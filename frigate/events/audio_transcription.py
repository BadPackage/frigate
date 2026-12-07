"""Live audio transcription of the cameras' audio.

Audio detection runs in the stream server, which also writes each camera's
decoded audio to a Unix socket for whoever listens. This process exists only
when a camera has audio transcription enabled: it reads those sockets and
feeds the transcription models, which run in Python (sherpa-onnx, Whisper or
a GenAI provider).
"""

import logging
import os
import socket
import threading
from multiprocessing.synchronize import Event as MpEvent
from typing import Any

import numpy as np

from frigate.comms.inter_process import InterProcessRequestor
from frigate.config import CameraConfig, FrigateConfig
from frigate.config.camera.updater import (
    CameraConfigUpdateEnum,
    CameraConfigUpdateSubscriber,
)
from frigate.config.classification import AudioTranscriptionModelEnum
from frigate.const import (
    AUDIO_DURATION,
    AUDIO_SAMPLE_RATE,
    CACHE_DIR,
    PROCESS_PRIORITY_HIGH,
)
from frigate.data_processing.common.audio_transcription.model import (
    AudioTranscriptionModelRunner,
)
from frigate.data_processing.real_time.audio_transcription import (
    AudioTranscriptionRealTimeProcessor,
)
from frigate.data_processing.types import DataProcessorMetrics
from frigate.util.process import FrigateProcess

logger = logging.getLogger(__name__)

# a chunk of 16-bit samples, the audio detector's 0.975 s
CHUNK_BYTES = int(round(AUDIO_DURATION * AUDIO_SAMPLE_RATE)) * 2


def audio_socket_path(camera: str) -> str:
    """The socket the stream server writes a camera's audio to."""
    return os.path.join(CACHE_DIR, f"audio_{camera}.sock")


def transcribes(camera: CameraConfig) -> bool:
    """Whether a camera has live transcription in its config."""
    return bool(camera.enabled_in_config and camera.audio_transcription.enabled)


def transcription_enabled(config: FrigateConfig) -> bool:
    """Whether any camera transcribes, which is when this process runs."""
    return any(transcribes(camera) for camera in config.cameras.values())


class AudioSocket:
    """A camera's audio from the stream server: 16 kHz mono s16le PCM, the
    format ffmpeg's `-f s16le -ar 16000 -ac 1` piped before."""

    def __init__(self, path: str) -> None:
        self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)

        try:
            self.socket.connect(path)
        except OSError:
            self.socket.close()
            raise

    def read(self, size: int, timeout: float) -> bytes | None:
        """Read exactly size bytes, or None when the audio stopped."""
        self.socket.settimeout(timeout)
        data = bytearray()

        while len(data) < size:
            try:
                chunk = self.socket.recv(size - len(data))
            except OSError:
                return None

            if not chunk:
                return None

            data += chunk

        return bytes(data)

    def close(self) -> None:
        self.socket.close()


class AudioTranscriptionProcess(FrigateProcess):
    """Runs a transcriber for each camera with audio transcription."""

    name = "frigate.audio_transcription"

    def __init__(
        self,
        config: FrigateConfig,
        embeddings_metrics: DataProcessorMetrics,
        stop_event: MpEvent,
    ):
        super().__init__(
            stop_event,
            PROCESS_PRIORITY_HIGH,
            name="frigate.audio_transcription",
            daemon=True,
        )

        self.config = config
        self.embeddings_metrics = embeddings_metrics

    def spawn_if_needed(self, camera: CameraConfig) -> None:
        """Start a transcriber for the camera once everything it needs has
        arrived. Returning early leaves the camera for the next poll."""
        name = camera.name
        if name is None or name in self.transcribers:
            return
        if not transcribes(camera):
            return
        # ffmpeg update may not have arrived yet
        if not any("audio" in i.roles for i in camera.ffmpeg.inputs):
            return
        thread = AudioTranscriber(
            camera,
            self.config,
            self.embeddings_metrics,
            self.model_runner,
            self.stop_event,  # type: ignore[arg-type]
            self.genai_manager,
        )
        self.transcribers[name] = thread
        thread.start()
        self.logger.info("Audio transcription started for %s", name)

    def stop_transcriber(self, camera: str) -> None:
        thread = self.transcribers.pop(camera, None)
        if thread is None:
            return

        thread.stop()
        thread.join(10)
        if thread.is_alive():
            self.logger.warning("Audio transcription for %s is still running", camera)
        else:
            self.logger.info("Audio transcription stopped for %s", camera)

    def run(self) -> None:
        self.pre_run_setup(self.config.logger)
        self.transcribers: dict[str, AudioTranscriber] = {}

        threading.current_thread().name = "process:audio_transcription"

        self.model_runner: AudioTranscriptionModelRunner | None = None
        self.genai_manager: Any = None

        if isinstance(
            self.config.audio_transcription.model, AudioTranscriptionModelEnum
        ):
            # AudioTranscriptionModelRunner.__init__ unconditionally fetches
            # sherpa-onnx or whisper weights, so only build it on the local path
            self.model_runner = AudioTranscriptionModelRunner(
                self.config.audio_transcription.device or "AUTO",
                self.config.audio_transcription.model_size,
            )
        else:
            # imported here rather than at module scope: frigate.genai pulls in
            # the provider SDKs, frigate.models, and the prompt builders. built
            # after the fork because SDK clients hold sockets and TLS state that
            # must not cross it; clients themselves stay lazy behind the role
            # property.
            from frigate.genai.manager import GenAIClientManager

            self.genai_manager = GenAIClientManager(self.config)

        config_subscriber = CameraConfigUpdateSubscriber(
            self.config,
            self.config.cameras,
            [
                CameraConfigUpdateEnum.add,
                CameraConfigUpdateEnum.ffmpeg,
                CameraConfigUpdateEnum.remove,
            ],
        )

        for camera in self.config.cameras.values():
            self.spawn_if_needed(camera)

        self.logger.info("Audio transcription process started (pid: %s)", self.pid)

        # poll for cameras added or removed at runtime
        while not self.stop_event.wait(timeout=1.0):
            updated_topics = config_subscriber.check_for_updates()

            for removed_camera in updated_topics.get(
                CameraConfigUpdateEnum.remove.name, []
            ):
                self.stop_transcriber(removed_camera)

            for camera in self.config.cameras.values():
                self.spawn_if_needed(camera)

        config_subscriber.stop()

        for thread in self.transcribers.values():
            thread.join(10)
            if thread.is_alive():
                self.logger.warning("Thread %s is still alive", thread.name)

        self.logger.info("Exiting audio transcription process")


class AudioTranscriber(threading.Thread):
    """Feeds a camera's audio to its transcription processor while live
    transcription is on."""

    def __init__(
        self,
        camera: CameraConfig,
        config: FrigateConfig,
        embeddings_metrics: DataProcessorMetrics,
        model_runner: AudioTranscriptionModelRunner | None,
        stop_event: threading.Event,
        genai_manager: Any = None,
    ) -> None:
        super().__init__(name=f"{camera.name}_audio_transcriber")

        self.camera_config = camera
        self.stop_event = stop_event
        # per-camera stop signal so one transcriber can be torn down at
        # runtime (e.g. on camera removal) without stopping the process
        self.camera_stop_event = threading.Event()
        self.logger = logging.getLogger(f"audio_transcription.{camera.name}")
        self.audio_listener: AudioSocket | None = None
        self.requestor = InterProcessRequestor()
        self.config_subscriber = CameraConfigUpdateSubscriber(
            None,
            {str(camera.name): camera},
            [
                CameraConfigUpdateEnum.audio,
                CameraConfigUpdateEnum.enabled,
                CameraConfigUpdateEnum.audio_transcription,
            ],
        )
        self.processor = AudioTranscriptionRealTimeProcessor(
            config=config,
            camera_config=camera,
            requestor=self.requestor,
            model_runner=model_runner,
            metrics=embeddings_metrics,
            stop_event=stop_event,
            genai_manager=genai_manager,
        )
        self.processor_thread = threading.Thread(
            target=self.processor.run,
            name=f"{camera.name}_transcription_processor",
            daemon=True,
        )

    def stop(self) -> None:
        """Signal this transcriber to exit its run loop and clean up."""
        self.camera_stop_event.set()

    def stopped(self) -> bool:
        return self.stop_event.is_set() or self.camera_stop_event.is_set()

    def listening(self) -> bool:
        """Whether the camera's audio is wanted: transcription follows audio
        detection, as it was fed from it."""
        camera = self.camera_config
        return bool(
            camera.enabled
            and camera.audio.enabled
            and camera.audio_transcription.live_enabled
        )

    def start_listening(self) -> None:
        assert self.camera_config.name is not None

        try:
            self.audio_listener = AudioSocket(
                audio_socket_path(self.camera_config.name)
            )
        except OSError:
            # the server hasn't started the camera yet
            self.audio_listener = None

    def stop_listening(self) -> None:
        if self.audio_listener is not None:
            self.audio_listener.close()

        self.audio_listener = None

    def read_audio(self) -> None:
        if self.audio_listener is None:
            self.start_listening()

            if self.audio_listener is None:
                self.camera_stop_event.wait(1)
                return

        # a few chunks' time without audio means the camera stopped sending it
        chunk = self.audio_listener.read(CHUNK_BYTES, timeout=AUDIO_DURATION * 5)

        if chunk is None:
            self.logger.debug("No audio from the stream server, reconnecting")
            self.stop_listening()
            self.camera_stop_event.wait(self.camera_config.ffmpeg.retry_interval)
            return

        self.processor.process_audio(
            {
                "id": f"{self.camera_config.name}_audio",
                "camera": self.camera_config.name,
            },
            np.frombuffer(chunk, dtype=np.int16),
        )

    def run(self) -> None:
        self.processor_thread.start()

        while not self.stopped():
            self.config_subscriber.check_for_updates()

            if self.listening():
                self.read_audio()
                continue

            # releases the model, or the GenAI state, once live
            # transcription is turned off
            self.stop_listening()
            self.processor.check_unload_model()
            self.camera_stop_event.wait(1)

        self.stop_listening()
        self.processor_thread.join(timeout=2)
        if self.processor_thread.is_alive():
            self.logger.warning(
                "Audio transcription thread %s is still alive",
                self.processor_thread.name,
            )
        self.requestor.stop()
        self.config_subscriber.stop()
