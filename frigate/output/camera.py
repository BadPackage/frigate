"""Handle outputting individual cameras via jsmpeg."""

import logging
import queue
import subprocess as sp
import threading
import time
from collections.abc import Callable
from multiprocessing.synchronize import Event as MpEvent
from typing import Any

from frigate.config import CameraConfig, FfmpegConfig, FrigateConfig
from frigate.output.ws_auth import ws_has_camera_access

logger = logging.getLogger(__name__)

# Grace period before shutting down an idle JSMpeg converter with no viewers
IDLE_TIMEOUT_SECONDS = 5.0

# How long stopping a converter waits for each of its threads before forcing
# FFmpeg down and moving on
SHUTDOWN_TIMEOUT_SECONDS = 10.0


class FFMpegConverter(threading.Thread):
    def __init__(
        self,
        camera: str,
        ffmpeg: FfmpegConfig,
        input_queue: queue.Queue[bytes | None],
        stop_event: MpEvent,
        in_width: int,
        in_height: int,
        out_width: int,
        out_height: int,
        quality: int,
        local_stop: threading.Event | None = None,
        should_stop_idle: Callable[[], bool] | None = None,
        idle_poll_interval: float = 0.5,
    ) -> None:
        super().__init__(name=f"{camera}_output_converter")
        self.camera = camera
        self.input_queue = input_queue
        self.stop_event = stop_event
        self.local_stop = local_stop
        self.should_stop_idle = should_stop_idle
        self.idle_poll_interval = max(0.01, min(idle_poll_interval, 0.5))

        ffmpeg_cmd = [
            ffmpeg.ffmpeg_path,
            "-threads",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-video_size",
            f"{in_width}x{in_height}",
            "-i",
            "pipe:",
            "-threads",
            "1",
            "-f",
            "mpegts",
            "-s",
            f"{out_width}x{out_height}",
            "-codec:v",
            "mpeg1video",
            "-q",
            f"{quality}",
            "-bf",
            "0",
            "pipe:",
        ]

        self.process = sp.Popen(
            ffmpeg_cmd,
            stdout=sp.PIPE,
            stderr=sp.DEVNULL,
            stdin=sp.PIPE,
            start_new_session=True,
        )

    def _should_stop(self) -> bool:
        return self.stop_event.is_set() or (
            self.local_stop is not None and self.local_stop.is_set()
        )

    def __write(self, b: bytes) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write(b)

    def read(self, length: int) -> Any:
        try:
            return self.process.stdout.read1(length)  # type: ignore[union-attr]
        except ValueError:
            return False

    def kill(self) -> None:
        """Kill FFmpeg so a write blocked on its full stdin pipe fails."""
        if self.process.poll() is None:
            try:
                self.process.kill()
            except OSError:
                pass

    def exit(self) -> None:
        if self.process.stdin is not None:
            try:
                self.process.stdin.close()
            except OSError:
                pass

        if self.process.poll() is None:
            self.process.terminate()

            try:
                self.process.wait(timeout=5)
            except sp.TimeoutExpired:
                self.process.kill()
                self.process.wait()

    def run(self) -> None:
        while not self._should_stop():
            try:
                frame = self.input_queue.get(True, timeout=self.idle_poll_interval)
                if frame is None:
                    break
                self.__write(frame)
            except queue.Empty:
                if self.should_stop_idle is not None and self.should_stop_idle():
                    break
            except OSError:
                logger.debug("JSMpeg ffmpeg stdin closed for %s", self.camera)
                break

        self.exit()


class BroadcastThread(threading.Thread):
    def __init__(
        self,
        camera: str,
        converter: FFMpegConverter,
        websocket_server: Any,
        stop_event: MpEvent,
        config: FrigateConfig,
        local_stop: threading.Event | None = None,
    ) -> None:
        super().__init__(name=f"{camera}_output_broadcaster")
        self.camera = camera
        self.converter = converter
        self.websocket_server = websocket_server
        self.stop_event = stop_event
        self.local_stop = local_stop
        self.config = config

    def _should_stop(self) -> bool:
        return self.stop_event.is_set() or (
            self.local_stop is not None and self.local_stop.is_set()
        )

    def run(self) -> None:
        # Drain FFmpeg's stdout until it exits, even after a stop request. If
        # output stopped being read, FFmpeg would block writing it, the
        # converter would block writing frames to FFmpeg, and joining the
        # converter would never return
        while True:
            buf = self.converter.read(65536)
            if not buf:
                # read1() only returns nothing at EOF, once FFmpeg has exited
                break

            if self._should_stop():
                continue

            manager = self.websocket_server.manager
            with manager.lock:
                websockets = manager.websockets.copy()
                ws_iter = iter(websockets.values())

            for ws in ws_iter:
                if (
                    not ws.terminated
                    and ws.environ.get("PATH_INFO") == f"/{self.camera}"
                    and ws_has_camera_access(ws, self.camera, self.config)
                ):
                    ws.send(buf, binary=True)


class JsmpegCamera:
    """Lazily manages an FFmpeg mpeg1video converter for a camera's JSMpeg stream."""

    def __init__(
        self,
        config: CameraConfig,
        frigate_config: FrigateConfig,
        stop_event: MpEvent,
        websocket_server: Any,
        idle_timeout: float = IDLE_TIMEOUT_SECONDS,
    ) -> None:
        self.config = config
        self.frigate_config = frigate_config
        self.stop_event = stop_event
        self.websocket_server = websocket_server
        self.idle_timeout = idle_timeout
        self.width = int(
            config.live.height * (config.frame_shape[1] / config.frame_shape[0])
        )
        self._lock = threading.Lock()
        self._input: queue.Queue[bytes | None] | None = None
        self._converter: FFMpegConverter | None = None
        self._broadcaster: BroadcastThread | None = None
        self._converter_stop: threading.Event | None = None
        self._last_client_time: float = 0.0

    @property
    def is_running(self) -> bool:
        """Return True when the converter thread is currently active."""
        with self._lock:
            return (
                self._converter is not None
                and self._converter.is_alive()
                and self._converter_stop is not None
                and not self._converter_stop.is_set()
            )

    def has_active_clients(self) -> bool:
        """Return True when at least one authorized JSMpeg websocket is connected."""
        manager = self.websocket_server.manager
        with manager.lock:
            websockets = list(manager.websockets.values())

        camera_name = self.config.name or ""
        target_path = f"/{camera_name}"
        return any(
            not ws.terminated
            and ws.environ.get("PATH_INFO") == target_path
            and ws_has_camera_access(ws, camera_name, self.frigate_config)
            for ws in websockets
        )

    def _should_stop_idle(self, converter_stop: threading.Event) -> bool:
        has_clients = self.has_active_clients()
        now = time.monotonic()

        with self._lock:
            if self._converter_stop is not converter_stop:
                return True
            if has_clients:
                self._last_client_time = now
                return False
            if now - self._last_client_time >= self.idle_timeout:
                converter_stop.set()
                return True
            return False

    def _detach_converter_locked(
        self,
    ) -> tuple[
        FFMpegConverter | None,
        BroadcastThread | None,
        threading.Event | None,
        queue.Queue[bytes | None] | None,
    ]:
        converter = self._converter
        broadcaster = self._broadcaster
        converter_stop = self._converter_stop
        input_queue = self._input
        self._converter = None
        self._broadcaster = None
        self._converter_stop = None
        self._input = None
        return converter, broadcaster, converter_stop, input_queue

    @staticmethod
    def _shutdown_detached(
        converter: FFMpegConverter | None,
        broadcaster: BroadcastThread | None,
        converter_stop: threading.Event | None,
        input_queue: queue.Queue[bytes | None] | None,
    ) -> None:
        if converter_stop is not None:
            converter_stop.set()

        if input_queue is not None:
            # Wake the converter thread immediately if waiting on queue.get()
            try:
                input_queue.put_nowait(None)
            except queue.Full:
                try:
                    input_queue.get_nowait()
                    input_queue.put_nowait(None)
                except queue.Empty, queue.Full:
                    pass

        if converter is not None:
            converter.join(timeout=SHUTDOWN_TIMEOUT_SECONDS)
            if converter.is_alive():
                # The converter is stuck writing a frame because nothing is
                # draining FFmpeg's output (e.g. a viewer that stopped reading)
                logger.warning(
                    "JSMpeg converter for %s did not stop, killing ffmpeg",
                    converter.camera,
                )
                converter.kill()
                converter.join(timeout=SHUTDOWN_TIMEOUT_SECONDS)

        if broadcaster is not None:
            broadcaster.join(timeout=SHUTDOWN_TIMEOUT_SECONDS)
            if broadcaster.is_alive():
                logger.warning(
                    "JSMpeg broadcaster for %s is stuck sending to a viewer",
                    broadcaster.camera,
                )
                # Closing stdout under a thread still reading it is unsafe
                return

        if converter is not None and converter.process.stdout is not None:
            try:
                converter.process.stdout.close()
            except OSError:
                pass

    def _start_converter_locked(self) -> queue.Queue[bytes | None]:
        camera_name = self.config.name or ""
        input_queue: queue.Queue[bytes | None] = queue.Queue(
            maxsize=max(1, self.config.detect.fps)
        )
        converter_stop = threading.Event()
        converter = FFMpegConverter(
            camera_name,
            self.config.ffmpeg,
            input_queue,
            self.stop_event,
            self.config.frame_shape[1],
            self.config.frame_shape[0],
            self.width,
            self.config.live.height,
            self.config.live.quality,
            local_stop=converter_stop,
            should_stop_idle=lambda: self._should_stop_idle(converter_stop),
            idle_poll_interval=min(0.5, self.idle_timeout / 2),
        )
        broadcaster = BroadcastThread(
            camera_name,
            converter,
            self.websocket_server,
            self.stop_event,
            self.frigate_config,
            local_stop=converter_stop,
        )

        converter.start()
        broadcaster.start()
        self._input = input_queue
        self._converter = converter
        self._broadcaster = broadcaster
        self._converter_stop = converter_stop
        logger.debug("Started JSMpeg converter for %s", camera_name)
        return input_queue

    def write_frame(self, frame_bytes: bytes) -> None:
        """Forward a raw YUV frame to FFmpeg when JSMpeg clients are connected."""
        if self.stop_event.is_set():
            return

        if not self.has_active_clients():
            self.check_idle(has_clients=False)
            return

        detached = None
        input_queue: queue.Queue[bytes | None] | None = None
        now = time.monotonic()

        with self._lock:
            self._last_client_time = now
            needs_start = (
                self._converter is None
                or self._converter_stop is None
                or self._converter_stop.is_set()
                or not self._converter.is_alive()
            )
            if needs_start:
                if self._converter is not None:
                    detached = self._detach_converter_locked()
                else:
                    input_queue = self._start_converter_locked()
            else:
                input_queue = self._input

        if detached is not None:
            self._shutdown_detached(*detached)
            if self.stop_event.is_set():
                return

            with self._lock:
                self._last_client_time = time.monotonic()
                if self._converter is None:
                    input_queue = self._start_converter_locked()
                else:
                    input_queue = self._input

        if input_queue is not None:
            try:
                input_queue.put_nowait(frame_bytes)
            except queue.Full:
                # drop frames if queue is full
                pass

    def check_idle(self, has_clients: bool | None = None) -> None:
        """Stop the converter if no clients have been connected past the grace period."""
        converter = self._converter
        if converter is None:
            return

        if has_clients is None:
            has_clients = self.has_active_clients()

        now = time.monotonic()
        detached = None

        with self._lock:
            if self._converter is None:
                return
            if has_clients:
                self._last_client_time = now
                return
            already_stopping = (
                self._converter_stop is not None and self._converter_stop.is_set()
            ) or not self._converter.is_alive()
            if already_stopping or (now - self._last_client_time >= self.idle_timeout):
                detached = self._detach_converter_locked()

        if detached is not None:
            self._shutdown_detached(*detached)
            logger.debug("Stopped idle JSMpeg converter for %s", self.config.name or "")

    def stop(self) -> None:
        """Stop the converter and broadcaster threads if they were started."""
        with self._lock:
            detached = self._detach_converter_locked()

        self._shutdown_detached(*detached)
