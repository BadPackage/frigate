"""Tests for the live audio transcription process and its per-camera threads."""

import threading
import unittest
from unittest.mock import MagicMock, patch

from frigate.config import FrigateConfig
from frigate.events.audio_transcription import (
    AudioTranscriber,
    AudioTranscriptionProcess,
    transcription_enabled,
)


def _build_config(transcription: bool = True) -> FrigateConfig:
    return FrigateConfig(
        **{
            "mqtt": {"host": "mqtt"},
            "cameras": {
                "front_door": {
                    "ffmpeg": {
                        "inputs": [
                            {
                                "path": "rtsp://10.0.0.1:554/video",
                                "roles": ["detect", "audio"],
                            }
                        ]
                    },
                    "audio": {"enabled": True},
                    "audio_transcription": {"enabled": transcription},
                }
            },
        }
    )


class TestTranscriptionEnabled(unittest.TestCase):
    def test_audio_detection_alone_needs_no_process(self):
        assert not transcription_enabled(_build_config(transcription=False))

    def test_a_transcribing_camera_needs_the_process(self):
        assert transcription_enabled(_build_config())

    def test_a_camera_disabled_in_config_does_not_count(self):
        config = _build_config()
        config.cameras["front_door"].enabled_in_config = False

        assert not transcription_enabled(config)


class TestTranscriberSpawn(unittest.TestCase):
    def _process(self, config: FrigateConfig) -> AudioTranscriptionProcess:
        process = AudioTranscriptionProcess.__new__(AudioTranscriptionProcess)
        process.config = config
        process.embeddings_metrics = MagicMock()
        process.transcribers = {}
        process.model_runner = None
        process.genai_manager = None
        process.stop_event = threading.Event()
        process.logger = MagicMock()
        return process

    def test_spawns_for_a_transcribing_camera(self):
        config = _build_config()
        process = self._process(config)

        with patch("frigate.events.audio_transcription.AudioTranscriber") as thread:
            process.spawn_if_needed(config.cameras["front_door"])

        assert "front_door" in process.transcribers
        thread.return_value.start.assert_called_once()

    def test_skips_a_camera_without_transcription(self):
        config = _build_config(transcription=False)
        process = self._process(config)

        with patch("frigate.events.audio_transcription.AudioTranscriber") as thread:
            process.spawn_if_needed(config.cameras["front_door"])

        thread.assert_not_called()

    def test_does_not_respawn_for_a_camera_already_running(self):
        config = _build_config()
        process = self._process(config)
        process.transcribers["front_door"] = MagicMock()

        with patch("frigate.events.audio_transcription.AudioTranscriber") as thread:
            process.spawn_if_needed(config.cameras["front_door"])

        thread.assert_not_called()

    def test_skips_a_camera_whose_ffmpeg_update_has_not_arrived_yet(self):
        """The add update carries the camera before its ffmpeg inputs are
        applied, so the audio role can be briefly missing."""
        config = _build_config()
        camera = config.cameras["front_door"]
        camera.ffmpeg.inputs[0].roles = ["detect"]
        process = self._process(config)

        with patch("frigate.events.audio_transcription.AudioTranscriber") as thread:
            process.spawn_if_needed(camera)

        thread.assert_not_called()

    def test_a_removed_camera_stops_its_transcriber(self):
        config = _build_config()
        process = self._process(config)
        transcriber = MagicMock()
        transcriber.is_alive.return_value = False
        process.transcribers["front_door"] = transcriber

        process.stop_transcriber("front_door")

        transcriber.stop.assert_called_once()
        assert process.transcribers == {}


class TestTranscriberListening(unittest.TestCase):
    def _transcriber(self) -> AudioTranscriber:
        config = _build_config()

        with (
            patch("frigate.events.audio_transcription.InterProcessRequestor"),
            patch("frigate.events.audio_transcription.CameraConfigUpdateSubscriber"),
            patch(
                "frigate.events.audio_transcription.AudioTranscriptionRealTimeProcessor"
            ),
        ):
            return AudioTranscriber(
                config.cameras["front_door"],
                config,
                MagicMock(),
                None,
                threading.Event(),
            )

    def test_listens_only_while_live_transcription_is_on(self):
        transcriber = self._transcriber()
        camera = transcriber.camera_config

        camera.audio_transcription.live_enabled = True
        assert transcriber.listening()

        camera.audio_transcription.live_enabled = False
        assert not transcriber.listening()

    def test_follows_the_camera_and_audio_detection(self):
        transcriber = self._transcriber()
        camera = transcriber.camera_config
        camera.audio_transcription.live_enabled = True

        camera.audio.enabled = False
        assert not transcriber.listening()

        camera.audio.enabled = True
        camera.enabled = False
        assert not transcriber.listening()

    def test_unloads_the_model_while_not_listening(self):
        transcriber = self._transcriber()
        transcriber.camera_config.audio_transcription.live_enabled = False
        transcriber.camera_stop_event = MagicMock()
        transcriber.camera_stop_event.is_set.side_effect = [False, True]
        transcriber.processor_thread = MagicMock()
        transcriber.processor_thread.is_alive.return_value = False

        transcriber.run()

        transcriber.processor.check_unload_model.assert_called_once()  # type: ignore[attr-defined]
        transcriber.processor.process_audio.assert_not_called()  # type: ignore[attr-defined]
