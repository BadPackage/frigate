"""Tests for local Whisper post-event audio transcription over enrichment RPC."""

import ast
import builtins
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

from frigate.config import FrigateConfig
from frigate.const import MODEL_CACHE_DIR, UPDATE_EVENT_DESCRIPTION
from frigate.data_processing.post.audio_transcription import (
    AudioTranscriptionPostProcessor,
)
from frigate.data_processing.types import PostProcessDataEnum
from frigate.detectors.enrichment_client import EnrichmentError, WhisperResult
from frigate.types import TrackedObjectUpdateTypesEnum


def _make_config(
    *,
    language: str = "auto",
    device: str = "CPU",
    semantic_search_enabled: bool = False,
) -> FrigateConfig:
    return FrigateConfig(
        **{
            "mqtt": {"host": "mqtt"},
            "semantic_search": {"enabled": semantic_search_enabled},
            "audio_transcription": {
                "enabled": True,
                "model": "whisper",
                "language": language,
                "device": device,
            },
            "cameras": {
                "front": {
                    "ffmpeg": {
                        "inputs": [
                            {
                                "path": "rtsp://10.0.0.1:554/video",
                                "roles": ["detect", "audio"],
                            }
                        ]
                    },
                    "detect": {"height": 1080, "width": 1920, "fps": 5},
                    "audio": {"enabled": True},
                }
            },
        }
    )


def _tracked_object_payload(event_id: str = "1700.1-xyz") -> dict[str, Any]:
    return {
        "event_id": event_id,
        "camera": "front",
        "event": {
            "id": event_id,
            "camera": "front",
            "start_time": 100.0,
            "end_time": 112.0,
            "data": {},
        },
    }


class TestAudioTranscriptionWhisper(unittest.TestCase):
    def test_gpu_auto_language_publishes_and_embeds_without_temp_files(self) -> None:
        config = _make_config(
            language="auto",
            device="GPU",
            semantic_search_enabled=True,
        )
        requestor = MagicMock()
        embeddings = MagicMock()
        client = MagicMock()
        client.whisper_transcribe_wav.return_value = WhisperResult(
            text="  <|en|>someone is at the porch<|endoftext|>  ",
            language="en",
            device="CUDA",
            model_size="small",
        )

        processor = AudioTranscriptionPostProcessor(
            config,
            requestor,
            embeddings,
            MagicMock(),
            client=client,
        )
        self.assertFalse(processor._use_genai)

        wav_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 32
        real_open = builtins.open
        opened_for_write: list[str] = []

        def tracking_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            if any(flag in mode for flag in ("w", "a", "x", "+")):
                opened_for_write.append(str(file))
            return real_open(file, mode, *args, **kwargs)

        with (
            patch(
                "frigate.data_processing.post.audio_transcription.get_audio_from_recording",
                return_value=wav_bytes,
            ),
            patch("builtins.open", side_effect=tracking_open),
        ):
            processor.process_data(
                _tracked_object_payload(), PostProcessDataEnum.tracked_object
            )

        self.assertEqual(opened_for_write, [])
        client.whisper_transcribe_wav.assert_called_once_with(
            wav_bytes,
            language=None,
            device="GPU",
            model_size="small",
            model_dir=MODEL_CACHE_DIR,
        )
        requestor.send_data.assert_called_once_with(
            UPDATE_EVENT_DESCRIPTION,
            {
                "type": TrackedObjectUpdateTypesEnum.description,
                "id": "1700.1-xyz",
                "description": "someone is at the porch",
                "camera": "front",
            },
        )
        embeddings.embed_description.assert_called_once_with(
            "1700.1-xyz", "someone is at the porch"
        )

    def test_cpu_explicit_language_without_semantic_search(self) -> None:
        config = _make_config(
            language="en",
            device="CPU",
            semantic_search_enabled=False,
        )
        requestor = MagicMock()
        embeddings = MagicMock()
        client = MagicMock()
        client.whisper_transcribe_wav.return_value = WhisperResult(
            text="package delivered",
            language="en",
            device="CPU",
            model_size="small",
        )

        processor = AudioTranscriptionPostProcessor(
            config,
            requestor,
            embeddings,
            MagicMock(),
            client=client,
        )

        wav_bytes = b"RIFF....WAVEdata"
        with patch(
            "frigate.data_processing.post.audio_transcription.get_audio_from_recording",
            return_value=wav_bytes,
        ):
            processor.process_data(
                {
                    "event_id": "rec-1",
                    "camera": "front",
                    "frame_time": 200.0,
                    "recordings_available": 240.0,
                },
                PostProcessDataEnum.recording,
            )

        client.whisper_transcribe_wav.assert_called_once_with(
            wav_bytes,
            language="en",
            device="CPU",
            model_size="small",
            model_dir=MODEL_CACHE_DIR,
        )
        requestor.send_data.assert_called_once_with(
            UPDATE_EVENT_DESCRIPTION,
            {
                "type": TrackedObjectUpdateTypesEnum.description,
                "id": "rec-1",
                "description": "package delivered",
                "camera": "front",
            },
        )
        embeddings.embed_description.assert_not_called()

    def test_silent_or_empty_transcript_publishes_nothing(self) -> None:
        config = _make_config(semantic_search_enabled=True)
        requestor = MagicMock()
        embeddings = MagicMock()
        client = MagicMock()
        client.whisper_transcribe_wav.return_value = WhisperResult(
            text="   ",
            language="en",
            device="CPU",
            model_size="small",
        )

        processor = AudioTranscriptionPostProcessor(
            config,
            requestor,
            embeddings,
            MagicMock(),
            client=client,
        )

        with patch(
            "frigate.data_processing.post.audio_transcription.get_audio_from_recording",
            return_value=b"RIFF....WAVE",
        ):
            processor.process_data(
                _tracked_object_payload(), PostProcessDataEnum.tracked_object
            )

        requestor.send_data.assert_not_called()
        embeddings.embed_description.assert_not_called()

    def test_retries_once_on_connection_error(self) -> None:
        config = _make_config(language="en", device="GPU")
        requestor = MagicMock()
        embeddings = MagicMock()
        client = MagicMock()
        client.whisper_transcribe_wav.side_effect = [
            BrokenPipeError("detector restarted"),
            WhisperResult(
                text="recovered after restart",
                language="en",
                device="CUDA",
                model_size="small",
            ),
        ]

        processor = AudioTranscriptionPostProcessor(
            config,
            requestor,
            embeddings,
            MagicMock(),
            client=client,
        )

        with (
            patch(
                "frigate.data_processing.post.audio_transcription.get_audio_from_recording",
                return_value=b"RIFF....WAVE",
            ),
            self.assertLogs(
                "frigate.data_processing.post.audio_transcription", "WARNING"
            ),
        ):
            processor.process_data(
                _tracked_object_payload(), PostProcessDataEnum.tracked_object
            )

        self.assertEqual(client.whisper_transcribe_wav.call_count, 2)
        requestor.send_data.assert_called_once()
        payload = requestor.send_data.call_args.args[1]
        self.assertEqual(payload["description"], "recovered after restart")

    def test_returns_none_gracefully_on_enrichment_error_and_repeated_io_error(
        self,
    ) -> None:
        config = _make_config()
        requestor = MagicMock()
        embeddings = MagicMock()
        client = MagicMock()
        client.whisper_transcribe_wav.side_effect = EnrichmentError(
            "whisper model load failed"
        )

        processor = AudioTranscriptionPostProcessor(
            config,
            requestor,
            embeddings,
            MagicMock(),
            client=client,
        )

        with (
            patch(
                "frigate.data_processing.post.audio_transcription.get_audio_from_recording",
                return_value=b"RIFF....WAVE",
            ),
            self.assertLogs(
                "frigate.data_processing.post.audio_transcription", "ERROR"
            ),
        ):
            processor.process_data(
                _tracked_object_payload(), PostProcessDataEnum.tracked_object
            )

        # EnrichmentError must not trigger a retry
        self.assertEqual(client.whisper_transcribe_wav.call_count, 1)
        requestor.send_data.assert_not_called()

        # Repeated OSError/EOFError exhausts the single retry and returns cleanly
        client.whisper_transcribe_wav.reset_mock()
        client.whisper_transcribe_wav.side_effect = [
            EOFError("closed"),
            OSError("still down"),
        ]
        with (
            patch(
                "frigate.data_processing.post.audio_transcription.get_audio_from_recording",
                return_value=b"RIFF....WAVE",
            ),
            self.assertLogs(
                "frigate.data_processing.post.audio_transcription", "ERROR"
            ),
        ):
            processor.process_data(
                _tracked_object_payload(), PostProcessDataEnum.tracked_object
            )

        self.assertEqual(client.whisper_transcribe_wav.call_count, 2)
        requestor.send_data.assert_not_called()

    def test_lazy_enrichment_client_lookup(self) -> None:
        config = _make_config()
        requestor = MagicMock()
        mock_client = MagicMock()
        mock_client.whisper_transcribe_wav.return_value = WhisperResult(
            text="lazy lookup works",
            language="en",
            device="CPU",
            model_size="small",
        )

        with patch(
            "frigate.data_processing.post.audio_transcription.get_enrichment_client",
            return_value=mock_client,
        ) as get_client:
            processor = AudioTranscriptionPostProcessor(
                config,
                requestor,
                MagicMock(),
                MagicMock(),
            )
            get_client.assert_not_called()

            with patch(
                "frigate.data_processing.post.audio_transcription.get_audio_from_recording",
                return_value=b"RIFF....WAVE",
            ):
                processor.process_data(
                    _tracked_object_payload(), PostProcessDataEnum.tracked_object
                )

            get_client.assert_called_once()
            mock_client.whisper_transcribe_wav.assert_called_once()

    def test_audio_transcription_module_has_zero_faster_whisper_imports(self) -> None:
        module_path = (
            Path(__file__).resolve().parents[1]
            / "data_processing"
            / "post"
            / "audio_transcription.py"
        )
        source = module_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(module_path))

        imported_modules: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_modules.append(node.module)

        for name in imported_modules:
            self.assertNotIn("faster_whisper", name)
        self.assertNotIn("faster_whisper", source)
        self.assertNotIn("WhisperModel", source)


if __name__ == "__main__":
    unittest.main()
