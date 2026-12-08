import os
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from frigate.config import FrigateConfig
from frigate.output import preview
from frigate.output.preview import FFMpegConverter, is_complete_preview_frame
from frigate.util.image import write_image


class PreviewCacheTestCase(unittest.TestCase):
    def setUp(self):
        # a directory of its own so test groups running in parallel can't
        # delete each other's preview frames
        self.cache_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.cache_dir, ignore_errors=True)
        os.mkdir(os.path.join(self.cache_dir, preview.FOLDER_PREVIEW_FRAMES))

        for name in ("CACHE_DIR", "CLIPS_DIR"):
            patcher = patch(f"frigate.output.preview.{name}", self.cache_dir)
            patcher.start()
            self.addCleanup(patcher.stop)

        chown = patch("frigate.output.preview.chown_to_runtime")
        chown.start()
        self.addCleanup(chown.stop)

    def frame_path(self, frame_time: float) -> str:
        return preview.get_cache_image_name("front", frame_time)

    def write_frame(self, frame_time: float) -> str:
        path = self.frame_path(frame_time)
        self.assertTrue(write_image(path, np.full((18, 32, 3), 90, np.uint8)))
        return path

    def write_bytes(self, frame_time: float, data: bytes) -> str:
        path = self.frame_path(frame_time)

        with open(path, "wb") as f:
            f.write(data)

        return path


class TestCompletePreviewFrame(PreviewCacheTestCase):
    def test_complete_frame(self):
        self.assertTrue(is_complete_preview_frame(self.write_frame(1.0)))

    def test_empty_truncated_and_missing_frames(self):
        with open(self.write_frame(1.0), "rb") as f:
            data = f.read()

        self.assertFalse(is_complete_preview_frame(self.write_bytes(2.0, b"")))
        self.assertFalse(
            is_complete_preview_frame(self.write_bytes(3.0, data[: len(data) // 2]))
        )
        self.assertFalse(is_complete_preview_frame(self.frame_path(4.0)))


class TestFFMpegConverter(PreviewCacheTestCase):
    def setUp(self):
        super().setUp()
        config = FrigateConfig(
            mqtt={"host": "mqtt"},
            cameras={
                "front": {
                    "ffmpeg": {
                        "inputs": [
                            {"path": "rtsp://10.0.0.1:554/video", "roles": ["detect"]}
                        ]
                    }
                }
            },
        )
        self.camera = config.cameras["front"]
        self.requestor = MagicMock()

    def run_converter(self, frame_times: list[float]) -> MagicMock:
        with patch("frigate.output.preview.sp.run") as run:
            run.return_value.returncode = 0
            FFMpegConverter(self.camera, frame_times, self.requestor).run()

        return run

    def test_skips_incomplete_frames(self):
        self.write_bytes(10.0, b"")
        self.write_frame(11.0)
        self.write_bytes(12.0, b"RIFF")
        self.write_frame(13.0)

        run = self.run_converter([10.0, 11.0, 12.0, 13.0])

        playlist = run.call_args.kwargs["input"]
        self.assertNotIn(self.frame_path(10.0), playlist)
        self.assertNotIn(self.frame_path(12.0), playlist)
        self.assertEqual(
            playlist.splitlines(),
            [
                f"file '{self.frame_path(11.0)}'",
                "duration 2.0",
                f"file '{self.frame_path(13.0)}'",
            ],
        )

        inserted = self.requestor.send_data.call_args.args[1]
        self.assertEqual(inserted["start_time"], 11.0)
        self.assertEqual(inserted["end_time"], 13.0)

        # broken frames are cleaned up too; the last frame starts the next hour
        self.assertFalse(os.path.exists(self.frame_path(10.0)))
        self.assertFalse(os.path.exists(self.frame_path(12.0)))
        self.assertTrue(os.path.exists(self.frame_path(13.0)))

    def test_no_complete_frames_skips_ffmpeg(self):
        self.write_bytes(10.0, b"")
        self.write_bytes(11.0, b"")

        run = self.run_converter([10.0, 11.0])

        run.assert_not_called()
        self.requestor.send_data.assert_not_called()
        self.assertFalse(os.path.exists(self.frame_path(10.0)))


if __name__ == "__main__":
    unittest.main()
