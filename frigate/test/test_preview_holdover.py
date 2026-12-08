import errno
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

from frigate.output import output
from frigate.output.output import move_preview_frames


class TestPreviewHoldover(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.cache = os.path.join(self.root, "cache")
        self.clips = os.path.join(self.root, "clips")
        os.makedirs(os.path.join(self.cache, "preview_frames"))
        os.makedirs(self.clips)

        for name, value in (("CACHE_DIR", self.cache), ("CLIPS_DIR", self.clips)):
            patcher = patch.object(output, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

        self.frames = os.path.join(self.cache, "preview_frames")
        self.holdover = os.path.join(self.clips, "preview_restart_cache")

    def write(self, directory: str, name: str, data: bytes = b"frame") -> None:
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, name), "wb") as f:
            f.write(data)

    def test_round_trip(self):
        self.write(self.frames, "preview_front-1.0.webp", b"one")
        self.write(self.frames, "preview_front-2.0.webp", b"two")

        move_preview_frames("clips")
        self.assertFalse(os.path.exists(self.frames))
        self.assertEqual(
            sorted(os.listdir(self.holdover)),
            ["preview_front-1.0.webp", "preview_front-2.0.webp"],
        )

        move_preview_frames("cache")
        self.assertFalse(os.path.exists(self.holdover))
        with open(os.path.join(self.frames, "preview_front-2.0.webp"), "rb") as f:
            self.assertEqual(f.read(), b"two")

    def test_copies_across_filesystems_without_temp_files(self):
        self.write(self.frames, "preview_front-1.0.webp", b"one")
        real_rename = os.rename

        def cross_device(src, dst):
            if os.path.dirname(src) != os.path.dirname(dst):
                raise OSError(errno.EXDEV, "cross-device link")
            real_rename(src, dst)

        with patch("frigate.output.output.os.rename", side_effect=cross_device):
            move_preview_frames("clips")

        self.assertEqual(os.listdir(self.holdover), ["preview_front-1.0.webp"])
        self.assertFalse(os.path.exists(self.frames))

    def test_merges_into_an_existing_cache_and_drops_temp_leftovers(self):
        self.write(self.frames, "preview_front-3.0.webp")
        self.write(self.holdover, "preview_front-1.0.webp")
        # left by a move killed mid-copy
        self.write(self.holdover, ".preview_front-2.0.webp.tmp", b"half")

        move_preview_frames("cache")

        self.assertEqual(
            sorted(os.listdir(self.frames)),
            ["preview_front-1.0.webp", "preview_front-3.0.webp"],
        )
        self.assertFalse(os.path.exists(self.holdover))

    def test_a_failed_frame_keeps_the_source(self):
        self.write(self.frames, "preview_front-1.0.webp")

        with patch(
            "frigate.output.output._move_preview_frame",
            side_effect=OSError("share gone"),
        ):
            move_preview_frames("clips")

        self.assertEqual(os.listdir(self.frames), ["preview_front-1.0.webp"])


if __name__ == "__main__":
    unittest.main()
