"""Regression tests for runtime camera add and delete handling."""

import asyncio
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from frigate.ptz.autotrack import PtzAutoTracker
from frigate.review.maintainer import ReviewSegmentMaintainer
from frigate.util import camera_cleanup


class TestReviewMaintainerRemoval(unittest.TestCase):
    def test_camera_removal_ends_segment_and_clears_state(self):
        maintainer = ReviewSegmentMaintainer.__new__(ReviewSegmentMaintainer)
        maintainer.active_review_segments = {"deleted_cam": MagicMock()}
        maintainer.indefinite_events = {"deleted_cam": {"1234.5-abcdef": 1.0}}
        maintainer.recent_classification_state_changes = {
            "deleted_cam": [{"model": "gate", "from": "a", "to": "b", "timestamp": 1.0}]
        }
        maintainer.forcibly_end_segment = MagicMock()
        maintainer.frame_manager = MagicMock()

        maintainer._handle_camera_removed("deleted_cam")

        maintainer.forcibly_end_segment.assert_called_once_with("deleted_cam")
        maintainer.frame_manager.close_camera.assert_called_once_with("deleted_cam")
        self.assertNotIn("deleted_cam", maintainer.indefinite_events)
        self.assertNotIn("deleted_cam", maintainer.recent_classification_state_changes)


class TestAutotrackerMoveQueue(unittest.TestCase):
    def test_move_queue_drops_move_for_removed_camera(self):
        tracker = PtzAutoTracker.__new__(PtzAutoTracker)
        tracker.stop_event = MagicMock()
        # one pass through the loop, then stop
        tracker.stop_event.is_set.side_effect = [False, True]
        tracker.ptz_metrics = {}
        tracker.move_queues = {"deleted_cam": asyncio.Queue()}
        tracker.move_queue_locks = {"deleted_cam": asyncio.Lock()}
        tracker.onvif = MagicMock()
        tracker.config = SimpleNamespace(cameras={})
        tracker.move_queues["deleted_cam"].put_nowait((1234.5, 0.1, 0.1, 0.0))

        asyncio.run(tracker._process_move_queue("deleted_cam"))

        tracker.onvif._move_relative.assert_not_called()


class TestDetectedFramesProxyFallback(unittest.TestCase):
    def test_get_current_frame_time_is_zero_when_rpc_unavailable(self):
        from frigate.detectors.enrichment_client import EnrichmentError
        from frigate.track.object_processing import DetectedFramesProxy

        client = MagicMock()
        client.state_current_frame_time.side_effect = EnrichmentError("offline")
        client.state_has_tracked_object.side_effect = EnrichmentError("offline")
        client.state_live_objects.side_effect = EnrichmentError("offline")
        cfg = SimpleNamespace(
            cameras={},
            birdseye=SimpleNamespace(enabled=False, restream=False),
        )
        proxy = DetectedFramesProxy(cfg, enrichment_client=client)  # type: ignore[arg-type]

        self.assertEqual(proxy.get_current_frame_time("deleted_cam"), 0.0)
        self.assertIsNone(proxy.has_tracked_object("1234.5-abcdef"))
        self.assertIsNone(proxy.get_live_objects("deleted_cam"))


class TestCameraFileCleanup(unittest.TestCase):
    def test_delete_keeps_media_of_camera_sharing_name_prefix(self):
        own = [
            "front-1700000000.123456-abc123.jpg",
            "front-1700000000.123456-abc123-clean.webp",
            "review/thumb-front-1700000000.5-abc123.webp",
        ]
        other = [
            "front-door-1700000000.123456-def456.jpg",
            "front-door-1700000000.123456-def456-clean.webp",
            "review/thumb-front-door-1700000000.5-def456.webp",
        ]

        with tempfile.TemporaryDirectory() as clips:
            os.makedirs(os.path.join(clips, "review"))
            for name in own + other:
                open(os.path.join(clips, name), "w").close()

            with patch.multiple(
                camera_cleanup, CLIPS_DIR=clips, RECORD_DIR=clips, THUMB_DIR=clips
            ):
                camera_cleanup.cleanup_camera_files("front")

            remaining = [
                n for n in own + other if os.path.exists(os.path.join(clips, n))
            ]

        self.assertEqual(remaining, other)

    def test_delete_removes_recordings_and_keeps_colliding_dirs(self):
        own = [
            "recordings/2026-11-22/10/front/00.00.mp4",
            "recordings/2026-11-22/10/front@sub/00.00.mp4",
            "recordings/2026-11-23/03/front/10.00.mp4",
            "clips/thumbs/front/a.webp",
            "clips/previews/front/1.mp4",
            "clips/lpr/front/a/1.jpg",
            "clips/triggers/front/t.webp",
        ]
        other = [
            "recordings/2026-11-22/10/front_door/00.00.mp4",
            "recordings/front/keep.mp4",
            "clips/front/dataset/a.jpg",
            "clips/thumbs/front_door/b.webp",
        ]

        with tempfile.TemporaryDirectory() as root:
            for name in own + other:
                path = os.path.join(root, name)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                open(path, "w").close()

            clips = os.path.join(root, "clips")
            with patch.multiple(
                camera_cleanup,
                CLIPS_DIR=clips,
                RECORD_DIR=os.path.join(root, "recordings"),
                THUMB_DIR=os.path.join(clips, "thumbs"),
            ):
                camera_cleanup.cleanup_camera_files("front")

            remaining = [
                n for n in own + other if os.path.exists(os.path.join(root, n))
            ]

        self.assertEqual(remaining, other)
