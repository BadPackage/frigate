"""Tests for how cameras are handed to their trackers in frigate-detector."""

import json
import mmap
import os
import queue
import struct
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import zmq

from frigate import camera as camera_module
from frigate.camera import PTZ_METRICS_SIZE, PTZMetrics
from frigate.config import FrigateConfig
from frigate.object_detection.base import assign_detector
from frigate.track.receiver import TrackedObjectReceiver, decode
from frigate.video.detect import CameraTracker, run_lengths, tracker_settings


def frigate_config(camera: dict) -> FrigateConfig:
    return FrigateConfig(
        **{
            "mqtt": {"host": "mqtt"},
            "cameras": {
                "front": {
                    "ffmpeg": {
                        "inputs": [
                            {"path": "rtsp://10.0.0.1/main", "roles": ["detect"]}
                        ]
                    },
                    "detect": {"width": 64, "height": 48, "fps": 5},
                    **camera,
                }
            },
        }
    )


class TestRunLengths(unittest.TestCase):
    def test_runs_start_with_unset_pixels(self):
        self.assertEqual(run_lengths(np.array([0, 0, 1, 1, 1, 0])), [2, 3, 1])
        self.assertEqual(run_lengths(np.array([[255, 0], [0, 0]])), [0, 1, 3])
        self.assertEqual(run_lengths(np.array([1, 1])), [0, 2])
        self.assertEqual(run_lengths(np.array([], np.uint8)), [0])

    def test_runs_cover_the_mask(self):
        mask = np.random.default_rng(1).integers(0, 2, (37, 53))
        runs = run_lengths(mask)
        decoded = np.concatenate(
            [np.full(n, i % 2, np.int64) for i, n in enumerate(runs)]
        )
        np.testing.assert_array_equal(decoded, mask.ravel())


class TestTrackerSettings(unittest.TestCase):
    def test_settings_follow_the_camera_config(self):
        config = frigate_config(
            {
                "objects": {
                    "track": ["person", "car"],
                    "filters": {"car": {"min_area": 50}},
                },
                "motion": {
                    "mask": {"m": {"coordinates": "0,0,0.5,0,0.5,0.5,0,0.5"}},
                },
            }
        )
        camera = config.cameras["front"]
        model = config.model_for_camera("front")
        settings = tracker_settings(camera, model)

        self.assertEqual(settings["name"], "front")
        self.assertEqual((settings["width"], settings["height"]), (64, 48))
        self.assertEqual(settings["track"], ["person", "car"])
        self.assertEqual(settings["filters"]["car"]["min_area"], 50)
        self.assertEqual(settings["input_pixel_format"], model.input_pixel_format.value)
        self.assertFalse(settings["autotracking"]["zooming"])
        self.assertIn("license_plate", settings["all_attributes"])

        # the motion mask, shrunk to the motion frame (frame_height rows), is
        # where motion is ignored; the estimator's mask is where it is looked for
        frame_height = camera.motion.frame_height
        motion_mask = settings["motion"]["mask"]
        self.assertEqual(sum(motion_mask), frame_height * (frame_height * 64 // 48))
        self.assertGreater(motion_mask[1], 0)
        self.assertEqual(
            settings["autotracking"]["motion_mask"],
            run_lengths(camera.motion.rasterized_mask),
        )

        # the settings are what the detector reads as JSON
        json.dumps(settings)

    def test_a_dedicated_lpr_camera_has_no_plate_attribute(self):
        config = frigate_config({"type": "lpr"})
        settings = tracker_settings(
            config.cameras["front"], config.model_for_camera("front")
        )

        self.assertNotIn("license_plate", settings["all_attributes"])
        self.assertTrue(
            all("license_plate" not in a for a in settings["attributes_map"].values())
        )

    def test_camera_tracker_setup_includes_runner_name(self):
        config = frigate_config({})
        camera = config.cameras["front"]
        model = config.model_for_camera("front")
        detector = SimpleNamespace(name="onnx:0")
        ptz = SimpleNamespace(path=None)
        tracker = CameraTracker(
            camera,
            model,
            detector,
            SimpleNamespace(),
            ptz,
            [],
            SimpleNamespace(),
        )

        setup = tracker.setup()
        self.assertEqual(setup["name"], "front")
        self.assertEqual(setup["runner"], "onnx:0")


class TestPtzMetrics(unittest.TestCase):
    def test_values_are_shared_through_the_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(camera_module, "PTZ_METRICS_DIR", tmp):
                metrics = PTZMetrics("front")

            self.assertEqual(metrics.path, os.path.join(tmp, "frigate_ptz_front"))
            self.assertTrue(metrics.motor_stopped.is_set())
            self.assertFalse(metrics.reset.is_set())

            metrics.start_time.value = 12.5
            metrics.stop_time.value = 13.25
            metrics.reset.set()
            metrics.motor_stopped.clear()

            # the layout the tracker in frigate-detector reads
            with open(metrics.path, "r+b") as f:
                block = mmap.mmap(f.fileno(), PTZ_METRICS_SIZE)
                self.assertEqual(struct.unpack_from("<dd", block, 0), (12.5, 13.25))
                self.assertEqual((block[48], block[49]), (0, 1))
                # and writes
                struct.pack_into("<d", block, 16, 99.5)
                block[49] = 0
                block.close()

            self.assertEqual(metrics.frame_time.value, 99.5)
            self.assertFalse(metrics.reset.is_set())

            metrics.close()
            self.assertFalse(os.path.exists(os.path.join(tmp, "frigate_ptz_front")))

    def test_metrics_without_a_camera_live_in_memory(self):
        metrics = PTZMetrics()
        metrics.zoom_level.value = 0.5

        self.assertIsNone(metrics.path)
        self.assertEqual(metrics.zoom_level.value, 0.5)
        metrics.close()


class TestTrackedObjectReceiver(unittest.TestCase):
    MESSAGE = [
        "front",
        "front_frame3",
        1700000000.5,
        {
            "1700000000.1-abc": {
                "id": "1700000000.1-abc",
                "label": "car",
                "box": [1, 2, 30, 40],
                "region": [0, 0, 64, 64],
                "centroid": [15, 21],
                "estimate": [1, 2, 30, 40],
                "estimate_velocity": [[0.5, 0.0], [0.25, 0.0]],
                "attributes": [
                    {"label": "license_plate", "score": 0.9, "box": [5, 30, 15, 38]}
                ],
            }
        },
        [[0, 0, 10, 10]],
        [[0, 0, 64, 64]],
    ]

    def test_messages_become_the_queue_items_the_python_tracker_made(self):
        camera, frame_name, frame_time, objects, motion, regions = decode(
            json.dumps(self.MESSAGE).encode()
        )
        obj = objects["1700000000.1-abc"]

        self.assertEqual((camera, frame_name, frame_time), tuple(self.MESSAGE[:3]))
        self.assertEqual(obj["box"], (1, 2, 30, 40))
        self.assertEqual(obj["centroid"], (15, 21))
        self.assertEqual(obj["attributes"][0]["box"], (5, 30, 15, 38))
        self.assertEqual(obj["estimate_velocity"].shape, (2, 2))
        self.assertEqual(motion, [(0, 0, 10, 10)])
        self.assertEqual(regions, [(0, 0, 64, 64)])

    def test_receiver_takes_pushed_results_and_times_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            endpoint = f"ipc://{tmp}/objects"
            receiver = TrackedObjectReceiver(endpoint)
            context = zmq.Context()
            push = context.socket(zmq.PUSH)
            push.connect(endpoint)

            try:
                with self.assertRaises(queue.Empty):
                    receiver.get(True, 0.05)

                push.send(json.dumps(self.MESSAGE).encode())
                self.assertEqual(receiver.get(True, 5)[1], "front_frame3")

                with self.assertRaises(queue.Empty):
                    receiver.get(False)
            finally:
                push.close(linger=0)
                context.term()
                receiver.close()


class TestAssignDetector(unittest.TestCase):
    def test_cameras_go_to_the_least_loaded_detector_of_their_model(self):
        a = SimpleNamespace(model=SimpleNamespace(scene="day"), cameras=["x", "y"])
        b = SimpleNamespace(model=SimpleNamespace(scene="day"), cameras=["z"])
        c = SimpleNamespace(model=SimpleNamespace(scene="night"), cameras=[])
        detectors = {"a": a, "b": b, "c": c}

        self.assertIs(assign_detector(detectors, SimpleNamespace(scene="day")), b)
        self.assertIs(assign_detector(detectors, SimpleNamespace(scene="night")), c)
        self.assertIsNone(assign_detector(detectors, SimpleNamespace(scene="other")))


if __name__ == "__main__":
    unittest.main()
