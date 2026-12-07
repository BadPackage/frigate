"""Tests for the supervisor that runs and restarts the detector process.

A shell script stands in for frigate-detector, so these run without it. It
execs into cat so that, like the real detector, it is a single process.
"""

import json
import os
import stat
import struct
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

from frigate.detectors.detector_config import DetectorConfig, ModelConfig
from frigate.object_detection import base
from frigate.object_detection.base import ObjectDetectProcess


def _wait_for(condition, timeout: float = 10) -> bool:
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        if condition():
            return True

        time.sleep(0.02)

    return False


class TestDetectorSupervisor(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.starts = os.path.join(self.tmp.name, "starts")
        self.stop_event = MagicMock()
        self.stop_event.is_set.return_value = False
        self.stop_event.wait.side_effect = lambda timeout=None: time.sleep(0.01)
        self.detectors: list[ObjectDetectProcess] = []
        self.addCleanup(self._stop_all)

    def _stop_all(self):
        for detector in self.detectors:
            detector.stop()

    def _script(self, body: str) -> str:
        """A stand-in detector that counts its starts and then runs body."""
        path = os.path.join(self.tmp.name, "detector")

        with open(path, "w") as f:
            f.write(f"#!/bin/sh\nread config\necho start >> {self.starts}\n{body}\n")

        os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)
        return path

    def _starts(self) -> int:
        try:
            with open(self.starts) as f:
                return len(f.readlines())
        except FileNotFoundError:
            return 0

    def _detector(self, body: str) -> ObjectDetectProcess:
        model = ModelConfig(path="/yolox_nano.onnx")

        with patch.object(base, "migraphx_library", return_value=None):
            detector = ObjectDetectProcess(
                "test",
                model,
                DetectorConfig(device="CPU", model=model),
                self.stop_event,
                output_endpoint=f"ipc://{self.tmp.name}/objects",
                stats_path=os.path.join(self.tmp.name, "stats"),
                shm_dir=self.tmp.name,
                binary=self._script(body),
            )

        self.detectors.append(detector)
        return detector

    def _set_detection_start(self, detector: ObjectDetectProcess, value: float):
        struct.pack_into("<d", detector._stats, 0, value)

    def test_logs_are_forwarded_at_their_level(self):
        with self.assertLogs("frigate.detector.test", level="INFO") as logs:
            detector = self._detector(
                "echo 'WARNING the model is slow'\necho 'raw output'\nexec cat > /dev/null"
            )
            self.assertTrue(_wait_for(lambda: len(logs.output) >= 2))

        self.assertIn("WARNING:frigate.detector.test:the model is slow", logs.output)
        self.assertIn("INFO:frigate.detector.test:raw output", logs.output)
        self.assertTrue(detector.is_alive())
        self.assertIsNotNone(detector.pid)

    def test_stop_closes_stdin_and_the_detector_exits(self):
        detector = self._detector("exec cat > /dev/null")
        self.assertTrue(_wait_for(lambda: self._starts() == 1))
        process = detector.detect_process

        detector.stop()

        self.assertIsNotNone(process.poll())
        self.assertFalse(detector.is_alive())
        self.assertFalse(os.path.exists(detector.stats_path))

    def test_a_detector_that_exits_is_restarted(self):
        # exits the first time, keeps running after that
        detector = self._detector(
            f'[ "$(wc -l < {self.starts})" -gt 1 ] || exit 3\nexec cat > /dev/null'
        )

        self.assertTrue(_wait_for(lambda: self._starts() == 2))
        self.assertTrue(detector.is_alive())

    def test_a_detector_that_keeps_exiting_is_given_up_on(self):
        detector = self._detector("exit 1")

        self.assertTrue(_wait_for(lambda: not detector.is_alive()))
        self.assertEqual(self._starts(), base.MAX_RESTARTS)

    def test_stats_are_read_from_the_stats_file(self):
        detector = self._detector("exec cat > /dev/null")
        struct.pack_into("<dd", detector._stats, 0, 12.5, 0.008)

        self.assertEqual(detector.detection_start, 12.5)
        self.assertEqual(detector.avg_inference_speed, 0.008)

    def test_stuck_detector_is_killed_and_started_again(self):
        detector = self._detector("exec cat > /dev/null")
        self.assertTrue(_wait_for(lambda: self._starts() == 1))
        first = detector.detect_process
        struct.pack_into("<dd", detector._stats, 0, time.monotonic() - 20, 0.01)

        with patch.object(base, "RECOVERY_TIMEOUT_S", 0.2):
            detector.start_or_restart()

        self.assertTrue(_wait_for(lambda: self._starts() == 2))
        self.assertIsNotNone(first.poll())
        self.assertTrue(_wait_for(lambda: detector.detect_process is not first))
        # the new detector isn't detecting, and the speed carries over
        self.assertEqual(detector.detection_start, 0.0)
        self.assertEqual(detector.avg_inference_speed, 0.01)
        self.assertTrue(detector.is_alive())

    def test_restart_is_abandoned_when_inference_recovers(self):
        detector = self._detector("exec cat > /dev/null")
        self.assertTrue(_wait_for(lambda: self._starts() == 1))
        process = detector.detect_process
        self._set_detection_start(detector, time.monotonic() - 20)

        threading.Timer(0.2, self._set_detection_start, (detector, 0.0)).start()
        detector.start_or_restart()

        self.assertIsNone(process.poll())
        self.assertIs(detector.detect_process, process)
        self.assertEqual(self._starts(), 1)

    def test_given_up_detector_is_started_again_by_a_restart(self):
        detector = self._detector(
            f'[ "$(wc -l < {self.starts})" -gt {base.MAX_RESTARTS} ] || exit 1\n'
            "exec cat > /dev/null"
        )
        self.assertTrue(_wait_for(lambda: not detector.is_alive()))

        detector.start_or_restart()

        self.assertTrue(_wait_for(lambda: self._starts() == base.MAX_RESTARTS + 1))
        self.assertTrue(detector.is_alive())

    def _commands(self, path: str) -> list[dict]:
        try:
            with open(path) as f:
                return [json.loads(line) for line in f if line.strip()]
        except FileNotFoundError:
            return []

    def test_cameras_are_sent_again_to_a_restarted_detector(self):
        commands = os.path.join(self.tmp.name, "commands")
        # exits after its first camera, keeps running after that
        detector = self._detector(
            f'if [ "$(wc -l < {self.starts})" -gt 1 ]; then exec cat >> {commands}; fi\n'
            f"head -n 1 >> {commands}\nexit 3"
        )
        detector.track_camera({"name": "front", "config": {}})
        detector.track_camera({"name": "back", "config": {}})
        detector.set_region_grid("back", [[{"sizes": [0.5]}]])

        self.assertTrue(_wait_for(lambda: len(self._commands(commands)) >= 3))
        received = self._commands(commands)
        self.assertEqual(
            received[0], {"command": "camera", "name": "front", "config": {}}
        )
        # the restarted detector gets both cameras, with the latest grid
        self.assertEqual(sorted(c["name"] for c in received[1:3]), ["back", "front"])
        back = next(c for c in received[1:3] if c["name"] == "back")
        self.assertEqual(back["region_grid"], [[{"sizes": [0.5]}]])
        self.assertEqual(sorted(detector.cameras), ["back", "front"])

    def test_an_untracked_camera_is_removed_and_not_sent_again(self):
        commands = os.path.join(self.tmp.name, "commands")
        detector = self._detector(f"exec cat >> {commands}")
        self.assertTrue(_wait_for(lambda: self._starts() == 1))
        detector.track_camera({"name": "front", "config": {}})
        detector.untrack_camera("front")
        detector.untrack_camera("front")

        self.assertTrue(_wait_for(lambda: len(self._commands(commands)) >= 2))
        self.assertEqual(
            self._commands(commands)[1], {"command": "remove_camera", "name": "front"}
        )
        self.assertEqual(detector.cameras, [])

    def test_camera_stats_are_read_from_the_camera_stats_file(self):
        detector = self._detector("exec cat > /dev/null")
        self.assertEqual(detector.camera_stats(), {})
        stats = {"pid": 7, "cameras": {"front": {"process_fps": 5.0}}}

        with open(detector.camera_stats_path, "w") as f:
            json.dump(stats, f)

        self.assertEqual(detector.camera_stats(), stats)
        detector.stop()
        self.assertFalse(os.path.exists(detector.camera_stats_path))


if __name__ == "__main__":
    unittest.main()
