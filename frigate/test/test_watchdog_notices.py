"""Tests for the detector stuck notice raised by the Frigate watchdog."""

import unittest
from unittest.mock import MagicMock, patch

from frigate.watchdog import FrigateWatchdog


class TestDetectorStuckNotice(unittest.TestCase):
    def _stuck_detector(self) -> MagicMock:
        detector = MagicMock()
        detector.detection_start = 1.0
        detector.is_alive.return_value = True
        return detector

    def test_stuck_restart_raises_notice(self):
        detector = self._stuck_detector()
        watchdog = FrigateWatchdog({"ov": detector}, MagicMock())

        with (
            patch("frigate.watchdog.time") as mock_time,
            patch("frigate.watchdog.raise_notice") as raise_notice,
        ):
            mock_time.monotonic.return_value = 100.0
            watchdog._check_detectors()

        detector.start_or_restart.assert_called_once()
        raise_notice.assert_called_once_with(
            "detector_stuck", scope="ov", params={"detector": "ov"}
        )

    def test_healthy_detector_raises_nothing(self):
        detector = self._stuck_detector()
        detector.detection_start = 0.0
        watchdog = FrigateWatchdog({"ov": detector}, MagicMock())

        with patch("frigate.watchdog.raise_notice") as raise_notice:
            watchdog._check_detectors()

        raise_notice.assert_not_called()

    def test_stopped_shared_detectors_restart_frigate_once(self):
        det_a = MagicMock()
        det_a.detection_start = 0.0
        det_a.is_alive.return_value = False
        det_b = MagicMock()
        det_b.detection_start = 0.0
        det_b.is_alive.return_value = False
        watchdog = FrigateWatchdog({"onnx:0": det_a, "onnx:1": det_b}, MagicMock())

        with patch("frigate.watchdog.restart_frigate") as restart:
            watchdog._check_detectors()

        restart.assert_called_once()
