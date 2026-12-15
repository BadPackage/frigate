"""Review severity rules shared by review segments and tracked objects."""

import unittest
from typing import Any

from frigate.config import FrigateConfig
from frigate.review.severity import get_review_severity
from frigate.review.types import SeverityEnum

CAMERA = "cam"
FPS = 5
ZONE = "porch"
INSIDE_X = 480
OUTSIDE_X = 160


def _config(alerts_enabled: bool = True) -> FrigateConfig:
    return FrigateConfig(
        **{
            "mqtt": {"enabled": False},
            "cameras": {
                CAMERA: {
                    "ffmpeg": {
                        "inputs": [
                            {"path": "rtsp://10.0.0.1:554/video", "roles": ["detect"]}
                        ]
                    },
                    "detect": {"width": 640, "height": 480, "fps": FPS},
                    "objects": {"track": ["person"]},
                    "zones": {ZONE: {"coordinates": "0.5,0,1,0,1,1,0.5,1"}},
                    "review": {
                        "alerts": {
                            "enabled": alerts_enabled,
                            "required_zones": [ZONE],
                        }
                    },
                }
            },
        }
    )


class TestGetReviewSeverity(unittest.TestCase):
    def setUp(self):
        self.camera_config = _config().cameras[CAMERA]
        self.stationary_threshold = self.camera_config.detect.stationary.threshold

    def _severity(self, camera_config=None, **overrides: Any) -> SeverityEnum | None:
        kwargs = {
            "label": "person",
            "current_zones": [ZONE],
            "false_positive": False,
            "detected": True,
            "position_changes": 1,
            "motionless_count": 0,
            "pending_loitering": False,
            **overrides,
        }
        return get_review_severity(camera_config or self.camera_config, **kwargs)

    def test_alert_in_required_zone(self):
        self.assertEqual(self._severity(), SeverityEnum.alert)

    def test_detection_outside_alert_required_zone(self):
        self.assertEqual(self._severity(current_zones=[]), SeverityEnum.detection)

    def test_detection_when_alerts_disabled(self):
        camera_config = _config(alerts_enabled=False).cameras[CAMERA]
        self.assertEqual(
            self._severity(camera_config=camera_config), SeverityEnum.detection
        )

    def test_stationary_object_does_not_qualify(self):
        self.assertIsNone(self._severity(motionless_count=self.stationary_threshold))

    def test_stationary_loitering_object_qualifies(self):
        self.assertEqual(
            self._severity(
                motionless_count=self.stationary_threshold, pending_loitering=True
            ),
            SeverityEnum.alert,
        )

    def test_object_that_never_moved_does_not_qualify(self):
        self.assertIsNone(self._severity(position_changes=0))

    def test_undetected_object_does_not_qualify(self):
        self.assertIsNone(self._severity(detected=False))

    def test_false_positive_does_not_qualify(self):
        self.assertIsNone(self._severity(false_positive=True))


if __name__ == "__main__":
    unittest.main()
