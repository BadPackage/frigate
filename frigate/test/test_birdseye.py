"""Tests for Birdseye canvas sizing and its MQTT mode payloads.

The layout and activity rules live in the stream server; see
rust/frigate-stream/src/output/birdseye.rs.
"""

import unittest

from frigate.config import (
    BirdseyeModeEnum,
    birdseye_modes_from_mqtt_payload,
    birdseye_modes_to_mqtt_payload,
)
from frigate.util.birdseye import get_canvas_shape


class TestBirdseyeCanvas(unittest.TestCase):
    def test_16x9(self):
        """Test 16x9 aspect ratio works as expected for birdseye."""
        width = 1280
        height = 720
        canvas_width, canvas_height = get_canvas_shape(width, height)
        assert canvas_width == width
        assert canvas_height == height

    def test_4x3(self):
        """Test 4x3 aspect ratio works as expected for birdseye."""
        width = 1280
        height = 960
        canvas_width, canvas_height = get_canvas_shape(width, height)
        assert canvas_width == width
        assert canvas_height == height

    def test_32x9(self):
        """Test 32x9 aspect ratio works as expected for birdseye."""
        width = 2560
        height = 720
        canvas_width, canvas_height = get_canvas_shape(width, height)
        assert canvas_width == width
        assert canvas_height == height

    def test_9x16(self):
        """Test 9x16 aspect ratio works as expected for birdseye."""
        width = 720
        height = 1280
        canvas_width, canvas_height = get_canvas_shape(width, height)
        assert canvas_width == width
        assert canvas_height == height

    def test_non_16x9(self):
        """Test non 16x9 aspect ratio fails for birdseye."""
        width = 1280
        height = 840
        canvas_width, canvas_height = get_canvas_shape(width, height)
        assert canvas_width == width  # width will be the same
        assert canvas_height != height


class TestBirdseyeModePayload(unittest.TestCase):
    """Test the MQTT payload contract for Birdseye activity modes."""

    def test_single_mode_round_trips(self):
        modes = birdseye_modes_from_mqtt_payload("ALERTS")

        assert modes == [BirdseyeModeEnum.alerts]
        assert birdseye_modes_to_mqtt_payload(modes) == "ALERTS"

    def test_combined_modes_are_published_in_enum_order(self):
        modes = birdseye_modes_from_mqtt_payload("ALERTS,MOTION")

        assert modes == [BirdseyeModeEnum.alerts, BirdseyeModeEnum.motion]
        assert birdseye_modes_to_mqtt_payload(modes) == "MOTION,ALERTS"

    def test_none_round_trips_to_an_empty_list(self):
        assert birdseye_modes_from_mqtt_payload("NONE") == []
        assert birdseye_modes_to_mqtt_payload([]) == "NONE"

    def test_invalid_payloads_are_rejected(self):
        for payload in (
            "UNKNOWN",
            "motion",
            "MOTION_OBJECTS",
            "NONE,MOTION",
            "MOTION,MOTION",
            "MOTION,",
            "",
        ):
            with self.subTest(payload=payload):
                assert birdseye_modes_from_mqtt_payload(payload) is None


if __name__ == "__main__":
    unittest.main()
