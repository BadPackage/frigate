"""Tests for the hardware decoding recommendation."""

import unittest
from unittest.mock import patch

from frigate.detectors.hardware import DetectionHardware
from frigate.util import hwaccel


def found(key: str) -> DetectionHardware:
    """A probe result carrying only the fields the recommendation reads."""
    return DetectionHardware(
        key=key,
        detector=key.partition(":")[0],
        name=key,
        units=[],
        count=0,
        unlimited=True,
    )


class HwaccelRecommendationTestCase(unittest.TestCase):
    def options(self, keys=(), detector_key=None, codecs=None):
        """Run the recommendation against a fixed set of hardware keys."""
        with patch.object(
            hwaccel.hardware_prober,
            "probe",
            return_value=[found(key) for key in keys],
        ):
            return hwaccel.hwaccel_options(detector_key, codecs)

    def recommend(self, keys=(), detector_key=None, codecs=None) -> str:
        """The recommended family key."""
        return self.options(keys, detector_key, codecs)[0]

    def available(self, keys=(), detector_key=None, codecs=None) -> list[str]:
        """The keys of the usable families, best first."""
        return [family.key for family in self.options(keys, detector_key, codecs)[1]]

    def presets(self, keys=(), detector_key=None, codecs=None) -> dict:
        """The presets each usable family provides."""
        return {
            family.key: family.presets
            for family in self.options(keys, detector_key, codecs)[1]
        }


class TestPriority(HwaccelRecommendationTestCase):
    def test_nothing_found_recommends_nothing(self):
        self.assertEqual(self.recommend(), "")

    def test_nvidia_wins_over_amd(self):
        self.assertEqual(self.recommend(["onnx:nvidia", "onnx:amd"]), "nvidia")

    def test_an_amd_gpu_uses_vaapi(self):
        self.assertEqual(self.recommend(["onnx:amd"]), "vaapi")


class TestDetectorBias(HwaccelRecommendationTestCase):
    def test_a_chosen_amd_gpu_beats_a_present_nvidia(self):
        self.assertEqual(
            self.recommend(["onnx:nvidia", "onnx:amd"], "onnx:amd"), "vaapi"
        )

    def test_a_cpu_choice_still_recommends_the_present_gpu(self):
        self.assertEqual(self.recommend(["cpu", "onnx:amd"], "cpu"), "vaapi")


class TestAvailableFamilies(HwaccelRecommendationTestCase):
    def test_nothing_found_offers_nothing(self):
        self.assertEqual(self.available(), [])

    def test_only_families_the_hardware_can_use_are_offered(self):
        self.assertEqual(self.available(["onnx:nvidia"]), ["nvidia"])

    def test_every_gpu_present_is_offered(self):
        self.assertEqual(
            self.available(["onnx:nvidia", "onnx:amd"]), ["nvidia", "vaapi"]
        )

    def test_the_recommendation_is_always_offered(self):
        recommended, families = self.options(["onnx:amd"], codecs={"h264"})

        self.assertIn(recommended, [family.key for family in families])


class TestCodecCoverage(HwaccelRecommendationTestCase):
    def test_a_codec_agnostic_family_carries_one_preset(self):
        self.assertEqual(
            self.presets(["onnx:nvidia"])["nvidia"], {"any": "preset-nvidia"}
        )
        self.assertEqual(self.presets(["onnx:amd"])["vaapi"], {"any": "preset-vaapi"})

    def test_codec_agnostic_families_survive_any_codec(self):
        self.assertEqual(
            self.available(["onnx:nvidia"], codecs={"mjpeg", "hevc"}), ["nvidia"]
        )


if __name__ == "__main__":
    unittest.main()
