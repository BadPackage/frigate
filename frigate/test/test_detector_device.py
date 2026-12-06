"""Tests for parsing detection hardware device strings."""

import unittest

from frigate.detectors.detector_config import ModelConfig
from frigate.detectors.device import (
    DeviceParseError,
    build_detector_config,
    parse_device,
    runner_names,
)


class TestParseDevice(unittest.TestCase):
    def test_bare_detector_has_no_device(self):
        spec = parse_device("onnx")

        self.assertEqual(spec.detector, "onnx")
        self.assertIsNone(spec.device)

    def test_device_is_everything_after_the_colon(self):
        spec = parse_device("onnx:Tensorrt")

        self.assertEqual(spec.detector, "onnx")
        self.assertEqual(spec.device, "Tensorrt")

    def test_unknown_detector_is_rejected(self):
        with self.assertRaises(DeviceParseError):
            parse_device("not_a_detector:0")

    def test_removed_detectors_are_rejected_by_name(self):
        for detector in ("cpu", "openvino", "zmq", "edgetpu", "hailo", "tensorrt"):
            with (
                self.subTest(detector=detector),
                self.assertRaisesRegex(DeviceParseError, f"'{detector}:0'"),
            ):
                parse_device(f"{detector}:0")

    def test_device_that_onnx_cannot_use_is_rejected(self):
        for raw in ("onnx:", "onnx:GPU", "onnx:NPU", "onnx:the-fast-one"):
            with self.subTest(raw=raw), self.assertRaises(DeviceParseError):
                parse_device(raw)


class TestBuildDetectorConfig(unittest.TestCase):
    def _build(self, raw: str):
        return build_detector_config(parse_device(raw), ModelConfig())

    def test_device_lands_on_the_detector_field(self):
        for raw, expected in (
            ("onnx:CPU", "CPU"),
            ("onnx:OpenVINO", "OpenVINO"),
            ("onnx:Tensorrt", "Tensorrt"),
            ("onnx:1", "1"),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(self._build(raw).device, expected)

    def test_omitted_device_picks_the_best_available(self):
        self.assertEqual(self._build("onnx").device, "AUTO")

    def test_the_model_is_attached(self):
        model = ModelConfig(path="/yolox_nano.onnx")

        self.assertIs(build_detector_config(parse_device("onnx"), model).model, model)


class TestRunnerNames(unittest.TestCase):
    def test_unique_devices_keep_their_name(self):
        devices = [parse_device("onnx:0"), parse_device("onnx:1")]

        self.assertEqual(runner_names(devices), ["onnx:0", "onnx:1"])

    def test_repeated_devices_are_numbered(self):
        devices = [parse_device("onnx:CPU")] * 3

        self.assertEqual(
            runner_names(devices),
            ["onnx:CPU", "onnx:CPU#2", "onnx:CPU#3"],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
