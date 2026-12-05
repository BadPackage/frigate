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
        spec = parse_device("cpu")

        self.assertEqual(spec.detector, "cpu")
        self.assertIsNone(spec.device)

    def test_device_is_everything_after_the_first_colon(self):
        spec = parse_device("zmq:tcp://host:5555")

        self.assertEqual(spec.detector, "zmq")
        self.assertEqual(spec.device, "tcp://host:5555")

    def test_trailing_colon_keeps_an_empty_device(self):
        spec = parse_device("onnx:")

        self.assertEqual(spec.detector, "onnx")
        self.assertEqual(spec.device, "")

    def test_unknown_detector_is_rejected(self):
        with self.assertRaises(DeviceParseError):
            parse_device("not_a_detector:0")

    def test_removed_detectors_are_rejected_by_name(self):
        for detector in ("edgetpu", "hailo", "rknn", "tensorrt", "memryx"):
            with (
                self.subTest(detector=detector),
                self.assertRaisesRegex(DeviceParseError, f"'{detector}:0'"),
            ):
                parse_device(f"{detector}:0")

    def test_device_that_the_detector_cannot_use_is_rejected(self):
        # cpu takes a thread count
        with self.assertRaises(DeviceParseError):
            parse_device("cpu:the-fast-one")


class TestBuildDetectorConfig(unittest.TestCase):
    def _build(self, raw: str):
        return build_detector_config(parse_device(raw), ModelConfig())

    def test_device_lands_on_the_detector_field(self):
        for raw, expected in (
            ("openvino:CPU", "CPU"),
            ("onnx:CPU", "CPU"),
            ("onnx:1", "1"),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(self._build(raw).device, expected)

    def test_detectors_that_name_the_field_something_else(self):
        self.assertEqual(self._build("cpu:4").num_threads, 4)
        self.assertEqual(
            self._build("zmq:tcp://host.docker.internal:5555").endpoint,
            "tcp://host.docker.internal:5555",
        )

    def test_device_is_coerced_to_the_detector_field_type(self):
        self.assertEqual(self._build("cpu:2").num_threads, 2)

    def test_omitted_device_falls_back_to_the_detector_default(self):
        self.assertEqual(self._build("cpu").num_threads, 3)
        self.assertEqual(self._build("zmq").endpoint, "ipc:///tmp/cache/zmq_detector")
        self.assertEqual(self._build("openvino").device, "AUTO")

    def test_the_model_is_attached(self):
        model = ModelConfig(path="/cpu_model.tflite")

        self.assertIs(build_detector_config(parse_device("cpu"), model).model, model)


class TestRunnerNames(unittest.TestCase):
    def test_unique_devices_keep_their_name(self):
        devices = [parse_device("onnx:0"), parse_device("onnx:1")]

        self.assertEqual(runner_names(devices), ["onnx:0", "onnx:1"])

    def test_repeated_devices_are_numbered(self):
        devices = [parse_device("openvino:CPU")] * 3

        self.assertEqual(
            runner_names(devices),
            ["openvino:CPU", "openvino:CPU#2", "openvino:CPU#3"],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
