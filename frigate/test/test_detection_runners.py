"""Tests for remote enrichment model runners."""

import unittest
from unittest.mock import MagicMock

import numpy as np

from frigate.detectors.detection_runners import (
    RemoteOnnxRunner,
    clear_loaded_devices,
    get_optimized_runner,
    snapshot_loaded_devices,
)
from frigate.detectors.enrichment_client import LoadedModel, TensorSpec


class TestRemoteOnnxRunner(unittest.TestCase):
    def setUp(self) -> None:
        clear_loaded_devices()
        self.client = MagicMock()
        self.client.load_model.return_value = LoadedModel(
            model_id=7,
            device="CUDA",
            inputs=(TensorSpec(name="images", dtype="f32", shape=(1, 3, 48, 320)),),
            outputs=(TensorSpec(name="output", dtype="f32", shape=(1, 10)),),
        )

    def test_get_optimized_runner_loads_model_and_records_device(self) -> None:
        runner = get_optimized_runner(
            "/models/arcface.onnx", "GPU", "arcface", client=self.client
        )

        self.assertIsInstance(runner, RemoteOnnxRunner)
        self.client.load_model.assert_called_once_with(
            "/models/arcface.onnx", "GPU", "arcface"
        )
        self.assertEqual(runner.device_name, "CUDA")
        self.assertEqual(runner.get_input_names(), ["images"])
        self.assertEqual(runner.get_input_width(), 320)
        self.assertEqual(
            snapshot_loaded_devices(), {"/models/arcface.onnx": ("arcface", "CUDA")}
        )

    def test_none_device_defaults_to_auto(self) -> None:
        get_optimized_runner("/models/scrfd.onnx", None, "scrfd", client=self.client)

        self.client.load_model.assert_called_once_with(
            "/models/scrfd.onnx", "AUTO", "scrfd"
        )

    def test_dynamic_width_returns_symbolic_marker(self) -> None:
        self.client.load_model.return_value = LoadedModel(
            model_id=2,
            device="CPU",
            inputs=(TensorSpec(name="x", dtype="f32", shape=(None, 3, 48, None)),),
            outputs=(TensorSpec(name="y", dtype="f32", shape=(None, 10)),),
        )
        runner = RemoteOnnxRunner(
            "/models/recognition.onnx", "CPU", "paddleocr", client=self.client
        )

        self.assertEqual(runner.get_input_width(), "x")

    def test_run_and_unload_delegate_to_client(self) -> None:
        expected = [np.zeros((1, 10), dtype=np.float32)]
        self.client.run.return_value = expected
        runner = RemoteOnnxRunner(
            "/models/arcface.onnx", "GPU", "arcface", client=self.client
        )

        tensor = {"images": np.zeros((1, 3, 48, 320), dtype=np.float32)}
        result = runner.run(tensor)

        self.assertEqual(result, expected)
        self.client.run.assert_called_once_with(7, tensor)

        runner.unload()
        self.client.unload_model.assert_called_once_with(7)


if __name__ == "__main__":
    unittest.main()
