"""Tests for the device each model runner reports after loading."""

import threading
import unittest
from unittest.mock import MagicMock

from frigate.detectors.detection_runners import (
    RemoteOnnxRunner,
    clear_loaded_devices,
    get_optimized_runner,
    loaded_devices,
    record_loaded_device,
    snapshot_loaded_devices,
)
from frigate.detectors.enrichment_client import LoadedModel, TensorSpec


class TestRunnerDeviceName(unittest.TestCase):
    def _runner(self, device: str) -> RemoteOnnxRunner:
        client = MagicMock()
        client.load_model.return_value = LoadedModel(
            model_id=1,
            device=device,
            inputs=(TensorSpec(name="input", dtype="f32", shape=(1, 3, 112, 112)),),
            outputs=(TensorSpec(name="output", dtype="f32", shape=(1, 512)),),
        )
        return RemoteOnnxRunner(
            "/models/arcface.onnx", "AUTO", "arcface", client=client
        )

    def test_remote_runner_reports_server_device_labels(self) -> None:
        for label in ("CUDA", "TensorRT", "MIGraphX", "OpenVINO", "CPU"):
            with self.subTest(device=label):
                self.assertEqual(self._runner(label).device_name, label)


class TestLoadRegistry(unittest.TestCase):
    def setUp(self) -> None:
        clear_loaded_devices()

    def test_get_optimized_runner_records_device(self) -> None:
        client = MagicMock()
        client.load_model.return_value = LoadedModel(
            model_id=3,
            device="CPU",
            inputs=(TensorSpec(name="x", dtype="f32", shape=(1, 3, 112, 112)),),
            outputs=(TensorSpec(name="y", dtype="f32", shape=(1, 512)),),
        )

        runner = get_optimized_runner(
            "/models/arcface.onnx", "GPU", "arcface", client=client
        )

        self.assertIsInstance(runner, RemoteOnnxRunner)
        self.assertEqual(loaded_devices["/models/arcface.onnx"], ("arcface", "CPU"))


class TestLoadedDeviceSnapshot(unittest.TestCase):
    def setUp(self) -> None:
        clear_loaded_devices()

    def test_record_snapshot_copy_and_clear(self) -> None:
        record_loaded_device("/m/a.onnx", "arcface", "CUDA")

        snapshot = snapshot_loaded_devices()
        self.assertEqual(snapshot, {"/m/a.onnx": ("arcface", "CUDA")})

        # a copy, so a load on another thread cannot disturb a fold in progress
        record_loaded_device("/m/b.onnx", "jina_v1", "CPU")
        self.assertNotIn("/m/b.onnx", snapshot)
        self.assertIn("/m/b.onnx", loaded_devices)

        clear_loaded_devices()
        self.assertEqual(snapshot_loaded_devices(), {})

    def test_snapshot_survives_concurrent_inserts(self) -> None:
        stop = threading.Event()

        def writer() -> None:
            i = 0
            while not stop.is_set():
                record_loaded_device(f"/m/{i}.onnx", "paddleocr", "CPU")
                i += 1

        thread = threading.Thread(target=writer, daemon=True)
        thread.start()
        try:
            for _ in range(200):
                for _entry in snapshot_loaded_devices().values():
                    pass
        finally:
            stop.set()
            thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
