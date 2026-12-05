"""Run frigate-detector under its supervisor and send it detection requests.

Needs the detector binary, built with `cargo build --release` in rust/ or named
by FRIGATE_DETECTOR, and an ONNX Runtime library (ORT_DYLIB_PATH or the
onnxruntime package's).
Frames go through files in a temporary directory, standing in for /dev/shm.
"""

import mmap
import os
import signal
import struct
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from frigate.detectors.detector_config import DetectorConfig, ModelConfig
from frigate.object_detection import base
from frigate.object_detection.base import ObjectDetectProcess, RemoteObjectDetector

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SIZE = 32


def _find_binary() -> str | None:
    candidates = [
        os.environ.get("FRIGATE_DETECTOR", ""),
        os.path.join(REPO, "rust/target/release/frigate-detector"),
        os.path.join(REPO, "rust/target/debug/frigate-detector"),
        base.DETECTOR_BINARY,
    ]
    return next((c for c in candidates if c and os.access(c, os.X_OK)), None)


def _field(number: int, payload: bytes | int | str) -> bytes:
    """One protobuf field, as a varint or a length delimited value."""

    def varint(value: int) -> bytes:
        out = b""

        while True:
            byte = value & 0x7F
            value >>= 7

            if value:
                out += bytes([byte | 0x80])
            else:
                return out + bytes([byte])

    if isinstance(payload, int):
        return varint(number << 3) + varint(payload)

    if isinstance(payload, str):
        payload = payload.encode()

    return varint(number << 3 | 2) + varint(len(payload)) + payload


def _tensor_type(shape: list[int]) -> bytes:
    dims = b"".join(_field(1, _field(1, d)) for d in shape)
    # TypeProto.tensor_type: float elements of the given shape
    return _field(1, _field(1, 1) + _field(2, dims))


def yolox_model(predictions: np.ndarray) -> bytes:
    """A YOLOX shaped ONNX model that outputs the given predictions.

    Built by hand so the test needs no onnx package: the image input is
    accepted and the output is a constant.
    """
    tensor = (
        b"".join(_field(1, d) for d in predictions.shape)
        + _field(2, 1)
        + _field(8, "predictions")
        + _field(9, predictions.astype("<f4").tobytes())
    )
    node = _field(1, "predictions") + _field(2, "output") + _field(4, "Identity")
    graph = (
        _field(1, node)
        + _field(2, "yolox")
        + _field(5, tensor)
        + _field(11, _field(1, "images") + _field(2, _tensor_type([1, 3, SIZE, SIZE])))
        + _field(12, _field(1, "output") + _field(2, _tensor_type(predictions.shape)))
    )
    return _field(1, 8) + _field(7, graph) + _field(8, _field(2, 13))


BINARY = _find_binary()
ONNXRUNTIME = base.onnxruntime_library()


@unittest.skipUnless(BINARY and ONNXRUNTIME, "frigate-detector is not built")
class TestRustDetector(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.stop_event = MagicMock()
        self.stop_event.is_set.return_value = False
        self.stop_event.wait.side_effect = lambda timeout=None: time.sleep(0.01)

        # anchor 0 of a 32x32 YOLOX holds a box of class 1 scoring 0.9 * 0.95
        anchors = sum((SIZE // s) ** 2 for s in (8, 16, 32))
        predictions = np.zeros((1, anchors, 7), np.float32)
        predictions[0, 0] = [0.5, 0.5, np.log(2), np.log(2), 0.9, 0.1, 0.95]
        model_path = os.path.join(self.tmp.name, "model.onnx")

        with open(model_path, "wb") as f:
            f.write(yolox_model(predictions))

        self.model = ModelConfig(
            path=model_path,
            width=SIZE,
            height=SIZE,
            input_tensor="nchw",
            input_dtype="float_denorm",
            model_type="yolox",
        )
        self.endpoint = f"ipc://{self.tmp.name}/detector"

        # the camera's frame segment, which the detector maps by name
        frame_path = os.path.join(self.tmp.name, "front")

        with open(frame_path, "wb") as f:
            f.truncate(SIZE * SIZE * 3)

        with open(frame_path, "r+b") as f:
            self.frame = mmap.mmap(f.fileno(), SIZE * SIZE * 3)

        self.addCleanup(self.frame.close)

    def _start(self) -> ObjectDetectProcess:
        with patch.object(base, "migraphx_library", return_value=None):
            detector = ObjectDetectProcess(
                "test",
                self.model,
                DetectorConfig(device="CPU", model=self.model),
                self.stop_event,
                endpoint=self.endpoint,
                stats_path=os.path.join(self.tmp.name, "stats"),
                shm_dir=self.tmp.name,
                binary=BINARY,
            )

        self.addCleanup(detector.stop)
        return detector

    def _camera(self) -> RemoteObjectDetector:
        with patch.object(
            base,
            "UntrackedSharedMemory",
            return_value=SimpleNamespace(buf=self.frame, unlink=lambda: None),
        ):
            camera = RemoteObjectDetector(
                "front",
                {0: "person", 1: "car"},
                [self.endpoint],
                self.model,
                self.stop_event,
            )

        self.addCleanup(camera.cleanup)
        return camera

    def _detect_until_answered(self, camera, timeout: float = 30) -> list:
        deadline = time.monotonic() + timeout
        frame = np.full((1, SIZE, SIZE, 3), 7, np.uint8)

        while time.monotonic() < deadline:
            detections = camera.detect(frame)

            if detections:
                return detections

        return []

    def test_detects_reports_stats_and_comes_back_after_a_crash(self):
        with self.assertLogs("frigate.detector.test", level="INFO") as logs:
            detector = self._start()
            camera = self._camera()

            with patch.object(base, "DETECT_TIMEOUT_MS", 1000):
                detections = self._detect_until_answered(camera)

        self.assertEqual(len(detections), 1)
        label, score, box = detections[0]
        self.assertEqual(label, "car")
        self.assertAlmostEqual(score, 0.855, places=5)
        np.testing.assert_allclose(box, [-0.125, -0.125, 0.375, 0.375], atol=1e-6)
        self.assertTrue(any("Detecting objects with" in line for line in logs.output))

        # the frame reached the detector through the shared segment
        self.assertEqual(self.frame[0], 7)

        self.assertGreater(detector.avg_inference_speed, 0.0)
        self.assertEqual(detector.detection_start, 0.0)

        with open(detector.stats_path, "rb") as f:
            self.assertEqual(
                struct.unpack("<dd", f.read(16))[1], detector.avg_inference_speed
            )

        first_pid = detector.pid
        os.kill(first_pid, signal.SIGKILL)

        with patch.object(base, "DETECT_TIMEOUT_MS", 1000):
            detections = self._detect_until_answered(camera)

        self.assertEqual([d[0] for d in detections], ["car"])
        self.assertNotEqual(detector.pid, first_pid)
        self.assertTrue(detector.is_alive())

        process = detector.detect_process
        detector.stop()
        self.assertIsNotNone(process.poll())

    def test_requests_without_a_detector_time_out(self):
        camera = self._camera()

        with patch.object(base, "DETECT_TIMEOUT_MS", 100):
            started = time.monotonic()
            self.assertEqual(camera.detect(np.zeros((1, SIZE, SIZE, 3), np.uint8)), [])

        self.assertLess(time.monotonic() - started, 2)


if __name__ == "__main__":
    unittest.main()
