"""Run frigate-detector under its supervisor and have it track a camera.

Needs the detector binary, built with `cargo build --release` in rust/ or named
by FRIGATE_DETECTOR, and an ONNX Runtime library (ORT_DYLIB_PATH or the
onnxruntime package's).
Frames go through files in a temporary directory, standing in for /dev/shm,
and are announced on a socket as the stream server announces them.
"""

import os
import queue
import signal
import socket
import struct
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from frigate.config import FrigateConfig
from frigate.detectors.detector_config import DetectorConfig, ModelConfig
from frigate.object_detection import base
from frigate.object_detection.base import ObjectDetectProcess
from frigate.track.receiver import TrackedObjectReceiver
from frigate.util.object import create_empty_regions_grid
from frigate.video.detect import tracker_settings

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SIZE = 32

# the camera's detect size
WIDTH = 64
HEIGHT = 48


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


class FrameServer(threading.Thread):
    """Announces slot 0 of a camera every 20 ms, as the stream server does,
    to whichever detector connects."""

    def __init__(self, path: str) -> None:
        super().__init__(daemon=True)
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.listener.bind(path)
        self.listener.listen(2)
        self.listener.settimeout(0.2)
        self.stopped = threading.Event()
        self.frame_time = 1700000000.0

    def run(self) -> None:
        while not self.stopped.is_set():
            try:
                conn, _ = self.listener.accept()
            except TimeoutError:
                continue

            conn.settimeout(5)

            with conn:
                while not self.stopped.is_set():
                    self.frame_time += 0.2

                    try:
                        conn.sendall(struct.pack("<Id", 0, self.frame_time))

                        if not conn.recv(1):
                            break
                    except OSError:
                        break

                    time.sleep(0.02)

        self.listener.close()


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

        # the camera's frame slot, which the tracker maps by name
        with open(os.path.join(self.tmp.name, "front_frame0"), "wb") as f:
            f.write(bytes([7]) * (WIDTH * HEIGHT * 3 // 2))

        self.receiver = TrackedObjectReceiver(f"ipc://{self.tmp.name}/objects")
        self.addCleanup(self.receiver.close)
        self.frames = FrameServer(os.path.join(self.tmp.name, "frames_front.sock"))
        self.frames.start()
        self.addCleanup(self.frames.stopped.set)

    def _start(self) -> ObjectDetectProcess:
        with patch.object(base, "migraphx_library", return_value=None):
            detector = ObjectDetectProcess(
                "test",
                self.model,
                DetectorConfig(device="CPU", model=self.model),
                self.stop_event,
                stats_path=os.path.join(self.tmp.name, "stats"),
                output_endpoint=f"ipc://{self.tmp.name}/objects",
                shm_dir=self.tmp.name,
                binary=BINARY,
            )

        self.addCleanup(detector.stop)
        return detector

    def _setup(self) -> dict:
        config = FrigateConfig(
            **{
                "mqtt": {"host": "mqtt"},
                "cameras": {
                    "front": {
                        "ffmpeg": {
                            "inputs": [
                                {"path": "rtsp://10.0.0.1/main", "roles": ["detect"]}
                            ]
                        },
                        "detect": {
                            "enabled": True,
                            "width": WIDTH,
                            "height": HEIGHT,
                            "fps": 5,
                        },
                        "objects": {"track": ["car"]},
                    }
                },
            }
        )
        settings = tracker_settings(config.cameras["front"], self.model)
        settings["min_initialized"] = 1
        # a learned size in one cell, so the first frame scans a region there
        grid = create_empty_regions_grid()
        grid[1][1] = {"sizes": [0.5], "x": 1, "y": 1, "mean": 0.5, "std_dev": 0.1}
        return {
            "name": "front",
            "config": settings,
            "region_grid": grid,
            "frame_socket": os.path.join(self.tmp.name, "frames_front.sock"),
            "ptz_path": None,
            "labelmap": {"0": "person", "1": "car"},
        }

    def _results_until(self, condition, timeout: float = 30) -> list:
        deadline = time.monotonic() + timeout
        results: list = []

        while time.monotonic() < deadline:
            try:
                results.append(self.receiver.get(True, 0.5))
            except queue.Empty:
                continue

            if condition(results):
                break

        return results

    def _stats_ready(self, detector: ObjectDetectProcess) -> bool:
        stats = detector.camera_stats()
        front = stats.get("cameras", {}).get("front", {})
        return front.get("detection_fps", 0) > 0 and stats["pid"] == detector.pid

    def test_tracks_a_camera_reports_stats_and_comes_back_after_a_crash(self):
        with self.assertLogs("frigate.detector.test", level="INFO") as logs:
            detector = self._start()
            detector.track_camera(self._setup())
            results = self._results_until(lambda r: any(item[3] for item in r))

        self.assertTrue(any("Detecting objects with" in line for line in logs.output))
        self.assertTrue(results, "no tracked objects arrived")
        camera, frame_name, frame_time, _, _, regions = results[0]
        self.assertEqual((camera, frame_name), ("front", "front_frame0"))
        self.assertGreater(frame_time, 1700000000.0)
        # the startup scan looked where the grid learned objects are
        self.assertTrue(regions)

        objects = [o for item in results for o in item[3].values()]
        self.assertTrue(objects, "the car was never tracked")
        self.assertEqual({o["label"] for o in objects}, {"car"})
        self.assertAlmostEqual(objects[0]["score"], 0.855, places=5)
        self.assertGreater(detector.avg_inference_speed, 0.0)

        deadline = time.monotonic() + 10

        while not self._stats_ready(detector) and time.monotonic() < deadline:
            time.sleep(0.1)

        self.assertTrue(self._stats_ready(detector))
        front = detector.camera_stats()["cameras"]["front"]
        self.assertGreater(front["process_fps"], 0)
        self.assertGreater(front["detection_frame"], 1700000000.0)

        # a restarted detector gets the camera again and carries on
        first_pid = detector.pid
        os.kill(first_pid, signal.SIGKILL)
        self._results_until(lambda r: detector.pid != first_pid and len(r) > 3)
        self.assertNotEqual(detector.pid, first_pid)
        self.assertTrue(detector.is_alive())
        self.assertTrue(self._results_until(lambda r: len(r) > 3, timeout=10))

        # an untracked camera stops taking frames
        detector.untrack_camera("front")
        time.sleep(1)

        while True:
            try:
                self.receiver.get(False)
            except queue.Empty:
                break

        with self.assertRaises(queue.Empty):
            self.receiver.get(True, 1)

        process = detector.detect_process
        detector.stop()
        self.assertIsNotNone(process.poll())


if __name__ == "__main__":
    unittest.main()
