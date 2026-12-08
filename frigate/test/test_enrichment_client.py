"""Tests for EnrichmentClient and RemoteOnnxRunner over Unix domain sockets."""

import json
import os
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest
from collections.abc import Callable
from typing import Any
from unittest.mock import patch

import numpy as np

from frigate.detectors import detection_runners, enrichment_client
from frigate.detectors.detection_runners import (
    RemoteOnnxRunner,
    clear_loaded_devices,
    get_optimized_runner,
    snapshot_loaded_devices,
)
from frigate.detectors.enrichment_client import (
    _WIRE_TO_DTYPE,
    EnrichmentClient,
    EnrichmentError,
    WhisperResult,
    _encode_inputs,
    _recv_exact,
)


class MockEnrichmentServer:
    """In-process Unix domain socket mock implementing frigate-detector's RPC."""

    def __init__(
        self,
        socket_path: str,
        *,
        device: str = "CUDA",
        model_specs: dict[str, dict[str, Any]] | None = None,
        run_handler: (
            Callable[
                [dict[str, Any], dict[str, np.ndarray]], list[tuple[str, np.ndarray]]
            ]
            | None
        ) = None,
        auto_start: bool = True,
    ) -> None:
        self.socket_path = socket_path
        self.device = device
        self.model_specs = model_specs or {}
        self.run_handler = run_handler
        self._lock = threading.Lock()
        self._next_id = 1
        self.models: dict[int, dict[str, Any]] = {}
        self.semantic_models: dict[int, dict[str, Any]] = {}
        self.face_config: dict[str, Any] | None = None
        self.load_calls: list[dict[str, Any]] = []
        self.run_calls: list[dict[str, Any]] = []
        self.unload_calls: list[int] = []
        self.semantic_load_calls: list[dict[str, Any]] = []
        self.semantic_text_calls: list[dict[str, Any]] = []
        self.semantic_image_calls: list[tuple[int, list[bytes]]] = []
        self.face_configure_calls: list[dict[str, Any]] = []
        self.face_process_calls: list[tuple[dict[str, Any], bytes]] = []
        self.face_recognize_calls: list[tuple[bytes, float]] = []
        self.face_detect_crop_calls: list[tuple[bytes, float]] = []
        self.face_reprocess_calls: list[tuple[str, float]] = []
        self.face_clear_calls: int = 0
        self.whisper_calls: list[tuple[dict[str, Any], bytes]] = []
        self.whisper_text: str = "hello world"
        self.fail_load_error: str | None = None
        self.fail_run_error: str | None = None
        self.fail_whisper_error: str | None = None

        self._stop = threading.Event()
        self._listener: socket.socket | None = None
        self._clients: set[socket.socket] = set()
        self._accept_thread: threading.Thread | None = None

        if auto_start:
            self.start()

    def start(self) -> None:
        self._stop.clear()
        try:
            os.unlink(self.socket_path)
        except FileNotFoundError:
            pass

        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(self.socket_path)
        listener.listen(16)
        listener.settimeout(0.05)
        self._listener = listener

        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._accept_thread.start()

    def _accept_loop(self) -> None:
        listener = self._listener
        if listener is None:
            return

        while not self._stop.is_set():
            try:
                conn, _ = listener.accept()
            except TimeoutError:
                continue
            except OSError:
                break

            with self._lock:
                self._clients.add(conn)

            threading.Thread(
                target=self._serve_client, args=(conn,), daemon=True
            ).start()

    def _send_response(
        self,
        conn: socket.socket,
        header: dict[str, Any],
        payloads: list[memoryview] | None = None,
    ) -> None:
        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        conn.sendall(struct.pack("<I", len(header_bytes)) + header_bytes)
        if payloads:
            for view in payloads:
                if view:
                    conn.sendall(view)

    def _serve_client(self, conn: socket.socket) -> None:
        try:
            while not self._stop.is_set():
                try:
                    length_bytes = _recv_exact(conn, 4)
                except EOFError, OSError:
                    break

                (header_len,) = struct.unpack("<I", length_bytes)
                header = json.loads(_recv_exact(conn, header_len).decode("utf-8"))
                op = header.get("op")

                if op == "ping":
                    self._send_response(conn, {"ok": True})
                elif op == "load_model":
                    self._handle_load(conn, header)
                elif op == "run":
                    self._handle_run(conn, header)
                elif op == "unload_model":
                    self._handle_unload(conn, header)
                elif op == "loaded_devices":
                    self._handle_loaded_devices(conn)
                elif op == "semantic_load":
                    self._handle_semantic_load(conn, header)
                elif op == "semantic_embed_text":
                    self._handle_semantic_embed_text(conn, header)
                elif op == "semantic_embed_images":
                    self._handle_semantic_embed_images(conn, header)
                elif op == "face_configure":
                    self._handle_face_configure(conn, header)
                elif op == "face_process_shm":
                    self._handle_face_process_shm(conn, header)
                elif op == "face_recognize":
                    self._handle_face_recognize(conn, header)
                elif op == "face_detect_crop":
                    self._handle_face_detect_crop(conn, header)
                elif op == "face_reprocess":
                    self._handle_face_reprocess(conn, header)
                elif op == "face_clear_gallery":
                    self._handle_face_clear_gallery(conn)
                elif op == "whisper_transcribe_wav":
                    self._handle_whisper_transcribe_wav(conn, header)
                else:
                    self._send_response(
                        conn, {"ok": False, "error": f"unknown op: {op}"}
                    )
        finally:
            with self._lock:
                self._clients.discard(conn)
            try:
                conn.close()
            except OSError:
                pass

    def _handle_load(self, conn: socket.socket, header: dict[str, Any]) -> None:
        with self._lock:
            self.load_calls.append(dict(header))
            if self.fail_load_error:
                self._send_response(conn, {"ok": False, "error": self.fail_load_error})
                return

            path = header["path"]
            spec = self.model_specs.get(
                path,
                {
                    "device": self.device,
                    "inputs": [{"name": "x", "dtype": "f32", "shape": [1, 3, 48, 320]}],
                    "outputs": [{"name": "y", "dtype": "f32", "shape": [1, 16]}],
                },
            )
            model_id = self._next_id
            self._next_id += 1
            entry = {
                "model_id": model_id,
                "path": path,
                "device": spec.get("device", self.device),
                "model_type": header["model_type"],
                "inputs": spec["inputs"],
                "outputs": spec["outputs"],
            }
            self.models[model_id] = entry

        self._send_response(
            conn,
            {
                "ok": True,
                "model_id": entry["model_id"],
                "device": entry["device"],
                "inputs": entry["inputs"],
                "outputs": entry["outputs"],
            },
        )

    def _handle_run(self, conn: socket.socket, header: dict[str, Any]) -> None:
        input_specs = header.get("inputs", [])
        total_bytes = sum(int(spec["bytes"]) for spec in input_specs)
        payload = _recv_exact(conn, total_bytes) if total_bytes > 0 else bytearray()

        inputs: dict[str, np.ndarray] = {}
        offset = 0
        for spec in input_specs:
            dtype = _WIRE_TO_DTYPE[spec["dtype"]]
            shape = tuple(int(dim) for dim in spec["shape"])
            byte_len = int(spec["bytes"])
            count = int(np.prod(shape)) if shape else 1
            if count == 0:
                arr = np.empty(shape, dtype=dtype)
            else:
                arr = (
                    np.frombuffer(payload, dtype=dtype, count=count, offset=offset)
                    .reshape(shape)
                    .copy()
                )
            inputs[spec["name"]] = arr
            offset += byte_len

        with self._lock:
            self.run_calls.append(
                {"model_id": header["model_id"], "input_names": list(inputs)}
            )
            if self.fail_run_error:
                self._send_response(conn, {"ok": False, "error": self.fail_run_error})
                return

            model_info = self.models.get(int(header["model_id"]))

        if model_info is None:
            self._send_response(
                conn,
                {"ok": False, "error": f"unknown model_id: {header['model_id']}"},
            )
            return

        if self.run_handler is not None:
            output_pairs = self.run_handler(model_info, inputs)
        else:
            output_pairs = [(f"out_{name}", arr) for name, arr in inputs.items()]

        out_specs, out_views = _encode_inputs(dict(output_pairs))
        self._send_response(conn, {"ok": True, "outputs": out_specs}, out_views)

    def _handle_unload(self, conn: socket.socket, header: dict[str, Any]) -> None:
        model_id = int(header["model_id"])
        with self._lock:
            self.unload_calls.append(model_id)
            existed = self.models.pop(model_id, None) is not None

        if existed:
            self._send_response(conn, {"ok": True})
        else:
            self._send_response(
                conn, {"ok": False, "error": f"unknown model_id: {model_id}"}
            )

    def _handle_loaded_devices(self, conn: socket.socket) -> None:
        with self._lock:
            models = [
                {
                    "model_id": m["model_id"],
                    "path": m["path"],
                    "model_type": m["model_type"],
                    "device": m["device"],
                }
                for m in self.models.values()
            ]
        self._send_response(conn, {"ok": True, "models": models})

    def _handle_semantic_load(
        self, conn: socket.socket, header: dict[str, Any]
    ) -> None:
        with self._lock:
            self.semantic_load_calls.append(dict(header))
            if self.fail_load_error:
                self._send_response(conn, {"ok": False, "error": self.fail_load_error})
                return
            model_id = self._next_id
            self._next_id += 1
            entry = {
                "model_id": model_id,
                "kind": header["kind"],
                "model_path": header["model_path"],
                "device": self.device,
            }
            self.semantic_models[model_id] = entry
        self._send_response(
            conn,
            {
                "ok": True,
                "model_id": entry["model_id"],
                "device": entry["device"],
            },
        )

    def _handle_semantic_embed_text(
        self, conn: socket.socket, header: dict[str, Any]
    ) -> None:
        model_id = int(header["model_id"])
        texts = list(header.get("texts", []))
        with self._lock:
            self.semantic_text_calls.append({"model_id": model_id, "texts": texts})
            entry = self.semantic_models.get(model_id)
        if entry is None:
            self._send_response(
                conn,
                {"ok": False, "error": f"unknown semantic model_id {model_id}"},
            )
            return
        embs = np.zeros((len(texts), 768), dtype=np.float32)
        for idx, text in enumerate(texts):
            embs[idx, 0] = float(len(text))
        specs, views = _encode_inputs({"embeddings": embs})
        self._send_response(conn, {"ok": True, "outputs": specs}, views)

    def _handle_semantic_embed_images(
        self, conn: socket.socket, header: dict[str, Any]
    ) -> None:
        model_id = int(header["model_id"])
        lengths = [int(x) for x in header.get("lengths", [])]
        total = sum(lengths)
        payload = _recv_exact(conn, total) if total > 0 else bytearray()
        images: list[bytes] = []
        offset = 0
        for length in lengths:
            images.append(bytes(payload[offset : offset + length]))
            offset += length
        with self._lock:
            self.semantic_image_calls.append((model_id, images))
            entry = self.semantic_models.get(model_id)
        if entry is None:
            self._send_response(
                conn,
                {"ok": False, "error": f"unknown semantic model_id {model_id}"},
            )
            return
        embs = np.zeros((len(images), 768), dtype=np.float32)
        for idx, img_bytes in enumerate(images):
            embs[idx, 0] = float(len(img_bytes))
        specs, views = _encode_inputs({"embeddings": embs})
        self._send_response(conn, {"ok": True, "outputs": specs}, views)

    def _handle_face_configure(
        self, conn: socket.socket, header: dict[str, Any]
    ) -> None:
        with self._lock:
            self.face_configure_calls.append(dict(header))
            det_id = self._next_id
            emb_id = self._next_id + 1
            self._next_id += 2
            self.face_config = {
                "detector_model_id": det_id,
                "detector_device": self.device,
                "embedder_model_id": emb_id,
                "embedder_device": self.device,
                "header": dict(header),
            }
        self._send_response(
            conn,
            {
                "ok": True,
                "detector_model_id": det_id,
                "detector_device": self.device,
                "embedder_model_id": emb_id,
                "embedder_device": self.device,
            },
        )

    def _handle_face_process_shm(
        self, conn: socket.socket, header: dict[str, Any]
    ) -> None:
        raw_len = int(header.get("raw_rgb_bytes") or 0)
        raw_payload = bytes(_recv_exact(conn, raw_len)) if raw_len > 0 else b""
        with self._lock:
            self.face_process_calls.append((dict(header), raw_payload))
            configured = self.face_config is not None
        if not configured:
            self._send_response(
                conn, {"ok": False, "error": "face engine not configured"}
            )
            return
        crop = bytes([10, 20, 30] * 16) if header.get("return_crop") else b""
        resp: dict[str, Any] = {
            "ok": True,
            "status": "ok",
            "face_name": "alice",
            "score": 0.96,
            "face_box": [1, 2, 5, 6],
            "face_area": 16,
            "crop_width": 4 if crop else 0,
            "crop_height": 4 if crop else 0,
            "crop_bytes": len(crop),
        }
        views = [memoryview(crop)] if crop else None
        self._send_response(conn, resp, views)

    def _handle_face_recognize(
        self, conn: socket.socket, header: dict[str, Any]
    ) -> None:
        img_len = int(header.get("image_bytes") or 0)
        raw = bytes(_recv_exact(conn, img_len)) if img_len > 0 else b""
        threshold = float(header.get("threshold", 0.5))
        with self._lock:
            self.face_recognize_calls.append((raw, threshold))
            configured = self.face_config is not None
        if not configured:
            self._send_response(
                conn, {"ok": False, "error": "face engine not configured"}
            )
            return
        self._send_response(
            conn,
            {
                "ok": True,
                "found": True,
                "status": "ok",
                "face_name": "alice",
                "score": 0.94,
            },
        )

    def _handle_face_detect_crop(
        self, conn: socket.socket, header: dict[str, Any]
    ) -> None:
        img_len = int(header.get("image_bytes") or 0)
        raw = bytes(_recv_exact(conn, img_len)) if img_len > 0 else b""
        threshold = float(header.get("threshold", 0.5))
        with self._lock:
            self.face_detect_crop_calls.append((raw, threshold))
            configured = self.face_config is not None
        if not configured:
            self._send_response(
                conn, {"ok": False, "error": "face engine not configured"}
            )
            return
        self._send_response(
            conn,
            {
                "ok": True,
                "found": True,
                "status": "ok",
                "bbox": [10, 20, 90, 100],
                "score": 0.92,
            },
        )

    def _handle_face_reprocess(
        self, conn: socket.socket, header: dict[str, Any]
    ) -> None:
        image_path = str(header["image_path"])
        threshold = float(header.get("threshold", 0.5))
        with self._lock:
            self.face_reprocess_calls.append((image_path, threshold))
            configured = self.face_config is not None
        if not configured:
            self._send_response(
                conn, {"ok": False, "error": "face engine not configured"}
            )
            return
        self._send_response(
            conn,
            {
                "ok": True,
                "found": True,
                "status": "ok",
                "face_name": "bob",
                "score": 0.91,
            },
        )

    def _handle_face_clear_gallery(self, conn: socket.socket) -> None:
        with self._lock:
            self.face_clear_calls += 1
        self._send_response(conn, {"ok": True})

    def _handle_whisper_transcribe_wav(
        self, conn: socket.socket, header: dict[str, Any]
    ) -> None:
        wav_len = int(header.get("wav_bytes") or 0)
        wav_payload = bytes(_recv_exact(conn, wav_len)) if wav_len > 0 else b""
        with self._lock:
            self.whisper_calls.append((dict(header), wav_payload))
            error = self.fail_whisper_error
            text = self.whisper_text
            device = self.device
        if error:
            self._send_response(conn, {"ok": False, "error": error})
            return
        self._send_response(
            conn,
            {
                "ok": True,
                "text": text,
                "language": header.get("language") or "en",
                "device": device,
                "model_size": header.get("model_size", "small"),
            },
        )

    def clear_models(self) -> None:
        with self._lock:
            self.models.clear()
            self.semantic_models.clear()
            self.face_config = None
            self._next_id = 1

    def drop_connections_and_restart(self, delay: float = 0.1) -> None:
        """Simulate frigate-detector crashing and restarting on the same socket."""
        self.stop()
        self.clear_models()

        def restart() -> None:
            time.sleep(delay)
            self.start()

        threading.Thread(target=restart, daemon=True).start()

    def stop(self) -> None:
        self._stop.set()
        if self._listener is not None:
            try:
                self._listener.close()
            except OSError:
                pass
            self._listener = None

        with self._lock:
            clients = list(self._clients)
            self._clients.clear()

        for conn in clients:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass

        if self._accept_thread is not None:
            self._accept_thread.join(timeout=2)
            self._accept_thread = None

        try:
            os.unlink(self.socket_path)
        except FileNotFoundError:
            pass


class TestEnrichmentClient(unittest.TestCase):
    def setUp(self) -> None:
        clear_loaded_devices()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.socket_path = os.path.join(self.tmp.name, "enrichment.sock")

    def _start_server(self, **kwargs: Any) -> MockEnrichmentServer:
        server = MockEnrichmentServer(self.socket_path, **kwargs)
        self.addCleanup(server.stop)
        return server

    def _client(self, **kwargs: Any) -> EnrichmentClient:
        client = EnrichmentClient(self.socket_path, connect_timeout=3.0, **kwargs)
        self.addCleanup(client.close)
        return client

    def test_ping_load_list_and_unload(self) -> None:
        server = self._start_server(device="OpenVINO")
        client = self._client()

        self.assertTrue(client.ping())
        self.assertEqual(client.loaded_devices(), [])

        loaded = client.load_model("/models/arcface.onnx", "GPU", "arcface")
        self.assertEqual(loaded.model_id, 1)
        self.assertEqual(loaded.device, "OpenVINO")
        self.assertEqual(loaded.inputs[0].name, "x")
        self.assertEqual(loaded.inputs[0].shape, (1, 3, 48, 320))

        devices = client.loaded_devices()
        self.assertEqual(len(devices), 1)
        self.assertEqual(devices[0]["device"], "OpenVINO")
        self.assertEqual(devices[0]["path"], "/models/arcface.onnx")

        client.unload_model(loaded.model_id)
        self.assertEqual(server.unload_calls, [1])
        self.assertEqual(client.loaded_devices(), [])

    def test_binary_framing_round_trip_multiple_dtypes_and_shapes(self) -> None:
        def handler(
            _model: dict[str, Any], inputs: dict[str, np.ndarray]
        ) -> list[tuple[str, np.ndarray]]:
            # Return outputs in a specific order to verify ordering preservation
            return [
                ("f32_out", inputs["f32"] * 2.0),
                ("i64_out", inputs["i64"] + 1),
                ("f64_out", inputs["f64"]),
                ("i32_out", inputs["i32"]),
                ("i16_out", inputs["i16"]),
                ("i8_out", inputs["i8"]),
                ("u8_out", inputs["u8"]),
                ("u16_out", inputs["u16"]),
                ("u32_out", inputs["u32"]),
                ("u64_out", inputs["u64"]),
                ("bool_out", ~inputs["flag"]),
                ("empty_out", inputs["empty"]),
                ("scalar_out", inputs["scalar"]),
            ]

        self._start_server(run_handler=handler)
        client = self._client()
        loaded = client.load_model("/models/multi.onnx", "AUTO", "jina_v2")

        # Include a non-contiguous transposed float32 array and big-endian int32
        f32_non_contig = np.arange(12, dtype=np.float32).reshape(3, 4).T
        self.assertFalse(f32_non_contig.flags["C_CONTIGUOUS"])
        i32_be = np.array([10, -20, 30], dtype=">i4")

        inputs = {
            "f32": f32_non_contig,
            "i64": np.array([[101, 202, 303]], dtype=np.int64),
            "f64": np.array([1.25, -2.5], dtype=np.float64),
            "i32": i32_be,
            "i16": np.array([-5, 12], dtype=np.int16),
            "i8": np.array([-128, 127], dtype=np.int8),
            "u8": np.array([0, 255], dtype=np.uint8),
            "u16": np.array([0, 65535], dtype=np.uint16),
            "u32": np.array([0, 2**31], dtype=np.uint32),
            "u64": np.array([0, 2**60], dtype=np.uint64),
            "flag": np.array([True, False, True], dtype=np.bool_),
            "empty": np.empty((0, 3), dtype=np.float32),
            "scalar": np.array(42, dtype=np.int64),
        }

        outputs = client.run(loaded.model_id, inputs)
        self.assertEqual(len(outputs), 13)
        np.testing.assert_allclose(outputs[0], f32_non_contig * 2.0)
        np.testing.assert_array_equal(outputs[1], np.array([[102, 203, 304]], np.int64))
        np.testing.assert_array_equal(outputs[2], inputs["f64"])
        np.testing.assert_array_equal(outputs[3], np.array([10, -20, 30], np.int32))
        np.testing.assert_array_equal(outputs[4], inputs["i16"])
        np.testing.assert_array_equal(outputs[5], inputs["i8"])
        np.testing.assert_array_equal(outputs[6], inputs["u8"])
        np.testing.assert_array_equal(outputs[7], inputs["u16"])
        np.testing.assert_array_equal(outputs[8], inputs["u32"])
        np.testing.assert_array_equal(outputs[9], inputs["u64"])
        np.testing.assert_array_equal(
            outputs[10], np.array([False, True, False], np.bool_)
        )
        self.assertEqual(outputs[11].shape, (0, 3))
        self.assertEqual(outputs[11].dtype, np.float32)
        self.assertEqual(outputs[12].shape, ())
        self.assertEqual(int(outputs[12]), 42)

    def test_remote_runner_shapes_input_width_and_device_recording(self) -> None:
        self._start_server(
            model_specs={
                "/models/static.onnx": {
                    "device": "CUDA",
                    "inputs": [
                        {"name": "images", "dtype": "f32", "shape": [1, 3, 48, 320]}
                    ],
                    "outputs": [{"name": "out", "dtype": "f32", "shape": [1, 10]}],
                },
                "/models/dynamic_none.onnx": {
                    "device": "CPU",
                    "inputs": [
                        {"name": "x", "dtype": "f32", "shape": [None, 3, 48, None]}
                    ],
                    "outputs": [{"name": "out", "dtype": "f32", "shape": [None, 10]}],
                },
                "/models/dynamic_neg.onnx": {
                    "device": "MIGraphX",
                    "inputs": [{"name": "x", "dtype": "f32", "shape": [-1, 3, 48, -1]}],
                    "outputs": [{"name": "out", "dtype": "f32", "shape": [-1, 10]}],
                },
                "/models/text.onnx": {
                    "device": "TensorRT",
                    "inputs": [
                        {"name": "input_ids", "dtype": "i64", "shape": [None, None]},
                        {
                            "name": "attention_mask",
                            "dtype": "i64",
                            "shape": [None, None],
                        },
                    ],
                    "outputs": [{"name": "emb", "dtype": "f32", "shape": [None, 768]}],
                },
            }
        )
        client = self._client()

        static_runner = RemoteOnnxRunner(
            "/models/static.onnx", "GPU", "paddleocr", client=client
        )
        self.assertEqual(static_runner.get_input_names(), ["images"])
        self.assertEqual(static_runner.get_input_width(), 320)
        self.assertEqual(static_runner.device_name, "CUDA")

        dynamic_runner = RemoteOnnxRunner(
            "/models/dynamic_none.onnx", "CPU", "paddleocr", client=client
        )
        self.assertEqual(dynamic_runner.get_input_width(), "x")
        self.assertEqual(dynamic_runner.device_name, "CPU")

        neg_runner = RemoteOnnxRunner(
            "/models/dynamic_neg.onnx", "AUTO", "arcface", client=client
        )
        self.assertEqual(neg_runner.get_input_width(), "x")

        text_runner = RemoteOnnxRunner(
            "/models/text.onnx", "GPU", "jina_v1", client=client
        )
        self.assertEqual(text_runner.get_input_names(), ["input_ids", "attention_mask"])
        self.assertEqual(text_runner.get_input_width(), "x")

        self.assertEqual(
            snapshot_loaded_devices(),
            {
                "/models/static.onnx": ("paddleocr", "CUDA"),
                "/models/dynamic_none.onnx": ("paddleocr", "CPU"),
                "/models/dynamic_neg.onnx": ("arcface", "MIGraphX"),
                "/models/text.onnx": ("jina_v1", "TensorRT"),
            },
        )

    def test_server_errors_raise_enrichment_error_without_spurious_reload(self) -> None:
        server = self._start_server()
        client = self._client()

        server.fail_load_error = "model file not found"
        with self.assertRaisesRegex(EnrichmentError, "model file not found"):
            RemoteOnnxRunner("/models/missing.onnx", "CPU", "arcface", client=client)

        server.fail_load_error = None
        runner = RemoteOnnxRunner("/models/ok.onnx", "CPU", "arcface", client=client)
        self.assertEqual(len(server.load_calls), 2)

        server.fail_run_error = "input shape mismatch"
        with self.assertRaisesRegex(EnrichmentError, "input shape mismatch"):
            runner.run({"x": np.zeros((1, 3), dtype=np.float32)})

        # Non-model-id errors must not trigger a reload retry
        self.assertEqual(len(server.load_calls), 2)

    def test_startup_wait_retries_until_socket_exists(self) -> None:
        server = MockEnrichmentServer(self.socket_path, device="CPU", auto_start=False)
        self.addCleanup(server.stop)

        threading.Timer(0.15, server.start).start()
        client = self._client()
        runner = RemoteOnnxRunner(
            "/models/delayed.onnx", "CPU", "arcface", client=client
        )

        self.assertEqual(runner.device_name, "CPU")
        self.assertEqual(len(server.load_calls), 1)

    def test_auto_reconnect_and_reload_after_server_restart(self) -> None:
        server = self._start_server(device="CUDA")
        client = self._client()
        runner = RemoteOnnxRunner("/models/face.onnx", "GPU", "arcface", client=client)

        sample = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
        np.testing.assert_array_equal(runner.run({"x": sample})[0], sample)
        self.assertEqual(len(server.load_calls), 1)

        # Crash and restart the mock server on the same socket path
        server.drop_connections_and_restart(delay=0.15)
        time.sleep(0.05)

        out = runner.run({"x": sample * 3.0})
        np.testing.assert_array_equal(out[0], sample * 3.0)
        self.assertEqual(len(server.load_calls), 2)

    def test_reloads_model_when_server_reports_unknown_model_id(self) -> None:
        server = self._start_server(device="CUDA")
        client = self._client()
        runner = RemoteOnnxRunner("/models/face.onnx", "GPU", "arcface", client=client)

        sample = np.array([[4.0, 5.0]], dtype=np.float32)
        np.testing.assert_array_equal(runner.run({"x": sample})[0], sample)

        # Keep socket alive but clear server model registry, simulating a fresh
        # connection to a restarted server that has not reloaded this model yet
        server.clear_models()

        out = runner.run({"x": sample})
        np.testing.assert_array_equal(out[0], sample)
        self.assertEqual(len(server.load_calls), 2)

    def test_concurrent_threads_use_independent_connections(self) -> None:
        def handler(
            _model: dict[str, Any], inputs: dict[str, np.ndarray]
        ) -> list[tuple[str, np.ndarray]]:
            return [("out", inputs["x"] + 10.0)]

        server = self._start_server(run_handler=handler)
        client = self._client()
        runner = RemoteOnnxRunner(
            "/models/shared.onnx", "GPU", "jina_v2", client=client
        )

        errors: list[Exception] = []
        barrier = threading.Barrier(4)

        def worker(worker_id: int) -> None:
            try:
                barrier.wait(timeout=5)
                for step in range(5):
                    arr = np.full((1, 4), float(worker_id * 100 + step), np.float32)
                    out = runner.run({"x": arr})[0]
                    np.testing.assert_allclose(out, arr + 10.0)
            except Exception as err:
                errors.append(err)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)

        self.assertEqual(errors, [])
        self.assertEqual(len(server.run_calls), 20)

    def test_finished_threads_release_their_connections(self) -> None:
        server = self._start_server()
        client = self._client()

        def caller() -> None:
            client.ping()

        for _ in range(20):
            thread = threading.Thread(target=caller)
            thread.start()
            thread.join(timeout=5)

        def open_connections() -> int:
            with server._lock:
                return len(server._clients)

        deadline = time.monotonic() + 3.0
        while open_connections() > 0 and time.monotonic() < deadline:
            time.sleep(0.02)

        self.assertEqual(open_connections(), 0)
        self.assertEqual(len(client._connections), 0)

        # The client still works from the current thread afterwards
        self.assertTrue(client.ping())

    def test_get_optimized_runner_uses_env_socket_and_avoids_onnxruntime(self) -> None:
        self._start_server(device="CUDA")

        with patch.dict(
            os.environ, {"FRIGATE_ENRICHMENT_SOCKET": self.socket_path}, clear=False
        ):
            runner = get_optimized_runner("/models/scrfd.onnx", "GPU", "scrfd")
            self.addCleanup(enrichment_client.get_enrichment_client().close)

        self.assertIsInstance(runner, RemoteOnnxRunner)
        self.assertEqual(runner.device_name, "CUDA")
        self.assertEqual(
            snapshot_loaded_devices()["/models/scrfd.onnx"], ("scrfd", "CUDA")
        )
        self.assertNotIn("onnxruntime", sys.modules)
        self.assertFalse(hasattr(detection_runners, "ort"))

    def test_semantic_and_face_rpc_client_round_trips(self) -> None:
        server = self._start_server(device="CUDA")
        client = self._client()

        sem = client.semantic_load(
            kind="jina_v2",
            model_path="/models/jina_v2.onnx",
            device="GPU",
            tokenizer_path="/models/tokenizer.json",
        )
        self.assertEqual(sem.device, "CUDA")
        self.assertEqual(server.semantic_load_calls[0]["kind"], "jina_v2")

        text_embs = client.semantic_embed_text(sem.model_id, ["hi", "hello"])
        self.assertEqual(text_embs.shape, (2, 768))
        self.assertEqual(text_embs[0, 0], 2.0)
        self.assertEqual(text_embs[1, 0], 5.0)

        img_embs = client.semantic_embed_images(sem.model_id, [b"jpeg1", b"png222"])
        self.assertEqual(img_embs.shape, (2, 768))
        self.assertEqual(img_embs[0, 0], 5.0)
        self.assertEqual(img_embs[1, 0], 6.0)
        self.assertEqual(server.semantic_image_calls[0][1], [b"jpeg1", b"png222"])

        face_cfg = client.face_configure(
            detector_path="/models/scrfd_10g.onnx",
            detector_device="GPU",
            embedder_path="/models/arcface.onnx",
            embedder_device="GPU",
            embedder_model_type="arcface",
            face_dir="/faces",
            unknown_score=0.8,
            blur_confidence_filter=True,
        )
        self.assertEqual(face_cfg.detector_device, "CUDA")
        self.assertEqual(face_cfg.embedder_device, "CUDA")

        shm_res, crop_bytes = client.face_process_shm(
            bbox=(10, 20, 110, 220),
            width=1280,
            height=720,
            mode="manual",
            detection_threshold=0.7,
            min_area=750,
            shm_name="front_frame0",
            camera="front",
            frame_time=1700000000.5,
            return_crop=True,
        )
        self.assertEqual(shm_res["status"], "ok")
        self.assertEqual(shm_res["face_name"], "alice")
        self.assertEqual(len(crop_bytes), 48)
        self.assertEqual(server.face_process_calls[0][1], b"")

        rec = client.face_recognize(b"imgbytes", threshold=0.5)
        self.assertTrue(rec["found"])
        self.assertEqual(rec["face_name"], "alice")

        det = client.face_detect_crop(b"imgbytes", threshold=0.5)
        self.assertTrue(det["found"])
        self.assertEqual(det["bbox"], [10, 20, 90, 100])

        reproc = client.face_reprocess("/faces/train/test.webp", threshold=0.5)
        self.assertTrue(reproc["found"])
        self.assertEqual(reproc["face_name"], "bob")

        client.face_clear_gallery()
        self.assertEqual(server.face_clear_calls, 1)

    def test_whisper_transcribe_wav_round_trip(self) -> None:
        server = self._start_server(device="CUDA")
        server.whisper_text = "delivery at the front door"
        client = self._client()

        wav_payload = b"RIFF\x24\x00\x00\x00WAVEfmt " + bytes(range(64))
        result = client.whisper_transcribe_wav(
            wav_payload,
            language="en",
            device="GPU",
            model_size="small",
            model_dir="/config/model_cache",
        )

        self.assertEqual(
            result,
            WhisperResult(
                text="delivery at the front door",
                language="en",
                device="CUDA",
                model_size="small",
            ),
        )
        self.assertEqual(len(server.whisper_calls), 1)
        req_header, received_wav = server.whisper_calls[0]
        self.assertEqual(
            req_header,
            {
                "op": "whisper_transcribe_wav",
                "language": "en",
                "device": "GPU",
                "model_size": "small",
                "model_dir": "/config/model_cache",
                "wav_bytes": len(wav_payload),
            },
        )
        self.assertEqual(received_wav, wav_payload)

        # Optional language and model_dir are omitted when None, and bytearray works
        auto_wav = bytearray(b"RIFF....WAVEdata")
        auto_result = client.whisper_transcribe_wav(
            auto_wav,
            language=None,
            device="CPU",
            model_size="tiny",
            model_dir=None,
        )
        self.assertEqual(auto_result.model_size, "tiny")
        self.assertEqual(auto_result.language, "en")
        auto_header, auto_received = server.whisper_calls[1]
        self.assertNotIn("language", auto_header)
        self.assertNotIn("model_dir", auto_header)
        self.assertEqual(auto_header["wav_bytes"], len(auto_wav))
        self.assertEqual(auto_received, bytes(auto_wav))

        server.fail_whisper_error = "invalid wav header"
        with self.assertRaisesRegex(EnrichmentError, "invalid wav header"):
            client.whisper_transcribe_wav(b"not-a-wav")

    def test_whisper_transcribe_wav_reconnects_after_server_restart(self) -> None:
        server = self._start_server(device="CUDA")
        server.whisper_text = "first clip"
        client = self._client()

        first = client.whisper_transcribe_wav(
            b"RIFF1111WAVE",
            language="en",
            device="GPU",
            model_size="small",
            model_dir="/config/model_cache",
        )
        self.assertEqual(first.text, "first clip")

        server.whisper_text = "second clip after restart"
        server.drop_connections_and_restart(delay=0.15)
        time.sleep(0.05)

        second = client.whisper_transcribe_wav(
            memoryview(b"RIFF2222WAVE"),
            language="de",
            device="GPU",
            model_size="small",
            model_dir="/config/model_cache",
        )
        self.assertEqual(second.text, "second clip after restart")
        self.assertEqual(second.language, "de")
        self.assertEqual(len(server.whisper_calls), 2)
        self.assertEqual(server.whisper_calls[1][1], b"RIFF2222WAVE")


if __name__ == "__main__":
    unittest.main()
