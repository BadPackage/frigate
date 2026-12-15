"""Unix domain socket RPC client for enrichment inference.

Enrichment models (semantic search, face detection/recognition, LPR, Whisper
audio transcription) run inside the single frigate-detector process so Python
processes never load libonnxruntime.so or create a second GPU context.

Wire framing for every request and response:
    [header_len: u32 LE][header_json: UTF-8][raw LE contiguous tensor bytes...]
"""

import errno
import json
import logging
import math
import os
import socket
import struct
import threading
import time
import weakref
from dataclasses import dataclass
from typing import Any

import numpy as np

from frigate.const import CACHE_DIR

logger = logging.getLogger(__name__)

DEFAULT_ENRICHMENT_SOCKET = os.path.join(CACHE_DIR, "enrichment.sock")
DEFAULT_CONNECT_TIMEOUT_S = 15.0
DEFAULT_REQUEST_TIMEOUT_S = 120.0
DEFAULT_LOAD_TIMEOUT_S = 300.0
_MAX_HEADER_BYTES = 16 * 1024 * 1024
_RETRYABLE_CONNECT_ERRNOS = frozenset(
    {errno.ENOENT, errno.ECONNREFUSED, errno.ECONNRESET}
)

_WIRE_TO_DTYPE: dict[str, np.dtype[Any]] = {
    "f32": np.dtype("<f4"),
    "f64": np.dtype("<f8"),
    "i64": np.dtype("<i8"),
    "i32": np.dtype("<i4"),
    "i16": np.dtype("<i2"),
    "i8": np.dtype("<i1"),
    "u8": np.dtype("<u1"),
    "u16": np.dtype("<u2"),
    "u32": np.dtype("<u4"),
    "u64": np.dtype("<u8"),
    "bool": np.dtype("?"),
}

_KIND_SIZE_TO_WIRE: dict[tuple[str, int], str] = {
    ("f", 4): "f32",
    ("f", 8): "f64",
    ("i", 8): "i64",
    ("i", 4): "i32",
    ("i", 2): "i16",
    ("i", 1): "i8",
    ("u", 1): "u8",
    ("u", 2): "u16",
    ("u", 4): "u32",
    ("u", 8): "u64",
    ("b", 1): "bool",
}


class EnrichmentError(RuntimeError):
    """Error returned by the frigate-detector enrichment RPC server."""


@dataclass(frozen=True)
class TensorSpec:
    name: str
    dtype: str
    shape: tuple[int | None, ...]


@dataclass(frozen=True)
class LoadedModel:
    model_id: int
    device: str
    inputs: tuple[TensorSpec, ...]
    outputs: tuple[TensorSpec, ...]


@dataclass(frozen=True)
class SemanticModel:
    model_id: int
    device: str


@dataclass(frozen=True)
class FaceConfigResult:
    detector_model_id: int
    detector_device: str
    embedder_model_id: int
    embedder_device: str


@dataclass(frozen=True)
class WhisperResult:
    text: str
    language: str
    device: str
    model_size: str


def enrichment_socket_path() -> str:
    return os.environ.get("FRIGATE_ENRICHMENT_SOCKET") or DEFAULT_ENRICHMENT_SOCKET


def is_unknown_model_error(err: EnrichmentError) -> bool:
    message = str(err).lower()
    return "model_id" in message


def is_face_unconfigured_error(err: EnrichmentError) -> bool:
    message = str(err).lower()
    return "not configured" in message or "model_id" in message


def _recv_exact(sock: socket.socket, size: int) -> bytearray:
    buf = bytearray(size)
    view = memoryview(buf)
    received = 0

    while received < size:
        chunk_len = sock.recv_into(view[received:])
        if chunk_len == 0:
            raise EOFError(
                f"Enrichment server closed connection after {received}/{size} bytes"
            )
        received += chunk_len

    return buf


def _send_frame(
    sock: socket.socket,
    header: dict[str, Any],
    payloads: list[memoryview] | None = None,
) -> None:
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    sock.sendall(struct.pack("<I", len(header_bytes)) + header_bytes)

    if payloads:
        for view in payloads:
            if view:
                sock.sendall(view)


def _recv_frame(
    sock: socket.socket, *, expect_payload: bool = False
) -> tuple[dict[str, Any], bytearray]:
    length_bytes = _recv_exact(sock, 4)
    (header_len,) = struct.unpack("<I", length_bytes)

    if header_len == 0 or header_len > _MAX_HEADER_BYTES:
        raise EnrichmentError(
            f"Invalid enrichment response header length: {header_len}"
        )

    header_bytes = _recv_exact(sock, header_len)
    try:
        header: dict[str, Any] = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as err:
        raise EnrichmentError("Invalid JSON in enrichment response header") from err

    if not header.get("ok"):
        raise EnrichmentError(
            str(header.get("error") or "Enrichment server returned an error")
        )

    if not expect_payload:
        return header, bytearray()

    if "outputs" in header:
        outputs = header.get("outputs") or []
        total_bytes = sum(int(spec["bytes"]) for spec in outputs)
    elif "crop_bytes" in header:
        total_bytes = int(header.get("crop_bytes") or 0)
    else:
        total_bytes = 0
    payload = _recv_exact(sock, total_bytes) if total_bytes > 0 else bytearray()
    return header, payload


def _encode_inputs(
    inputs: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[memoryview]]:
    specs: list[dict[str, Any]] = []
    views: list[memoryview] = []

    for name, raw_value in inputs.items():
        arr = np.asarray(raw_value)
        wire_dtype = _KIND_SIZE_TO_WIRE.get((arr.dtype.kind, arr.dtype.itemsize))
        if wire_dtype is None:
            raise ValueError(
                f"Unsupported input tensor dtype for {name!r}: {arr.dtype}"
            )

        target_dtype = _WIRE_TO_DTYPE[wire_dtype]
        contiguous = (
            arr.astype(target_dtype, copy=False)
            if arr.ndim == 0
            else np.ascontiguousarray(arr, dtype=target_dtype)
        )
        view = (
            memoryview(contiguous).cast("B") if contiguous.nbytes else memoryview(b"")
        )
        specs.append(
            {
                "name": name,
                "dtype": wire_dtype,
                "shape": [int(dim) for dim in contiguous.shape],
                "bytes": int(contiguous.nbytes),
            }
        )
        views.append(view)

    return specs, views


def _decode_outputs(
    specs: list[dict[str, Any]], payload: bytearray
) -> list[np.ndarray]:
    results: list[np.ndarray] = []
    offset = 0

    for spec in specs:
        dtype_str = spec["dtype"]
        dtype = _WIRE_TO_DTYPE.get(dtype_str)
        if dtype is None:
            raise EnrichmentError(f"Unsupported output tensor dtype: {dtype_str}")

        shape = tuple(int(dim) for dim in spec["shape"])
        byte_len = int(spec["bytes"])
        count = math.prod(shape) if shape else 1
        expected_bytes = count * dtype.itemsize

        if byte_len != expected_bytes:
            raise EnrichmentError(
                f"Output tensor {spec.get('name', '')!r} byte length {byte_len} "
                f"does not match shape {shape} and dtype {dtype_str}"
            )

        if offset + byte_len > len(payload):
            raise EnrichmentError("Truncated enrichment output tensor payload")

        if count == 0:
            arr = np.empty(shape, dtype=dtype)
        else:
            arr = (
                np.frombuffer(payload, dtype=dtype, count=count, offset=offset)
                .reshape(shape)
                .copy()
            )

        results.append(arr)
        offset += byte_len

    return results


def _parse_tensor_specs(raw_specs: list[dict[str, Any]]) -> tuple[TensorSpec, ...]:
    return tuple(
        TensorSpec(
            name=str(spec["name"]),
            dtype=str(spec["dtype"]),
            shape=tuple(
                int(dim) if isinstance(dim, int) else None
                for dim in spec.get("shape", [])
            ),
        )
        for spec in raw_specs
    )


def _close_socket(sock: socket.socket) -> None:
    try:
        sock.close()
    except OSError:
        pass


class _Connection:
    """One thread's socket to the enrichment server.

    Only the owning thread's local storage holds a strong reference, so when
    that thread exits the connection is collected and its socket closed. That
    also ends the server's per-connection thread, which otherwise would live
    on for every short-lived caller thread (e.g. one per transcription).
    """

    __slots__ = ("sock", "_finalizer", "__weakref__")

    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self._finalizer = weakref.finalize(self, _close_socket, sock)

    def close(self) -> None:
        self._finalizer()


class EnrichmentClient:
    """Thread-safe Unix domain socket client for frigate-detector enrichments.

    Each thread keeps its own persistent AF_UNIX socket so concurrent callers
    (realtime processors, reindex, face builder, API responder) do not contend
    on a single connection. A thread's socket is closed when the thread exits.
    """

    def __init__(
        self,
        socket_path: str | None = None,
        *,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT_S,
        timeout: float = DEFAULT_REQUEST_TIMEOUT_S,
        load_timeout: float = DEFAULT_LOAD_TIMEOUT_S,
    ) -> None:
        self.socket_path = socket_path or enrichment_socket_path()
        self.connect_timeout = connect_timeout
        self.timeout = timeout
        self.load_timeout = load_timeout
        self._local = threading.local()
        # Weak, so finished threads' connections can be collected and closed
        self._connections: weakref.WeakSet[_Connection] = weakref.WeakSet()
        self._connections_lock = threading.Lock()

    def _connect(self, wait_timeout: float) -> socket.socket:
        deadline = time.monotonic() + max(0.0, wait_timeout)
        delay = 0.05

        while True:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                sock.settimeout(self.timeout)
                sock.connect(self.socket_path)
            except OSError as err:
                sock.close()
                retryable = (
                    isinstance(
                        err,
                        (
                            FileNotFoundError,
                            ConnectionRefusedError,
                            ConnectionResetError,
                        ),
                    )
                    or err.errno in _RETRYABLE_CONNECT_ERRNOS
                )
                remaining = deadline - time.monotonic()
                if not retryable or remaining <= 0:
                    raise

                time.sleep(min(delay, remaining))
                delay = min(delay * 1.5, 0.5)
                continue

            conn = _Connection(sock)
            with self._connections_lock:
                self._connections.add(conn)

            self._local.conn = conn
            return sock

    def _get_socket(self, wait_timeout: float) -> tuple[socket.socket, bool]:
        conn: _Connection | None = getattr(self._local, "conn", None)
        if conn is not None:
            return conn.sock, True

        return self._connect(wait_timeout), False

    def _close_local(self) -> None:
        conn: _Connection | None = getattr(self._local, "conn", None)
        self._local.conn = None

        if conn is None:
            return

        with self._connections_lock:
            self._connections.discard(conn)

        conn.close()

    def close(self) -> None:
        with self._connections_lock:
            connections = list(self._connections)
            self._connections.clear()

        self._local.conn = None

        for conn in connections:
            conn.close()

    def _rpc(
        self,
        header: dict[str, Any],
        *,
        timeout: float | None = None,
        retry_on_stale: bool = True,
        payloads: list[memoryview] | None = None,
        expect_payload: bool = False,
    ) -> tuple[dict[str, Any], bytearray]:
        effective_timeout = self.timeout if timeout is None else timeout
        sock, reused = self._get_socket(self.connect_timeout)

        try:
            sock.settimeout(effective_timeout)
            _send_frame(sock, header, payloads)
            return _recv_frame(sock, expect_payload=expect_payload)
        except OSError, EOFError:
            self._close_local()
            if not (retry_on_stale and reused):
                raise

        sock = self._connect(self.connect_timeout)
        try:
            sock.settimeout(effective_timeout)
            _send_frame(sock, header, payloads)
            return _recv_frame(sock, expect_payload=expect_payload)
        except OSError, EOFError:
            self._close_local()
            raise

    def ping(self) -> bool:
        self._rpc({"op": "ping"}, retry_on_stale=True)
        return True

    def load_model(self, path: str, device: str, model_type: str) -> LoadedModel:
        header, _ = self._rpc(
            {
                "op": "load_model",
                "path": path,
                "device": device,
                "model_type": model_type,
            },
            timeout=self.load_timeout,
            retry_on_stale=True,
        )
        return LoadedModel(
            model_id=int(header["model_id"]),
            device=str(header["device"]),
            inputs=_parse_tensor_specs(header.get("inputs", [])),
            outputs=_parse_tensor_specs(header.get("outputs", [])),
        )

    def run(self, model_id: int, inputs: dict[str, Any]) -> list[np.ndarray]:
        """Run inference for a loaded model and return outputs in session order."""
        input_specs, views = _encode_inputs(inputs)
        header, payload = self._rpc(
            {
                "op": "run",
                "model_id": model_id,
                "inputs": input_specs,
            },
            payloads=views,
            expect_payload=True,
            retry_on_stale=False,
        )
        return _decode_outputs(header.get("outputs", []), payload)

    def unload_model(self, model_id: int) -> None:
        self._rpc(
            {"op": "unload_model", "model_id": model_id},
            retry_on_stale=False,
        )

    def loaded_devices(self) -> list[dict[str, Any]]:
        header, _ = self._rpc({"op": "loaded_devices"}, retry_on_stale=True)
        models = header.get("models", [])
        return list(models)

    def semantic_load(
        self,
        kind: str,
        model_path: str,
        device: str = "AUTO",
        *,
        tokenizer_path: str | None = None,
        preprocessor_config_path: str | None = None,
    ) -> SemanticModel:
        header, _ = self._rpc(
            {
                "op": "semantic_load",
                "kind": kind,
                "model_path": model_path,
                "device": device or "AUTO",
                "tokenizer_path": tokenizer_path,
                "preprocessor_config_path": preprocessor_config_path,
            },
            timeout=self.load_timeout,
            retry_on_stale=True,
        )
        return SemanticModel(
            model_id=int(header["model_id"]),
            device=str(header["device"]),
        )

    def semantic_embed_text(self, model_id: int, texts: list[str]) -> np.ndarray:
        header, payload = self._rpc(
            {
                "op": "semantic_embed_text",
                "model_id": model_id,
                "texts": texts,
            },
            expect_payload=True,
            retry_on_stale=False,
        )
        return _decode_outputs(header.get("outputs", []), payload)[0]

    def semantic_embed_images(self, model_id: int, images: list[bytes]) -> np.ndarray:
        views = [memoryview(img).cast("B") for img in images]
        header, payload = self._rpc(
            {
                "op": "semantic_embed_images",
                "model_id": model_id,
                "lengths": [len(v) for v in views],
            },
            payloads=views,
            expect_payload=True,
            retry_on_stale=False,
        )
        return _decode_outputs(header.get("outputs", []), payload)[0]

    def face_configure(
        self,
        detector_path: str,
        detector_device: str,
        embedder_path: str,
        embedder_device: str,
        embedder_model_type: str,
        face_dir: str,
        *,
        unknown_score: float = 0.8,
        blur_confidence_filter: bool = True,
    ) -> FaceConfigResult:
        header, _ = self._rpc(
            {
                "op": "face_configure",
                "detector_path": detector_path,
                "detector_device": detector_device or "AUTO",
                "embedder_path": embedder_path,
                "embedder_device": embedder_device or "AUTO",
                "embedder_model_type": embedder_model_type,
                "face_dir": face_dir,
                "unknown_score": float(unknown_score),
                "blur_confidence_filter": bool(blur_confidence_filter),
            },
            timeout=self.load_timeout,
            retry_on_stale=True,
        )
        return FaceConfigResult(
            detector_model_id=int(header["detector_model_id"]),
            detector_device=str(header["detector_device"]),
            embedder_model_id=int(header["embedder_model_id"]),
            embedder_device=str(header["embedder_device"]),
        )

    def face_process_shm(
        self,
        bbox: tuple[int, int, int, int] | list[int],
        width: int,
        height: int,
        *,
        mode: str = "manual",
        detection_threshold: float = 0.7,
        min_area: int = 750,
        shm_name: str | None = None,
        camera: str | None = None,
        frame_time: float | None = None,
        return_crop: bool = False,
        raw_rgb: bytes | bytearray | memoryview | None = None,
        crop_width: int = 0,
        crop_height: int = 0,
    ) -> tuple[dict[str, Any], bytearray]:
        payloads: list[memoryview] | None = None
        raw_rgb_bytes = 0
        if raw_rgb is not None:
            view = memoryview(raw_rgb).cast("B")
            raw_rgb_bytes = len(view)
            payloads = [view]

        header, payload = self._rpc(
            {
                "op": "face_process_shm",
                "shm_name": shm_name,
                "camera": camera,
                "frame_time": frame_time,
                "width": int(width),
                "height": int(height),
                "bbox": [int(v) for v in bbox],
                "mode": mode,
                "detection_threshold": float(detection_threshold),
                "min_area": int(min_area),
                "return_crop": bool(return_crop),
                "raw_rgb_bytes": raw_rgb_bytes,
                "crop_width": int(crop_width),
                "crop_height": int(crop_height),
            },
            payloads=payloads,
            expect_payload=True,
            retry_on_stale=False,
        )
        return header, payload

    def face_recognize(
        self, image_bytes: bytes | bytearray | memoryview, threshold: float = 0.5
    ) -> dict[str, Any]:
        view = memoryview(image_bytes).cast("B")
        header, _ = self._rpc(
            {
                "op": "face_recognize",
                "image_bytes": len(view),
                "threshold": float(threshold),
            },
            payloads=[view],
            retry_on_stale=False,
        )
        return header

    def face_detect_crop(
        self, image_bytes: bytes | bytearray | memoryview, threshold: float = 0.5
    ) -> dict[str, Any]:
        view = memoryview(image_bytes).cast("B")
        header, _ = self._rpc(
            {
                "op": "face_detect_crop",
                "image_bytes": len(view),
                "threshold": float(threshold),
            },
            payloads=[view],
            retry_on_stale=False,
        )
        return header

    def face_reprocess(self, image_path: str, threshold: float = 0.5) -> dict[str, Any]:
        header, _ = self._rpc(
            {
                "op": "face_reprocess",
                "image_path": image_path,
                "threshold": float(threshold),
            },
            retry_on_stale=False,
        )
        return header

    def face_clear_gallery(self) -> None:
        self._rpc({"op": "face_clear_gallery"}, retry_on_stale=True)

    def classify_load(
        self,
        name: str,
        kind: str,
        path: str,
        *,
        backbone_path: str | None = None,
        device: str = "CPU",
    ) -> int:
        """Load a classification model; returns its class count."""
        header, _ = self._rpc(
            {
                "op": "classify_load",
                "name": name,
                "kind": kind,
                "path": path,
                "backbone_path": backbone_path,
                "device": device,
            },
            timeout=self.load_timeout,
            retry_on_stale=True,
        )
        return int(header["classes"])

    def classify_unload(self, name: str) -> None:
        self._rpc({"op": "classify_unload", "name": name}, retry_on_stale=True)

    def classify_predict(
        self,
        name: str,
        *,
        bbox: tuple[int, int, int, int] | list[int] = (0, 0, 0, 0),
        width: int = 0,
        height: int = 0,
        shm_name: str | None = None,
        camera: str | None = None,
        frame_time: float | None = None,
        raw_rgb: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """Class probabilities for a crop of a shared memory frame, or for an
        RGB crop; None when the frame is gone or the crop is empty."""
        header: dict[str, Any] = {"op": "classify_predict", "name": name}
        payloads: list[memoryview] | None = None

        if raw_rgb is not None:
            crop = np.ascontiguousarray(raw_rgb, dtype=np.uint8)
            view = memoryview(crop).cast("B")
            payloads = [view]
            header.update(
                raw_rgb_bytes=len(view),
                crop_width=int(crop.shape[1]),
                crop_height=int(crop.shape[0]),
            )
        else:
            header.update(
                shm_name=shm_name,
                camera=camera,
                frame_time=frame_time,
                width=int(width),
                height=int(height),
                bbox=[int(v) for v in bbox],
            )

        resp, _ = self._rpc(header, payloads=payloads, retry_on_stale=False)

        if resp.get("status") != "ok":
            return None

        return np.asarray(resp["probs"], dtype=np.float64)

    def classify_train(
        self,
        dataset_dir: str,
        model_dir: str,
        backbone_path: str,
        *,
        device: str = "CPU",
        timeout: float = 3600.0,
    ) -> list[str]:
        """Train a custom classification head; returns the class names in
        output order."""
        header, _ = self._rpc(
            {
                "op": "classify_train",
                "dataset_dir": dataset_dir,
                "model_dir": model_dir,
                "backbone_path": backbone_path,
                "device": device,
            },
            timeout=timeout,
            retry_on_stale=True,
        )
        return [str(c) for c in header["classes"]]

    def whisper_transcribe_wav(
        self,
        wav_bytes: bytes | bytearray | memoryview,
        *,
        language: str | None = None,
        device: str = "CPU",
        model_size: str = "small",
        model_dir: str | None = None,
    ) -> WhisperResult:
        view = memoryview(wav_bytes).cast("B")
        header: dict[str, Any] = {
            "op": "whisper_transcribe_wav",
            "device": device,
            "model_size": model_size,
            "wav_bytes": len(view),
        }
        if language is not None:
            header["language"] = language
        if model_dir is not None:
            header["model_dir"] = model_dir

        resp, _ = self._rpc(
            header,
            payloads=[view],
            timeout=self.load_timeout,
            retry_on_stale=True,
        )
        return WhisperResult(
            text=str(resp.get("text") or ""),
            language=str(resp.get("language") or ""),
            device=str(resp.get("device") or ""),
            model_size=str(resp.get("model_size") or model_size),
        )

    def state_current_frame(
        self,
        camera: str,
        draw_options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray | None, float]:
        """Fetch the latest BGR frame (with optional overlays) from frigate-detector."""
        opts = draw_options or {}
        header: dict[str, Any] = {
            "op": "state_current_frame",
            "camera": camera,
            "draw_options": {
                "bounding_boxes": bool(opts.get("bounding_boxes", False)),
                "timestamp": bool(opts.get("timestamp", False)),
                "zones": bool(opts.get("zones", False)),
                "mask": bool(opts.get("mask", False)),
                "motion_boxes": bool(opts.get("motion_boxes", False)),
                "regions": bool(opts.get("regions", False)),
                "paths": bool(opts.get("paths", False)),
            },
        }
        resp, payload = self._rpc(header, timeout=5.0, retry_on_stale=True)
        if not resp.get("found"):
            return None, 0.0
        h = int(resp["height"])
        w = int(resp["width"])
        c = int(resp["channels"])
        ft = float(resp["frame_time"])
        if len(payload) != h * w * c:
            return None, ft
        frame = np.frombuffer(payload, dtype=np.uint8).reshape((h, w, c)).copy()
        return frame, ft

    def state_current_frame_time(self, camera: str) -> float:
        """Fetch the latest tracked frame timestamp for a camera."""
        resp, _ = self._rpc(
            {"op": "state_current_frame_time", "camera": camera},
            timeout=2.0,
            retry_on_stale=True,
        )
        return float(resp.get("frame_time", 0.0))

    def state_event_snapshot(
        self,
        event_id: str,
        ext: str = "jpg",
        *,
        timestamp: bool | None = None,
        bounding_box: bool | None = None,
        crop: bool | None = None,
        height: int | None = None,
        quality: int | None = None,
    ) -> tuple[str | None, bytes | None, float]:
        """Fetch an encoded snapshot for an ongoing tracked object."""
        header: dict[str, Any] = {
            "op": "state_event_snapshot",
            "event_id": event_id,
            "ext": ext,
        }
        if timestamp is not None:
            header["timestamp"] = timestamp
        if bounding_box is not None:
            header["bounding_box"] = bounding_box
        if crop is not None:
            header["crop"] = crop
        if height is not None:
            header["height"] = height
        if quality is not None:
            header["quality"] = quality
        resp, payload = self._rpc(header, timeout=5.0, retry_on_stale=True)
        if not resp.get("found"):
            return None, None, 0.0
        return resp.get("camera"), bytes(payload), float(resp.get("frame_time", 0.0))

    def state_event_thumbnail(
        self, event_id: str, ext: str = "webp"
    ) -> tuple[str | None, bytes | None]:
        """Fetch an encoded thumbnail for an ongoing tracked object."""
        resp, payload = self._rpc(
            {"op": "state_event_thumbnail", "event_id": event_id, "ext": ext},
            timeout=5.0,
            retry_on_stale=True,
        )
        if not resp.get("found"):
            return None, None
        return resp.get("camera"), bytes(payload)

    def state_event_clean_webp(self, event_id: str) -> tuple[str | None, bytes | None]:
        """Fetch a clean WebP snapshot for an ongoing tracked object."""
        resp, payload = self._rpc(
            {"op": "state_event_clean_webp", "event_id": event_id},
            timeout=5.0,
            retry_on_stale=True,
        )
        if not resp.get("found"):
            return None, None
        return resp.get("camera"), bytes(payload)

    def state_has_tracked_object(self, event_id: str) -> str | None:
        """Return the camera name if event_id is an active tracked object, else None."""
        resp, _ = self._rpc(
            {"op": "state_has_tracked_object", "event_id": event_id},
            timeout=2.0,
            retry_on_stale=True,
        )
        cam = resp.get("camera")
        return str(cam) if cam is not None else None

    def state_live_objects(
        self, camera: str
    ) -> tuple[float, list[dict[str, Any]]] | None:
        """Fetch the current frame time and active tracked object dicts for a camera."""
        resp, _ = self._rpc(
            {"op": "state_live_objects", "camera": camera},
            timeout=2.0,
            retry_on_stale=True,
        )
        if not resp.get("found"):
            return None
        return float(resp.get("frame_time", 0.0)), list(resp.get("objects") or [])


_default_client: EnrichmentClient | None = None
_default_client_lock = threading.Lock()


def get_enrichment_client(socket_path: str | None = None) -> EnrichmentClient:
    global _default_client
    path = socket_path or enrichment_socket_path()

    with _default_client_lock:
        if _default_client is None or _default_client.socket_path != path:
            _default_client = EnrichmentClient(path)
        return _default_client
