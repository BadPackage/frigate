"""Face recognition against the faces in the face library.

Production inference, alignment, quality filtering, gallery building, and
zero-copy `/dev/shm` cropping run natively in `frigate-detector` over the
enrichment Unix socket RPC.
"""

import logging
import os
import threading
from collections.abc import Callable
from typing import Any, TypeVar

import cv2
import numpy as np

from frigate.config import FrigateConfig
from frigate.const import FACE_DIR
from frigate.data_processing.common.face.detector import (
    FACE_TEMPLATE,
    FACE_TEMPLATE_SIZE,
    FaceDetector,
)
from frigate.detectors.detection_runners import record_loaded_device
from frigate.detectors.enrichment_client import (
    EnrichmentClient,
    EnrichmentError,
    get_enrichment_client,
    is_face_unconfigured_error,
)
from frigate.embeddings.onnx.face_embedding import (
    ARCFACE_INPUT_SIZE,
    ArcfaceEmbedding,
)
from frigate.embeddings.types import EnrichmentModelTypeEnum

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

# Motion blur smears a face along one direction while the others keep their
# detail. Below this ratio of the weakest to the strongest edge direction a
# face is too smeared to recognize: on LFW faces shrunk to camera size, sharp,
# small, night, and soft faces stayed above 0.53 at the 5th percentile, while
# faces smeared over 15px fell to a median of 0.39 and matched the wrong
# people. Plain sharpness measures fail here, as they rate soft but readable
# faces below smeared ones.
MIN_EDGE_BALANCE = 0.45

# How far the nose sits from the middle of the eyes, along the eye line and in
# eye distances. Frontal faces sit near 0 and 0.5 puts the nose in line with
# an eye, where one side of the face is hidden.
MAX_YAW = 0.45

# A match whose similarity is within this of the next person's is a guess
# between the two, so it is reported as unknown. On blurry LFW faces it cut
# wrong matches from 93 to 14 while clear faces lost no matches.
MIN_MARGIN = 0.08

# the inner face, where the eyes, nose, and mouth are, on the 112px template
INNER_FACE = (slice(36, 100), slice(24, 88))
EDGE_DIRECTIONS = np.deg2rad(np.arange(0, 180, 22.5))


def yaw(landmarks: tuple[tuple[float, float], ...]) -> float:
    """Signed offset of the nose from the middle of the eyes, in eye distances."""
    left_eye, right_eye, nose = (np.array(p, np.float32) for p in landmarks[:3])
    eye_line = right_eye - left_eye
    eye_distance = float(np.linalg.norm(eye_line))

    if eye_distance == 0:
        return float("inf")

    offset = nose - (left_eye + right_eye) / 2
    return float(np.dot(offset, eye_line)) / eye_distance**2


def edge_balance(aligned: np.ndarray) -> float:
    """Edge strength along the weakest direction over the strongest one.

    Measured over the inner part of an aligned face, so it is 1 for detail
    that runs every way and falls toward 0 as motion blur smears it.
    """
    scale = aligned.shape[0] / FACE_TEMPLATE_SIZE
    rows, cols = INNER_FACE
    inner = aligned[
        int(rows.start * scale) : int(rows.stop * scale),
        int(cols.start * scale) : int(cols.stop * scale),
    ]
    gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY) if inner.ndim == 3 else inner
    gray = gray.astype(np.float32)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    strengths = [
        float(np.abs(np.cos(angle) * dx + np.sin(angle) * dy).mean())
        for angle in EDGE_DIRECTIONS
    ]

    # a face without any detail has no direction it is sharp in
    if max(strengths) == 0:
        return 0.0

    return min(strengths) / max(strengths)


def _trim_mean(arr: np.ndarray, proportiontocut: float) -> np.ndarray:
    """Per-column trimmed mean matching scipy.stats.trim_mean(..., axis=0)."""
    n = arr.shape[0]
    lowercut = int(proportiontocut * n)
    uppercut = n - lowercut
    if lowercut == 0 or lowercut >= uppercut:
        return np.asarray(np.mean(arr, axis=0))
    sorted_arr = np.sort(arr, axis=0)
    return np.asarray(np.mean(sorted_arr[lowercut:uppercut], axis=0))


def build_class_mean(
    embs: list[np.ndarray],
    trim: float = 0.15,
    outlier_threshold: float = 0.30,
    min_keep_frac: float = 0.7,
    max_iters: int = 3,
) -> np.ndarray:
    """Build a class-mean embedding with two-layer outlier protection.

    Layer 1 (iterative, vector-wise): drop whole embeddings whose cosine
    similarity to the current class mean is below ``outlier_threshold``.
    Catches mislabeled or corrupted training samples (wrong face in the
    folder, full-frame screenshots, extreme crops) that per-dimension
    trimming cannot detect.

    Layer 2 (per-dimension): trimmed mean on the retained set to smooth
    per-component noise (lighting, expression, alignment jitter).

    Collections with fewer than 5 images bypass outlier rejection because too
    few samples exist to establish a reliable class center.
    """
    arr = np.stack(embs, axis=0)

    if len(arr) < 5:
        return _trim_mean(arr, trim)

    keep = np.ones(len(arr), dtype=bool)
    floor = max(5, int(np.ceil(min_keep_frac * len(arr))))

    for _ in range(max_iters):
        mean = _trim_mean(arr[keep], trim)
        m_norm = mean / (np.linalg.norm(mean) + 1e-9)
        e_norms = arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-9)
        cos = e_norms @ m_norm
        new_keep = cos >= outlier_threshold

        if new_keep.sum() < floor:
            top = np.argsort(-cos)[:floor]
            new_keep = np.zeros(len(arr), dtype=bool)
            new_keep[top] = True

        if np.array_equal(new_keep, keep):
            break
        keep = new_keep

    dropped = int((~keep).sum())

    if dropped:
        logger.debug(
            "Vector-wise outlier filter dropped %d/%d embeddings", dropped, len(arr)
        )

    return _trim_mean(arr[keep], trim)


def similarity_to_confidence(
    cosine_similarity: float,
    median: float = 0.3,
    range_width: float = 0.6,
    slope_factor: float = 12,
) -> float:
    """Default sigmoid function to map cosine similarity to confidence.

    Args:
        cosine_similarity: The input cosine similarity.
        median: Assumed median of cosine similarity distribution.
        range_width: Assumed range of cosine similarity distribution.
        slope_factor: Adjusts the steepness of the curve.

    Returns:
        The confidence score.
    """
    slope = slope_factor / range_width
    bias = median
    confidence: float = 1 / (1 + np.exp(-slope * (cosine_similarity - bias)))
    return confidence


class FaceRecognizer:
    """Matches faces against the library using native Rust enrichment RPCs."""

    def __init__(
        self,
        config: FrigateConfig,
        detector: FaceDetector,
        client: EnrichmentClient | None = None,
    ) -> None:
        self.config = config
        self.detector = detector
        self.mean_embs: dict[str, np.ndarray] = {}
        self._client = client
        self._config_lock = threading.Lock()
        self._configured = False
        self._config_generation = 0
        self.face_embedder: ArcfaceEmbedding | None = None
        self.face_embedder = ArcfaceEmbedding(
            config.face_recognition, on_ready=self.build
        )

    def _enrichment_client(self) -> EnrichmentClient:
        if self._client is None:
            self._client = get_enrichment_client()
        return self._client

    def ensure_configured(self, *, force: bool = False) -> bool:
        """Configure SCRFD, ArcFace/MobileFaceNet, and gallery settings in Rust."""
        if (
            not self.detector.is_ready
            or self.face_embedder is None
            or not self.face_embedder.is_ready
        ):
            return False

        with self._config_lock:
            if self._configured and not force:
                return True

            if not (
                os.path.exists(self.detector.model_path)
                and os.path.exists(self.face_embedder.model_path)
            ):
                return False

            result = self._enrichment_client().face_configure(
                detector_path=self.detector.model_path,
                detector_device=self.detector.device or "AUTO",
                embedder_path=self.face_embedder.model_path,
                embedder_device=self.face_embedder.device or "AUTO",
                embedder_model_type=self.face_embedder.model_type.value,
                face_dir=FACE_DIR,
                unknown_score=self.config.face_recognition.unknown_score,
                blur_confidence_filter=self.config.face_recognition.blur_confidence_filter,
            )
            record_loaded_device(
                self.detector.model_path,
                EnrichmentModelTypeEnum.scrfd.value,
                result.detector_device,
            )
            record_loaded_device(
                self.face_embedder.model_path,
                self.face_embedder.model_type.value,
                result.embedder_device,
            )
            self._configured = True
            self._config_generation += 1
            return True

    def _reconfigure_if_stale(self, failed_generation: int) -> bool:
        with self._config_lock:
            if self._configured and self._config_generation != failed_generation:
                return True
        return self.ensure_configured(force=True)

    def _call_rpc(self, fn: Callable[[EnrichmentClient], _T]) -> _T | None:
        if not self.ensure_configured():
            return None

        with self._config_lock:
            generation = self._config_generation

        client = self._enrichment_client()
        try:
            return fn(client)
        except (OSError, EOFError) as err:
            logger.warning(
                "Enrichment connection lost during face RPC (%s), reconfiguring", err
            )
            if not self._reconfigure_if_stale(generation):
                return None
            return fn(client)
        except EnrichmentError as err:
            if not is_face_unconfigured_error(err):
                raise
            logger.warning(
                "Face engine unconfigured on server (%s), reconfiguring", err
            )
            if not self._reconfigure_if_stale(generation):
                return None
            return fn(client)

    def build(self) -> None:
        """Configure the native face engine and kick off background gallery build."""
        try:
            self.ensure_configured()
        except (OSError, EOFError, EnrichmentError) as err:
            logger.debug("Deferring face engine configuration: %s", err)

    def reconfigure(self) -> None:
        """Push updated face recognition runtime config to frigate-detector."""
        try:
            self.ensure_configured(force=True)
        except (OSError, EOFError, EnrichmentError) as err:
            logger.warning("Failed to reconfigure native face engine: %s", err)

    def clear(self) -> None:
        """Drop the cached face gallery so it is rebuilt from the library."""
        self.mean_embs = {}
        with self._config_lock:
            configured = self._configured
        if not configured:
            return
        try:
            self._enrichment_client().face_clear_gallery()
        except (OSError, EOFError, EnrichmentError) as err:
            logger.warning("Failed to clear native face gallery: %s", err)

    def process_shm(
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
    ) -> tuple[dict[str, Any], bytearray] | None:
        """Run end-to-end SCRFD + alignment + quality + ArcFace + classify in Rust."""
        return self._call_rpc(
            lambda client: client.face_process_shm(
                bbox=bbox,
                width=width,
                height=height,
                mode=mode,
                detection_threshold=detection_threshold,
                min_area=min_area,
                shm_name=shm_name,
                camera=camera,
                frame_time=frame_time,
                return_crop=return_crop,
                raw_rgb=raw_rgb,
                crop_width=crop_width,
                crop_height=crop_height,
            )
        )

    def recognize_image(
        self, image_bytes: bytes, threshold: float = 0.5
    ) -> dict[str, Any] | None:
        """Detect the largest face in encoded image bytes and classify it in Rust."""
        return self._call_rpc(
            lambda client: client.face_recognize(image_bytes, threshold=threshold)
        )

    def detect_crop(
        self, image_bytes: bytes, threshold: float = 0.5
    ) -> dict[str, Any] | None:
        """Detect the largest face bounding box in encoded image bytes in Rust."""
        return self._call_rpc(
            lambda client: client.face_detect_crop(image_bytes, threshold=threshold)
        )

    def reprocess_image(
        self, image_path: str, threshold: float = 0.5
    ) -> dict[str, Any] | None:
        """Reprocess a tight face crop image file on disk in Rust."""
        return self._call_rpc(
            lambda client: client.face_reprocess(image_path, threshold=threshold)
        )

    @staticmethod
    def align_face(
        image: np.ndarray,
        landmarks: tuple[tuple[float, float], ...],
        output_size: int = ARCFACE_INPUT_SIZE,
    ) -> np.ndarray | None:
        """Warp a face onto the template the embedding model was trained on.

        Args:
            image: An image containing the face
            landmarks: The face's 5 landmarks in image coordinates
            output_size: Width and height of the model input

        Returns:
            The aligned face, or None if it could not be aligned
        """
        matrix, _ = cv2.estimateAffinePartial2D(
            np.array(landmarks, dtype=np.float32),
            FACE_TEMPLATE * (output_size / FACE_TEMPLATE_SIZE),
            method=cv2.LMEDS,
        )

        if matrix is None:
            return None  # type: ignore[unreachable]

        return cv2.warpAffine(
            image, matrix, (output_size, output_size), flags=cv2.INTER_CUBIC
        )

    def _landmarks(
        self,
        image: np.ndarray,
        landmarks: tuple[tuple[float, float], ...] | None,
    ) -> tuple[tuple[float, float], ...] | None:
        """The given landmarks, or those of the face the image was cropped to."""
        if landmarks is not None:
            return landmarks

        detection = self.detector.detect_in_crop(image)
        return None if detection is None else detection.landmarks

    def quality_issue(
        self,
        image: np.ndarray,
        landmarks: tuple[tuple[float, float], ...],
    ) -> str | None:
        """Why a face is too poor to recognize, or None if it is usable."""
        turned = abs(yaw(landmarks))

        if turned > MAX_YAW:
            return f"turned away (yaw {turned:.2f})"

        if not self.config.face_recognition.blur_confidence_filter:
            return None

        aligned = self.align_face(image, landmarks)

        if aligned is None:
            return "could not be aligned"

        balance = edge_balance(aligned)

        if balance < MIN_EDGE_BALANCE:
            return f"too blurry (edge balance {balance:.2f})"

        return None

    def embed(
        self,
        image: np.ndarray,
        landmarks: tuple[tuple[float, float], ...] | None = None,
    ) -> np.ndarray | None:
        """Embedding of a face, normalized to unit length (local helper path)."""
        landmarks = self._landmarks(image, landmarks)

        if landmarks is None:
            return None

        aligned = self.align_face(image, landmarks)

        if aligned is None or self.face_embedder is None:
            return None

        embedding = np.asarray(self.face_embedder([aligned])[0]).squeeze()  # type: ignore[arg-type]
        return np.asarray(embedding / (np.linalg.norm(embedding) + 1e-9))

    def classify(
        self,
        image: np.ndarray,
        landmarks: tuple[tuple[float, float], ...] | None = None,
    ) -> tuple[str, float] | None:
        """Find the library person a face belongs to (local helper path)."""
        if not self.detector.is_ready:
            return None

        if not self.mean_embs:
            return None

        embedding = self.embed(image, landmarks)

        if embedding is None:
            return None

        similarities = sorted(
            (
                (float(np.dot(embedding, mean)), name)
                for name, mean in self.mean_embs.items()
            ),
            reverse=True,
        )
        best, label = similarities[0]
        score = similarity_to_confidence(best)

        if len(similarities) > 1 and best - similarities[1][0] < MIN_MARGIN:
            logger.debug(
                "Face is %.2f from %s and %.2f from %s, too close to tell apart",
                best,
                label,
                similarities[1][0],
                similarities[1][1],
            )
            score = min(score, self.config.face_recognition.unknown_score)

        return label, round(score, 2)
