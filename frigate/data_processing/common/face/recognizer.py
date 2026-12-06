"""Face recognition against the faces in the face library."""

import logging
import os
import queue
import threading

import cv2
import numpy as np
from scipy import stats

from frigate.config import FrigateConfig
from frigate.const import FACE_DIR
from frigate.data_processing.common.face.detector import (
    FACE_TEMPLATE,
    FACE_TEMPLATE_SIZE,
    FaceDetector,
)
from frigate.embeddings.onnx.face_embedding import (
    ARCFACE_INPUT_SIZE,
    ArcfaceEmbedding,
)

logger = logging.getLogger(__name__)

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

    Layer 2 (per-dimension): ``scipy.stats.trim_mean`` on the retained set
    to smooth per-component noise (lighting, expression, alignment jitter).

    Collections with fewer than 5 images bypass outlier rejection — too few
    samples to establish a reliable class center.
    """
    arr = np.stack(embs, axis=0)

    if len(arr) < 5:
        return np.asarray(stats.trim_mean(arr, trim, axis=0))

    keep = np.ones(len(arr), dtype=bool)
    floor = max(5, int(np.ceil(min_keep_frac * len(arr))))

    for _ in range(max_iters):
        mean = stats.trim_mean(arr[keep], trim, axis=0)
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
            f"Vector-wise outlier filter dropped {dropped}/{len(arr)} embeddings"
        )

    return np.asarray(stats.trim_mean(arr[keep], trim, axis=0))


def similarity_to_confidence(
    cosine_similarity: float,
    median: float = 0.3,
    range_width: float = 0.6,
    slope_factor: float = 12,
) -> float:
    """
    Default sigmoid function to map cosine similarity to confidence.

    Args:
        cosine_similarity (float): The input cosine similarity.
        median (float): Assumed median of cosine similarity distribution.
        range_width (float): Assumed range of cosine similarity distribution (90th percentile - 10th percentile).
        slope_factor (float): Adjusts the steepness of the curve.

    Returns:
        float: The confidence score.
    """

    # Calculate slope and bias
    slope = slope_factor / range_width
    bias = median

    # Calculate confidence
    confidence: float = 1 / (1 + np.exp(-slope * (cosine_similarity - bias)))
    return confidence


class FaceRecognizer:
    """Matches faces against the mean embedding of every person in the library."""

    def __init__(self, config: FrigateConfig, detector: FaceDetector) -> None:
        self.config = config
        self.detector = detector
        self.mean_embs: dict[str, np.ndarray] = {}
        self.face_embedder = ArcfaceEmbedding(config.face_recognition)
        self.model_builder_queue: queue.Queue | None = None

    def clear(self) -> None:
        """Drop the built model so it is rebuilt from the library."""
        self.mean_embs = {}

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
        # fitting all 5 points constrains rotation, scale, and position, an eye
        # line alone leaves them free to slip on the small faces from a camera
        matrix, _ = cv2.estimateAffinePartial2D(
            np.array(landmarks, dtype=np.float32),
            FACE_TEMPLATE * (output_size / FACE_TEMPLATE_SIZE),
            method=cv2.LMEDS,
        )

        # the fit fails on degenerate landmarks even though the stub says
        # otherwise, for example when every point collapses onto one pixel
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
        """Why a face is too poor to recognize, or None if it is usable.

        Args:
            image: An image containing the face
            landmarks: The face's 5 landmarks in image coordinates
        """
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
        """Embedding of a face, normalized to unit length.

        Args:
            image: An image containing the face
            landmarks: The face's 5 landmarks in image coordinates, found by
                detecting the face in the image when not given

        Returns:
            The embedding, or None if no face could be aligned
        """
        landmarks = self._landmarks(image, landmarks)

        if landmarks is None:
            return None

        aligned = self.align_face(image, landmarks)

        if aligned is None:
            return None

        embedding = np.asarray(self.face_embedder([aligned])[0]).squeeze()  # type: ignore[arg-type]
        return np.asarray(embedding / (np.linalg.norm(embedding) + 1e-9))

    def run_build_task(self) -> None:
        self.model_builder_queue = queue.Queue()

        def build_model() -> None:
            face_embeddings_map: dict[str, list[np.ndarray]] = {}

            for name in os.listdir(FACE_DIR):
                if name == "train":
                    continue

                face_folder = os.path.join(FACE_DIR, name)

                if not os.path.isdir(face_folder):
                    continue

                usable: list[np.ndarray] = []
                poor: list[np.ndarray] = []

                for image in os.listdir(face_folder):
                    img = cv2.imread(os.path.join(face_folder, image))

                    if img is None:
                        continue

                    detection = self.detector.detect_in_crop(img)

                    if detection is None:
                        continue

                    emb = self.embed(img, detection.landmarks)

                    if emb is None:
                        continue

                    if self.quality_issue(img, detection.landmarks) is None:
                        usable.append(emb)
                    else:
                        poor.append(emb)

                # blurry faces look alike to the model, so a person built from
                # them attracts everyone else's blurry faces. They only count
                # when the person has nothing better.
                if usable and poor:
                    logger.debug(
                        "Leaving %d poor quality faces of %s out of the model",
                        len(poor),
                        name,
                    )

                face_embeddings_map[name] = usable or poor

            assert self.model_builder_queue is not None
            self.model_builder_queue.put(face_embeddings_map)

        thread = threading.Thread(target=build_model, daemon=True)
        thread.start()

    def build(self) -> None:
        """Build the per person mean embeddings from the face library."""
        if not self.detector.is_ready:
            return None

        if self.model_builder_queue is not None:
            try:
                face_embeddings_map: dict[str, list[np.ndarray]] = (
                    self.model_builder_queue.get(timeout=0.1)
                )
                self.model_builder_queue = None
            except queue.Empty:
                return
        else:
            self.run_build_task()
            return

        if not face_embeddings_map:
            return

        for name, embs in face_embeddings_map.items():
            if embs:
                mean = build_class_mean(embs)
                self.mean_embs[name] = mean / (np.linalg.norm(mean) + 1e-9)

        logger.debug("Finished building the face recognition model")

    def classify(
        self,
        image: np.ndarray,
        landmarks: tuple[tuple[float, float], ...] | None = None,
    ) -> tuple[str, float] | None:
        """Find the library person a face belongs to.

        Args:
            image: An image containing the face
            landmarks: The face's 5 landmarks in image coordinates, found by
                detecting the face in the image when not given

        Returns:
            The closest person and the confidence of the match, which falls
            to the unknown range when the match is a guess between two
            people, or None if the model is not ready or no face was found
        """
        if not self.detector.is_ready:
            return None

        if not self.mean_embs:
            self.build()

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
