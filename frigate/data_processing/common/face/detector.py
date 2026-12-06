"""Face detection with SCRFD."""

import logging
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from frigate.const import MODEL_CACHE_DIR
from frigate.detectors.detection_runners import BaseModelRunner, get_optimized_runner
from frigate.embeddings.types import EnrichmentModelTypeEnum
from frigate.util.image import area

logger = logging.getLogger(__name__)

FACE_DET_DIR = os.path.join(MODEL_CACHE_DIR, "facedet")

# SCRFD from the InsightFace model packs the embedding models come from: the
# 500M detector of buffalo_s for the small model size and the 10G detector of
# buffalo_l for the large one. Both return the 5 alignment landmarks.
SCRFD_MODELS = {
    "small": (
        "scrfd_500m.onnx",
        "immich-app/buffalo_s/resolve/0ff1751885575e62e084dff70549ce24a11fa5dc/detection/model.onnx",
    ),
    "large": (
        "scrfd_10g.onnx",
        "immich-app/buffalo_l/resolve/d09715916a0778919a770c343533641e250b8699/detection/model.onnx",
    ),
}

# replaced by SCRFD, removed from the model cache so they don't take up space
LEGACY_FILES = ("facedet.onnx", "landmarkdet.yaml", "facenet.tflite")

# fixed so the session can be captured as a CUDA graph
SCRFD_INPUT_SIZE = 640
SCRFD_STRIDES = (8, 16, 32)
SCRFD_ANCHORS_PER_POINT = 2
NMS_THRESHOLD = 0.4

# A face crop that is already tight around the face fills the whole detector
# input, larger than any face SCRFD was trained on, so it is padded with this
# share of its size on every side before detection.
CROP_PADDING = 0.5

# 5 point template the arcface models are trained on, defined against a 112x112
# crop and scaled to whatever size the embedding model takes
FACE_TEMPLATE_SIZE = 112
FACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


@dataclass
class DetectionResult:
    """A face detected by the face detector."""

    # (x1, y1, x2, y2)
    face: tuple[int, int, int, int]

    # eyes, nose tip, and mouth corners as (x, y) pairs, in the order of the
    # arcface template. kept as floats for sub pixel alignment accuracy
    landmarks: tuple[tuple[float, float], ...]

    score: float


def _anchor_centers(stride: int) -> np.ndarray:
    """Centers of the anchors of one stride, in input pixels."""
    size = SCRFD_INPUT_SIZE // stride
    ys, xs = np.mgrid[:size, :size]
    centers = np.stack([xs, ys], axis=-1).reshape(-1, 2).astype(np.float32) * stride
    return np.repeat(centers, SCRFD_ANCHORS_PER_POINT, axis=0)


ANCHOR_CENTERS = {stride: _anchor_centers(stride) for stride in SCRFD_STRIDES}


def nms(boxes: np.ndarray, scores: np.ndarray, threshold: float) -> list[int]:
    """Indices of the boxes kept by non maximum suppression, best first."""
    order = scores.argsort()[::-1]
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep: list[int] = []

    while order.size:
        best = int(order[0])
        keep.append(best)
        rest = order[1:]
        x1 = np.maximum(boxes[best, 0], boxes[rest, 0])
        y1 = np.maximum(boxes[best, 1], boxes[rest, 1])
        x2 = np.minimum(boxes[best, 2], boxes[rest, 2])
        y2 = np.minimum(boxes[best, 3], boxes[rest, 3])
        overlap = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
        iou = overlap / (areas[best] + areas[rest] - overlap)
        order = rest[iou <= threshold]

    return keep


def decode(
    outputs: list[np.ndarray], threshold: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Turn the SCRFD outputs into boxes, scores, and landmarks.

    The model returns scores for every stride first, then box distances, then
    landmark offsets, all in units of their stride.
    """
    boxes, scores, landmarks = [], [], []
    count = len(SCRFD_STRIDES)

    for i, stride in enumerate(SCRFD_STRIDES):
        stride_scores = outputs[i].reshape(-1)
        keep = stride_scores >= threshold

        if not keep.any():
            continue

        centers = ANCHOR_CENTERS[stride][keep]
        distances = outputs[i + count].reshape(-1, 4)[keep] * stride
        offsets = outputs[i + 2 * count].reshape(-1, 10)[keep] * stride

        boxes.append(
            np.concatenate([centers - distances[:, :2], centers + distances[:, 2:]], 1)
        )
        scores.append(stride_scores[keep])
        landmarks.append(offsets.reshape(-1, 5, 2) + centers[:, None, :])

    if not boxes:
        return np.empty((0, 4)), np.empty(0), np.empty((0, 5, 2))

    return np.concatenate(boxes), np.concatenate(scores), np.concatenate(landmarks)


class FaceDetector:
    """Face detection runner."""

    def __init__(
        self,
        model_size: str = "large",
        device: str | None = None,
        on_ready: Callable[[], None] | None = None,
    ) -> None:
        self.runner: BaseModelRunner | None = None
        self.on_ready = on_ready
        self.device = device if model_size == "large" else "CPU"
        self.model_file, model_url = SCRFD_MODELS[model_size]
        self.model_path = os.path.join(FACE_DET_DIR, self.model_file)

        # the session is shared by the processing thread and API requests
        self.lock = threading.Lock()

        self.__remove_legacy_files()

        if not os.path.exists(self.model_path):
            # conditionally import ModelDownloader
            from frigate.util.downloader import ModelDownloader

            hf_endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
            self.model_url = f"{hf_endpoint}/{model_url}"
            self.downloader = ModelDownloader(
                model_name="facedet",
                download_path=FACE_DET_DIR,
                file_names=[self.model_file],
                download_func=self.__download_model,
                complete_func=self.__load_model,
            )
            self.downloader.ensure_model_files()
        else:
            self.__load_model()

    @staticmethod
    def __remove_legacy_files() -> None:
        for name in LEGACY_FILES:
            path = os.path.join(FACE_DET_DIR, name)

            try:
                os.remove(path)
            except FileNotFoundError:
                continue
            except OSError as e:
                logger.debug("Could not remove the unused face model %s: %s", path, e)
            else:
                logger.debug("Removed the unused face model %s", path)

    def __download_model(self, path: str) -> None:
        # conditionally import ModelDownloader
        from frigate.util.downloader import ModelDownloader

        ModelDownloader.download_from_url(self.model_url, path)

    def __load_model(self) -> None:
        self.runner = get_optimized_runner(
            self.model_path,
            self.device,
            EnrichmentModelTypeEnum.scrfd.value,
        )
        self.input_name = self.runner.get_input_names()[0]

        if self.on_ready is not None:
            self.on_ready()

    @property
    def is_ready(self) -> bool:
        """Whether the detection model is loaded."""
        return self.runner is not None

    def detect_all(self, input: np.ndarray, threshold: float) -> list[DetectionResult]:
        """Detect every face in a BGR image, best scoring first.

        Args:
            input: The image to run detection on
            threshold: Minimum detection confidence to accept a face

        Returns:
            The detected faces in image coordinates
        """
        if self.runner is None:
            return []

        height, width = input.shape[:2]
        scale = SCRFD_INPUT_SIZE / max(height, width)
        resized = cv2.resize(
            input,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
        )

        # letterboxed into the top left corner, so only the scale has to be
        # undone afterwards
        canvas = np.zeros((SCRFD_INPUT_SIZE, SCRFD_INPUT_SIZE, 3), np.float32)
        canvas[: resized.shape[0], : resized.shape[1]] = resized[:, :, ::-1]
        tensor = ((canvas - 127.5) / 128.0).transpose(2, 0, 1)[None]

        with self.lock:
            outputs = self.runner.run({self.input_name: np.ascontiguousarray(tensor)})

        if outputs is None:
            return []

        boxes, scores, landmarks = decode(outputs, threshold)
        faces: list[DetectionResult] = []

        for i in nms(boxes, scores, NMS_THRESHOLD):
            x1, y1, x2, y2 = boxes[i] / scale
            faces.append(
                DetectionResult(
                    face=(
                        max(int(x1), 0),
                        max(int(y1), 0),
                        min(int(x2), width),
                        min(int(y2), height),
                    ),
                    # left unclamped for a more accurate alignment fit
                    landmarks=tuple(
                        (float(x), float(y)) for x, y in landmarks[i] / scale
                    ),
                    score=float(scores[i]),
                )
            )

        return faces

    def detect(self, input: np.ndarray, threshold: float) -> DetectionResult | None:
        """Detect the largest face in a BGR image.

        Args:
            input: The image to run detection on
            threshold: Minimum detection confidence to accept a face

        Returns:
            The largest detected face with its landmarks, or None
        """
        faces = self.detect_all(input, threshold)

        if not faces:
            return None

        return max(faces, key=lambda face: area(face.face))

    def detect_in_crop(
        self, input: np.ndarray, threshold: float = 0.5
    ) -> DetectionResult | None:
        """Detect the face in an image that is already a crop around it.

        Args:
            input: The face crop
            threshold: Minimum detection confidence to accept a face

        Returns:
            The face in crop coordinates, or None
        """
        height, width = input.shape[:2]
        pad_x = int(width * CROP_PADDING)
        pad_y = int(height * CROP_PADDING)
        padded = cv2.copyMakeBorder(
            input, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=(0, 0, 0)
        )
        detection = self.detect(padded, threshold)

        if detection is None:
            return None

        x1, y1, x2, y2 = detection.face
        return DetectionResult(
            face=(
                max(x1 - pad_x, 0),
                max(y1 - pad_y, 0),
                min(x2 - pad_x, width),
                min(y2 - pad_y, height),
            ),
            landmarks=tuple((x - pad_x, y - pad_y) for x, y in detection.landmarks),
            score=detection.score,
        )
