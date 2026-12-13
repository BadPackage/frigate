"""Image classification models run by frigate-detector."""

import logging
import mmap
import threading
from typing import Any

import numpy as np

from frigate.const import CLASSIFICATION_BACKBONE_PATH
from frigate.detectors.enrichment_client import (
    EnrichmentClient,
    EnrichmentError,
    get_enrichment_client,
)
from frigate.util.image import yuv_crop_to_rgb

logger = logging.getLogger(__name__)


class RemoteClassifier:
    """One classification model loaded in frigate-detector.

    `kind` is `model` for a whole ONNX model at `path`, or `custom` for a
    custom model directory, whose head runs on the shared backbone. The model
    is loaded again when frigate-detector restarted and no longer knows it.
    """

    def __init__(self, name: str, kind: str, path: str) -> None:
        self.name = name
        self.kind = kind
        self.path = path
        self.classes = 0
        self._loaded = False
        self._lock = threading.Lock()
        self._client: EnrichmentClient | None = None

    def _enrichment_client(self) -> EnrichmentClient:
        if self._client is None:
            self._client = get_enrichment_client()
        return self._client

    def load(self) -> bool:
        """Load or reload the model; False when it could not be loaded."""
        with self._lock:
            try:
                self.classes = self._enrichment_client().classify_load(
                    self.name,
                    self.kind,
                    self.path,
                    backbone_path=CLASSIFICATION_BACKBONE_PATH
                    if self.kind == "custom"
                    else None,
                )
            except (OSError, EOFError, EnrichmentError) as err:
                logger.warning(
                    "Failed to load classification model %s: %s", self.name, err
                )
                self._loaded = False
                return False

            self._loaded = True
            return True

    def unload(self) -> None:
        with self._lock:
            if not self._loaded:
                return

            self._loaded = False

            try:
                self._enrichment_client().classify_unload(self.name)
            except (OSError, EOFError, EnrichmentError) as err:
                logger.debug(
                    "Failed to unload classification model %s: %s", self.name, err
                )

    @property
    def loaded(self) -> bool:
        return self._loaded

    def _predict(self, **kwargs: Any) -> np.ndarray | None:
        if not self._loaded and not self.load():
            return None

        client = self._enrichment_client()

        try:
            return client.classify_predict(self.name, **kwargs)
        except (OSError, EOFError) as err:
            logger.debug("Classification connection lost (%s), reloading", err)
        except EnrichmentError as err:
            if "not loaded" not in str(err):
                logger.warning("Classification with %s failed: %s", self.name, err)
                return None

            logger.debug("%s is not loaded in frigate-detector, reloading", self.name)

        if not self.load():
            return None

        try:
            return client.classify_predict(self.name, **kwargs)
        except (OSError, EOFError, EnrichmentError) as err:
            logger.warning("Classification with %s failed: %s", self.name, err)
            return None

    def predict_rgb(self, crop: np.ndarray) -> np.ndarray | None:
        """Class probabilities for an RGB crop, resized to the model input in
        frigate-detector."""
        if crop.size == 0:
            return None

        return self._predict(raw_rgb=crop)

    def predict_frame(
        self,
        frame: np.ndarray,
        bbox: tuple[int, int, int, int] | list[int],
        obj_data: dict[str, Any],
    ) -> np.ndarray | None:
        """Class probabilities for a box of an I420 frame.

        A frame in shared memory is cropped by frigate-detector itself; any
        other frame (tests, for one) has only its crop converted and sent.
        """
        shm_name: str | None = obj_data.get("frame_name")
        frame_time: float | None = obj_data.get("frame_time")
        frame_base: Any = frame.base
        in_shm = shm_name is not None or (
            isinstance(frame_base, (mmap.mmap, memoryview)) and frame_time is not None
        )

        if in_shm and frame.ndim == 2:
            return self._predict(
                bbox=bbox,
                width=int(frame.shape[1]),
                height=int(frame.shape[0]) * 2 // 3,
                shm_name=shm_name,
                camera=obj_data.get("camera"),
                frame_time=frame_time,
            )

        return self.predict_rgb(yuv_crop_to_rgb(frame, bbox))
