"""Handle processing images to classify birds."""

import logging
from typing import Any

import numpy as np

from frigate.comms.event_metadata_updater import (
    EventMetadataPublisher,
    EventMetadataTypeEnum,
)
from frigate.config import FrigateConfig
from frigate.const import BIRD_LABELMAP_PATH, BIRD_MODEL_PATH
from frigate.data_processing.common.classifier import RemoteClassifier
from frigate.util.image import calculate_region

from ..types import DataProcessorMetrics
from .api import RealTimeProcessorApi

logger = logging.getLogger(__name__)

# The labelmap's "background" class
NO_BIRD_ID = 964


def load_bird_labels(path: str) -> dict[int, str]:
    """Common names from the iNaturalist labelmap, `id  Latin (Common)`."""
    labels: dict[int, str] = {}

    with open(path) as f:
        for i, line in enumerate(f):
            start = line.find("(")
            end = line.find(")")
            labels[i] = line[start + 1 : end]

    return labels


class BirdRealTimeProcessor(RealTimeProcessorApi):
    def __init__(
        self,
        config: FrigateConfig,
        sub_label_publisher: EventMetadataPublisher,
        metrics: DataProcessorMetrics,
    ):
        super().__init__(config, metrics)
        self.sub_label_publisher = sub_label_publisher
        self.detected_birds: dict[str, float] = {}
        self.labelmap = load_bird_labels(BIRD_LABELMAP_PATH)
        self.classifier = RemoteClassifier("bird", "model", BIRD_MODEL_PATH)
        self.classifier.load()

    def process_frame(self, obj_data: dict[str, Any], frame: np.ndarray) -> None:
        if obj_data["label"] != "bird":
            return

        x, y, x2, y2 = calculate_region(
            frame.shape,
            obj_data["box"][0],
            obj_data["box"][1],
            obj_data["box"][2],
            obj_data["box"][3],
            int(
                max(
                    obj_data["box"][1] - obj_data["box"][0],
                    obj_data["box"][3] - obj_data["box"][2],
                )
                * 1.1
            ),
            1.0,
        )

        res = self.classifier.predict_frame(frame, (x, y, x2, y2), obj_data)

        if res is None:
            return

        probs = res / res.sum(axis=0)
        best_id = int(np.argmax(probs))

        if best_id == NO_BIRD_ID:
            logger.debug("No bird classification was detected.")
            return

        score = round(float(probs[best_id]), 2)

        if score < self.config.classification.bird.threshold:
            logger.debug(f"Score {score} is not above required threshold")
            return

        previous_score = self.detected_birds.get(obj_data["id"], 0.0)

        if score <= previous_score:
            logger.debug(f"Score {score} is worse than previous score {previous_score}")
            return

        self.sub_label_publisher.publish(
            (obj_data["id"], self.labelmap[best_id], score),
            EventMetadataTypeEnum.sub_label.value,
        )
        self.detected_birds[obj_data["id"]] = score

    CONFIG_UPDATE_TOPIC = "config/classification"

    def update_config(self, topic: str, payload: Any) -> None:
        """Update bird classification config at runtime."""
        if topic != self.CONFIG_UPDATE_TOPIC:
            return

        self.config.classification = payload
        logger.debug("Bird classification config updated dynamically")

    def handle_request(
        self, topic: str, request_data: dict[str, Any]
    ) -> dict[str, Any] | None:
        return None

    def expire_object(self, object_id: str, camera: str) -> None:
        if object_id in self.detected_birds:
            self.detected_birds.pop(object_id)
