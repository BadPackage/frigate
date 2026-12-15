"""Embeddings types."""

from __future__ import annotations

from enum import Enum
from multiprocessing.managers import SyncManager, ValueProxy


class DataProcessorMetrics:
    review_desc_speed: ValueProxy[float]
    review_desc_dps: ValueProxy[float]
    object_desc_speed: ValueProxy[float]
    object_desc_dps: ValueProxy[float]

    def __init__(self, manager: SyncManager):
        self.review_desc_speed = manager.Value("d", 0.0)
        self.review_desc_dps = manager.Value("d", 0.0)
        self.object_desc_speed = manager.Value("d", 0.0)
        self.object_desc_dps = manager.Value("d", 0.0)


class PostProcessDataEnum(str, Enum):
    recording = "recording"
    review = "review"
    tracked_object = "tracked_object"
