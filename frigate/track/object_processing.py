"""Thin RPC proxy to object state hosted inside frigate-detector.

Object state (TrackedObject, CameraState, zones, snapshots, thumbnails,
camera activity counts, and PTZ autotracker math) runs inside frigate-detector's
camera threads (see rust/frigate-detector/src/state/). This proxy serves
on-demand frame and ongoing-event queries for FastAPI, chat tools, and jobs.
"""

import logging
from enum import Enum
from typing import Any

import numpy as np

from frigate.config import FrigateConfig
from frigate.detectors.enrichment_client import (
    EnrichmentClient,
    EnrichmentError,
    get_enrichment_client,
)
from frigate.util.birdseye import get_canvas_shape
from frigate.util.image import SharedMemoryFrameManager

logger = logging.getLogger(__name__)


class ManualEventState(str, Enum):
    complete = "complete"
    start = "start"
    end = "end"


class DetectedFramesProxy:
    """On-demand RPC facade over frigate-detector's in-process camera states."""

    def __init__(
        self,
        config: FrigateConfig,
        enrichment_client: EnrichmentClient | None = None,
    ) -> None:
        self.config = config
        self._client = enrichment_client
        self.frame_manager = SharedMemoryFrameManager()
        self.birdseye_yuv_shape: tuple[int, int] | None = None
        if config.birdseye.enabled and config.birdseye.restream:
            birdseye_width, birdseye_height = get_canvas_shape(
                config.birdseye.width, config.birdseye.height
            )
            self.birdseye_yuv_shape = (birdseye_height * 3 // 2, birdseye_width)

    def _get_client(self) -> EnrichmentClient:
        return self._client or get_enrichment_client()

    def get_current_frame(
        self, camera: str, draw_options: dict[str, Any] | None = None
    ) -> np.ndarray | None:
        """Return the latest frame for a camera (BGR) or birdseye (YUV)."""
        if camera == "birdseye":
            if self.birdseye_yuv_shape is None:
                return None
            return self.frame_manager.get("birdseye", self.birdseye_yuv_shape)

        camera_config = self.config.cameras.get(camera)
        try:
            frame, _ = self._get_client().state_current_frame(
                camera, draw_options or {}
            )
            if frame is not None:
                return frame
        except EnrichmentError:
            logger.debug("State RPC unavailable for get_current_frame(%s)", camera)

        if camera_config is None:
            return None
        height, width = camera_config.frame_shape
        return np.zeros((height, width, 3), np.uint8)

    def get_current_frame_time(self, camera: str) -> float:
        """Return the latest tracked frame timestamp for a camera, or 0.0."""
        try:
            return self._get_client().state_current_frame_time(camera)
        except EnrichmentError:
            return 0.0

    def get_event_snapshot(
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
        """Return (camera_name, image_bytes, frame_time) for an ongoing event."""
        try:
            return self._get_client().state_event_snapshot(
                event_id,
                ext,
                timestamp=timestamp,
                bounding_box=bounding_box,
                crop=crop,
                height=height,
                quality=quality,
            )
        except EnrichmentError:
            return None, None, 0.0

    def get_event_thumbnail(
        self, event_id: str, ext: str = "webp"
    ) -> tuple[str | None, bytes | None]:
        """Return (camera_name, thumbnail_bytes) for an ongoing event."""
        try:
            return self._get_client().state_event_thumbnail(event_id, ext)
        except EnrichmentError:
            return None, None

    def get_event_clean_webp(self, event_id: str) -> tuple[str | None, bytes | None]:
        """Return (camera_name, clean_webp_bytes) for an ongoing event."""
        try:
            return self._get_client().state_event_clean_webp(event_id)
        except EnrichmentError:
            return None, None

    def has_tracked_object(self, event_id: str) -> str | None:
        """Return the camera name if event_id is actively tracked, else None."""
        try:
            return self._get_client().state_has_tracked_object(event_id)
        except EnrichmentError:
            return None

    def get_live_objects(
        self, camera: str
    ) -> tuple[float, list[dict[str, Any]]] | None:
        """Return (frame_time, objects) for objects on the camera's latest frame."""
        try:
            return self._get_client().state_live_objects(camera)
        except EnrichmentError:
            return None

    def close(self) -> None:
        self.frame_manager.cleanup()


# Alias kept for type annotations across API/app modules
TrackedObjectProcessor = DetectedFramesProxy
