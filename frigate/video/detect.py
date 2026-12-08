"""Keeps each camera tracked by a frigate-detector process.

Motion detection, regions, inference and object tracking of a camera run in
a thread of one of its model's detectors (see rust/frigate-detector/src/host.rs).
This sends the detector the camera's settings, again whenever they change,
refreshes its region grid daily, and copies its stats into the camera
metrics.
"""

import logging
import random
import threading
from datetime import UTC, datetime, timedelta
from multiprocessing.synchronize import Event as MpEvent
from typing import Any

import cv2
import numpy as np

from frigate.camera import CameraMetrics, PTZMetrics
from frigate.config import CameraConfig, ModelConfig
from frigate.config.camera.camera import CameraTypeEnum
from frigate.config.camera.onvif import ZoomingModeEnum
from frigate.config.camera.updater import (
    CameraConfigUpdateEnum,
    CameraConfigUpdateSubscriber,
)
from frigate.object_detection.base import ObjectDetectProcess
from frigate.util.object import get_camera_regions_grid
from frigate.util.time import get_tomorrow_at_time
from frigate.video.frames import frame_socket_path

logger = logging.getLogger(__name__)

# how often the camera's stats are copied and its config checked, in seconds;
# the camera watchdog counts a stall when detection_frame lags 2 seconds
UPDATE_INTERVAL = 0.5


def run_lengths(mask: np.ndarray) -> list[int]:
    """The run lengths of a mask's set pixels in row order, starting with a
    run of unset ones, as the tracker takes masks.

    Args:
        mask: Any array; nonzero values are set

    Returns:
        Alternating run lengths of unset and set pixels
    """
    flat = np.ascontiguousarray(mask).ravel() != 0

    if flat.size == 0:
        return [0]

    # where the value changes, plus both ends
    edges = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    bounds = np.concatenate(([0], edges, [flat.size]))
    runs = np.diff(bounds).tolist()

    if flat[0]:
        runs.insert(0, 0)

    return [int(r) for r in runs]


def tracker_settings(camera: CameraConfig, model: ModelConfig) -> dict[str, Any]:
    """The settings the camera's tracker in frigate-detector is given.

    Args:
        camera: The camera's config
        model: The camera's model

    Returns:
        The `config` of the detector's `camera` command
    """
    motion = camera.motion
    height = camera.frame_shape[0]
    frame_height = motion.frame_height or height
    motion_size = (frame_height, frame_height * camera.frame_shape[1] // height)
    # the motion detector works on a smaller frame, with the mask shrunk to it
    resized_mask = cv2.resize(
        motion.rasterized_mask,
        dsize=(motion_size[1], motion_size[0]),
        interpolation=cv2.INTER_AREA,
    )

    attributes_map = model.attributes_map
    all_attributes = model.all_attributes

    # a dedicated LPR camera finds the plates itself
    if camera.type == CameraTypeEnum.lpr:
        attributes_map = {
            label: [attr for attr in attributes if attr != "license_plate"]
            for label, attributes in model.attributes_map.items()
        }
        all_attributes = [
            attr for attr in model.all_attributes if attr != "license_plate"
        ]

    filters = {
        label: {
            "min_area": f.min_area,
            "max_area": f.max_area,
            "min_score": f.min_score,
            "min_ratio": f.min_ratio,
            "max_ratio": f.max_ratio,
            "mask": None
            if f.rasterized_mask is None
            else run_lengths(f.rasterized_mask),
        }
        for label, f in camera.objects.filters.items()
    }
    autotracking = camera.onvif.autotracking

    return {
        "name": camera.name,
        "width": camera.detect.width,
        "height": camera.detect.height,
        "model_width": model.width,
        "model_height": model.height,
        "input_pixel_format": model.input_pixel_format.value,
        "detect_enabled": camera.detect.enabled,
        "min_initialized": camera.detect.min_initialized,
        "max_disappeared": camera.detect.max_disappeared,
        "stationary_interval": camera.detect.stationary.interval,
        "stationary_threshold": camera.detect.stationary.threshold,
        "max_frames_default": camera.detect.stationary.max_frames.default,
        "max_frames_objects": camera.detect.stationary.max_frames.objects,
        "stationary_classifier": camera.detect.stationary.classifier,
        "track": camera.objects.track,
        "filters": filters,
        "attributes_map": attributes_map,
        "all_attributes": sorted(all_attributes),
        "motion": {
            "enabled": motion.enabled,
            "threshold": motion.threshold,
            "lightning_threshold": motion.lightning_threshold,
            "skip_motion_threshold": motion.skip_motion_threshold,
            "improve_contrast": motion.improve_contrast,
            "contour_area": motion.contour_area,
            "frame_alpha": motion.frame_alpha,
            "frame_height": motion.frame_height,
            "mask": run_lengths(resized_mask == 0),
        },
        "autotracking": {
            "enabled": autotracking.enabled,
            "enabled_in_config": autotracking.enabled_in_config,
            "track": autotracking.track,
            "zooming": autotracking.zooming != ZoomingModeEnum.disabled,
            # the motion estimator only looks where motion is detected
            "motion_mask": run_lengths(motion.rasterized_mask),
        },
    }


class CameraTracker(threading.Thread):
    """Keeps one camera tracked by a detector."""

    def __init__(
        self,
        config: CameraConfig,
        model_config: ModelConfig,
        detector: ObjectDetectProcess,
        camera_metrics: CameraMetrics,
        ptz_metrics: PTZMetrics,
        region_grid: list[list[dict[str, Any]]],
        stop_event: MpEvent,
    ) -> None:
        super().__init__(name=f"camera_tracker:{config.name}", daemon=True)
        assert config.name is not None
        self.camera = config.name
        self.config = config
        self.model_config = model_config
        self.detector = detector
        self.camera_metrics = camera_metrics
        self.ptz_metrics = ptz_metrics
        self.region_grid = region_grid
        self.stop_event = stop_event
        self._last_stats: dict[str, Any] = {}

    def setup(self) -> dict[str, Any]:
        """The detector's `camera` command for this camera, less its command tag."""
        return {
            "name": self.camera,
            "runner": self.detector.name,
            "config": tracker_settings(self.config, self.model_config),
            "enabled": self.config.enabled,
            "region_grid": self.region_grid,
            "frame_socket": frame_socket_path(self.camera),
            "ptz_path": self.ptz_metrics.path,
            "labelmap": {
                str(class_id): label
                for class_id, label in self.model_config.merged_labelmap.items()
            },
        }

    def _copy_stats(self) -> None:
        stats = self.detector.camera_stats()
        camera_stats = stats.get("cameras", {}).get(self.camera)

        if camera_stats is None:
            return

        metrics = self.camera_metrics
        values = {
            "process_fps": camera_stats["process_fps"],
            "detection_fps": camera_stats["detection_fps"],
            "dropped_fps": camera_stats["dropped_fps"],
            "detection_frame": camera_stats["detection_frame"],
            "detect_cpu": camera_stats["cpu"],
            "process_pid": stats.get("pid", 0),
        }

        # each write is a round trip to the metrics manager, so skip the
        # unchanged ones
        for field, value in values.items():
            if self._last_stats.get(field) != value:
                getattr(metrics, field).value = value

        self._last_stats = values

    def run(self) -> None:
        config_subscriber = CameraConfigUpdateSubscriber(
            None,
            {self.camera: self.config},
            [
                CameraConfigUpdateEnum.autotracking,
                CameraConfigUpdateEnum.detect,
                CameraConfigUpdateEnum.enabled,
                CameraConfigUpdateEnum.motion,
                CameraConfigUpdateEnum.objects,
                CameraConfigUpdateEnum.onvif,
            ],
        )
        # cameras share the database, so stagger the daily grid rebuilds
        region_update_offset = timedelta(seconds=random.randrange(3600))
        next_region_update = get_tomorrow_at_time(2) + region_update_offset
        self.detector.track_camera(self.setup())
        logger.debug("%s: tracked by detector %s", self.camera, self.detector.name)

        while not self.stop_event.wait(UPDATE_INTERVAL):
            if config_subscriber.check_for_updates():
                self.detector.track_camera(self.setup())

            if datetime.now().astimezone(UTC) > next_region_update:
                next_region_update = get_tomorrow_at_time(2) + region_update_offset

                try:
                    grid = get_camera_regions_grid(
                        self.camera,
                        self.config.detect,
                        max(self.model_config.width, self.model_config.height),
                    )
                except Exception:
                    # keep tracking with the current grid
                    logger.exception(
                        "%s: failed to update the region grid", self.camera
                    )
                else:
                    self.region_grid = grid
                    self.detector.set_region_grid(self.camera, grid)

            self._copy_stats()

        self.detector.untrack_camera(self.camera)
        config_subscriber.stop()
        logger.info("%s: tracker stopped", self.camera)
