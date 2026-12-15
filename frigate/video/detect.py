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
from frigate.config import CameraConfig, FrigateConfig, ModelConfig
from frigate.config.camera.camera import CameraTypeEnum
from frigate.config.camera.onvif import ZoomingModeEnum
from frigate.config.camera.updater import (
    CameraConfigUpdateEnum,
    CameraConfigUpdateSubscriber,
)
from frigate.const import CLIPS_DIR, REPLAY_CAMERA_PREFIX, THUMB_DIR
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


def state_settings(
    camera: CameraConfig,
    model: ModelConfig,
    global_config: FrigateConfig,
) -> dict[str, Any]:
    """Build the CameraStateConfig payload sent to frigate-detector."""
    zones: dict[str, dict[str, Any]] = {}
    for zone_name, zone in camera.zones.items():
        zone_filters = {
            label: {
                "min_area": f.min_area,
                "max_area": f.max_area,
                "min_ratio": f.min_ratio,
                "max_ratio": f.max_ratio,
                "threshold": f.threshold,
            }
            for label, f in zone.filters.items()
        }
        zones[zone_name] = {
            "contour": zone.contour.tolist(),
            "enabled": zone.enabled,
            "inertia": zone.inertia,
            "loitering_time": float(zone.loitering_time),
            "objects": list(zone.objects),
            "filters": zone_filters,
            "distances": [float(d) for d in zone.distances],
            "speed_threshold": zone.speed_threshold,
            "color": list(zone.color),
        }

    face_min_obj_area = 0
    if (
        camera.face_recognition.enabled
        and "face" not in global_config.objects.all_objects
    ):
        face_min_obj_area = camera.face_recognition.min_area * 6

    lpr_min_obj_area = 0
    if camera.lpr.enabled and "license_plate" not in camera.objects.track:
        lpr_min_obj_area = camera.lpr.min_area * 20

    lp_objects = [
        label
        for label, attrs in model.attributes_map.items()
        if "license_plate" in attrs
    ]

    ts_style = camera.timestamp_style
    ts_color = ts_style.color
    autotracking = camera.onvif.autotracking
    weights = (
        [float(w) for w in autotracking.movement_weights]
        if autotracking.movement_weights
        else []
    )

    return {
        "detect_fps": float(camera.detect.fps),
        "width": int(camera.detect.width or 0),
        "height": int(camera.detect.height or 0),
        "stationary_threshold": int(camera.detect.stationary.threshold or 50),
        "track_labels": list(camera.objects.track),
        "object_thresholds": {
            label: float(f.threshold) for label, f in camera.objects.filters.items()
        },
        "zones": zones,
        "snapshots": {
            "enabled": camera.snapshots.enabled,
            "clean_copy": camera.snapshots.clean_copy,
            "timestamp": camera.snapshots.timestamp,
            "bounding_box": camera.snapshots.bounding_box,
            "crop": camera.snapshots.crop,
            "height": camera.snapshots.height,
            "required_zones": list(camera.snapshots.required_zones),
            "quality": int(camera.snapshots.quality),
        },
        "record_enabled": camera.record.enabled,
        "record_event_pre_capture": float(camera.record.event_pre_capture),
        "review": {
            "alerts": {
                "enabled": camera.review.alerts.enabled,
                "labels": list(camera.review.alerts.labels)
                if camera.review.alerts.labels is not None
                else None,
                "required_zones": list(camera.review.alerts.required_zones),
            },
            "detections": {
                "enabled": camera.review.detections.enabled,
                "labels": list(camera.review.detections.labels)
                if camera.review.detections.labels is not None
                else None,
                "required_zones": list(camera.review.detections.required_zones),
            },
        },
        "mqtt": {
            "enabled": camera.mqtt.enabled,
            "timestamp": camera.mqtt.timestamp,
            "bounding_box": camera.mqtt.bounding_box,
            "crop": camera.mqtt.crop,
            "height": int(camera.mqtt.height),
            "required_zones": list(camera.mqtt.required_zones),
            "quality": int(camera.mqtt.quality),
        },
        "motion_mqtt_off_delay": float(camera.motion.mqtt_off_delay),
        "motion_mask": run_lengths(camera.motion.rasterized_mask),
        "timestamp_style": {
            "position": ts_style.position.value
            if hasattr(ts_style.position, "value")
            else str(ts_style.position),
            "format": ts_style.format,
            "color": [int(ts_color.blue), int(ts_color.green), int(ts_color.red)],
            "effect": ts_style.effect.value
            if ts_style.effect is not None and hasattr(ts_style.effect, "value")
            else ts_style.effect,
            "thickness": int(ts_style.thickness),
        },
        "best_image_timeout": float(camera.best_image_timeout),
        "face_recognition_min_obj_area": int(face_min_obj_area),
        "lpr_min_obj_area": int(lpr_min_obj_area),
        "lp_objects": lp_objects,
        "colormap": {
            label: [int(c) for c in bgr] for label, bgr in model.colormap.items()
        },
        "all_attributes": sorted(model.all_attributes),
        "all_attribute_logos": sorted(model.all_attribute_logos),
        "non_logo_attributes": sorted(model.non_logo_attributes),
        "attributes_map": {
            label: list(attrs) for label, attrs in model.attributes_map.items()
        },
        "unit_system": global_config.ui.unit_system.value,
        "clips_dir": CLIPS_DIR,
        "thumb_dir": THUMB_DIR,
        "is_replay": bool(camera.name and camera.name.startswith(REPLAY_CAMERA_PREFIX)),
        "autotracking": {
            "enabled": autotracking.enabled,
            "enabled_in_config": autotracking.enabled_in_config,
            "required_zones": list(autotracking.required_zones),
            "track": list(autotracking.track),
            "zooming": autotracking.zooming.value,
            "zoom_factor": float(autotracking.zoom_factor),
            "movement_weights": weights,
        },
    }


class CameraTracker(threading.Thread):
    def __init__(
        self,
        config: CameraConfig,
        model_config: ModelConfig,
        detector: ObjectDetectProcess,
        camera_metrics: CameraMetrics,
        ptz_metrics: PTZMetrics,
        region_grid: list[list[dict[str, Any]]],
        stop_event: MpEvent,
        global_config: FrigateConfig | None = None,
    ) -> None:
        super().__init__(name=f"camera_tracker:{config.name}", daemon=True)
        assert config.name is not None
        self.camera = config.name
        self.config = config
        self.global_config = global_config
        self.model_config = model_config
        self.detector = detector
        self.camera_metrics = camera_metrics
        self.ptz_metrics = ptz_metrics
        self.region_grid = region_grid
        self.stop_event = stop_event
        self._last_stats: dict[str, Any] = {}

    def setup(self, *, refresh: bool = False) -> dict[str, Any]:
        """The detector's `camera` command for this camera, less its command tag."""
        payload: dict[str, Any] = {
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
        if self.global_config is not None:
            payload["state"] = state_settings(
                self.config, self.model_config, self.global_config
            )
            if refresh:
                payload["refresh"] = True
        return payload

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
                CameraConfigUpdateEnum.face_recognition,
                CameraConfigUpdateEnum.lpr,
                CameraConfigUpdateEnum.motion,
                CameraConfigUpdateEnum.mqtt,
                CameraConfigUpdateEnum.objects,
                CameraConfigUpdateEnum.onvif,
                CameraConfigUpdateEnum.record,
                CameraConfigUpdateEnum.refresh,
                CameraConfigUpdateEnum.review,
                CameraConfigUpdateEnum.snapshots,
                CameraConfigUpdateEnum.timestamp_style,
                CameraConfigUpdateEnum.ui,
                CameraConfigUpdateEnum.zones,
            ],
        )
        # cameras share the database, so stagger the daily grid rebuilds
        region_update_offset = timedelta(seconds=random.randrange(3600))
        next_region_update = get_tomorrow_at_time(2) + region_update_offset
        self.detector.track_camera(self.setup())
        logger.debug("%s: tracked by detector %s", self.camera, self.detector.name)

        while not self.stop_event.wait(UPDATE_INTERVAL):
            updated = config_subscriber.check_for_updates()
            if updated:
                refresh = CameraConfigUpdateEnum.refresh.value in updated
                if refresh and self.global_config is not None:
                    self.model_config = self.global_config.model_for_camera(self.camera)
                self.detector.track_camera(self.setup(refresh=refresh))

            if datetime.now().astimezone(UTC) > next_region_update:
                next_region_update = get_tomorrow_at_time(2) + region_update_offset

                try:
                    grid = get_camera_regions_grid(
                        self.camera,
                        self.config.detect,
                        max(self.model_config.width, self.model_config.height),
                    )
                except Exception:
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
