"""Build initial embeddings config for frigate-detector and forward live updates."""

from __future__ import annotations

import logging
import os
from multiprocessing.synchronize import Event as MpEvent
from typing import TYPE_CHECKING, Any

from frigate.comms.config_updater import ConfigSubscriber
from frigate.config import FrigateConfig
from frigate.config.camera.updater import (
    CameraConfigUpdateEnum,
    CameraConfigUpdateSubscriber,
)
from frigate.config.classification import AudioTranscriptionModelEnum
from frigate.const import (
    BIRD_LABELMAP_PATH,
    BIRD_MODEL_PATH,
    CACHE_DIR,
    CLASSIFICATION_BACKBONE_PATH,
    CLIPS_DIR,
    CONFIG_DIR,
    MODEL_CACHE_DIR,
)

if TYPE_CHECKING:
    from frigate.object_detection.base import InferenceServer

logger = logging.getLogger(__name__)

SHM_DIR = "/dev/shm"
SYNC_INTERVAL_S = 1.0


def _enum_str(value: Any) -> str:
    return str(value.value) if hasattr(value, "value") else str(value)


def _camera_maintainer_config(camera: Any) -> dict[str, Any]:
    triggers: dict[str, Any] = {}
    for name, trig in (camera.semantic_search.triggers or {}).items():
        triggers[name] = {
            "type": _enum_str(trig.type),
            "data": trig.data,
            "threshold": trig.threshold,
            "enabled": trig.enabled,
            "actions": [_enum_str(a) for a in (trig.actions or [])],
            "friendly_name": trig.friendly_name,
        }

    return {
        "name": camera.name,
        "enabled": bool(camera.enabled),
        "camera_type": _enum_str(camera.type),
        "detect_width": int(camera.detect.width or 0),
        "detect_height": int(camera.detect.height or 0),
        "objects_track": list(camera.objects.track or []),
        "face_enabled": bool(camera.face_recognition.enabled),
        "face_min_area": int(camera.face_recognition.min_area),
        "lpr_enabled": bool(camera.lpr.enabled),
        "lpr_min_area": int(camera.lpr.min_area),
        "lpr_enhancement": int(camera.lpr.enhancement),
        "lpr_expire_time": float(camera.lpr.expire_time),
        "audio_transcription_enabled": bool(camera.audio_transcription.enabled),
        "triggers": triggers,
    }


def _face_config(config: FrigateConfig) -> dict[str, Any]:
    fr = config.face_recognition
    return {
        "enabled": bool(fr.enabled),
        "model_size": _enum_str(fr.model_size),
        "device": fr.device,
        "detection_threshold": float(fr.detection_threshold),
        "recognition_threshold": float(fr.recognition_threshold),
        "unknown_score": float(fr.unknown_score),
        "min_area": int(fr.min_area),
        "blur_confidence_filter": bool(fr.blur_confidence_filter),
        "save_attempts": int(fr.save_attempts),
        "min_faces": int(fr.min_faces),
    }


def _lpr_config(config: FrigateConfig) -> dict[str, Any]:
    lpr = config.lpr
    replace_rules = [
        [str(r.pattern), str(r.replacement)] for r in (lpr.replace_rules or [])
    ]
    return {
        "enabled": bool(lpr.enabled),
        "model_size": _enum_str(lpr.model_size),
        "device": _enum_str(lpr.device) if lpr.device else "AUTO",
        "detection_threshold": float(lpr.detection_threshold),
        "recognition_threshold": float(lpr.recognition_threshold),
        "min_area": int(lpr.min_area),
        "min_plate_length": int(lpr.min_plate_length),
        "format": lpr.format,
        "match_distance": int(lpr.match_distance),
        "known_plates": {k: list(v) for k, v in (lpr.known_plates or {}).items()},
        "replace_rules": replace_rules,
        "enhancement": int(lpr.enhancement),
        "debug_save_plates": bool(lpr.debug_save_plates),
    }


def _bird_config(config: FrigateConfig) -> dict[str, Any]:
    bird = config.classification.bird
    return {
        "enabled": bool(bird.enabled),
        "threshold": float(bird.threshold),
        "model_path": BIRD_MODEL_PATH,
        "labelmap_path": BIRD_LABELMAP_PATH,
    }


def _custom_model_config(model_cfg: Any) -> dict[str, Any]:
    state_cfg = None
    if model_cfg.state_config is not None:
        state_cfg = {
            "cameras": {
                cam: {"crop": list(cc.crop)}
                for cam, cc in (model_cfg.state_config.cameras or {}).items()
            },
            "motion": bool(model_cfg.state_config.motion),
            "interval": model_cfg.state_config.interval,
        }
    obj_cfg = None
    if model_cfg.object_config is not None:
        ctype = model_cfg.object_config.classification_type
        obj_cfg = {
            "objects": list(model_cfg.object_config.objects or []),
            "classification_type": ctype.value
            if hasattr(ctype, "value")
            else str(ctype),
        }
    return {
        "name": model_cfg.name,
        "enabled": bool(model_cfg.enabled),
        "threshold": float(model_cfg.threshold),
        "save_attempts": model_cfg.save_attempts,
        "state_config": state_cfg,
        "object_config": obj_cfg,
    }


def embeddings_server_config(
    config: FrigateConfig, stats_path: str | None = None
) -> dict[str, Any]:
    """Build the `ServerConfig.embeddings` JSON dict for `frigate-detector`."""
    sem = config.semantic_search
    sem_model = _enum_str(sem.model) if sem.model is not None else "jinav1"
    audio_enabled = any(
        c.enabled_in_config and c.audio_transcription.enabled
        for c in config.cameras.values()
    )
    at = config.audio_transcription
    at_use_genai = not isinstance(at.model, AudioTranscriptionModelEnum)

    return {
        "db_path": config.database.path,
        "config_dir": CONFIG_DIR,
        "model_cache_dir": MODEL_CACHE_DIR,
        "clips_dir": CLIPS_DIR,
        "cache_dir": CACHE_DIR,
        "shm_dir": SHM_DIR,
        "stats_path": stats_path
        or os.path.join(SHM_DIR, "frigate_detector_embeddings.json"),
        "classification_backbone_path": CLASSIFICATION_BACKBONE_PATH,
        "semantic_search": {
            "enabled": bool(sem.enabled),
            "reindex": bool(sem.reindex),
            "model": sem_model,
            "model_size": _enum_str(sem.model_size),
            "device": sem.device,
        },
        "face_recognition": _face_config(config),
        "lpr": _lpr_config(config),
        "bird_classification": _bird_config(config),
        "custom_classification": {
            name: _custom_model_config(m)
            for name, m in (config.classification.custom or {}).items()
        },
        "audio_transcription": {
            "enabled": bool(audio_enabled),
            "model_size": _enum_str(at.model_size),
            "device": _enum_str(at.device) if at.device else "AUTO",
            "language": str(at.language),
            "use_genai": bool(at_use_genai),
        },
        "cameras": {
            name: _camera_maintainer_config(cam) for name, cam in config.cameras.items()
        },
    }


class EmbeddingsConfigSync:
    """Forwards live camera and enrichment config updates to `frigate-detector`."""

    def __init__(
        self,
        config: FrigateConfig,
        stop_event: MpEvent,
        inference_server: InferenceServer,
    ) -> None:
        self.config = config
        self.stop_event = stop_event
        self.inference_server = inference_server
        self.camera_subscriber = CameraConfigUpdateSubscriber(
            self.config,
            self.config.cameras,
            [
                CameraConfigUpdateEnum.add,
                CameraConfigUpdateEnum.remove,
                CameraConfigUpdateEnum.detect,
                CameraConfigUpdateEnum.face_recognition,
                CameraConfigUpdateEnum.lpr,
                CameraConfigUpdateEnum.objects,
                CameraConfigUpdateEnum.semantic_search,
            ],
        )
        self.enrichment_subscriber = ConfigSubscriber("config/")

    def sync(self) -> None:
        updated = self.camera_subscriber.check_for_updates()
        for removed in updated.get("remove", []):
            self.inference_server.send_embeddings_update(
                {"update": "remove_camera", "name": removed}
            )
        touched_cameras: set[str] = set()
        for key, cams in updated.items():
            if key != "remove":
                touched_cameras.update(cams)
        for cam_name in touched_cameras:
            cam = self.config.cameras.get(cam_name)
            if cam is not None:
                self.inference_server.send_embeddings_update(
                    {"update": "camera", "camera": _camera_maintainer_config(cam)}
                )

        while True:
            topic, payload = self.enrichment_subscriber.check_for_update()
            if topic is None:
                break
            if topic == "config/face_recognition":
                self.config.face_recognition = payload
                self.inference_server.send_embeddings_update(
                    {"update": "face_recognition", "config": _face_config(self.config)}
                )
            elif topic == "config/lpr":
                self.config.lpr = payload
                self.inference_server.send_embeddings_update(
                    {"update": "lpr", "config": _lpr_config(self.config)}
                )
            elif topic == "config/classification":
                self.config.classification = payload
                self.inference_server.send_embeddings_update(
                    {
                        "update": "bird_classification",
                        "config": _bird_config(self.config),
                    }
                )
            elif topic.startswith("config/classification/custom/"):
                model_name = topic.split("/")[-1]
                self.inference_server.send_embeddings_update(
                    {
                        "update": "custom_classification",
                        "name": model_name,
                        "config": (
                            _custom_model_config(payload)
                            if payload is not None
                            else None
                        ),
                    }
                )

    def run(self) -> None:
        try:
            while not self.stop_event.wait(SYNC_INTERVAL_S):
                self.sync()
        finally:
            self.camera_subscriber.stop()
            self.enrichment_subscriber.stop()
