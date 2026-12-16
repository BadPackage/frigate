"""ZMQ REQ client bridging Python's Dispatcher to the Rust frigate-core service.

When frigate-core is running (started by s6 on ipc:///tmp/cache/core_comms),
it owns the MQTT connection, WebSocket server (127.0.0.1:5002), WebPush worker,
and runtime state persistence. This communicator pushes CoreConfig and forwards
outbound broadcasts and runtime snapshots to frigate-core.
"""

import base64
import json
import logging
import os
import threading
from collections.abc import Callable
from typing import Any

import zmq

from frigate.comms.base_communicator import Communicator
from frigate.config import FrigateConfig
from frigate.const import (
    BASE_DIR,
    CACHE_DIR,
    CLIPS_DIR,
    CONFIG_DIR,
    EXPORT_DIR,
    FACE_DIR,
    INSTALL_DIR,
    MODEL_CACHE_DIR,
    RECORD_DIR,
    THUMB_DIR,
    TRIGGER_DIR,
)
from frigate.models import User
from frigate.util.config import find_config_file
from frigate.version import VERSION

logger = logging.getLogger(__name__)

CORE_COMMS_ENDPOINT = os.environ.get(
    "FRIGATE_CORE_COMMS", f"ipc://{CACHE_DIR}/core_comms"
)

NOTIFICATION_TTL_MAP: dict[str, int] = {
    "none": 0,
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "6h": 21600,
    "12h": 43200,
    "24h": 86400,
}


def _serialize_record_retention(rec: Any) -> dict[str, Any]:
    def _mode(val: Any) -> str:
        return val.value if hasattr(val, "value") else str(val)

    return {
        "continuous_days": float(rec.continuous.days),
        "motion_days": float(rec.motion.days),
        "alerts": {
            "days": float(rec.alerts.retain.days),
            "mode": _mode(rec.alerts.retain.mode),
            "pre_capture": float(rec.alerts.pre_capture),
            "post_capture": float(rec.alerts.post_capture),
        },
        "detections": {
            "days": float(rec.detections.retain.days),
            "mode": _mode(rec.detections.retain.mode),
            "pre_capture": float(rec.detections.pre_capture),
            "post_capture": float(rec.detections.post_capture),
        },
        "sub": {
            "enabled": bool(rec.sub.enabled),
            "continuous_days": float(rec.sub.continuous.days),
            "motion_days": float(rec.sub.motion.days),
            "alerts": {
                "days": float(rec.sub.alerts.days),
                "mode": _mode(rec.sub.alerts.mode),
                "pre_capture": float(rec.alerts.pre_capture),
                "post_capture": float(rec.alerts.post_capture),
            },
            "detections": {
                "days": float(rec.sub.detections.days),
                "mode": _mode(rec.sub.detections.mode),
                "pre_capture": float(rec.detections.pre_capture),
                "post_capture": float(rec.detections.post_capture),
            },
        },
        "expire_interval": int(getattr(rec, "expire_interval", 60)),
    }


def build_core_config(config: FrigateConfig) -> dict[str, Any]:
    """Serialize FrigateConfig + DB push subscriptions into frigate-core's CoreConfig."""
    cameras: dict[str, dict[str, Any]] = {}
    for name, cam in config.cameras.items():
        motion_masks = {
            m_name: {
                "enabled": m_cfg.enabled,
                "enabled_in_config": m_cfg.enabled_in_config,
            }
            for m_name, m_cfg in cam.motion.mask.items()
        }
        object_masks: dict[str, dict[str, bool]] = {}
        for m_name, m_cfg in cam.objects.mask.items():
            object_masks[m_name] = {
                "enabled": m_cfg.enabled,
                "enabled_in_config": m_cfg.enabled_in_config,
            }
        for flt in cam.objects.filters.values():
            for m_name, m_cfg in flt.mask.items():
                object_masks[m_name] = {
                    "enabled": m_cfg.enabled,
                    "enabled_in_config": m_cfg.enabled_in_config,
                }
        zones = {
            z_name: {
                "enabled": z_cfg.enabled,
                "enabled_in_config": z_cfg.enabled_in_config,
            }
            for z_name, z_cfg in cam.zones.items()
        }
        triggers = {
            t_name: {
                "friendly_name": t_cfg.friendly_name,
                "actions": [
                    a.value if hasattr(a, "value") else str(a) for a in t_cfg.actions
                ],
            }
            for t_name, t_cfg in cam.semantic_search.triggers.items()
        }

        model_hash: str | None = None
        model_type: str | None = None
        detector_type: str | None = None
        try:
            cam_model = config.model_for_camera(name)
            model_hash = cam_model.model_hash
            model_type = (
                cam_model.model_type.value
                if hasattr(cam_model.model_type, "value")
                else str(cam_model.model_type)
            )
            devs = config.devices_for_model(cam_model)
            if devs:
                detector_type = devs[0].detector
        except Exception:
            pass

        cameras[name] = {
            "enabled": cam.enabled,
            "enabled_in_config": cam.enabled_in_config,
            "friendly_name": cam.friendly_name,
            "detect_enabled": cam.detect.enabled,
            "record": {
                "enabled": cam.record.enabled,
                "enabled_in_config": cam.record.enabled_in_config,
            },
            "snapshots_enabled": cam.snapshots.enabled,
            "audio": {
                "enabled": cam.audio.enabled,
                "enabled_in_config": cam.audio.enabled_in_config,
            },
            "audio_transcription": {
                "enabled": cam.audio_transcription.live_enabled,
                "enabled_in_config": cam.audio_transcription.enabled_in_config,
            },
            "motion_enabled": cam.motion.enabled,
            "motion_improve_contrast": cam.motion.improve_contrast,
            "motion_threshold": int(cam.motion.threshold),
            "motion_contour_area": int(cam.motion.contour_area),
            "ptz_autotracker": {
                "enabled": cam.onvif.autotracking.enabled,
                "enabled_in_config": cam.onvif.autotracking.enabled_in_config,
            },
            "birdseye_enabled": cam.birdseye.enabled,
            "birdseye_mode": cam.birdseye.mode.value
            if hasattr(cam.birdseye.mode, "value")
            else str(cam.birdseye.mode),
            "review_alerts": {
                "enabled": cam.review.alerts.enabled,
                "enabled_in_config": cam.review.alerts.enabled_in_config,
            },
            "review_detections": {
                "enabled": cam.review.detections.enabled,
                "enabled_in_config": cam.review.detections.enabled_in_config,
            },
            "object_descriptions": {
                "enabled": cam.objects.genai.enabled,
                "enabled_in_config": cam.objects.genai.enabled_in_config,
            },
            "review_descriptions": {
                "enabled": cam.review.genai.enabled,
                "enabled_in_config": cam.review.genai.enabled_in_config,
            },
            "notifications": {
                "enabled": cam.notifications.enabled,
                "enabled_in_config": cam.notifications.enabled_in_config,
            },
            "notifications_cooldown": float(cam.notifications.cooldown),
            "motion_masks": motion_masks,
            "object_masks": object_masks,
            "zones": zones,
            "triggers": triggers,
            "detect": {
                "width": cam.detect.width,
                "height": cam.detect.height,
                "fps": int(cam.detect.fps),
                "stationary_threshold": int(cam.detect.stationary.threshold or 50),
            },
            "record_retention": _serialize_record_retention(cam.record),
            "review": {
                "alerts": {
                    "enabled": cam.review.alerts.enabled,
                    "labels": list(cam.review.alerts.labels)
                    if cam.review.alerts.labels is not None
                    else None,
                    "required_zones": list(cam.review.alerts.required_zones),
                    "cutoff_time": float(cam.review.alerts.cutoff_time),
                },
                "detections": {
                    "enabled": cam.review.detections.enabled,
                    "labels": list(cam.review.detections.labels)
                    if cam.review.detections.labels is not None
                    else None,
                    "required_zones": list(cam.review.detections.required_zones),
                    "cutoff_time": float(cam.review.detections.cutoff_time),
                },
            },
            "snapshots_retain": {
                "default": float(cam.snapshots.retain.default),
                "objects": {
                    k: float(v) for k, v in cam.snapshots.retain.objects.items()
                },
            },
            "model_hash": model_hash,
            "model_type": model_type,
            "detector_type": detector_type,
            "live_streams": dict(cam.live.streams or {}),
            "ffmpeg_inputs": [
                {
                    "path": inp.path,
                    "roles": [
                        r.value if hasattr(r, "value") else str(r) for r in inp.roles
                    ],
                }
                for inp in cam.ffmpeg.inputs
            ],
            "snapshots_bounding_box": bool(cam.snapshots.bounding_box),
            "snapshots_crop": bool(cam.snapshots.crop),
            "snapshots_timestamp": bool(cam.snapshots.timestamp),
            "snapshots_quality": int(cam.snapshots.quality),
            "snapshots_height": cam.snapshots.height,
            "review_genai_enabled": bool(cam.review.genai.enabled),
            "object_genai_enabled": bool(cam.objects.genai.enabled),
        }

    users: dict[str, dict[str, Any]] = {}
    try:
        for user in User.select():
            tokens = []
            for tok in user.notification_tokens or []:
                if (
                    isinstance(tok, dict)
                    and isinstance(tok.get("endpoint"), str)
                    and isinstance(tok.get("keys"), dict)
                    and isinstance(tok["keys"].get("p256dh"), str)
                    and isinstance(tok["keys"].get("auth"), str)
                ):
                    tokens.append(
                        {
                            "endpoint": tok["endpoint"],
                            "keys": {
                                "p256dh": tok["keys"]["p256dh"],
                                "auth": tok["keys"]["auth"],
                            },
                        }
                    )
            users[user.username] = {
                "role": user.role or "viewer",
                "tokens": tokens,
            }
    except Exception:
        logger.debug("Skipping User push token load before DB ready")

    ttl_raw = (
        config.notifications.ttl.value
        if hasattr(config.notifications.ttl, "value")
        else str(config.notifications.ttl)
    )
    config_dir = os.path.dirname(find_config_file()) or CONFIG_DIR

    all_attributes: list[str] = []
    for attr_list in config.model.all_attributes_map.values():
        for a in attr_list:
            if a not in all_attributes:
                all_attributes.append(a)

    custom_attribute_models: list[str] = [
        m_name
        for m_name, m_cfg in config.classification.custom.items()
        if m_cfg.object_config is not None
        and getattr(m_cfg.object_config, "classification_type", None) == "attribute"
    ]

    detectors_info: list[dict[str, Any]] = []
    try:
        for idx, (det_name, det_cfg) in enumerate(config.detectors.items()):
            detectors_info.append(
                {
                    "name": det_name,
                    "index": idx,
                    "detector_type": str(getattr(det_cfg, "type", "")),
                }
            )
    except Exception:
        pass

    custom_classifications: dict[str, dict[str, Any]] = {}
    for m_name, m_cfg in config.classification.custom.items():
        obj_cfg = getattr(m_cfg, "object_config", None)
        custom_classifications[m_name] = {
            "enabled": bool(getattr(m_cfg, "enabled", True)),
            "name": getattr(m_cfg, "name", m_name),
            "classification_type": str(
                getattr(obj_cfg, "classification_type", "state") if obj_cfg else "state"
            ),
            "objects": list(getattr(obj_cfg, "objects", []) or []) if obj_cfg else [],
            "threshold": float(getattr(m_cfg, "threshold", 0.8)),
        }

    full_config_json: dict[str, Any] | None = None
    try:
        full_config_json = config.model_dump(
            mode="json", warnings="none", exclude_none=False
        )
    except Exception:
        logger.debug("Could not serialize full_config_json for frigate-core")

    schema_json: dict[str, Any] | None = None
    try:
        schema_json = FrigateConfig.model_json_schema()
    except Exception:
        logger.debug("Could not build config_schema_json for frigate-core")

    role_map = getattr(config.proxy.header_map, "role_map", None) or {}
    restream_streams: dict[str, Any] = {}
    if getattr(config, "restream", None) and getattr(config.restream, "streams", None):
        restream_streams = dict(config.restream.streams)

    return {
        "ws_bind": "127.0.0.1:5002",
        "api_bind": os.environ.get("FRIGATE_CORE_API_BIND", "127.0.0.1:5003"),
        "python_api_url": os.environ.get(
            "FRIGATE_PYTHON_API_URL", "http://127.0.0.1:5001"
        ),
        "mqtt": {
            "enabled": config.mqtt.enabled,
            "host": config.mqtt.host or "",
            "port": int(config.mqtt.port),
            "topic_prefix": config.mqtt.topic_prefix,
            "client_id": config.mqtt.client_id,
            "user": config.mqtt.user,
            "password": config.mqtt.password,
            "tls_ca_certs": config.mqtt.tls_ca_certs,
            "tls_client_cert": config.mqtt.tls_client_cert,
            "tls_client_key": config.mqtt.tls_client_key,
            "tls_insecure": bool(config.mqtt.tls_insecure),
            "qos": int(config.mqtt.qos),
            "stats_interval": int(config.mqtt.stats_interval),
        },
        "auth": {
            "enabled": bool(config.auth.enabled),
            "reset_admin_password": bool(config.auth.reset_admin_password),
            "admin_first_time_login": bool(
                getattr(config.auth, "admin_first_time_login", False)
            ),
            "cookie_name": str(config.auth.cookie_name),
            "cookie_secure": bool(config.auth.cookie_secure),
            "session_length": int(config.auth.session_length),
            "refresh_time": int(config.auth.refresh_time),
            "failed_login_rate_limit": config.auth.failed_login_rate_limit,
            "trusted_proxies": list(config.auth.trusted_proxies or []),
            "hash_iterations": int(config.auth.hash_iterations),
            "roles": {
                role: list(cams) for role, cams in (config.auth.roles or {}).items()
            },
            "proxy_separator": config.proxy.separator,
        },
        "proxy": {
            "auth_secret": config.proxy.auth_secret,
            "default_role": str(config.proxy.default_role),
            "separator": str(config.proxy.separator),
            "header_map_user": config.proxy.header_map.user,
            "header_map_role": config.proxy.header_map.role,
            "header_map_role_map": {k: list(v) for k, v in role_map.items()},
        },
        "notifications": {
            "enabled": config.notifications.enabled,
            "enabled_in_config": config.notifications.enabled_in_config,
            "email": config.notifications.email,
            "cooldown": float(config.notifications.cooldown),
            "ttl_seconds": NOTIFICATION_TTL_MAP.get(ttl_raw, 0),
            "vapid_pem_path": os.path.join(CONFIG_DIR, "notifications.pem"),
            "users": users,
        },
        "cameras": cameras,
        "active_profile": config.active_profile,
        "runtime_state_path": os.path.join(config_dir, ".runtime_state.json"),
        "config_dir": config_dir,
        "base_dir": BASE_DIR,
        "database_path": config.database.path,
        "clips_dir": CLIPS_DIR,
        "thumb_dir": THUMB_DIR,
        "record_dir": RECORD_DIR,
        "export_dir": EXPORT_DIR,
        "trigger_dir": TRIGGER_DIR,
        "face_dir": FACE_DIR,
        "model_cache_dir": MODEL_CACHE_DIR,
        "install_dir": INSTALL_DIR,
        "cache_dir": CACHE_DIR,
        "safe_mode": bool(config.safe_mode),
        "version": VERSION,
        "internal_port": int(getattr(config.networking.listen, "internal", 5000)),
        "ui_timezone": getattr(config.ui, "timezone", None),
        "record_retention": _serialize_record_retention(config.record),
        "snapshots_retain": {
            "default": float(config.snapshots.retain.default),
            "objects": {
                k: float(v) for k, v in config.snapshots.retain.objects.items()
            },
        },
        "all_attributes": all_attributes,
        "custom_attribute_models": custom_attribute_models,
        "custom_classifications": custom_classifications,
        "detectors": detectors_info,
        "telemetry": {
            "version_check": bool(config.telemetry.version_check),
            "amd_gpu_stats": bool(config.telemetry.stats.amd_gpu_stats),
            "network_bandwidth": bool(config.telemetry.stats.network_bandwidth),
            "gpu_demanded": True,
        },
        "birdseye_enabled": bool(config.birdseye.enabled),
        "birdseye_restream": bool(config.birdseye.restream),
        "semantic_search_enabled": bool(config.semantic_search.enabled),
        "face_recognition_enabled": bool(config.face_recognition.enabled),
        "lpr_enabled": bool(config.lpr.enabled),
        "lpr_dedicated": any(
            c.type.value == "lpr" if hasattr(c.type, "value") else str(c.type) == "lpr"
            for c in config.cameras.values()
        ),
        "audio_transcription_enabled": bool(config.audio_transcription.enabled),
        "restream_streams": restream_streams,
        "full_config_json": full_config_json,
        "config_schema_json": schema_json,
    }


class CoreCommsClient(Communicator):
    """Communicator delegating MQTT, WebSocket, and WebPush to frigate-core."""

    def __init__(
        self,
        config: FrigateConfig,
        endpoint: str = CORE_COMMS_ENDPOINT,
    ) -> None:
        self.config = config
        self.endpoint = endpoint
        self._lock = threading.Lock()
        self._ctx = zmq.Context()
        self._sock: zmq.Socket | None = None
        self._connect()

    def _connect(self) -> None:
        if self._sock is not None:
            self._sock.close(linger=0)
        sock = self._ctx.socket(zmq.REQ)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVTIMEO, 5000)
        sock.setsockopt(zmq.SNDTIMEO, 5000)
        sock.connect(self.endpoint)
        self._sock = sock

    def _rpc(self, op: str, data: Any) -> dict[str, Any] | None:
        with self._lock:
            if self._sock is None:
                self._connect()
            assert self._sock is not None
            try:
                self._sock.send_string(json.dumps([op, data]))
                raw = self._sock.recv_string()
                parsed = json.loads(raw)
                return parsed if isinstance(parsed, dict) else None
            except zmq.ZMQError, ValueError:
                self._connect()
                return None

    @classmethod
    def probe(cls, endpoint: str = CORE_COMMS_ENDPOINT) -> bool:
        """Return True if a frigate-core service responds on `endpoint`."""
        ctx = zmq.Context()
        sock = ctx.socket(zmq.REQ)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVTIMEO, 500)
        sock.setsockopt(zmq.SNDTIMEO, 500)
        try:
            sock.connect(endpoint)
            sock.send_string(json.dumps(["ping", {}]))
            raw = sock.recv_string()
            return bool(json.loads(raw).get("ok"))
        except zmq.ZMQError, ValueError:
            return False
        finally:
            sock.close(linger=0)
            ctx.term()

    def configure(self, config: FrigateConfig | None = None) -> None:
        if config is not None:
            self.config = config
        self._rpc("configure", build_core_config(self.config))

    def update_snapshot(self, kind: str, data: Any) -> None:
        self._rpc("update_snapshot", {"kind": kind, "data": data})

    def suspend_notifications(self, camera: str, duration: int) -> int:
        resp = self._rpc("webpush_suspend", {"camera": camera, "duration": duration})
        if resp and isinstance(resp.get("suspended_until"), int):
            return int(resp["suspended_until"])
        return 0

    def db_init(self, run_vacuum_check: bool = True) -> bool:
        resp = self._rpc("db_init", {"run_vacuum_check": run_vacuum_check})
        return bool(resp and resp.get("ok"))

    def start_bookkeeping(self, run_vacuum_check: bool = False) -> bool:
        resp = self._rpc("start_bookkeeping", {"run_vacuum_check": run_vacuum_check})
        return bool(resp and resp.get("ok"))

    def stop_before_recording_flush(self) -> None:
        self._rpc("stop_before_recording_flush", {})

    def flush_recordings_and_stop(self) -> None:
        self._rpc("flush_recordings_and_stop", {})

    def send_segment_report(self, report: dict[str, Any]) -> None:
        self._rpc("segment_report", report)

    def db_insert_preview(self, preview: dict[str, Any]) -> None:
        self._rpc("db_insert_preview", preview)

    def db_delete_embeddings(self, table: str, ids: list[str]) -> None:
        if ids:
            self._rpc("db_delete_embeddings", {"table": table, "ids": ids})

    def get_latest_stats(self) -> dict[str, Any]:
        resp = self._rpc("get_latest_stats", {})
        if resp and isinstance(resp.get("stats"), dict):
            return resp["stats"]
        return {}

    def get_stats_history(self, keys: list[str] | None = None) -> list[dict[str, Any]]:
        resp = self._rpc("get_stats_history", {"keys": keys or []})
        if resp and isinstance(resp.get("history"), list):
            return resp["history"]
        return []

    def get_camera_storage_usages(self) -> dict[str, Any]:
        resp = self._rpc("get_camera_storage_usages", {})
        if resp and isinstance(resp.get("usages"), dict):
            return resp["usages"]
        return {}

    def update_genai_stats(self, stats: dict[str, float]) -> None:
        self._rpc("update_genai_stats", stats)

    def publish(self, topic: str, payload: Any, retain: bool = False) -> None:
        self._send_publish(topic, payload, retain=retain, local_only=False)

    def publish_local(self, topic: str, payload: Any) -> None:
        self._send_publish(topic, payload, retain=False, local_only=True)

    def _send_publish(
        self, topic: str, payload: Any, *, retain: bool, local_only: bool
    ) -> None:
        binary = isinstance(payload, (bytes, bytearray))
        wire_payload: Any = (
            base64.b64encode(bytes(payload)).decode("ascii") if binary else payload
        )
        self._rpc(
            "publish",
            {
                "topic": topic,
                "payload": wire_payload,
                "retain": retain,
                "binary": binary,
                "local_only": local_only,
            },
        )

    def subscribe(self, receiver: Callable) -> None:
        # Inbound commands arrive from frigate-core via InterProcessCommunicator
        pass

    def stop(self) -> None:
        with self._lock:
            if self._sock is not None:
                self._sock.close(linger=0)
                self._sock = None
            self._ctx.term()


class CoreStatsProxy:
    """Thin StatsEmitter proxy backed by frigate-core (until Step 1.4 moves HTTP API)."""

    def __init__(self, core_client: CoreCommsClient, config: FrigateConfig) -> None:
        self.core_client = core_client
        self.config = config

    def get_latest_stats(self) -> dict[str, Any]:
        return self.core_client.get_latest_stats()

    def get_stats_history(self, keys: list[str] | None = None) -> list[dict[str, Any]]:
        return self.core_client.get_stats_history(keys)

    def join(self) -> None:
        pass


class CoreStorageProxy:
    """Thin StorageMaintainer proxy backed by frigate-core (until Step 1.4 moves HTTP API)."""

    def __init__(self, core_client: CoreCommsClient) -> None:
        self.core_client = core_client

    def calculate_camera_usages(self) -> dict[str, Any]:
        return self.core_client.get_camera_storage_usages()

    def join(self) -> None:
        pass
