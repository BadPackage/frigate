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
from frigate.const import CACHE_DIR, CONFIG_DIR
from frigate.models import User
from frigate.util.config import find_config_file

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

    return {
        "ws_bind": "127.0.0.1:5002",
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
        },
        "auth": {
            "roles": {
                role: list(cams) for role, cams in (config.auth.roles or {}).items()
            },
            "proxy_separator": config.proxy.separator,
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
