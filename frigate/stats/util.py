"""Utilities for stats."""

import logging
import re
import shutil
import time
from json import JSONDecodeError
from multiprocessing.managers import DictProxy
from typing import TYPE_CHECKING, Any

import httpx

from frigate.config import FrigateConfig
from frigate.const import CACHE_DIR, CLIPS_DIR, RECORD_DIR
from frigate.data_processing.types import DataProcessorMetrics
from frigate.object_detection.base import ObjectDetectProcess
from frigate.stats.hardware import HardwareStats
from frigate.types import StatsTrackingTypes
from frigate.util.services import (
    calculate_shm_requirements,
    get_bandwidth_stats,
    get_fs_type,
)
from frigate.version import VERSION

if TYPE_CHECKING:
    from frigate.storage import StorageMaintainer

logger = logging.getLogger(__name__)


def get_latest_version(config: FrigateConfig) -> str:
    if not config.telemetry.version_check:
        return "disabled"

    try:
        request = httpx.get(
            "https://api.github.com/repos/blakeblackshear/frigate/releases/latest",
            timeout=10,
            follow_redirects=True,
        )
        response = request.json()
    except httpx.HTTPError, JSONDecodeError:
        return "unknown"

    if not request.is_error and response and "tag_name" in response:
        return str(response.get("tag_name").replace("v", ""))
    else:
        return "unknown"


def _version_tuple(value: str) -> tuple[int, int, int] | None:
    match = re.match(r"^(\d+)\.(\d+)\.(\d+)", value or "")

    if match is None:
        return None

    return int(match.group(1)), int(match.group(2)), int(match.group(3))


# a build's git hash suffix is not a prerelease marker
PRERELEASE_PATTERN = re.compile(r"^\d+\.\d+\.\d+-(?:beta|rc)", re.IGNORECASE)


def _is_prerelease(value: str) -> bool:
    return PRERELEASE_PATTERN.match(value or "") is not None


def is_newer_version(current: str, latest: str) -> bool:
    """Whether latest is a release newer than the running version.

    Build suffixes after the third number are ignored, and a value that does
    not parse (disabled, unknown) is never newer. A prerelease is behind the
    final release of the same number, so 0.19.0-beta2 is behind 0.19.0.
    """
    current_tuple = _version_tuple(current)
    latest_tuple = _version_tuple(latest)

    if current_tuple is None or latest_tuple is None:
        return False

    if current_tuple == latest_tuple:
        return _is_prerelease(current) and not _is_prerelease(latest)

    return latest_tuple > current_tuple


def stats_init(
    config: FrigateConfig,
    camera_metrics: DictProxy,
    embeddings_metrics: DataProcessorMetrics | None,
    detectors: dict[str, ObjectDetectProcess],
    processes: dict[str, int],
    storage_maintainer: StorageMaintainer | None = None,
    embeddings_stats_reader: Any = None,
) -> StatsTrackingTypes:
    stats_tracking: StatsTrackingTypes = {
        "camera_metrics": camera_metrics,
        "embeddings_metrics": embeddings_metrics,
        "embeddings_stats_reader": embeddings_stats_reader,
        "detectors": detectors,
        "started": int(time.time()),
        "latest_frigate_version": get_latest_version(config),
        "last_updated": int(time.time()),
        "processes": processes,
        "storage_maintainer": storage_maintainer,
    }
    return stats_tracking


def _monotonic_to_wall(timestamp: float) -> float:
    """Convert a monotonic timestamp to wall clock time, keeping 0 as unset."""
    if timestamp <= 0:
        return 0.0

    return time.time() - (time.monotonic() - timestamp)


def get_detector_stats(
    stats_tracking: StatsTrackingTypes,
) -> dict[str, dict[str, Any]]:
    """Get stats for all detectors."""
    detector_stats: dict[str, dict[str, Any]] = {}

    for name, detector in stats_tracking["detectors"].items():
        detector_stats[name] = {
            "inference_speed": round(detector.avg_inference_speed * 1000, 2),
            "detection_start": _monotonic_to_wall(detector.detection_start),
            "pid": detector.pid,
        }

    return detector_stats


def embeddings_stats(
    config: FrigateConfig,
    embeddings_metrics: DataProcessorMetrics | None,
    rust_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Enrichment speed metrics plus the device each enrichment loaded on."""
    stats: dict[str, Any] = {}

    if rust_stats:
        if config.semantic_search.enabled:
            stats.update(
                {
                    "image_embedding_speed": round(
                        float(rust_stats.get("image_embedding_speed", 0.0)) * 1000, 2
                    ),
                    "image_embedding": round(
                        float(rust_stats.get("image_embedding", 0.0)), 2
                    ),
                    "text_embedding_speed": round(
                        float(rust_stats.get("text_embedding_speed", 0.0)) * 1000, 2
                    ),
                    "text_embedding": round(
                        float(rust_stats.get("text_embedding", 0.0)), 2
                    ),
                }
            )
        if config.face_recognition.enabled:
            stats["face_recognition_speed"] = round(
                float(rust_stats.get("face_recognition_speed", 0.0)) * 1000, 2
            )
            stats["face_recognition"] = round(
                float(rust_stats.get("face_recognition", 0.0)), 2
            )
        if config.lpr.enabled:
            stats["plate_recognition_speed"] = round(
                float(rust_stats.get("plate_recognition_speed", 0.0)) * 1000, 2
            )
            stats["plate_recognition"] = round(
                float(rust_stats.get("plate_recognition", 0.0)), 2
            )
            if float(rust_stats.get("yolov9_plate_detection", 0.0)) > 0.0:
                stats["yolov9_plate_detection_speed"] = round(
                    float(rust_stats.get("yolov9_plate_detection_speed", 0.0)) * 1000,
                    2,
                )
                stats["yolov9_plate_detection"] = round(
                    float(rust_stats.get("yolov9_plate_detection", 0.0)), 2
                )
        speeds = rust_stats.get("classification_speeds") or {}
        cps = rust_stats.get("classification_cps") or {}
        for key, speed in speeds.items():
            stats[f"{key}_classification_speed"] = round(float(speed) * 1000, 2)
            stats[f"{key}_classification_events_per_second"] = round(
                float(cps.get(key, 0.0)), 2
            )
        devices = rust_stats.get("devices") or {}
        if devices:
            stats["devices"] = dict(devices)
        if embeddings_metrics is not None:
            if embeddings_metrics.review_desc_speed.value > 0.0:
                stats["review_description_speed"] = round(
                    embeddings_metrics.review_desc_speed.value * 1000, 2
                )
                stats["review_description_events_per_second"] = round(
                    embeddings_metrics.review_desc_dps.value, 2
                )
            if embeddings_metrics.object_desc_speed.value > 0.0:
                stats["object_description_speed"] = round(
                    embeddings_metrics.object_desc_speed.value * 1000, 2
                )
                stats["object_description_events_per_second"] = round(
                    embeddings_metrics.object_desc_dps.value, 2
                )
        return stats

    if not embeddings_metrics:
        return stats

    # Add metrics based on what's enabled
    if config.semantic_search.enabled:
        stats.update(
            {
                "image_embedding_speed": round(
                    embeddings_metrics.image_embeddings_speed.value * 1000, 2
                ),
                "image_embedding": round(
                    embeddings_metrics.image_embeddings_eps.value, 2
                ),
                "text_embedding_speed": round(
                    embeddings_metrics.text_embeddings_speed.value * 1000, 2
                ),
                "text_embedding": round(
                    embeddings_metrics.text_embeddings_eps.value, 2
                ),
            }
        )

    if config.face_recognition.enabled:
        stats["face_recognition_speed"] = round(
            embeddings_metrics.face_rec_speed.value * 1000, 2
        )
        stats["face_recognition"] = round(embeddings_metrics.face_rec_fps.value, 2)

    if config.lpr.enabled:
        stats["plate_recognition_speed"] = round(
            embeddings_metrics.alpr_speed.value * 1000, 2
        )
        stats["plate_recognition"] = round(embeddings_metrics.alpr_pps.value, 2)

        if embeddings_metrics.yolov9_lpr_pps.value > 0.0:
            stats["yolov9_plate_detection_speed"] = round(
                embeddings_metrics.yolov9_lpr_speed.value * 1000, 2
            )
            stats["yolov9_plate_detection"] = round(
                embeddings_metrics.yolov9_lpr_pps.value, 2
            )

    if embeddings_metrics.review_desc_speed.value > 0.0:
        stats["review_description_speed"] = round(
            embeddings_metrics.review_desc_speed.value * 1000, 2
        )
        stats["review_description_events_per_second"] = round(
            embeddings_metrics.review_desc_dps.value, 2
        )

    if embeddings_metrics.object_desc_speed.value > 0.0:
        stats["object_description_speed"] = round(
            embeddings_metrics.object_desc_speed.value * 1000, 2
        )
        stats["object_description_events_per_second"] = round(
            embeddings_metrics.object_desc_dps.value, 2
        )

    speeds = embeddings_metrics.classification_speeds.copy()
    cps = embeddings_metrics.classification_cps.copy()

    for key, speed in speeds.items():
        stats[f"{key}_classification_speed"] = round(speed * 1000, 2)
        stats[f"{key}_classification_events_per_second"] = round(cps.get(key, 0.0), 2)

    devices = dict(embeddings_metrics.runtime_devices)

    if devices:
        stats["devices"] = devices

    return stats


def frame_percent(fps: float, camera_fps: float, enabled: bool) -> float:
    """Share of a camera's frames, in percent, that a rate such as skipped_fps represents.

    camera_fps counts every frame read from the camera. A disabled camera keeps
    its last readings, so it reports zero.
    """
    if not enabled or camera_fps <= 0:
        return 0.0

    return round(fps / camera_fps * 100, 1)


def get_stream_server_pid(cpu_usages: dict[str, dict[str, Any]]) -> int | None:
    """Find the pid of the stream server in the cpu usages.

    The camera session does the work, so it is preferred to the HTTP server
    that runs it (`frigate-stream serve`).
    """
    found: int | None = None

    for pid, usage in cpu_usages.items():
        args = usage.get("cmdline", "").split(" ")

        if not args[0].endswith("/frigate-stream"):
            continue

        if args[1:2] == ["session"]:
            return int(pid)

        found = found or int(pid)

    return found


def stats_snapshot(
    config: FrigateConfig,
    stats_tracking: StatsTrackingTypes,
    hardware_stats: HardwareStats,
) -> dict[str, Any]:
    """Get a snapshot of the current stats that are being tracked."""
    camera_metrics = stats_tracking["camera_metrics"]
    stats: dict[str, Any] = {}

    total_camera_fps = total_process_fps = total_skipped_fps = total_dropped_fps = 0
    total_detection_fps = 0

    stats["cameras"] = {}
    for name, camera_stats in list(camera_metrics.items()):
        camera_config = config.cameras.get(name)
        if camera_config is None:
            continue

        total_camera_fps += camera_stats.camera_fps.value
        total_process_fps += camera_stats.process_fps.value
        total_skipped_fps += camera_stats.skipped_fps.value
        total_dropped_fps += camera_stats.dropped_fps.value
        total_detection_fps += camera_stats.detection_fps.value
        pid = camera_stats.process_pid.value if camera_stats.process_pid.value else None
        ffmpeg_pid = camera_stats.ffmpeg_pid.value if camera_stats.ffmpeg_pid else None
        capture_pid = (
            camera_stats.capture_process_pid.value
            if camera_stats.capture_process_pid.value
            else None
        )
        # Calculate connection quality based on current state
        # This is computed at stats-collection time so offline cameras
        # correctly show as unusable rather than excellent
        expected_fps = camera_config.detect.fps
        current_fps = camera_stats.camera_fps.value
        reconnects = camera_stats.reconnects_last_hour.value
        stalls = camera_stats.stalls_last_hour.value

        if current_fps < 0.1:
            quality_str = "unusable"
        elif reconnects == 0 and current_fps >= 0.9 * expected_fps and stalls < 5:
            quality_str = "excellent"
        elif reconnects <= 2 and current_fps >= 0.6 * expected_fps:
            quality_str = "fair"
        elif reconnects > 10 or current_fps < 1.0 or stalls > 100:
            quality_str = "unusable"
        else:
            quality_str = "poor"

        connection_quality = {
            "connection_quality": quality_str,
            "expected_fps": expected_fps,
            "reconnects_last_hour": reconnects,
            "stalls_last_hour": stalls,
        }

        stats["cameras"][name] = {
            "camera_fps": round(camera_stats.camera_fps.value, 2),
            "process_fps": round(camera_stats.process_fps.value, 2),
            "skipped_fps": round(camera_stats.skipped_fps.value, 2),
            "skipped_pct": frame_percent(
                camera_stats.skipped_fps.value,
                current_fps,
                config.cameras[name].enabled,
            ),
            "dropped_fps": round(camera_stats.dropped_fps.value, 2),
            "dropped_pct": frame_percent(
                camera_stats.dropped_fps.value,
                current_fps,
                config.cameras[name].enabled,
            ),
            "detection_fps": round(camera_stats.detection_fps.value, 2),
            "detection_enabled": camera_config.detect.enabled,
            # the detector process that tracks the camera
            "pid": pid,
            # the camera's tracker thread in it, as cpu_usages formats cpu
            "detect_cpu": str(round(camera_stats.detect_cpu.value, 1)),
            "capture_pid": capture_pid,
            # the stream server process, shared by all cameras
            "ffmpeg_pid": ffmpeg_pid,
            # the camera's own threads in it, as cpu_usages formats cpu
            "ffmpeg_cpu": str(round(camera_stats.stream_cpu.value, 1)),
            "audio_rms": round(camera_stats.audio_rms.value, 4),
            "audio_dBFS": round(camera_stats.audio_dBFS.value, 4),
            **connection_quality,
        }

    stats["detectors"] = get_detector_stats(stats_tracking)
    stats["camera_fps"] = round(total_camera_fps, 2)
    stats["process_fps"] = round(total_process_fps, 2)
    stats["skipped_fps"] = round(total_skipped_fps, 2)
    stats["dropped_fps"] = round(total_dropped_fps, 2)
    stats["detection_fps"] = round(total_detection_fps, 2)

    stats_reader = stats_tracking.get("embeddings_stats_reader")
    rust_emb_stats = stats_reader() if callable(stats_reader) else None
    stats["embeddings"] = embeddings_stats(
        config,
        stats_tracking.get("embeddings_metrics"),
        rust_stats=rust_emb_stats,
    )

    hardware_stats.update_stats(stats)

    if config.telemetry.stats.network_bandwidth:
        bandwidth_stats = get_bandwidth_stats(config)

        if bandwidth_stats:
            stats["bandwidth_usages"] = bandwidth_stats

    storage_maintainer = stats_tracking.get("storage_maintainer")

    stats["service"] = {
        "uptime": (int(time.time()) - stats_tracking["started"]),
        "version": VERSION,
        "latest_version": stats_tracking["latest_frigate_version"],
        "storage": {},
        "last_updated": int(time.time()),
        "retention_unmet": bool(
            storage_maintainer and storage_maintainer.retention_unmet
        ),
    }

    for path in [RECORD_DIR, CLIPS_DIR, CACHE_DIR]:
        try:
            storage_stats = shutil.disk_usage(path)
        except FileNotFoundError, OSError:
            stats["service"]["storage"][path] = {}
            continue

        stats["service"]["storage"][path] = {
            "total": round(storage_stats.total / pow(2, 20), 1),
            "used": round(storage_stats.used / pow(2, 20), 1),
            "free": round(storage_stats.free / pow(2, 20), 1),
            "mount_type": get_fs_type(path),
        }

    stats["service"]["storage"]["/dev/shm"] = calculate_shm_requirements(config)

    cpu_usages = stats.get("cpu_usages", {})

    # the stream server's pid changes when it is restarted
    stream_server_pid = get_stream_server_pid(cpu_usages)

    if stream_server_pid is not None:
        stats_tracking["processes"]["stream_server"] = stream_server_pid

    stats["processes"] = {}
    for name, pid in stats_tracking["processes"].items():
        stats["processes"][name] = {
            "pid": pid,
        }

    # Embed cpu/mem stats into detectors, cameras, and processes
    # so history consumers don't need the full cpu_usages dict

    for det_stats in stats["detectors"].values():
        pid_str = str(det_stats.get("pid", ""))
        usage = cpu_usages.get(pid_str, {})
        det_stats["cpu"] = usage.get("cpu")
        det_stats["mem"] = usage.get("mem")

    for cam_stats in stats["cameras"].values():
        pid_str = str(cam_stats.get("capture_pid", ""))
        cam_stats["capture_cpu"] = cpu_usages.get(pid_str, {}).get("cpu")

    for proc_stats in stats["processes"].values():
        pid_str = str(proc_stats.get("pid", ""))
        usage = cpu_usages.get(pid_str, {})
        proc_stats["cpu"] = usage.get("cpu")
        proc_stats["mem"] = usage.get("mem")

    return stats
