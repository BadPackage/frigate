"""Keeps a camera running in the stream server and reports its health.

The stream server connects, decodes and records on its own; the watchdog
tells it what to run for the camera, follows config changes, publishes the
detect and record status, keeps the camera's metrics, and has the server
reconnect a stream that stopped producing frames or valid segments.
"""

import logging
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from multiprocessing.synchronize import Event as MpEvent
from typing import Any

from frigate.camera import CameraMetrics
from frigate.comms.inter_process import InterProcessRequestor
from frigate.comms.recordings_updater import (
    RecordingsDataSubscriber,
    RecordingsDataTypeEnum,
)
from frigate.config import CameraConfig
from frigate.config.camera.updater import (
    CameraConfigUpdateEnum,
    CameraConfigUpdateSubscriber,
)
from frigate.const import (
    RECORD_STREAM_TYPES,
    STREAM_TYPE_MAIN,
    STREAM_TYPE_SUB,
    STREAM_TYPE_TO_ROLE,
)
from frigate.util.builtin import get_record_segment_time
from frigate.video.stream_server import StreamServer

RECORD_GRACE_SECONDS = 90

# a camera that delivers no frame for this long is offline and reconnected
NO_FRAMES_TIMEOUT = 20
# seconds without frames before detect is reported offline
DETECT_OFFLINE_GRACE = 3


@dataclass
class RoleStatus:
    """Publishes a role's status when it changes or the resend interval elapses."""

    requestor: InterProcessRequestor
    topic: str
    resend_interval: float
    last_status: str | None = None
    last_update_time: float = 0.0

    def send(self, status: str, now: float) -> None:
        """Publish a changed status or resend it after the configured interval."""
        if (
            status != self.last_status
            or (now - self.last_update_time) >= self.resend_interval
        ):
            self.requestor.send_data(self.topic, status)
            self.last_status = status
            self.last_update_time = now


class CameraWatchdog(threading.Thread):
    def __init__(
        self,
        config: CameraConfig,
        server: StreamServer,
        shm_frame_count: int,
        camera_metrics: CameraMetrics,
        stop_event: MpEvent,
    ) -> None:
        super().__init__(name=f"watchdog:{config.name}", daemon=True)
        self.logger = logging.getLogger(f"watchdog.{config.name}")
        # config updates are applied to this copy, as they were in the old
        # capture process, so they're seen here as changes
        self.config = config.model_copy(deep=True)
        self.server = server
        self.shm_frame_count = shm_frame_count
        self.camera_metrics = camera_metrics
        self.stop_event = stop_event
        self.sleeptime = self.config.ffmpeg.retry_interval
        # the frame time from the server is wall clock, so track the
        # monotonic time it last changed for the no frames check
        self.last_frame_value = 0.0
        self.last_frame_change = time.monotonic()
        self.detect_offline_since: float | None = None

        self.config_subscriber = CameraConfigUpdateSubscriber(
            None,
            {self.config.name: self.config},
            [
                CameraConfigUpdateEnum.audio,
                CameraConfigUpdateEnum.audio_transcription,
                CameraConfigUpdateEnum.enabled,
                CameraConfigUpdateEnum.ffmpeg,
                CameraConfigUpdateEnum.record,
            ],
        )
        self.requestor = InterProcessRequestor()
        self.was_enabled = self.config.enabled
        self.was_record_enabled_in_config = self.config.record.enabled_in_config
        self.was_record_sub_enabled = self.config.record.sub.enabled

        self.segment_subscriber = RecordingsDataSubscriber(RecordingsDataTypeEnum.all)
        self.latest_valid_segment_time: dict[str, float] = defaultdict(float)
        self.latest_invalid_segment_time: dict[str, float] = defaultdict(float)
        self.latest_cache_segment_time: dict[str, float] = defaultdict(float)
        self.record_enable_time: datetime | None = None
        self.stream_grace_until: dict[str, datetime] = {}

        # `valid` segments are published with the segment's start time, so the
        # gap between consecutive publishes can reach 2 * segment_time. Pad the
        # staleness threshold so it's never tighter than that worst case.
        self.record_stale_threshold: dict[str, int] = {
            stream_type: max(
                120, 2 * get_record_segment_time(self.config, stream_type) + 30
            )
            for stream_type in RECORD_STREAM_TYPES
        }

        # Stall tracking (based on last processed frame)
        self._stall_timestamps: deque[float] = deque()
        self._stall_active: bool = False

        # Status caching to reduce message volume
        self.detect_status = self._role_status("detect")
        self.record_status = {
            stream_type: self._role_status(role)
            for stream_type, role in STREAM_TYPE_TO_ROLE.items()
        }

    def _role_status(self, role: str) -> RoleStatus:
        return RoleStatus(
            self.requestor, f"{self.config.name}/status/{role}", self.sleeptime
        )

    def _reset_segment_times(self) -> None:
        self.latest_valid_segment_time.clear()
        self.latest_invalid_segment_time.clear()
        self.latest_cache_segment_time.clear()
        self.stream_grace_until.clear()

    def _grant_restart_grace(self, stream_types: list[str], now_utc: datetime) -> None:
        for stream_type in stream_types:
            self.stream_grace_until[stream_type] = now_utc + timedelta(
                seconds=RECORD_GRACE_SECONDS
            )

    def _stream_staleness(self, stream_type: str, now_utc: datetime) -> str | None:
        """Return why the stream's segments are stale, or None if they're healthy."""
        # the server needs time to cut a first segment after recording is
        # enabled and after a reconnect, per stream
        in_grace_period = (
            self.record_enable_time is not None
            and (now_utc - self.record_enable_time)
            < timedelta(seconds=RECORD_GRACE_SECONDS)
        ) or now_utc < self.stream_grace_until.get(stream_type, now_utc)

        if in_grace_period:
            return None

        latest_cache = self.latest_cache_segment_time[stream_type]
        latest_valid = self.latest_valid_segment_time[stream_type]
        latest_invalid = self.latest_invalid_segment_time[stream_type]

        def as_dt(timestamp: float) -> datetime:
            if timestamp > 0:
                return datetime.fromtimestamp(timestamp, tz=UTC)

            return now_utc - timedelta(seconds=1)

        stale_window = timedelta(seconds=self.record_stale_threshold[stream_type])

        if now_utc > (as_dt(latest_cache) + stale_window):
            return "No new recording segments were created"

        if now_utc > (as_dt(latest_valid) + stale_window):
            return "No new valid recording segments were created"

        if (
            latest_invalid > 0
            and now_utc > (as_dt(latest_invalid) + stale_window)
            and latest_valid <= latest_invalid
        ):
            return "No valid segments created since last invalid segment"

        return None

    def _no_frames_received(self, last_frame: float, now: float) -> bool:
        """Whether the server handed detection no new frame in the timeout."""
        if last_frame != self.last_frame_value:
            self.last_frame_value = last_frame
            self.last_frame_change = now
            return False

        return now - self.last_frame_change > NO_FRAMES_TIMEOUT

    def _recorded_streams(self) -> list[str]:
        """Record stream types that are currently recording."""
        return [
            stream_type
            for stream_type in RECORD_STREAM_TYPES
            if self.config.record.stream_enabled(stream_type)
            and self.server.camera_stream(
                self.config.name, STREAM_TYPE_TO_ROLE[stream_type]
            )
            is not None
        ]

    def _apply(self) -> None:
        """Tell the server what to run for the camera."""
        self.server.set_camera(
            self.config.name,
            self.config,
            self.shm_frame_count,
            self.config.enabled,
        )
        self.last_frame_change = time.monotonic()

    def _restart(self) -> None:
        """Apply a changed config, giving recording its startup grace again."""
        self._apply()
        self._reset_segment_times()
        self.record_enable_time = datetime.now().astimezone(UTC)

    def _read_segment_updates(self) -> None:
        while True:
            update = self.segment_subscriber.check_for_update(timeout=0)

            if update == (None, None):
                return

            raw_topic, payload = update

            if not raw_topic or not payload:
                continue

            topic = str(raw_topic)
            camera, stream_type, segment_time, _ = payload

            if camera != self.config.name:
                continue

            if topic.endswith(RecordingsDataTypeEnum.invalid.value):
                self.logger.warning(
                    f"Invalid recording segment detected for {camera} ({stream_type}) at {segment_time}"
                )
                self.latest_invalid_segment_time[stream_type] = segment_time
            elif topic.endswith(RecordingsDataTypeEnum.valid.value):
                self.logger.debug(
                    f"Latest valid recording segment time on {camera} ({stream_type}): {segment_time}"
                )
                self.latest_valid_segment_time[stream_type] = segment_time
            elif topic.endswith(RecordingsDataTypeEnum.latest.value):
                self.latest_cache_segment_time[stream_type] = (
                    segment_time if segment_time is not None else 0
                )

    def _update_stalls(self, camera_fps: float) -> None:
        """Count stalls from the time of the last frame detection processed."""
        now = datetime.now().timestamp()
        processed_ts = float(self.camera_metrics.detection_frame.value)

        if processed_ts <= 0:
            return

        delta = now - processed_ts
        observed_fps = camera_fps if camera_fps > 0 else self.config.detect.fps
        interval = 1.0 / max(observed_fps, 0.1)
        stall_threshold = max(2.0 * interval, 2.0)

        if delta > stall_threshold:
            if not self._stall_active:
                self._stall_timestamps.append(now)
                self._stall_active = True
        else:
            self._stall_active = False

        while self._stall_timestamps and self._stall_timestamps[0] < now - 3600:
            self._stall_timestamps.popleft()

        self.camera_metrics.stalls_last_hour.value = len(self._stall_timestamps)

    def _check_health(self, last_restart_time: float) -> float:
        """Publish the camera's status and reconnect what stopped working.

        Returns the time of the last reconnect.
        """
        name = self.config.name
        stats = self.server.stats()
        camera: dict[str, Any] = stats.get("cameras", {}).get(name, {})
        streams: dict[str, Any] = stats.get("streams", {})
        camera_fps = float(camera.get("camera_fps", 0))

        self.camera_metrics.camera_fps.value = camera_fps
        self.camera_metrics.skipped_fps.value = float(camera.get("skipped_fps", 0))
        # audio detection runs in the server, which keeps the last levels
        self.camera_metrics.audio_rms.value = float(camera.get("audio_rms", 0))
        self.camera_metrics.audio_dBFS.value = float(camera.get("audio_dBFS", 0))
        self.camera_metrics.ffmpeg_pid.value = self.server.pid or 0
        # the server is shared, so its process cpu would count every camera
        self.camera_metrics.stream_cpu.value = float(camera.get("cpu", 0))

        # monotonic so a wall clock step can't trigger or block reconnects
        now = time.monotonic()
        can_restart = now - last_restart_time >= self.sleeptime
        detect_stream = self.server.camera_stream(name, "detect")

        # the server knows within a second when frames stop; a short grace
        # keeps a hiccup from flapping the status
        if camera.get("detect_online", False):
            self.detect_offline_since = None
            self.detect_status.send("online", now)
        else:
            if self.detect_offline_since is None:
                self.detect_offline_since = now

            self.camera_metrics.camera_fps.value = 0

            if now - self.detect_offline_since >= DETECT_OFFLINE_GRACE:
                self.detect_status.send("offline", now)

        if self._no_frames_received(float(camera.get("last_frame", 0)), now):
            self.camera_metrics.camera_fps.value = 0

            if can_restart and detect_stream is not None:
                error = streams.get(detect_stream, {}).get("error")
                self.logger.info(
                    "No frames received from %s in %s seconds%s, reconnecting",
                    name,
                    NO_FRAMES_TIMEOUT,
                    f" ({error})" if error else "",
                )
                self.server.reconnect(detect_stream)
                self.last_frame_change = now
                last_restart_time = now

        if detect_stream is not None:
            self.camera_metrics.reconnects_last_hour.value = int(
                streams.get(detect_stream, {}).get("reconnects", 0)
            )

        now_utc = datetime.now().astimezone(UTC)

        for stream_type in self._recorded_streams():
            stream = self.server.camera_stream(name, STREAM_TYPE_TO_ROLE[stream_type])
            assert stream is not None
            stale_reason = self._stream_staleness(stream_type, now_utc)

            if stale_reason is None:
                online = streams.get(stream, {}).get("online", False)
                self.record_status[stream_type].send(
                    "online" if online else "offline", now
                )
            elif can_restart:
                self.logger.error(
                    f"{stale_reason} for {name} ({stream_type}) in the last {self.record_stale_threshold[stream_type]}s. Reconnecting the stream..."
                )
                self.record_status[stream_type].send("offline", now)
                self.server.reconnect(stream)
                self._grant_restart_grace([stream_type], now_utc)
                last_restart_time = now

        self._update_stalls(camera_fps)
        return last_restart_time

    def run(self) -> None:
        self._apply()

        if self.config.enabled and self.config.record.enabled:
            self.record_enable_time = datetime.now().astimezone(UTC)

        last_restart_time = time.monotonic()

        while not self.stop_event.wait(1):
            updates = self.config_subscriber.check_for_updates()

            if "ffmpeg" in updates and self.config.enabled:
                self.logger.debug(
                    "FFmpeg config updated for %s, reconnecting its streams",
                    self.config.name,
                )
                self._restart()
                last_restart_time = time.monotonic()
                continue

            if "audio" in updates or "audio_transcription" in updates:
                # the server applies audio detection and live transcription
                # without a restart
                self._apply()

            enabled = self.config.enabled

            if enabled != self.was_enabled:
                self.was_enabled = enabled

                if enabled:
                    self.logger.debug(f"Enabling camera {self.config.name}")
                    self._restart()
                else:
                    self.logger.debug(f"Disabling camera {self.config.name}")
                    self._apply()
                    self.record_enable_time = None
                    now = time.monotonic()
                    self.camera_metrics.camera_fps.value = 0
                    self.detect_status.send("disabled", now)
                    self.record_status[STREAM_TYPE_MAIN].send("disabled", now)

                    # cameras without a sub stream never get a record_sub topic
                    if self.config.record.sub.enabled:
                        self.record_status[STREAM_TYPE_SUB].send("disabled", now)

                continue

            record_enabled_in_config = self.config.record.enabled_in_config
            record_sub_enabled = self.config.record.sub.enabled

            if (
                record_enabled_in_config != self.was_record_enabled_in_config
                or record_sub_enabled != self.was_record_sub_enabled
            ):
                self.was_record_enabled_in_config = record_enabled_in_config
                self.was_record_sub_enabled = record_sub_enabled

                if enabled:
                    self.logger.debug(
                        f"Recording changed in config for {self.config.name}"
                    )
                    self._restart()
                    last_restart_time = time.monotonic()

                continue

            if not enabled:
                continue

            self._read_segment_updates()
            last_restart_time = self._check_health(last_restart_time)

        self.config_subscriber.stop()
        self.segment_subscriber.stop()
        self.requestor.stop()
