"""Tests for the camera watchdog: recording health and stream reconnects."""

import time
import unittest
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import MagicMock, patch

from frigate.config import FrigateConfig
from frigate.const import STREAM_TYPE_MAIN, STREAM_TYPE_SUB
from frigate.video.watchdog import (
    DETECT_OFFLINE_GRACE,
    NO_FRAMES_TIMEOUT,
    CameraWatchdog,
)


class FakeServer:
    """The parts of StreamServer the watchdog uses."""

    def __init__(self) -> None:
        self.pid = 1234
        self.reconnected: list[str] = []
        self.applied: list[bool] = []
        self.current_stats: dict[str, Any] = {}
        self.inputs = {
            "record": "_frigate_front_door_0",
            "detect": "_frigate_front_door_1",
            "record_sub": "_frigate_front_door_1",
        }

    def set_camera(self, name, camera, slots, enabled) -> None:
        self.applied.append(enabled)

    def camera_stream(self, name: str, role: str) -> str | None:
        return self.inputs.get(role)

    def reconnect(self, name: str) -> None:
        self.reconnected.append(name)

    def stats(self) -> dict[str, Any]:
        return self.current_stats


def build_watchdog(
    sub_enabled: bool = True, output_args: dict | None = None
) -> CameraWatchdog:
    config = FrigateConfig(
        **{
            "mqtt": {"host": "mqtt"},
            "cameras": {
                "front_door": {
                    "ffmpeg": {
                        "output_args": output_args or {},
                        "inputs": [
                            {
                                "path": "rtsp://10.0.0.1:554/video",
                                "roles": ["record"],
                            },
                            {
                                "path": "rtsp://10.0.0.1:554/video2",
                                "roles": ["detect", "record_sub"],
                            },
                        ],
                    },
                    "record": {
                        "enabled": True,
                        "sub": {"enabled": sub_enabled},
                    },
                }
            },
        }
    )
    camera_config = config.cameras["front_door"]

    with (
        patch("frigate.video.watchdog.InterProcessRequestor"),
        patch("frigate.video.watchdog.RecordingsDataSubscriber"),
        patch("frigate.video.watchdog.CameraConfigUpdateSubscriber"),
    ):
        watchdog = CameraWatchdog(
            camera_config,
            FakeServer(),  # type: ignore[arg-type]
            1,
            MagicMock(),
            MagicMock(),
        )

    watchdog.camera_metrics.detection_frame.value = 0
    return watchdog


class TestCameraWatchdogStreamHealth(unittest.TestCase):
    def test_stale_sub_does_not_mark_main_stale(self):
        watchdog = build_watchdog()
        now = datetime.now().astimezone(UTC)
        stale = (now - timedelta(hours=1)).timestamp()

        watchdog.latest_cache_segment_time[STREAM_TYPE_MAIN] = now.timestamp()
        watchdog.latest_valid_segment_time[STREAM_TYPE_MAIN] = now.timestamp()
        watchdog.latest_cache_segment_time[STREAM_TYPE_SUB] = stale
        watchdog.latest_valid_segment_time[STREAM_TYPE_SUB] = stale

        assert watchdog._stream_staleness(STREAM_TYPE_MAIN, now) is None
        assert watchdog._stream_staleness(STREAM_TYPE_SUB, now) is not None

    def test_stale_main_does_not_mark_sub_stale(self):
        watchdog = build_watchdog()
        now = datetime.now().astimezone(UTC)
        stale = (now - timedelta(hours=1)).timestamp()

        watchdog.latest_cache_segment_time[STREAM_TYPE_MAIN] = stale
        watchdog.latest_valid_segment_time[STREAM_TYPE_MAIN] = stale
        watchdog.latest_cache_segment_time[STREAM_TYPE_SUB] = now.timestamp()
        watchdog.latest_valid_segment_time[STREAM_TYPE_SUB] = now.timestamp()

        assert watchdog._stream_staleness(STREAM_TYPE_MAIN, now) is not None
        assert watchdog._stream_staleness(STREAM_TYPE_SUB, now) is None

    def test_grace_period_suppresses_staleness(self):
        watchdog = build_watchdog()
        now = datetime.now().astimezone(UTC)
        watchdog.record_enable_time = now - timedelta(seconds=10)
        watchdog.latest_cache_segment_time[STREAM_TYPE_SUB] = (
            now - timedelta(hours=1)
        ).timestamp()

        assert watchdog._stream_staleness(STREAM_TYPE_SUB, now) is None

    def test_status_goes_to_the_matching_role_topic(self):
        watchdog = build_watchdog()

        watchdog.record_status[STREAM_TYPE_MAIN].send("online", 100.0)
        watchdog.record_status[STREAM_TYPE_SUB].send("offline", 100.0)

        watchdog.requestor.send_data.assert_any_call(
            "front_door/status/record", "online"
        )
        watchdog.requestor.send_data.assert_any_call(
            "front_door/status/record_sub", "offline"
        )

    def test_status_is_cached_per_stream(self):
        watchdog = build_watchdog()

        watchdog.record_status[STREAM_TYPE_MAIN].send("online", 100.0)
        watchdog.record_status[STREAM_TYPE_SUB].send("online", 100.0)
        watchdog.record_status[STREAM_TYPE_MAIN].send("online", 100.0)

        assert watchdog.requestor.send_data.call_count == 2

    def test_recorded_streams_follows_config(self):
        assert build_watchdog()._recorded_streams() == [
            STREAM_TYPE_MAIN,
            STREAM_TYPE_SUB,
        ]
        assert build_watchdog(sub_enabled=False)._recorded_streams() == [
            STREAM_TYPE_MAIN
        ]

    def test_restart_grace_suppresses_repeat_staleness(self):
        watchdog = build_watchdog()
        now = datetime.now().astimezone(UTC)
        stale = (now - timedelta(hours=1)).timestamp()

        watchdog.latest_cache_segment_time[STREAM_TYPE_MAIN] = stale
        watchdog.latest_valid_segment_time[STREAM_TYPE_MAIN] = stale
        assert watchdog._stream_staleness(STREAM_TYPE_MAIN, now) is not None

        watchdog._grant_restart_grace([STREAM_TYPE_MAIN], now)

        assert watchdog._stream_staleness(STREAM_TYPE_MAIN, now) is None
        assert (
            watchdog._stream_staleness(STREAM_TYPE_MAIN, now + timedelta(seconds=89))
            is None
        )
        assert (
            watchdog._stream_staleness(STREAM_TYPE_MAIN, now + timedelta(seconds=91))
            is not None
        )

    def test_restart_grace_is_per_stream(self):
        watchdog = build_watchdog()
        now = datetime.now().astimezone(UTC)
        stale = (now - timedelta(hours=1)).timestamp()

        for stream_type in (STREAM_TYPE_MAIN, STREAM_TYPE_SUB):
            watchdog.latest_cache_segment_time[stream_type] = stale
            watchdog.latest_valid_segment_time[stream_type] = stale

        watchdog._grant_restart_grace([STREAM_TYPE_MAIN], now)

        assert watchdog._stream_staleness(STREAM_TYPE_MAIN, now) is None
        assert watchdog._stream_staleness(STREAM_TYPE_SUB, now) is not None

    def test_stale_threshold_follows_each_stream_segment_time(self):
        watchdog = build_watchdog(
            output_args={
                "record": "-f segment -segment_time 10 -c copy",
                "record_sub": "-f segment -segment_time 60 -c copy",
            }
        )

        assert watchdog.record_stale_threshold[STREAM_TYPE_MAIN] == 120
        assert watchdog.record_stale_threshold[STREAM_TYPE_SUB] == 150


class TestCameraWatchdogAudio(unittest.TestCase):
    def test_audio_changes_are_applied_without_a_restart(self):
        watchdog = build_watchdog()
        server: FakeServer = watchdog.server  # type: ignore[assignment]
        watchdog.stop_event.wait.side_effect = [False, True]  # type: ignore[attr-defined]
        watchdog.config_subscriber.check_for_updates.return_value = {  # type: ignore[attr-defined]
            "audio": ["front_door"]
        }

        with (
            patch.object(watchdog, "_restart") as restart,
            patch.object(watchdog, "_check_health", return_value=0),
            patch.object(watchdog, "_read_segment_updates"),
        ):
            watchdog.run()

        # once at startup and once for the change, which is no restart
        assert server.applied == [True, True]
        restart.assert_not_called()

    def test_the_live_transcription_switch_is_applied_without_a_restart(self):
        watchdog = build_watchdog()
        server: FakeServer = watchdog.server  # type: ignore[assignment]
        watchdog.stop_event.wait.side_effect = [False, True]  # type: ignore[attr-defined]
        watchdog.config_subscriber.check_for_updates.return_value = {  # type: ignore[attr-defined]
            "audio_transcription": ["front_door"]
        }

        with (
            patch.object(watchdog, "_restart") as restart,
            patch.object(watchdog, "_check_health", return_value=0),
            patch.object(watchdog, "_read_segment_updates"),
        ):
            watchdog.run()

        assert server.applied == [True, True]
        restart.assert_not_called()

    def test_audio_levels_come_from_the_server(self):
        watchdog = build_watchdog()
        server: FakeServer = watchdog.server  # type: ignore[assignment]
        server.current_stats = {
            "pid": 1234,
            "cameras": {
                "front_door": {
                    "last_frame": time.time(),
                    "detect_online": True,
                    "audio_rms": 812.5,
                    "audio_dBFS": -32.1,
                }
            },
            "streams": {},
        }

        watchdog._check_health(0)

        assert watchdog.camera_metrics.audio_rms.value == 812.5
        assert watchdog.camera_metrics.audio_dBFS.value == -32.1

    def test_cpu_is_the_cameras_own_threads_in_the_server(self):
        watchdog = build_watchdog()
        server: FakeServer = watchdog.server  # type: ignore[assignment]
        server.current_stats = {
            "pid": 1234,
            "cameras": {
                "front_door": {
                    "last_frame": time.time(),
                    "detect_online": True,
                    "cpu": 7.5,
                }
            },
            "streams": {},
        }

        watchdog._check_health(0)

        assert watchdog.camera_metrics.stream_cpu.value == 7.5


class TestCameraWatchdogReconnects(unittest.TestCase):
    def _healthy_stats(
        self, last_frame: float, detect_online: bool = True
    ) -> dict[str, Any]:
        return {
            "pid": 1234,
            "cameras": {
                "front_door": {
                    "camera_fps": 5.0,
                    "skipped_fps": 0.0,
                    "last_frame": last_frame,
                    "detect_online": detect_online,
                }
            },
            "streams": {
                "_frigate_front_door_0": {"online": True, "reconnects": 0},
                "_frigate_front_door_1": {"online": True, "reconnects": 3},
            },
        }

    def test_frames_keep_the_camera_online(self):
        watchdog = build_watchdog()
        server: FakeServer = watchdog.server  # type: ignore[assignment]
        server.current_stats = self._healthy_stats(time.time())

        watchdog._check_health(0)

        assert server.reconnected == []
        assert watchdog.detect_status.last_status == "online"
        assert watchdog.camera_metrics.camera_fps.value == 5.0
        assert watchdog.camera_metrics.reconnects_last_hour.value == 3
        assert watchdog.camera_metrics.ffmpeg_pid.value == 1234

    def test_no_frames_reconnects_the_detect_stream(self):
        watchdog = build_watchdog()
        server: FakeServer = watchdog.server  # type: ignore[assignment]
        server.current_stats = self._healthy_stats(100.0, detect_online=False)
        watchdog._check_health(0)

        # the same frame time, long after it last changed
        watchdog.last_frame_change = time.monotonic() - NO_FRAMES_TIMEOUT - 1
        watchdog.detect_offline_since = time.monotonic() - NO_FRAMES_TIMEOUT - 1
        watchdog._check_health(0)

        assert server.reconnected == ["_frigate_front_door_1"]
        assert watchdog.detect_status.last_status == "offline"
        assert watchdog.camera_metrics.camera_fps.value == 0

    def test_detect_goes_offline_after_a_short_grace(self):
        watchdog = build_watchdog()
        server: FakeServer = watchdog.server  # type: ignore[assignment]
        server.current_stats = self._healthy_stats(time.time())
        watchdog._check_health(0)
        assert watchdog.detect_status.last_status == "online"

        server.current_stats = self._healthy_stats(time.time(), detect_online=False)
        watchdog._check_health(0)

        # a hiccup shorter than the grace keeps the camera online
        assert watchdog.detect_status.last_status == "online"
        assert watchdog.camera_metrics.camera_fps.value == 0

        assert watchdog.detect_offline_since is not None
        watchdog.detect_offline_since -= DETECT_OFFLINE_GRACE
        watchdog._check_health(0)

        assert watchdog.detect_status.last_status == "offline"
        assert server.reconnected == []

    def test_reconnecting_does_not_bring_detect_back_online(self):
        watchdog = build_watchdog()
        server: FakeServer = watchdog.server  # type: ignore[assignment]
        server.current_stats = self._healthy_stats(100.0, detect_online=False)
        watchdog._check_health(0)
        watchdog.last_frame_change = time.monotonic() - NO_FRAMES_TIMEOUT - 1
        watchdog.detect_offline_since = time.monotonic() - NO_FRAMES_TIMEOUT - 1
        watchdog._check_health(0)

        # the reconnect resets the frame timer, but the camera is still down
        watchdog._check_health(time.monotonic())

        assert watchdog.detect_status.last_status == "offline"

    def test_reconnects_wait_for_the_retry_interval(self):
        watchdog = build_watchdog()
        server: FakeServer = watchdog.server  # type: ignore[assignment]
        server.current_stats = self._healthy_stats(100.0)
        watchdog._check_health(0)
        watchdog.last_frame_change = time.monotonic() - NO_FRAMES_TIMEOUT - 1

        watchdog._check_health(time.monotonic())

        assert server.reconnected == []

    def test_stale_recording_reconnects_its_stream(self):
        watchdog = build_watchdog()
        server: FakeServer = watchdog.server  # type: ignore[assignment]
        server.current_stats = self._healthy_stats(time.time())
        stale = (datetime.now().astimezone(UTC) - timedelta(hours=1)).timestamp()
        watchdog.latest_cache_segment_time[STREAM_TYPE_MAIN] = stale
        watchdog.latest_valid_segment_time[STREAM_TYPE_MAIN] = stale
        watchdog.latest_cache_segment_time[STREAM_TYPE_SUB] = time.time()
        watchdog.latest_valid_segment_time[STREAM_TYPE_SUB] = time.time()

        watchdog._check_health(0)

        assert server.reconnected == ["_frigate_front_door_0"]
        assert watchdog.record_status[STREAM_TYPE_MAIN].last_status == "offline"
        assert watchdog.record_status[STREAM_TYPE_SUB].last_status == "online"


if __name__ == "__main__":
    unittest.main()
