"""Tests for resolving the stream server pid from cpu usages."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from frigate.stats.util import get_stream_server_pid, stats_snapshot


class TestRestreamPid(unittest.TestCase):
    def test_finds_the_stream_server_by_binary_path(self):
        cpu_usages = {
            "frigate.full_system": {"cpu": "1.0", "mem": "2.0"},
            "100": {"cmdline": "ffmpeg -i rtsp://127.0.0.1:8554/restream_cam"},
            "200": {"cmdline": "/usr/local/bin/frigate-stream"},
            "300": {"cmdline": "frigate.recording"},
        }

        self.assertEqual(get_stream_server_pid(cpu_usages), 200)

    def test_prefers_the_camera_session_to_the_http_server(self):
        cpu_usages = {
            "200": {"cmdline": "/usr/local/bin/frigate-stream serve /tmp/x.sock"},
            "300": {"cmdline": "/usr/local/bin/frigate-stream session"},
        }

        self.assertEqual(get_stream_server_pid(cpu_usages), 300)

    def test_ignores_restream_itself(self):
        self.assertIsNone(get_stream_server_pid({"42": {"cmdline": "/config/go2rtc"}}))

    def test_returns_none_when_the_server_is_not_running(self):
        self.assertIsNone(get_stream_server_pid({"100": {"cmdline": "ffmpeg -i x"}}))
        self.assertIsNone(get_stream_server_pid({}))


class TestRestreamPidInSnapshot(unittest.TestCase):
    def snapshot(self, tracking: dict, stream_server_pid: int) -> dict:
        def update_stats(stats: dict) -> None:
            stats["cpu_usages"] = {
                str(stream_server_pid): {
                    "cmdline": "/usr/local/bin/frigate-stream",
                    "cpu": str(stream_server_pid / 100),
                    "mem": str(stream_server_pid / 10),
                }
            }

        config = SimpleNamespace(
            cameras={},
            telemetry=SimpleNamespace(stats=SimpleNamespace(network_bandwidth=False)),
        )
        hardware_stats = Mock()
        hardware_stats.update_stats.side_effect = update_stats

        with (
            patch("frigate.stats.util.get_detector_stats", return_value={}),
            patch("frigate.stats.util.embeddings_stats", return_value={}),
            patch("frigate.stats.util.calculate_shm_requirements", return_value={}),
        ):
            return stats_snapshot(config, tracking, hardware_stats)

    def test_snapshot_follows_restream_restart(self):
        tracking = {
            "camera_metrics": {},
            "detectors": {},
            "started": 0,
            "latest_frigate_version": "",
            "processes": {"go2rtc": 200, "recording": 50},
            "storage_maintainer": None,
        }

        first = self.snapshot(tracking, 200)["processes"]["stream_server"]
        self.assertEqual(first, {"pid": 200, "cpu": "2.0", "mem": "20.0"})

        restarted = self.snapshot(tracking, 300)["processes"]["stream_server"]
        self.assertEqual(restarted, {"pid": 300, "cpu": "3.0", "mem": "30.0"})
