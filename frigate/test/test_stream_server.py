"""Tests for the stream server config and the frame socket receiver."""

import os
import queue
import socket
import struct
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

import requests

from frigate.config import FrigateConfig
from frigate.video.frames import FrameReceiver
from frigate.video.stream_server import (
    camera_server_config,
    configured_streams,
    hwaccel_for,
    is_internal_stream_of,
    record_audio_for,
    restream_name,
    server_config,
    stun_server,
    supervisor_webrtc_candidate,
)


def frigate_config(camera: dict, **extra) -> FrigateConfig:
    return FrigateConfig(
        **{"mqtt": {"host": "mqtt"}, "cameras": {"front": camera}, **extra}
    )


class TestStreamServerConfig(unittest.TestCase):
    def test_restream_paths_resolve_to_their_stream(self):
        streams = {"front": ["rtsp://cam/main"], "front_sub": ["rtsp://cam/sub"]}

        assert restream_name("rtsp://127.0.0.1:8554/front", streams) == "front"
        assert restream_name("rtsp://localhost:8554/front_sub?mp4", streams) == (
            "front_sub"
        )
        assert restream_name("rtsp://user:pass@127.0.0.1:8554/front", streams) == (
            "front"
        )
        # a stream the server doesn't have, or another host, is read directly
        assert restream_name("rtsp://127.0.0.1:8554/back", streams) is None
        assert restream_name("rtsp://10.0.0.2:8554/front", streams) is None

    def test_direct_inputs_get_internal_streams(self):
        config = frigate_config(
            {
                "ffmpeg": {
                    "inputs": [
                        {
                            "path": "rtsp://127.0.0.1:8554/front",
                            "roles": ["record"],
                        },
                        {
                            "path": "rtsp://10.0.0.1:554/sub",
                            "input_args": "preset-rtsp-udp",
                            "roles": ["detect", "audio"],
                        },
                    ]
                },
                "detect": {"width": 640, "height": 360, "fps": 5},
                "record": {"enabled": True},
            },
            restream={"streams": {"front": "rtsp://10.0.0.1:554/main"}},
        )
        streams = configured_streams(config)
        camera, internal = camera_server_config(
            config.cameras["front"], streams, 20, True
        )

        assert internal == {
            "_frigate_front_1": ["rtsp://10.0.0.1:554/sub#transport=udp"]
        }
        assert camera["inputs"] == [
            {"stream": "front", "roles": ["record"]},
            {"stream": "_frigate_front_1", "roles": ["detect", "audio"]},
        ]
        assert camera["detect"]["width"] == 640
        assert camera["detect"]["slots"] == 20
        assert camera["record"]["enabled"] is True
        # the default record preset converts audio to AAC
        assert camera["record"]["main"]["audio"] == "aac"
        assert "sub" not in camera["record"]

    def test_internal_streams_belong_to_one_camera(self):
        assert is_internal_stream_of("front", "_frigate_front_0")
        assert not is_internal_stream_of("front", "_frigate_front_yard_0")
        assert not is_internal_stream_of("front", "front")

    def test_restricted_sources_are_left_out(self):
        config = frigate_config(
            {
                "ffmpeg": {
                    "inputs": [{"path": "rtsp://10.0.0.1/a", "roles": ["detect"]}]
                }
            },
            restream={
                "streams": {
                    "ok": ["rtsp://10.0.0.1/a", "exec:ffmpeg -i x {output}"],
                    "bad": "exec:rm -rf /",
                }
            },
        )

        assert configured_streams(config) == {"ok": ["rtsp://10.0.0.1/a"]}

    def test_record_audio_follows_the_output_args(self):
        assert record_audio_for("preset-record-generic") == "none"
        assert record_audio_for("preset-record-generic-audio-copy") == "copy"
        assert record_audio_for("preset-record-generic-audio-aac") == "aac"
        assert record_audio_for("-f segment -c:v copy -c:a aac") == "aac"
        assert record_audio_for("-f segment -c copy -an") == "none"
        assert record_audio_for("-f segment -c copy") == "copy"

    def test_hwaccel_follows_the_presets(self):
        assert hwaccel_for("preset-nvidia") == "cuda"
        assert hwaccel_for("preset-vaapi") == "vaapi"
        assert hwaccel_for("") == "none"
        assert hwaccel_for(["-hwaccel", "cuda"]) == "cuda"


def supervisor_response(data: dict) -> MagicMock:
    response = MagicMock()
    response.json.return_value = {"result": "ok", "data": data}
    return response


SUPERVISOR_REPLIES = {
    "http://supervisor/network/interface/default/info": {
        "ipv4": {"address": ["192.168.1.10/24"]}
    },
    "http://supervisor/addons/self/info": {"network": {"8555/tcp": 18555}},
}


class TestAudioDetectionConfig(unittest.TestCase):
    camera = {
        "ffmpeg": {
            "inputs": [{"path": "rtsp://10.0.0.1/a", "roles": ["detect", "audio"]}]
        },
        "detect": {"width": 640, "height": 360, "fps": 5},
        "audio": {
            "enabled": True,
            "min_volume": 200,
            "listen": ["bark", "dogs"],
            "filters": {"bark": {"threshold": 0.6}},
            "labelmap": {69: "dogs", 70: "dogs"},
            "num_threads": 3,
        },
    }

    def test_the_camera_carries_its_audio_settings(self):
        config = frigate_config(self.camera)
        camera, _ = camera_server_config(config.cameras["front"], {}, 2, True)

        assert camera["audio"] == {
            "enabled": True,
            "min_volume": 200,
            "listen": ["bark", "dogs"],
            # listened labels without a filter get the default threshold
            "thresholds": {"bark": 0.6, "dogs": 0.8},
            # JSON object keys, which the server reads back as indices
            "labelmap": {"69": "dogs", "70": "dogs"},
            "threads": 3,
        }

    def test_a_runtime_toggle_reaches_the_audio_settings(self):
        config = frigate_config(self.camera)
        config.cameras["front"].audio.enabled = False
        camera, _ = camera_server_config(config.cameras["front"], {}, 2, True)

        assert camera["audio"]["enabled"] is False

    @patch("frigate.video.stream_server.onnxruntime_library")
    def test_the_server_reports_to_frigates_sockets(self, library):
        library.return_value = "/usr/lib/libonnxruntime.so"
        startup = server_config(frigate_config(self.camera))

        assert startup["ipc"] == {
            "requests": "ipc:///tmp/cache/comms",
            "detections": "ipc:///tmp/cache/proxy_pub",
        }
        assert startup["audio"] == {
            "model": "/cpu_audio_model.onnx",
            "labelmap": "/audio-labelmap.txt",
            "onnxruntime": "/usr/lib/libonnxruntime.so",
        }


class TestNoInternetByDefault(unittest.TestCase):
    camera = {
        "ffmpeg": {"inputs": [{"path": "rtsp://10.0.0.1/a", "roles": ["detect"]}]},
        "detect": {"width": 640, "height": 360, "fps": 5},
    }

    @patch.dict(os.environ, {}, clear=True)
    def test_the_server_gets_no_stun_lookup_by_default(self):
        webrtc = server_config(frigate_config(self.camera))["webrtc"]

        assert webrtc["candidates"] == []
        assert webrtc["stun_server"] == ""

    @patch.dict(os.environ, {}, clear=True)
    def test_a_configured_stun_server_is_used(self):
        config = frigate_config(
            self.camera,
            restream={
                "webrtc": {
                    "candidates": ["stun:8555"],
                    "ice_servers": [
                        {"urls": "turn:turn.lan:3478", "username": "a"},
                        {"urls": ["stun:stun.lan:3478"]},
                    ],
                }
            },
        )
        webrtc = server_config(config)["webrtc"]

        assert webrtc["candidates"] == ["stun:8555"]
        assert webrtc["stun_server"] == "stun.lan:3478"

    def test_stun_urls_become_host_and_port(self):
        assert stun_server(None) == ""
        assert stun_server([{"urls": "turn:t.lan"}]) == ""
        assert stun_server([{"urls": "stun:stun.lan"}]) == "stun.lan:3478"
        assert stun_server([{"urls": ["stun:10.0.0.2:19302?x=1"]}]) == (
            "10.0.0.2:19302"
        )


class TestSupervisorWebrtcCandidate(unittest.TestCase):
    @patch.dict(os.environ, {}, clear=True)
    def test_outside_home_assistant_there_is_no_lookup(self):
        with patch("frigate.video.stream_server.requests.get") as get:
            assert supervisor_webrtc_candidate() is None
            get.assert_not_called()

    @patch.dict(os.environ, {"SUPERVISOR_TOKEN": "token"}, clear=True)
    def test_the_host_address_and_mapped_port_are_offered(self):
        with patch(
            "frigate.video.stream_server.requests.get",
            side_effect=lambda url, **_: supervisor_response(SUPERVISOR_REPLIES[url]),
        ):
            assert supervisor_webrtc_candidate() == "192.168.1.10:18555"

            config = frigate_config(
                {
                    "ffmpeg": {
                        "inputs": [{"path": "rtsp://10.0.0.1/a", "roles": ["detect"]}]
                    },
                    "detect": {"width": 640, "height": 360, "fps": 5},
                }
            )
            assert server_config(config)["webrtc"]["candidates"] == [
                "192.168.1.10:18555"
            ]

    @patch.dict(os.environ, {"SUPERVISOR_TOKEN": "token"}, clear=True)
    def test_an_unreachable_supervisor_leaves_the_defaults(self):
        with patch(
            "frigate.video.stream_server.requests.get",
            side_effect=requests.ConnectionError,
        ):
            with self.assertLogs("frigate.video.stream_server", "WARNING"):
                assert supervisor_webrtc_candidate() is None

    @patch.dict(os.environ, {"SUPERVISOR_TOKEN": "token"}, clear=True)
    def test_an_unmapped_port_is_ignored(self):
        replies = {**SUPERVISOR_REPLIES, "http://supervisor/addons/self/info": {}}

        with patch(
            "frigate.video.stream_server.requests.get",
            side_effect=lambda url, **_: supervisor_response(replies[url]),
        ):
            with self.assertLogs("frigate.video.stream_server", "WARNING"):
                assert supervisor_webrtc_candidate() is None


class TestFrameReceiver(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "frames_front.sock")

    def tearDown(self) -> None:
        self.dir.cleanup()

    def test_frames_arrive_as_queue_items_and_are_acked(self):
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(self.path)
        listener.listen(1)
        acks: list[bytes] = []

        def server() -> None:
            conn, _ = listener.accept()
            # one announcement split over two writes, then a second whole
            first = struct.pack("<Id", 3, 1700000000.5)
            conn.sendall(first[:5])
            conn.sendall(first[5:] + struct.pack("<Id", 4, 1700000000.7))
            acks.append(conn.recv(2))
            acks.append(conn.recv(2) if len(acks[0]) < 2 else b"")
            conn.close()

        thread = threading.Thread(target=server)
        thread.start()
        receiver = FrameReceiver("front", self.path)

        assert receiver.get(True, 2) == ("front_frame3", 1700000000.5)
        assert receiver.get(True, 2) == ("front_frame4", 1700000000.7)
        thread.join(2)
        receiver.close()
        listener.close()

        assert b"".join(acks) == b"\x01\x01"

    def test_no_server_means_empty(self):
        receiver = FrameReceiver("front", self.path)

        assert receiver.empty()

        with self.assertRaises(queue.Empty):
            receiver.get(True, 0.1)

        with self.assertRaises(queue.Empty):
            receiver.get(False)


if __name__ == "__main__":
    unittest.main()
