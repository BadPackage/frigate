import json
import os
import socket
import tempfile
import threading
import unittest
from multiprocessing import Event
from unittest.mock import MagicMock, patch

import requests

from frigate.config import FrigateConfig
from frigate.detectors.enrichment_client import enrichment_socket_path
from frigate.video.stream_server import (
    StreamServer,
    camera_server_config,
    configured_streams,
    hwaccel_for,
    is_internal_stream_of,
    output_server_config,
    record_audio_for,
    restream_name,
    server_config,
    stun_server,
    supervisor_webrtc_candidate,
    transcription_server_config,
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
            "thresholds": {"bark": 0.6, "dogs": 0.8},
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


class TestLiveTranscriptionConfig(unittest.TestCase):
    camera = {
        "ffmpeg": {
            "inputs": [{"path": "rtsp://10.0.0.1/a", "roles": ["detect", "audio"]}]
        },
        "detect": {"width": 640, "height": 360, "fps": 5},
        "audio": {"enabled": True},
    }

    def config(self, transcription: dict, camera: dict | None = None, **extra):
        return frigate_config(
            self.camera | (camera or {}),
            audio_transcription=transcription,
            **extra,
        )

    def test_nothing_is_sent_without_a_transcribing_camera(self):
        assert transcription_server_config(self.config({})) is None
        assert (
            transcription_server_config(
                self.config(
                    {"enabled": True},
                    {"audio_transcription": {"enabled": False}},
                )
            )
            is None
        )

    def test_the_model_size_picks_the_local_backend(self):
        small = transcription_server_config(
            self.config({"enabled": True, "language": "de"})
        )
        large = transcription_server_config(
            self.config({"enabled": True, "model_size": "large", "device": "GPU"})
        )

        assert small == {
            "backend": "zipformer",
            "language": "de",
            "device": "CPU",
            "model_dir": "/config/model_cache",
        }
        assert large is not None
        assert large["backend"] == "whisper"
        assert large["device"] == "GPU"
        assert large["enrichment_socket"] == enrichment_socket_path()

        with patch.dict(
            os.environ, {"FRIGATE_ENRICHMENT_SOCKET": "/tmp/custom-enrichment.sock"}
        ):
            large_custom = transcription_server_config(
                self.config({"enabled": True, "model_size": "large", "device": "CPU"})
            )
            assert large_custom is not None
            assert large_custom["enrichment_socket"] == "/tmp/custom-enrichment.sock"

    def test_a_genai_provider_is_sent_with_its_settings(self):
        settings = transcription_server_config(
            self.config(
                {"enabled": True, "model": "cloud"},
                genai={
                    "cloud": {
                        "provider": "openai",
                        "api_key": "sk-test",
                        "base_url": "https://example.com/v1",
                        "model": "whisper-1",
                        "roles": ["transcribe"],
                        "provider_options": {"organization": "org"},
                    }
                },
            )
        )

        assert settings is not None
        assert settings["backend"] == "genai"
        assert "enrichment_socket" not in settings
        assert settings["genai"] == {
            "provider": "openai",
            "base_url": "https://example.com/v1",
            "api_key": "sk-test",
            "model": "whisper-1",
            "timeout": 120.0,
            "provider_options": {"organization": "org"},
        }

    def test_the_camera_flag_follows_the_live_switch(self):
        config = self.config({"enabled": True, "live_enabled": True})
        front = config.cameras["front"]
        camera, _ = camera_server_config(front, {}, 2, True)
        assert camera["transcription"] is True

        front.audio_transcription.live_enabled = False
        camera, _ = camera_server_config(front, {}, 2, True)
        assert camera["transcription"] is False

    @patch("frigate.video.stream_server.onnxruntime_library")
    def test_the_server_starts_with_the_settings(self, library):
        library.return_value = None
        startup = server_config(self.config({"enabled": True}))

        assert startup["transcription"]["backend"] == "zipformer"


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


class TestOutputConfig(unittest.TestCase):
    def setUp(self) -> None:
        self.camera = {
            "ffmpeg": {"inputs": [{"path": "rtsp://cam/main", "roles": ["detect"]}]},
            "detect": {"height": 720, "width": 1280},
            "live": {"height": 361, "quality": 4},
            "record": {"enabled": True, "preview": {"quality": "high"}},
            "birdseye": {"order": 3, "modes": ["alerts", "motion"]},
        }

    def test_cameras_carry_their_live_preview_and_birdseye_settings(self):
        output = output_server_config(
            frigate_config(
                self.camera, birdseye={"enabled": True, "width": 1280, "height": 700}
            )
        )
        front = output["cameras"]["front"]

        self.assertEqual((front["width"], front["height"]), (1280, 720))
        self.assertEqual((front["live_width"], front["live_height"]), (640, 360))
        self.assertEqual(front["live_quality"], 4)
        self.assertTrue(front["record"])
        self.assertEqual(front["preview_qmax"], 25)
        self.assertEqual(front["birdseye_modes"], ["alerts", "motion"])
        self.assertEqual(front["birdseye_order"], 3)
        # the canvas is fitted to a supported aspect ratio
        self.assertEqual(
            (output["birdseye"]["width"], output["birdseye"]["height"]), (1280, 720)
        )

    def test_disabled_and_replay_cameras_have_no_outputs(self):
        self.camera["enabled"] = False
        output = output_server_config(frigate_config(self.camera))
        self.assertEqual(output["cameras"], {})

    def test_the_birdseye_restream_is_encoded_by_the_session(self):
        config = frigate_config(
            self.camera, birdseye={"enabled": True, "restream": True}
        )
        self.assertEqual(configured_streams(config)["birdseye"], ["birdseye:"])


if __name__ == "__main__":
    unittest.main()


class FakeControlSocket:
    def __init__(self, directory: str, stats_path: str) -> None:
        self.path = os.path.join(directory, "control.sock")
        self.stats_path = stats_path
        self.configs: list[dict] = []
        self.commands: list[dict] = []
        self.ended = threading.Event()
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.listener.bind(self.path)
        self.listener.listen()
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        while True:
            try:
                connection, _ = self.listener.accept()
            except OSError:
                return

            with connection, connection.makefile("rw", encoding="utf-8") as f:
                config = json.loads(f.readline())
                self.configs.append(config)
                with open(self.stats_path, "w") as stats:
                    json.dump({"pid": 4321, "session": config["session"]}, stats)
                f.write("INFO session up\n")
                f.write('SEGMENT {"name": "front@x.mp4", "duration": 10.0}\n')
                f.write("SEGMENT not json\n")
                f.flush()

                for line in f:
                    self.commands.append(json.loads(line))

                f.write("INFO Stopping\n")
                f.flush()
                self.ended.set()


class TestSessionSupervision(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.stats = os.path.join(self.dir.name, "stats.json")
        self.socket = FakeControlSocket(self.dir.name, self.stats)
        self.config = frigate_config(
            {
                "ffmpeg": {
                    "inputs": [{"path": "rtsp://cam/main", "roles": ["detect"]}]
                },
                "detect": {"height": 720, "width": 1280},
            }
        )

    def tearDown(self) -> None:
        self.socket.listener.close()
        self.dir.cleanup()

    def wait_for(self, condition) -> None:
        for _ in range(200):
            if condition():
                return
            threading.Event().wait(0.01)
        self.fail("timed out")

    def test_a_session_gets_the_config_and_commands_and_ends_on_stop(self):
        with self.assertLogs("frigate.stream", "INFO") as logs:
            server = StreamServer(
                self.config,
                Event(),
                control_socket=self.socket.path,
                stats_path=self.stats,
            )
            self.wait_for(lambda: self.socket.configs)
            config = self.socket.configs[0]
            self.assertEqual(config["stats_path"], self.stats)
            self.assertTrue(config["session"])

            self.wait_for(lambda: server.stats())
            self.assertEqual(server.pid, 4321)

            server.reconnect("front")
            self.wait_for(lambda: self.socket.commands)
            self.assertEqual(
                self.socket.commands[0], {"command": "reconnect", "name": "front"}
            )

            server.stop()

        self.assertTrue(self.socket.ended.is_set())
        self.assertIn("INFO:frigate.stream:session up", logs.output)
        self.assertIn("INFO:frigate.stream:Stopping", logs.output)
        self.assertEqual(server.stats(), {})

    def test_segment_reports_are_kept_for_the_recording_maintainer(self):
        taken: list[dict] = []

        with self.assertLogs("frigate.stream", "DEBUG") as logs:
            server = StreamServer(
                self.config,
                Event(),
                control_socket=self.socket.path,
                stats_path=self.stats,
            )
            self.wait_for(
                lambda: (
                    taken.append(server.take_segment_report("front@x.mp4") or {})
                    or taken[-1]
                )
            )
            server.stop()

        self.assertEqual(taken[-1]["duration"], 10.0)
        self.assertIsNone(server.take_segment_report("front@x.mp4"))
        self.assertFalse([line for line in logs.output if "SEGMENT" in line])

    def test_stats_of_another_session_are_ignored(self):
        server = StreamServer(
            self.config, Event(), control_socket=self.socket.path, stats_path=self.stats
        )
        self.wait_for(lambda: server.stats())

        with open(self.stats, "w") as stats:
            json.dump({"pid": 1, "session": "someone else"}, stats)

        self.assertEqual(server.stats(), {})
        server.stop()
