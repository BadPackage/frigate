"""Drives frigate-stream, the process that reads every camera once.

frigate-stream connects to each camera and fans the stream out to detection
(frames in shared memory), recording (segments in the cache), audio
detection and the live view (MSE, WebRTC and the RTSP restream). It replaces
go2rtc and the per-camera ffmpeg processes, and keeps go2rtc's API on
127.0.0.1:1984 so the rest of Frigate talks to it unchanged.

s6 runs frigate-stream next to Frigate, as the HTTP server. Frigate
connects to its control socket and gets a camera session: it sends the
session's config as one JSON line, then commands, one per line, and reads
the session's log lines back. Closing the connection ends the session once
its segments are finished; the HTTP server keeps running.
"""

import ipaddress
import json
import logging
import os
import re
import socket
import threading
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable
from multiprocessing.synchronize import Event as MpEvent
from typing import IO, Any

import requests

from frigate.comms.inter_process import SOCKET_REP_REQ
from frigate.comms.zmq_proxy import SOCKET_PUB
from frigate.config import CameraConfig, FrigateConfig
from frigate.config.classification import AudioTranscriptionModelEnum, ModelSizeEnum
from frigate.const import (
    BASE_DIR,
    CACHE_DIR,
    CLIPS_DIR,
    FFMPEG_HWACCEL_NVIDIA,
    FFMPEG_HWACCEL_VAAPI,
    INSTALL_DIR,
    MODEL_CACHE_DIR,
    REPLAY_CAMERA_PREFIX,
    STREAM_TYPE_SUB,
)
from frigate.detectors.enrichment_client import enrichment_socket_path
from frigate.object_detection.base import onnxruntime_library
from frigate.util.birdseye import get_canvas_shape
from frigate.util.builtin import get_ffmpeg_arg_list, get_record_segment_time
from frigate.util.config import resolve_ffmpeg_path
from frigate.util.env import substitute_frigate_vars
from frigate.util.live_streams import generated_transcode_streams
from frigate.util.preview import (
    PREVIEW_QMAX,
    PREVIEW_QUALITY_BIT_RATES,
    PREVIEW_QUALITY_WEBP,
)
from frigate.util.services import is_restricted_restream_source

logger = logging.getLogger(__name__)

SHM_DIR = "/dev/shm"
AUDIO_MODEL = "/cpu_audio_model.onnx"
AUDIO_LABELMAP = "/audio-labelmap.txt"
CONTROL_SOCKET = os.environ.get(
    "FRIGATE_STREAM_SOCKET", "/tmp/frigate-stream/control.sock"
)
STATS_PATH = os.path.join(SHM_DIR, "frigate_stream.json")
GENAI_TIMEOUT = 120.0
BIRDSEYE_SOURCE = "birdseye:"

# streams made for camera inputs that aren't restreams; the server neither
# lists nor serves them, since their sources hold the camera's credentials
INTERNAL_STREAM_PREFIX = "_frigate_"

RESTREAM_PORT = 8554
RESTREAM_HOSTS = ("127.0.0.1", "localhost")

MAX_RESTARTS = 5
RESTART_WINDOW_S = 60
STOP_TIMEOUT_S = 25

HWACCEL_BY_PRESET = {
    FFMPEG_HWACCEL_NVIDIA: "cuda",
    "preset-nvidia-h264": "cuda",
    "preset-nvidia-h265": "cuda",
    "preset-nvidia-mjpeg": "cuda",
    FFMPEG_HWACCEL_VAAPI: "vaapi",
}

RECORD_AUDIO_BY_PRESET = {
    "preset-record-generic": "none",
    "preset-record-generic-audio-aac": "aac",
    "preset-record-generic-audio-copy": "copy",
}

JPEG_INPUT_PRESETS = ("preset-http-jpeg-generic", "preset-http-mjpeg-generic")


def internal_stream_name(camera: str, index: int) -> str:
    return f"{INTERNAL_STREAM_PREFIX}{camera}_{index}"


def is_internal_stream_of(camera: str, stream: str) -> bool:
    return (
        re.fullmatch(rf"{INTERNAL_STREAM_PREFIX}{re.escape(camera)}_\d+", stream)
        is not None
    )


def hwaccel_for(args: Any) -> str:
    if isinstance(args, str):
        return HWACCEL_BY_PRESET.get(args, "none")

    joined = " ".join(str(arg) for arg in args or [])

    if "-hwaccel cuda" in joined:
        return "cuda"

    if "-hwaccel vaapi" in joined:
        return "vaapi"

    return "none"


def hwaccel_device(args: Any) -> str | None:
    parts = get_ffmpeg_arg_list(args) if args else []

    try:
        return str(parts[parts.index("-hwaccel_device") + 1])
    except ValueError, IndexError:
        return None


def record_audio_for(args: Any) -> str:
    if isinstance(args, str) and args in RECORD_AUDIO_BY_PRESET:
        return RECORD_AUDIO_BY_PRESET[args]

    parts = get_ffmpeg_arg_list(args)

    if isinstance(args, str) and args.startswith("preset-"):
        # the other presets (mjpeg, jpeg, ubiquiti) record video only
        return "none"

    if "-an" in parts:
        return "none"

    for flag in ("-c:a", "-acodec", "-codec:a"):
        if flag in parts and parts.index(flag) + 1 < len(parts):
            return "copy" if parts[parts.index(flag) + 1] == "copy" else "aac"

    if "-c" in parts and parts.index("-c") + 1 < len(parts):
        return "copy" if parts[parts.index("-c") + 1] == "copy" else "none"

    return "none"


def restream_name(path: str, streams: dict[str, list[str]]) -> str | None:
    match = re.fullmatch(
        rf"rtsp://(?:[^@/]*@)?(?:{'|'.join(map(re.escape, RESTREAM_HOSTS))}):"
        rf"{RESTREAM_PORT}/([^?#]+)(?:\?.*)?",
        path,
    )

    if match is None or match.group(1) not in streams:
        return None

    return match.group(1)


def input_source(camera: CameraConfig, index: int) -> str:
    ffmpeg_input = camera.ffmpeg.inputs[index]
    path = ffmpeg_input.path
    input_args = ffmpeg_input.input_args or camera.ffmpeg.input_args
    preset = input_args if isinstance(input_args, str) else None
    args = " ".join(get_ffmpeg_arg_list(input_args)) if not preset else ""

    if path.startswith("rtsp://"):
        if preset == "preset-rtsp-udp" or "-rtsp_transport udp" in args:
            return f"{path}#transport=udp"

        return path

    if preset in JPEG_INPUT_PRESETS:
        return f"ffmpeg:{path}#video=h264"

    return f"ffmpeg:{path}"


def configured_streams(config: FrigateConfig) -> dict[str, list[str]]:
    restream = config.restream.model_dump()
    streams: dict[str, list[str]] = {}

    for name, value in (restream.get("streams") or {}).items():
        if isinstance(value, str):
            sources = [value]
        elif isinstance(value, list):
            sources = [str(source) for source in value]
        else:
            logger.error(
                "Stream %s uses go2rtc's map form, which isn't supported; "
                "list its sources instead",
                name,
            )
            continue

        kept = []

        for source in sources:
            try:
                source = substitute_frigate_vars(source)
            except ValueError:
                logger.error("Stream %s has an invalid substitution", name)
                continue

            if is_restricted_restream_source(source):
                logger.error(
                    "Stream %s uses a restricted source (echo/expr/exec or "
                    "${VAR}), which is disabled by default for security. Set "
                    "GO2RTC_ALLOW_ARBITRARY_EXEC=true to enable arbitrary exec "
                    "sources",
                    name,
                )
                continue

            kept.append(source)

        if kept:
            streams[name] = kept

    # a user stream with the same name wins, and fails config validation
    for name, source in generated_transcode_streams(config).items():
        streams.setdefault(name, [source])

    if config.birdseye.restream:
        # the session encodes the canvas into this stream while it has
        # consumers
        streams["birdseye"] = [BIRDSEYE_SOURCE]

    return streams


def camera_streams(
    camera: CameraConfig, streams: dict[str, list[str]]
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    inputs: list[dict[str, Any]] = []
    internal: dict[str, list[str]] = {}

    for index, ffmpeg_input in enumerate(camera.ffmpeg.inputs):
        name = restream_name(ffmpeg_input.path, streams)

        if name is None:
            name = internal_stream_name(camera.name, index)
            internal[name] = [input_source(camera, index)]

        inputs.append(
            {"stream": name, "roles": [role.value for role in ffmpeg_input.roles]}
        )

    return inputs, internal


def audio_server_config(camera: CameraConfig) -> dict[str, Any]:
    audio = camera.audio

    return {
        "enabled": audio.enabled,
        "min_volume": audio.min_volume,
        "listen": list(audio.listen),
        "thresholds": {
            label: audio_filter.threshold
            for label, audio_filter in (audio.filters or {}).items()
        },
        "labelmap": {str(index): label for index, label in audio.labelmap.items()},
        "threads": audio.num_threads,
    }


def transcribes_live(camera: CameraConfig) -> bool:
    transcription = camera.audio_transcription
    return bool(
        camera.enabled_in_config
        and transcription.enabled
        and transcription.live_enabled
    )


def transcription_server_config(config: FrigateConfig) -> dict[str, Any] | None:
    if not any(
        camera.enabled_in_config and camera.audio_transcription.enabled
        for camera in config.cameras.values()
    ):
        return None

    transcription = config.audio_transcription
    settings: dict[str, Any] = {
        "language": transcription.language,
        "device": transcription.device.value,
        "model_dir": MODEL_CACHE_DIR,
    }

    if isinstance(transcription.model, AudioTranscriptionModelEnum):
        if transcription.model_size == ModelSizeEnum.large:
            settings["backend"] = "whisper"
            settings["enrichment_socket"] = enrichment_socket_path()
        else:
            settings["backend"] = "zipformer"
        return settings

    provider = config.genai.get(str(transcription.model))

    if provider is None:
        return None

    settings["backend"] = "genai"
    settings["genai"] = {
        "provider": provider.provider.value,
        "base_url": provider.base_url,
        "api_key": provider.api_key,
        "model": provider.model,
        "timeout": GENAI_TIMEOUT,
        "provider_options": provider.provider_options,
    }
    return settings


def camera_server_config(
    camera: CameraConfig, streams: dict[str, list[str]], slots: int, enabled: bool
) -> tuple[dict[str, Any], dict[str, list[str]]]:
    inputs, internal = camera_streams(camera, streams)
    detect_input = next(
        (i for i in camera.ffmpeg.inputs if "detect" in i.roles),
        camera.ffmpeg.inputs[0],
    )
    hwaccel_args = detect_input.hwaccel_args or camera.ffmpeg.hwaccel_args
    output_args = camera.ffmpeg.output_args
    record: dict[str, Any] = {
        "enabled": camera.record.enabled_in_config,
        "main": {
            "segment_time": get_record_segment_time(camera),
            "audio": record_audio_for(output_args.record),
        },
    }

    if camera.record.sub.enabled:
        record["sub"] = {
            "segment_time": get_record_segment_time(camera, STREAM_TYPE_SUB),
            "audio": record_audio_for(output_args.effective_record_sub),
        }

    return {
        "enabled": enabled,
        "inputs": inputs,
        "detect": {
            "width": camera.detect.width,
            "height": camera.detect.height,
            "fps": camera.detect.fps,
            "slots": slots,
            "hwaccel": hwaccel_for(hwaccel_args),
            "device": hwaccel_device(hwaccel_args),
        },
        "record": record,
        "audio": audio_server_config(camera),
        "transcription": transcribes_live(camera),
    }, internal


SUPERVISOR_URL = "http://supervisor"


def _supervisor_data(path: str, token: str) -> Any:
    response = requests.get(
        f"{SUPERVISOR_URL}{path}",
        headers={"Authorization": f"Bearer {token}"},
        timeout=5,
    )
    response.raise_for_status()
    return response.json()["data"]


def supervisor_webrtc_candidate() -> str | None:
    """The host address and WebRTC port Home Assistant reaches the app on.

    Inside the Home Assistant app the container's own addresses are not
    reachable from the LAN, so the Supervisor is asked for the host's address
    and the port 8555 is mapped to.
    """
    token = os.environ.get("SUPERVISOR_TOKEN")

    if not token:
        return None

    try:
        network = _supervisor_data("/network/interface/default/info", token)
        app = _supervisor_data("/addons/self/info", token)
    except requests.RequestException, ValueError, KeyError:
        logger.warning("Failed to get the WebRTC address from the Supervisor")
        return None

    try:
        address = ipaddress.ip_interface(network["ipv4"]["address"][0]).ip
        port = int(app["network"]["8555/tcp"])
    except KeyError, IndexError, TypeError, ValueError:
        logger.warning("The Supervisor returned no WebRTC address or port")
        return None

    if not 0 < port < 65536:
        logger.warning("The Supervisor returned an invalid WebRTC port")
        return None

    logger.info("WebRTC address from the Supervisor: %s:%s", address, port)
    return f"{address}:{port}"


def stun_server(ice_servers: Any) -> str:
    """The first STUN server in restream.webrtc.ice_servers as host:port, or
    an empty string when none is configured.

    Frigate has no default STUN server, so the stream server only looks up
    its public address when one is set.
    """
    for server in ice_servers or []:
        urls = server.get("urls") if isinstance(server, dict) else None

        for url in [urls] if isinstance(urls, str) else urls or []:
            if not isinstance(url, str) or not url.startswith("stun:"):
                continue

            address = url.removeprefix("stun:").split("?")[0]
            return address if ":" in address else f"{address}:3478"

    return ""


def server_config(config: FrigateConfig) -> dict[str, Any]:
    restream = config.restream.model_dump()
    rtsp = restream.get("rtsp") or {}
    webrtc = restream.get("webrtc") or {}
    candidates = webrtc.get("candidates")

    if candidates is None:
        candidates = []
        internal = (
            os.environ.get("FRIGATE_GO2RTC_WEBRTC_CANDIDATE_INTERNAL")
            or supervisor_webrtc_candidate()
        )

        if internal:
            candidates.append(internal)

    def credential(value: Any) -> str | None:
        if value is None:
            return None

        try:
            return substitute_frigate_vars(str(value))
        except ValueError:
            logger.error("The RTSP restream credentials have an invalid substitution")
            return None

    return {
        "api_listen": "127.0.0.1:1984",
        "rtsp": {
            "listen": str(rtsp.get("listen", f":{RESTREAM_PORT}")),
            "username": credential(rtsp.get("username")),
            "password": credential(rtsp.get("password")),
        },
        "webrtc": {
            "listen": str(webrtc.get("listen", ":8555")),
            "candidates": [str(candidate) for candidate in candidates],
            "stun_server": stun_server(webrtc.get("ice_servers")),
        },
        # the camera sessions run in the http service, which may be root
        "ffmpeg_path": resolve_ffmpeg_path(config.ffmpeg.path, "ffmpeg", "http"),
        "ffmpeg_hardware": hwaccel_for(config.ffmpeg.hwaccel_args),
        "shm_dir": SHM_DIR,
        "cache_dir": CACHE_DIR,
        "stats_path": STATS_PATH,
        "debug": logging.getLogger("frigate.stream").isEnabledFor(logging.DEBUG),
        "retry_interval": float(config.ffmpeg.retry_interval),
        "streams": configured_streams(config),
        "ipc": {"requests": SOCKET_REP_REQ, "detections": SOCKET_PUB},
        "audio": {
            "model": AUDIO_MODEL,
            "labelmap": AUDIO_LABELMAP,
            "onnxruntime": onnxruntime_library(),
        },
        "transcription": transcription_server_config(config),
        "output": output_server_config(config),
    }


def birdseye_logo() -> str | None:
    """A custom logo in the media folder wins over Frigate's own."""
    for path in (
        os.path.join(BASE_DIR, "custom.png"),
        os.path.join(INSTALL_DIR, "frigate/images/birdseye.png"),
    ):
        if os.path.exists(path):
            return path

    return None


def output_server_config(config: FrigateConfig) -> dict[str, Any]:
    """What the session's outputs (JSMpeg, previews, Birdseye) need to know,
    sent again whenever it changes."""
    birdseye = config.birdseye
    width, height = get_canvas_shape(birdseye.width, birdseye.height)
    cameras: dict[str, Any] = {}

    for name, camera in config.cameras.items():
        if not camera.enabled_in_config or name.startswith(REPLAY_CAMERA_PREFIX):
            continue

        frame_height, frame_width = camera.frame_shape
        live_height = camera.live.height // 2 * 2
        quality = camera.record.preview.quality
        cameras[name] = {
            "enabled": bool(camera.enabled),
            "width": frame_width,
            "height": frame_height,
            "live_width": int(live_height * frame_width / frame_height) // 2 * 2,
            "live_height": live_height,
            "live_quality": camera.live.quality,
            "record": bool(camera.record.enabled),
            "preview_webp_quality": PREVIEW_QUALITY_WEBP[quality],
            "preview_bit_rate": PREVIEW_QUALITY_BIT_RATES[quality],
            "preview_qmax": PREVIEW_QMAX[quality],
            "stationary_threshold": camera.detect.stationary.threshold,
            "birdseye": bool(camera.birdseye.enabled),
            "birdseye_modes": [mode.value for mode in camera.birdseye.modes],
            "birdseye_order": camera.birdseye.order,
        }

    return {
        "clips_dir": CLIPS_DIR,
        "birdseye": {
            "enabled": bool(birdseye.enabled),
            "restream": bool(birdseye.restream),
            "width": width,
            "height": height,
            "quality": birdseye.quality,
            "inactivity_threshold": float(birdseye.inactivity_threshold),
            "scaling_factor": float(birdseye.layout.scaling_factor),
            "max_cameras": birdseye.layout.max_cameras,
            "idle_heartbeat_fps": float(birdseye.idle_heartbeat_fps),
            "logo": birdseye_logo(),
        },
        "cameras": cameras,
    }


# a structured line the session writes when it closes a recording segment
SEGMENT_REPORT = "SEGMENT"
MAX_SEGMENT_REPORTS = 2000


class StreamServer:
    """Runs a camera session in frigate-stream and starts a new one when it
    ends.

    Cameras and streams it was told about are sent again to a new session,
    and the session's log lines go to the frigate.stream logger.
    """

    def __init__(
        self,
        config: FrigateConfig,
        stop_event: MpEvent,
        control_socket: str = CONTROL_SOCKET,
        stats_path: str = STATS_PATH,
    ) -> None:
        self.config = config
        self.stop_event = stop_event
        self.control_socket = control_socket
        self.stats_path = stats_path
        self.connection: socket.socket | None = None
        self._writer: IO[str] | None = None
        self.server_logger = logging.getLogger("frigate.stream")
        self._startup = server_config(config)
        self._startup["stats_path"] = stats_path
        self._session = ""
        self._pid: int | None = None
        self._cameras: dict[str, dict] = {}
        self._streams: dict[str, list[str]] = {}
        self._lock = threading.Lock()
        self._stopping = False
        self._exits: deque[float] = deque(maxlen=MAX_RESTARTS)
        # cache file name -> what the session reported when it closed the
        # segment, taken by the recording maintainer instead of probing it
        self._segment_reports: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._reports_lock = threading.Lock()
        self._supervisor = threading.Thread(
            target=self._supervise, name="stream_server", daemon=True
        )
        self._supervisor.start()

    @property
    def pid(self) -> int | None:
        return self._pid

    @property
    def streams(self) -> dict[str, list[str]]:
        with self._lock:
            return dict(self._startup["streams"]) | self._streams

    def set_camera(
        self, name: str, camera: CameraConfig, slots: int, enabled: bool
    ) -> None:
        config, internal = camera_server_config(camera, self.streams, slots, enabled)

        with self._lock:
            stale = {
                stream
                for stream in self._streams
                if is_internal_stream_of(name, stream) and stream not in internal
            }

            for stream, sources in internal.items():
                if self._streams.get(stream) != sources:
                    self._streams[stream] = sources
                    self._send(
                        {"command": "stream", "name": stream, "sources": sources}
                    )

            self._cameras[name] = config
            self._send({"command": "camera", "name": name, "config": config})

            for stream in stale:
                self._streams.pop(stream)
                self._send({"command": "remove_stream", "name": stream})

    def camera_stream(self, name: str, role: str) -> str | None:
        with self._lock:
            config = self._cameras.get(name)

        if config is None:
            return None

        return next((i["stream"] for i in config["inputs"] if role in i["roles"]), None)

    def remove_camera(self, name: str) -> None:
        with self._lock:
            self._cameras.pop(name, None)
            self._send({"command": "remove_camera", "name": name})
            for stream in [s for s in self._streams if is_internal_stream_of(name, s)]:
                self._streams.pop(stream)
                self._send({"command": "remove_stream", "name": stream})

    def set_stream(self, name: str, sources: list[str]) -> None:
        with self._lock:
            self._streams[name] = sources
            self._send({"command": "stream", "name": name, "sources": sources})

    def remove_stream(self, name: str) -> None:
        with self._lock:
            self._streams.pop(name, None)
            self._startup["streams"].pop(name, None)
            self._send({"command": "remove_stream", "name": name})

    def set_output(self, output: dict[str, Any]) -> None:
        """Send the outputs' config if it changed; a new session gets it too."""
        with self._lock:
            if self._startup.get("output") == output:
                return

            self._startup["output"] = output
            self._send({"command": "output", "config": output})

    def reconnect(self, name: str) -> None:
        with self._lock:
            self._send({"command": "reconnect", "name": name})

    def stats(self) -> dict[str, Any]:
        try:
            with open(self.stats_path) as f:
                stats: dict[str, Any] = json.load(f)
        except OSError, ValueError:
            return {}

        # a stale file from a session that has since ended
        if not self._session or stats.get("session") != self._session:
            return {}

        self._pid = stats.get("pid")
        return stats

    def _send(self, message: dict) -> None:
        """Write a command; called with the lock held."""
        writer = self._writer

        if writer is None:
            # the next session gets it with the rest
            return

        try:
            writer.write(json.dumps(message) + "\n")
            writer.flush()
        except OSError, ValueError:
            pass

    def _connect(self) -> tuple[socket.socket, IO[str]]:
        """Open a session and send it its config; called with the lock held."""
        connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)

        try:
            connection.connect(self.control_socket)
        except OSError:
            connection.close()
            raise

        reader = connection.makefile("r", encoding="utf-8", errors="replace")
        writer = connection.makefile("w", encoding="utf-8")
        # a new session takes the streams of the config as it is now,
        # which includes those the API added and saved since startup
        try:
            self._startup["streams"] = configured_streams(self.config)
        except Exception:
            logger.exception("Failed to rebuild the streams, keeping the old ones")

        self._session = uuid.uuid4().hex
        self._pid = None
        startup = dict(self._startup)
        startup["streams"] = dict(self._startup["streams"]) | self._streams
        startup["cameras"] = self._cameras
        startup["session"] = self._session

        try:
            writer.write(json.dumps(startup) + "\n")
            writer.flush()
        except OSError:
            # it already ended, which the supervisor finds out when it reads
            pass

        self.connection = connection
        self._writer = writer
        logger.info("Stream server session started")
        return connection, reader

    def set_segment_report_callback(
        self, callback: Callable[[dict[str, Any]], None] | None
    ) -> None:
        """Register a sink notified whenever a closed segment report arrives."""
        self._segment_report_cb = callback

    def take_segment_report(self, name: str) -> dict[str, Any] | None:
        """Return and forget the session's report on a closed cache segment."""
        with self._reports_lock:
            return self._segment_reports.pop(name, None)

    def _store_segment_report(self, payload: str) -> None:
        try:
            report = json.loads(payload)
            name = report["name"]
        except ValueError, KeyError, TypeError:
            logger.debug("Ignoring a malformed segment report: %s", payload)
            return

        cb = getattr(self, "_segment_report_cb", None)
        if cb is not None:
            try:
                cb(report)
            except Exception:
                logger.debug("Segment report callback failed for %s", name)
            return

        with self._reports_lock:
            self._segment_reports[name] = report

            # reports of segments the maintainer never takes (dropped as the
            # cache overflowed) must not pile up
            while len(self._segment_reports) > MAX_SEGMENT_REPORTS:
                self._segment_reports.popitem(last=False)

    def _forward_logs(self, reader: IO[str]) -> None:
        try:
            for line in reader:
                level_name, _, message = line.rstrip().partition(" ")

                if level_name == SEGMENT_REPORT:
                    self._store_segment_report(message)
                    continue

                level = logging.getLevelNamesMapping().get(level_name)

                if level is None:
                    # FFmpeg's own messages, only shown when debugging
                    self.server_logger.debug("%s", line.rstrip())
                else:
                    self.server_logger.log(level, "%s", message)
        except OSError, ValueError:
            pass

    def _should_stop(self) -> bool:
        return self._stopping or self.stop_event.is_set()

    def _supervise(self) -> None:
        waiting_since: float | None = None

        while True:
            with self._lock:
                if self._should_stop():
                    return

                try:
                    connection, reader = self._connect()
                except OSError as err:
                    if waiting_since is None:
                        waiting_since = time.monotonic()
                        logger.info("Waiting for the stream server: %s", err)
                    elif time.monotonic() - waiting_since > 30:
                        logger.error("The stream server isn't answering: %s", err)
                        waiting_since = time.monotonic()
                    connection = None

            if connection is None:
                self.stop_event.wait(1)
                continue

            waiting_since = None
            self._forward_logs(reader)

            with self._lock:
                self._writer = None
                self.connection = None
                self._session = ""
                self._pid = None

            for stream in (reader, connection):
                try:
                    stream.close()
                except OSError:
                    pass

            if self._should_stop():
                return

            now = time.monotonic()
            self._exits.append(now)

            if len(self._exits) == MAX_RESTARTS and now - self._exits[0] < (
                RESTART_WINDOW_S
            ):
                logger.error(
                    "The stream server session keeps ending, not starting another"
                )
                return

            logger.warning("The stream server session ended, starting another")
            self.stop_event.wait(1)

    def stop(self) -> None:
        with self._lock:
            self._stopping = True
            connection = self.connection

        if connection is not None:
            # the end of the commands finishes the segments being written,
            # and the session's end closes the connection
            try:
                connection.shutdown(socket.SHUT_WR)
            except OSError:
                pass

        self._supervisor.join(timeout=STOP_TIMEOUT_S)

        if self._supervisor.is_alive():
            logger.info("The stream server session didn't end in time")
            if connection is not None:
                connection.close()
