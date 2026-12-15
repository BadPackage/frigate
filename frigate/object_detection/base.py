"""Object detection: the inference server and detector supervisor.

Inference runs in a single frigate-detector Rust binary built on ONNX Runtime.
The server hosts every configured (model, device) detection runner plus the
enrichment RPC socket. Each camera is tracked by one of its model's runners:
motion detection, regions, inference, and object tracking run in a thread of
that process, which pushes each frame's tracked objects to the tracked object
processor.
"""

import glob
import importlib.util
import json
import logging
import mmap
import os
import struct
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from multiprocessing.synchronize import Event as MpEvent
from typing import IO, TYPE_CHECKING, Any

from frigate.const import CACHE_DIR, MODEL_CACHE_DIR
from frigate.detectors.detector_config import DetectorConfig, ModelConfig
from frigate.detectors.device import DeviceSpec, build_detector_config, runner_names

if TYPE_CHECKING:
    from frigate.config import FrigateConfig

logger = logging.getLogger(__name__)

DETECTOR_BINARY = os.environ.get("FRIGATE_DETECTOR", "/usr/local/bin/frigate-detector")

# where Python's SharedMemory segments live, which the detector maps as files
SHM_DIR = "/dev/shm"

TRACKED_OBJECTS_ENDPOINT = f"ipc://{CACHE_DIR}/tracked_objects"
CAMERA_STATS_PATH = os.path.join(SHM_DIR, "frigate_detector_cameras.json")
ENRICHMENT_SOCKET = os.path.join(CACHE_DIR, "enrichment.sock")

# the detector's stats block: when the running detection started on the
# monotonic clock (0 when idle) and the average inference time in seconds
STATS_FORMAT = "<dd"
STATS_SIZE = struct.calcsize(STATS_FORMAT)

# a detector that exits this many times within the window is given up on, and
# the watchdog restarts Frigate as it did before detectors restarted themselves
MAX_RESTARTS = 5
RESTART_WINDOW_S = 60

RECOVERY_TIMEOUT_S = 30


def enrichment_socket_path() -> str:
    return os.environ.get("FRIGATE_ENRICHMENT_SOCKET") or ENRICHMENT_SOCKET


@dataclass(frozen=True)
class DetectorRunner:
    """One detector process: a device running a model."""

    name: str
    model: ModelConfig
    device: DeviceSpec
    index: int


def detector_runners(config: FrigateConfig) -> list[DetectorRunner]:
    """Every detector process the config asks for, in config order.

    Args:
        config: The Frigate config

    Returns:
        A runner per device of every model
    """
    pairs = [
        (model, device)
        for model in config.models
        for device in config.devices_for_model(model)
    ]
    # a device may be listed more than once to run additional inference
    # processes on it, so names are only unique once de-duplicated
    names = runner_names([device for _, device in pairs])

    return [
        DetectorRunner(name=name, model=model, device=device, index=index)
        for index, (name, (model, device)) in enumerate(zip(names, pairs))
    ]


def assign_detector(
    detectors: dict[str, ObjectDetectProcess], model: ModelConfig
) -> ObjectDetectProcess | None:
    """The detector of a model that tracks the fewest cameras.

    Cameras assigned one at a time in config order take the model's detectors
    in turn, and a camera added later goes to the least loaded one.

    Args:
        detectors: Every detector, by name
        model: The camera's model

    Returns:
        The detector to track the camera with, or None if the model has none
    """
    candidates = [d for d in detectors.values() if d.model.scene == model.scene]

    if not candidates:
        return None

    return min(candidates, key=lambda d: len(d.cameras))


def onnxruntime_library() -> str | None:
    """The ONNX Runtime library the detector loads.

    Container images unpack native ONNX Runtime shared libraries and point
    ORT_DYLIB_PATH at them (with /usr/local/lib/onnxruntime/ as the default
    native location). Falls back to a pip-installed onnxruntime package for
    local development environments.
    """
    path = os.environ.get("ORT_DYLIB_PATH")

    if path and os.path.exists(path):
        return path

    native = sorted(glob.glob("/usr/local/lib/onnxruntime/libonnxruntime.so*"))

    if native:
        return native[0]

    spec = importlib.util.find_spec("onnxruntime")

    if spec is None or not spec.submodule_search_locations:
        return None

    capi = os.path.join(list(spec.submodule_search_locations)[0], "capi")
    libraries = sorted(glob.glob(os.path.join(capi, "libonnxruntime.*")))
    return libraries[0] if libraries else None


def migraphx_library() -> str | None:
    """AMD's MIGraphX provider library, when it is installed and has a GPU."""
    # Import here to avoid circular imports
    from frigate.detectors.hardware import detect_amd_gpu

    path = os.environ.get("MIGRAPHX_DYLIB_PATH")

    if path and os.path.exists(path):
        library = path
    else:
        try:
            import onnxruntime_ep_migraphx
        except ImportError:
            return None

        library = str(onnxruntime_ep_migraphx.get_library_path())

    if detect_amd_gpu() is None:
        return None

    return library


class InferenceServer:
    """Supervises one frigate-detector process for all runners and enrichments.

    Every configured (model, device) detection runner plus the enrichment RPC
    Unix domain socket live inside this single process, sharing one ONNX
    Runtime library instance and GPU context. Per-runner handles created via
    `create_handle` expose the `ObjectDetectProcess` interface to the rest of
    Frigate.
    """

    def __init__(
        self,
        runners: list[DetectorRunner],
        stop_event: MpEvent,
        *,
        detector_configs: dict[str, DetectorConfig] | None = None,
        stats_paths: dict[str, str] | None = None,
        camera_stats_path: str | None = None,
        embeddings_stats_path: str | None = None,
        embeddings_config: dict[str, Any] | None = None,
        state_ipc: dict[str, str] | None = None,
        enrichment_socket: str | None = None,
        output_endpoint: str = TRACKED_OBJECTS_ENDPOINT,
        shm_dir: str = SHM_DIR,
        binary: str = DETECTOR_BINARY,
    ) -> None:
        self.runners = list(runners)
        self.stop_event = stop_event
        self.camera_stats_path = camera_stats_path or os.path.join(
            shm_dir, "frigate_detector_cameras.json"
        )
        self.embeddings_stats_path = embeddings_stats_path or os.path.join(
            shm_dir, "frigate_detector_embeddings.json"
        )
        self.embeddings_config = embeddings_config
        self.state_ipc = state_ipc
        self.enrichment_socket = enrichment_socket or enrichment_socket_path()
        self.output_endpoint = output_endpoint
        self.shm_dir = shm_dir
        self.binary = binary
        self.process: subprocess.Popen[str] | None = None
        self.server_logger = logging.getLogger("frigate.detector")
        self._stopping = False
        self._restart_requested = False
        self._generation = 0
        self._killed_generation = 0
        self._exits: deque[float] = deque(maxlen=MAX_RESTARTS)
        self._lock = threading.Lock()
        # latest camera commands across all runners, replayed after a restart
        self._cameras: dict[str, dict[str, Any]] = {}
        self._ptz_runtime: dict[str, dict[str, Any]] = {}
        self._stdin_lock = threading.Lock()

        self._detector_configs: dict[str, DetectorConfig] = {}
        self._runner_stats_paths: dict[str, str] = {}
        self._runner_stats: dict[str, mmap.mmap] = {}

        for runner in self.runners:
            det_cfg = (
                detector_configs[runner.name]
                if detector_configs and runner.name in detector_configs
                else build_detector_config(runner.device, runner.model)
            )
            stats_path = (
                stats_paths[runner.name]
                if stats_paths and runner.name in stats_paths
                else os.path.join(shm_dir, f"frigate_detector_{runner.index}")
            )
            # the stats file lives as long as the supervisor, so the average
            # inference speed carries over restarts
            with open(stats_path, "w+b") as f:
                f.truncate(STATS_SIZE)
                stats_mmap = mmap.mmap(f.fileno(), STATS_SIZE)

            self._detector_configs[runner.name] = det_cfg
            self._runner_stats_paths[runner.name] = stats_path
            self._runner_stats[runner.name] = stats_mmap

        self._supervisor: threading.Thread | None = None
        self._start_supervisor()

    @property
    def pid(self) -> int | None:
        return self.process.pid if self.process else None

    @property
    def generation(self) -> int:
        """Monotonic counter incremented each time the server process spawns."""
        with self._lock:
            return self._generation

    @property
    def cameras(self) -> list[str]:
        with self._stdin_lock:
            return list(self._cameras)

    def cameras_for_runner(self, runner_name: str) -> list[str]:
        with self._stdin_lock:
            return [
                cam
                for cam, cmd in self._cameras.items()
                if cmd.get("runner") == runner_name
            ]

    def is_alive(self) -> bool:
        """Whether the inference server is running or being restarted."""
        return self._supervisor is not None and self._supervisor.is_alive()

    def create_handle(
        self, runner: DetectorRunner, stats_path: str | None = None
    ) -> ObjectDetectProcess:
        """Return an ObjectDetectProcess handle for one runner in this server.

        Args:
            runner: The configured detector runner
            stats_path: Optional expected stats path for the runner

        Returns:
            A handle delegating lifecycle and camera tracking to this server
        """
        if runner.name not in self._runner_stats:
            raise ValueError(f"Unknown detector runner: {runner.name}")

        resolved_stats_path = stats_path or self._runner_stats_paths[runner.name]
        return ObjectDetectProcess(
            runner.name,
            runner.model,
            self._detector_configs[runner.name],
            self.stop_event,
            stats_path=resolved_stats_path,
            camera_stats_path=self.camera_stats_path,
            output_endpoint=self.output_endpoint,
            shm_dir=self.shm_dir,
            binary=self.binary,
            server=self,
            stats=self._runner_stats[runner.name],
        )

    def _server_config(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "runners": [
                {
                    "name": runner.name,
                    "path": runner.model.path,
                    "model_type": runner.model.model_type.value,
                    "width": runner.model.width,
                    "height": runner.model.height,
                    "input_tensor": runner.model.input_tensor.value,
                    "input_dtype": runner.model.input_dtype.value,
                    "device": self._detector_configs[runner.name].device,
                    "stats_path": self._runner_stats_paths[runner.name],
                }
                for runner in self.runners
            ],
            "output_endpoint": self.output_endpoint,
            "shm_dir": self.shm_dir,
            "cache_dir": MODEL_CACHE_DIR,
            "camera_stats_path": self.camera_stats_path,
            "enrichment_socket": self.enrichment_socket,
            "tensorrt_fp16": os.environ.get("USE_FP16", "False").lower() == "true",
            "migraphx_library": migraphx_library(),
        }
        if self.embeddings_config is not None:
            cfg["embeddings"] = self.embeddings_config
        if self.state_ipc is not None:
            cfg["state_ipc"] = self.state_ipc
        return cfg

    def send_embeddings_update(self, update: dict[str, Any]) -> None:
        """Forward a live embeddings/enrichment config update to frigate-detector."""
        with self._stdin_lock:
            self._send({"command": "embeddings_update", **update})

    def send_ptz_runtime(
        self,
        camera: str,
        status: dict[str, Any],
        *,
        clear_tracking: bool = False,
    ) -> None:
        """Forward PTZ autotracker initialization/calibration runtime status."""
        cmd = {
            "command": "ptz_runtime",
            "name": camera,
            "status": status,
            "clear_tracking": clear_tracking,
        }
        with self._stdin_lock:
            self._ptz_runtime[camera] = {**cmd, "clear_tracking": False}
            self._send(cmd)

    def embeddings_stats(self) -> dict[str, Any]:
        """Read the latest embeddings & enrichment metrics snapshot from /dev/shm."""
        try:
            with open(self.embeddings_stats_path, encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except OSError, ValueError:
            return {}

    def _reset_detection_starts(self) -> None:
        for stats in self._runner_stats.values():
            struct.pack_into("<d", stats, 0, 0.0)

    def _send(self, command: dict[str, Any]) -> None:
        """Send a command to the running server. Call with _stdin_lock."""
        process = self.process

        if process is None or process.stdin is None or process.poll() is not None:
            # a restarted server receives all cameras when it starts
            return

        try:
            process.stdin.write(json.dumps(command) + "\n")
            process.stdin.flush()
        except OSError, ValueError:
            # it is exiting, which the supervisor finds out when it waits
            pass

    def track_camera(self, runner_name: str, setup: dict[str, Any]) -> None:
        """Track a camera on a specific runner, or update how it is tracked."""
        command = {"command": "camera", **setup, "runner": runner_name}

        with self._stdin_lock:
            self._cameras[setup["name"]] = command
            self._send(command)

    def set_region_grid(
        self,
        camera: str,
        grid: list[list[dict[str, Any]]],
        runner_name: str | None = None,
    ) -> None:
        with self._stdin_lock:
            command = self._cameras.get(camera)

            if command is None:
                return

            if runner_name is not None and command.get("runner") != runner_name:
                return

            command["region_grid"] = grid
            self._send({"command": "region_grid", "name": camera, "grid": grid})

    def untrack_camera(self, camera: str, runner_name: str | None = None) -> None:
        with self._stdin_lock:
            command = self._cameras.get(camera)

            if command is None:
                return

            if runner_name is not None and command.get("runner") != runner_name:
                return

            self._cameras.pop(camera, None)
            self._ptz_runtime.pop(camera, None)
            self._send({"command": "remove_camera", "name": camera})

    def camera_stats(self) -> dict[str, Any]:
        try:
            with open(self.camera_stats_path) as f:
                stats: dict[str, Any] = json.load(f)
        except OSError, ValueError:
            return {}

        return stats

    def _start_supervisor(self) -> None:
        self._supervisor = threading.Thread(
            target=self._supervise, name="inference_server", daemon=True
        )
        self._supervisor.start()

    def _spawn(self) -> subprocess.Popen[str]:
        # a fresh server is not detecting, whatever the last one was doing
        self._reset_detection_starts()

        env = os.environ.copy()
        library = onnxruntime_library()

        if library is not None:
            env["ORT_DYLIB_PATH"] = library

        process = subprocess.Popen(
            [self.binary],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        stdin: IO[str] = process.stdin  # type: ignore[assignment]

        # stdin stays open: the server exits when it closes
        try:
            stdin.write(json.dumps(self._server_config()) + "\n")
            stdin.flush()
        except BrokenPipeError:
            # it already exited, which the supervisor finds out when it waits
            pass

        logger.info("Inference server started: %s", process.pid)
        return process

    def _forward_logs(self, process: subprocess.Popen[str]) -> None:
        stdout: IO[str] = process.stdout  # type: ignore[assignment]

        for line in stdout:
            level_name, _, message = line.rstrip().partition(" ")
            level = logging.getLevelNamesMapping().get(level_name)

            if level is None:
                self.server_logger.info("%s", line.rstrip())
            else:
                self.server_logger.log(level, "%s", message)

    def _should_stop(self) -> bool:
        return self._stopping or self.stop_event.is_set()

    def _supervise(self) -> None:
        while True:
            with self._lock:
                if self._should_stop():
                    return

                try:
                    process = self._spawn()
                except OSError:
                    logger.exception("Failed to start inference server")
                    return

                self._generation += 1

                with self._stdin_lock:
                    self.process = process

                    for command in self._cameras.values():
                        self._send(command)

                    for ptz_cmd in self._ptz_runtime.values():
                        self._send(ptz_cmd)

            self._forward_logs(process)
            code = process.wait()

            for stream in (process.stdin, process.stdout):
                try:
                    stream.close()  # type: ignore[union-attr]
                except OSError:
                    pass

            if self._should_stop():
                return

            with self._lock:
                restart_requested = self._restart_requested
                self._restart_requested = False

            if restart_requested:
                continue

            now = time.monotonic()
            self._exits.append(now)

            if len(self._exits) == MAX_RESTARTS and now - self._exits[0] < (
                RESTART_WINDOW_S
            ):
                logger.error(
                    "Inference server keeps exiting (code %s), not restarting it",
                    code,
                )
                return

            logger.warning("Inference server exited with code %s, restarting it", code)
            self.stop_event.wait(1)

    def restart_if_generation(self, generation: int) -> bool:
        """Restart the server once for the given generation.

        If another runner already initiated a restart for this generation, this
        is a no-op and returns False.

        Args:
            generation: The server generation observed when a stall was seen

        Returns:
            True if this call killed the process or restarted a stopped supervisor
        """
        with self._lock:
            if self._should_stop():
                return False

            if self._generation != generation or self._killed_generation == generation:
                return False

            process = self.process
            if process is not None and process.poll() is None:
                logger.info("Detection process didn't recover, force killing")
                self._restart_requested = True
                self._killed_generation = generation
                self._reset_detection_starts()
                process.kill()
                return True

            if not self.is_alive():
                self._killed_generation = generation
                self._exits.clear()
                self._start_supervisor()
                return True

            return False

    def start_or_restart(self, stats: mmap.mmap | None = None) -> None:
        """Restart the server when a runner looks stuck, unless it recovers.

        The runner gets RECOVERY_TIMEOUT_S to finish the detection before the
        shared server is killed and started again. Concurrent or sequential
        stall reports for the same process generation only restart it once.
        """
        with self._lock:
            generation = self._generation
            process = self.process

        if process is not None and process.poll() is None:
            logger.info("Waiting for detection process to recover")
            deadline = time.monotonic() + RECOVERY_TIMEOUT_S

            while (
                time.monotonic() < deadline
                and process.poll() is None
                and self.generation == generation
                and not self._should_stop()
            ):
                if (
                    stats is not None
                    and float(struct.unpack_from(STATS_FORMAT, stats)[0]) == 0.0
                ):
                    logger.info("Detection process recovered before restart")
                    return

                self.stop_event.wait(0.5)

            if process.poll() is None and self.generation == generation:
                self.restart_if_generation(generation)
                return

        if not self.is_alive() and not self._should_stop():
            self.restart_if_generation(generation)

    def stop(self) -> None:
        with self._lock:
            if self._stopping:
                return

            self._stopping = True
            process = self.process

        if process is not None and process.poll() is None:
            logger.info("Waiting for detection process to exit gracefully")

            try:
                process.stdin.close()  # type: ignore[union-attr]
                process.wait(timeout=5)
            except OSError, subprocess.TimeoutExpired:
                logger.info("Detection process didn't exit, force killing")
                process.kill()
                process.wait()

        if self._supervisor is not None:
            self._supervisor.join(timeout=5)

        logger.info("Detection process has exited")

        for path in (
            *self._runner_stats_paths.values(),
            self.camera_stats_path,
            self.embeddings_stats_path,
            self.enrichment_socket,
        ):
            try:
                os.unlink(path)
            except OSError:
                pass


class ObjectDetectProcess:
    """Handle for one detector runner, either shared via InferenceServer or standalone.

    When `server` is provided, lifecycle supervision, process restarts, and
    stdin commands are delegated to the shared `InferenceServer` while this
    handle tracks its own runner's stats block and cameras. When `server` is
    None, this class runs a standalone single-runner `frigate-detector` process.
    """

    def __init__(
        self,
        name: str,
        model: ModelConfig,
        detector_config: DetectorConfig,
        stop_event: MpEvent,
        stats_path: str,
        camera_stats_path: str | None = None,
        output_endpoint: str = TRACKED_OBJECTS_ENDPOINT,
        shm_dir: str = SHM_DIR,
        binary: str = DETECTOR_BINARY,
        server: InferenceServer | None = None,
        stats: mmap.mmap | None = None,
    ) -> None:
        self.name = name
        self.model = model
        self.detector_config = detector_config
        self.stop_event = stop_event
        self.stats_path = stats_path
        self._server = server
        self.camera_stats_path = (
            server.camera_stats_path
            if server is not None
            else (camera_stats_path or f"{stats_path}_cameras.json")
        )
        self.output_endpoint = output_endpoint
        self.shm_dir = shm_dir
        self.binary = binary
        self._detect_process: subprocess.Popen[str] | None = None
        self.detector_logger = logging.getLogger(f"frigate.detector.{name}")
        self._stopping = False
        self._restart_requested = False
        self._exits: deque[float] = deque(maxlen=MAX_RESTARTS)
        self._lock = threading.Lock()
        # the cameras' latest commands, sent again to a restarted detector
        self._cameras: dict[str, dict[str, Any]] = {}
        self._stdin_lock = threading.Lock()
        self._supervisor: threading.Thread | None = None

        if server is not None and stats is not None:
            self._stats = stats
        else:
            # the file lives as long as the supervisor, so the average speed
            # carries over detector restarts as it did before
            with open(stats_path, "w+b") as f:
                f.truncate(STATS_SIZE)
                self._stats = mmap.mmap(f.fileno(), STATS_SIZE)

        if server is None:
            self._start_supervisor()

    @property
    def detect_process(self) -> subprocess.Popen[str] | None:
        if self._server is not None:
            return self._server.process

        return self._detect_process

    @detect_process.setter
    def detect_process(self, value: subprocess.Popen[str] | None) -> None:
        self._detect_process = value

    @property
    def detection_start(self) -> float:
        """When the running detection started on the monotonic clock, or 0."""
        return float(struct.unpack_from(STATS_FORMAT, self._stats)[0])

    @property
    def avg_inference_speed(self) -> float:
        """Average inference time in seconds, 0 until the first detection."""
        return float(struct.unpack_from(STATS_FORMAT, self._stats)[1])

    @property
    def pid(self) -> int | None:
        return self.detect_process.pid if self.detect_process else None

    def is_alive(self) -> bool:
        """Whether the detector is running or being restarted."""
        if self._server is not None:
            return self._server.is_alive()

        return self._supervisor is not None and self._supervisor.is_alive()

    def _detector_config(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "path": self.model.path,
            "model_type": self.model.model_type.value,
            "width": self.model.width,
            "height": self.model.height,
            "input_tensor": self.model.input_tensor.value,
            "input_dtype": self.model.input_dtype.value,
            "device": self.detector_config.device,
            "output_endpoint": self.output_endpoint,
            "shm_dir": self.shm_dir,
            "stats_path": self.stats_path,
            "camera_stats_path": self.camera_stats_path,
            "cache_dir": MODEL_CACHE_DIR,
            "tensorrt_fp16": os.environ.get("USE_FP16", "False").lower() == "true",
            "migraphx_library": migraphx_library(),
        }

    @property
    def cameras(self) -> list[str]:
        if self._server is not None:
            return self._server.cameras_for_runner(self.name)

        with self._stdin_lock:
            return list(self._cameras)

    def _send(self, command: dict[str, Any]) -> None:
        """Send a command to the running detector. Call with _stdin_lock."""
        process = self.detect_process

        if process is None or process.stdin is None or process.poll() is not None:
            # a restarted detector gets the cameras when it starts
            return

        try:
            process.stdin.write(json.dumps(command) + "\n")
            process.stdin.flush()
        except OSError, ValueError:
            # it is exiting, which the supervisor finds out when it waits
            pass

    def track_camera(self, setup: dict[str, Any]) -> None:
        """Track a camera, or update how it is tracked.

        Args:
            setup: The camera's name and tracking settings (see host.rs)
        """
        if self._server is not None:
            self._server.track_camera(self.name, setup)
            return

        command = {"command": "camera", **setup}

        with self._stdin_lock:
            self._cameras[setup["name"]] = command
            self._send(command)

    def set_region_grid(self, camera: str, grid: list[list[dict[str, Any]]]) -> None:
        if self._server is not None:
            self._server.set_region_grid(camera, grid, runner_name=self.name)
            return

        with self._stdin_lock:
            command = self._cameras.get(camera)

            if command is None:
                return

            command["region_grid"] = grid
            self._send({"command": "region_grid", "name": camera, "grid": grid})

    def untrack_camera(self, camera: str) -> None:
        if self._server is not None:
            self._server.untrack_camera(camera, runner_name=self.name)
            return

        with self._stdin_lock:
            if self._cameras.pop(camera, None) is not None:
                self._send({"command": "remove_camera", "name": camera})

    def camera_stats(self) -> dict[str, Any]:
        """The detector's pid and the stats of each camera it tracks.

        Returns:
            `{"pid": ..., "cameras": {name: {...}}}`, empty before the
            detector first wrote them
        """
        if self._server is not None:
            return self._server.camera_stats()

        try:
            with open(self.camera_stats_path) as f:
                stats: dict[str, Any] = json.load(f)
        except OSError, ValueError:
            return {}

        return stats

    def _start_supervisor(self) -> None:
        self._supervisor = threading.Thread(
            target=self._supervise, name=f"detector:{self.name}", daemon=True
        )
        self._supervisor.start()

    def _spawn(self) -> subprocess.Popen[str]:
        # a fresh detector isn't detecting, whatever the last one was doing
        struct.pack_into("<d", self._stats, 0, 0.0)

        env = os.environ.copy()
        library = onnxruntime_library()

        if library is not None:
            env["ORT_DYLIB_PATH"] = library

        process = subprocess.Popen(
            [self.binary],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        stdin: IO[str] = process.stdin  # type: ignore[assignment]

        # stdin stays open: the detector exits when it closes
        try:
            stdin.write(json.dumps(self._detector_config()) + "\n")
            stdin.flush()
        except BrokenPipeError:
            # it already exited, which the supervisor finds out when it waits
            pass

        logger.info("Detector %s started: %s", self.name, process.pid)
        return process

    def _forward_logs(self, process: subprocess.Popen[str]) -> None:
        stdout: IO[str] = process.stdout  # type: ignore[assignment]

        for line in stdout:
            level_name, _, message = line.rstrip().partition(" ")
            level = logging.getLevelNamesMapping().get(level_name)

            if level is None:
                self.detector_logger.info("%s", line.rstrip())
            else:
                self.detector_logger.log(level, "%s", message)

    def _should_stop(self) -> bool:
        return self._stopping or self.stop_event.is_set()

    def _supervise(self) -> None:
        while True:
            with self._lock:
                if self._should_stop():
                    return

                try:
                    process = self._spawn()
                except OSError:
                    logger.exception("Failed to start detector %s", self.name)
                    return

                with self._stdin_lock:
                    self.detect_process = process

                    for command in self._cameras.values():
                        self._send(command)

            self._forward_logs(process)
            code = process.wait()

            for stream in (process.stdin, process.stdout):
                try:
                    stream.close()  # type: ignore[union-attr]
                except OSError:
                    pass

            if self._should_stop():
                return

            if self._restart_requested:
                self._restart_requested = False
                continue

            now = time.monotonic()
            self._exits.append(now)

            if len(self._exits) == MAX_RESTARTS and now - self._exits[0] < (
                RESTART_WINDOW_S
            ):
                logger.error(
                    "Detector %s keeps exiting (code %s), not restarting it",
                    self.name,
                    code,
                )
                return

            logger.warning(
                "Detector %s exited with code %s, restarting it", self.name, code
            )
            self.stop_event.wait(1)

    def start_or_restart(self) -> None:
        """Restart a detector whose detection looks stuck, unless it recovers.

        The detector gets RECOVERY_TIMEOUT_S to finish the detection before it
        is killed and started again.
        """
        if self._server is not None:
            self._server.start_or_restart(self._stats)
            return

        process = self.detect_process

        if process is not None and process.poll() is None:
            logger.info("Waiting for detection process to recover...")
            deadline = time.monotonic() + RECOVERY_TIMEOUT_S

            while time.monotonic() < deadline and process.poll() is None:
                if self.detection_start == 0.0:
                    logger.info("Detection process recovered before restart")
                    return

                self.stop_event.wait(0.5)

            if process.poll() is None:
                logger.info("Detection process didn't recover. Force killing...")
                self._restart_requested = True
                process.kill()

        if not self.is_alive() and not self._should_stop():
            self._exits.clear()
            self._start_supervisor()

    def stop(self) -> None:
        if self._server is not None:
            self._server.stop()
            return

        with self._lock:
            self._stopping = True
            process = self.detect_process

        if process is not None and process.poll() is None:
            logger.info("Waiting for detection process to exit gracefully...")

            try:
                process.stdin.close()  # type: ignore[union-attr]
                process.wait(timeout=5)
            except OSError, subprocess.TimeoutExpired:
                logger.info("Detection process didn't exit. Force killing...")
                process.kill()
                process.wait()

        if self._supervisor is not None:
            self._supervisor.join(timeout=5)

        logger.info("Detection process has exited...")

        for path in (self.stats_path, self.camera_stats_path):
            try:
                os.unlink(path)
            except OSError:
                pass
