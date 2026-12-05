"""Object detection: the camera side client and the detector supervisor.

Inference runs in frigate-detector, a Rust binary built on ONNX Runtime. Each
configured device gets one detector process, which answers requests on its own
ZeroMQ REP socket. A camera copies its frame into its shared memory segment,
sends its name to one of its model's detectors and gets the detections back in
the reply.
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

import numpy as np
import zmq

from frigate.const import CACHE_DIR, MODEL_CACHE_DIR
from frigate.detectors.detector_config import DetectorConfig, ModelConfig
from frigate.detectors.device import DeviceSpec, runner_names
from frigate.util.builtin import EventsPerSecond
from frigate.util.image import UntrackedSharedMemory

if TYPE_CHECKING:
    from frigate.config import FrigateConfig

logger = logging.getLogger(__name__)

DETECTOR_BINARY = os.environ.get("FRIGATE_DETECTOR", "/usr/local/bin/frigate-detector")

# where Python's SharedMemory segments live, which the detector maps as files
SHM_DIR = "/dev/shm"

# a detection that takes longer than this is given up on by the camera
DETECT_TIMEOUT_MS = 5000

# rows of [class_id, score, y_min, x_min, y_max, x_max] in every reply
MAX_DETECTIONS = 20

# the detector's stats block: when the running detection started on the
# monotonic clock (0 when idle) and the average inference time in seconds
STATS_FORMAT = "<dd"
STATS_SIZE = struct.calcsize(STATS_FORMAT)

# a detector that exits this many times within the window is given up on, and
# the watchdog restarts Frigate as it did before detectors restarted themselves
MAX_RESTARTS = 5
RESTART_WINDOW_S = 60

# how long a detection that looks stuck gets to finish before the detector is
# killed and started again
RECOVERY_TIMEOUT_S = 30


@dataclass(frozen=True)
class DetectorRunner:
    """One detector process: a device running a model."""

    name: str
    model: ModelConfig
    device: DeviceSpec
    endpoint: str
    index: int


def detector_runners(config: FrigateConfig) -> list[DetectorRunner]:
    """Every detector process the config asks for, in config order.

    Args:
        config: The Frigate config

    Returns:
        A runner per device of every model, each with its own endpoint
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
        DetectorRunner(
            name=name,
            model=model,
            device=device,
            endpoint=f"ipc://{CACHE_DIR}/detector_{index}",
            index=index,
        )
        for index, (name, (model, device)) in enumerate(zip(names, pairs))
    ]


def detection_endpoints(config: FrigateConfig) -> dict[str, list[str]]:
    """The endpoints of each model's detectors, by scene."""
    endpoints: dict[str, list[str]] = {model.scene: [] for model in config.models}

    for runner in detector_runners(config):
        endpoints[runner.model.scene].append(runner.endpoint)

    return endpoints


class RemoteObjectDetector:
    """Sends a camera's frames to its model's detectors."""

    def __init__(
        self,
        name: str,
        labels: dict[int, str],
        endpoints: list[str],
        model_config: ModelConfig,
        stop_event: MpEvent,
    ):
        self.labels = labels
        self.name = name
        self.fps = EventsPerSecond()
        # class ids already warned about, so an incomplete labelmap logs once
        # per id instead of once per frame
        self.unnamed_class_ids: set[int] = set()
        self.stop_event = stop_event
        self.shm = UntrackedSharedMemory(name=self.name, create=False)
        self.np_shm: np.ndarray = np.ndarray(
            (1, model_config.height, model_config.width, 3),
            dtype=np.uint8,
            buffer=self.shm.buf,
        )
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REQ)
        # a request that times out must not block the next one, and a late
        # reply to it must not be taken for the next one's
        self.socket.setsockopt(zmq.REQ_RELAXED, 1)
        self.socket.setsockopt(zmq.REQ_CORRELATE, 1)
        # only hand requests to detectors that are running, so a restarting
        # one doesn't queue them; with several, requests take turns
        self.socket.setsockopt(zmq.IMMEDIATE, 1)
        self.socket.setsockopt(zmq.LINGER, 0)

        for endpoint in endpoints:
            self.socket.connect(endpoint)

    def _request(self) -> bytes | None:
        """Ask a detector for the detections of the frame in shared memory."""
        if not self.socket.poll(DETECT_TIMEOUT_MS, zmq.POLLOUT):
            return None

        self.socket.send_string(self.name)

        if not self.socket.poll(DETECT_TIMEOUT_MS, zmq.POLLIN):
            return None

        return self.socket.recv()

    def detect(self, tensor_input: np.ndarray, threshold: float = 0.4) -> list:
        detections: list = []

        if self.stop_event.is_set():
            return detections

        # copy input to shared memory
        self.np_shm[:] = tensor_input[:]

        try:
            reply = self._request()
        except zmq.ZMQError:
            logger.debug("Detection request for %s failed", self.name, exc_info=True)
            return detections

        if reply is None or len(reply) != MAX_DETECTIONS * 6 * 4:
            return detections

        for d in np.frombuffer(reply, dtype="<f4").reshape(MAX_DETECTIONS, 6):
            if d[1] < threshold:
                break

            class_id = int(d[0])
            label = self.labels.get(class_id)

            if label is None:
                if class_id not in self.unnamed_class_ids:
                    self.unnamed_class_ids.add(class_id)
                    logger.warning(
                        "Detector returned class id %d for %s, which the labelmap does not name. Check that labelmap_path matches the model",
                        class_id,
                        self.name,
                    )
                continue

            detections.append((label, float(d[1]), (d[2], d[3], d[4], d[5])))
        self.fps.update()
        return detections

    def cleanup(self) -> None:
        self.socket.close()
        self.context.destroy()
        self.shm.unlink()


def onnxruntime_library() -> str | None:
    """The ONNX Runtime library the detector loads.

    The standard amd64 image points ORT_DYLIB_PATH at a build with the
    OpenVINO execution provider. Otherwise it is the library of the image's
    onnxruntime package: the CPU, CUDA (TensorRT image) or ROCm build.
    """
    path = os.environ.get("ORT_DYLIB_PATH")

    if path and os.path.exists(path):
        return path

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

    try:
        import onnxruntime_ep_migraphx
    except ImportError:
        return None

    if detect_amd_gpu() is None:
        return None

    return str(onnxruntime_ep_migraphx.get_library_path())


class ObjectDetectProcess:
    """Runs one frigate-detector process and restarts it when it exits.

    The detector's log lines are forwarded to the frigate.detector.<name>
    logger, and its stats are read from a small file it keeps up to date.
    """

    def __init__(
        self,
        name: str,
        model: ModelConfig,
        detector_config: DetectorConfig,
        stop_event: MpEvent,
        endpoint: str,
        stats_path: str,
        shm_dir: str = SHM_DIR,
        binary: str = DETECTOR_BINARY,
    ):
        self.name = name
        self.model = model
        self.detector_config = detector_config
        self.stop_event = stop_event
        self.endpoint = endpoint
        self.stats_path = stats_path
        self.shm_dir = shm_dir
        self.binary = binary
        self.detect_process: subprocess.Popen[str] | None = None
        self.detector_logger = logging.getLogger(f"frigate.detector.{name}")
        self._stopping = False
        self._restart_requested = False
        self._exits: deque[float] = deque(maxlen=MAX_RESTARTS)
        self._lock = threading.Lock()

        # the file lives as long as the supervisor, so the average speed
        # carries over detector restarts as it did before
        with open(stats_path, "w+b") as f:
            f.truncate(STATS_SIZE)
            self._stats = mmap.mmap(f.fileno(), STATS_SIZE)

        self._supervisor: threading.Thread | None = None
        self._start_supervisor()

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
            "endpoint": self.endpoint,
            "shm_dir": self.shm_dir,
            "stats_path": self.stats_path,
            "cache_dir": MODEL_CACHE_DIR,
            "tensorrt_fp16": os.environ.get("USE_FP16", "False").lower() == "true",
            "migraphx_library": migraphx_library(),
        }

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
        """Log the detector's output until it exits."""
        stdout: IO[str] = process.stdout  # type: ignore[assignment]

        for line in stdout:
            level_name, _, message = line.rstrip().partition(" ")
            level = logging.getLevelNamesMapping().get(level_name)

            if level is None:
                # output that doesn't come from the detector's own logging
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

                self.detect_process = process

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
        with self._lock:
            self._stopping = True
            process = self.detect_process

        if process is not None and process.poll() is None:
            logger.info("Waiting for detection process to exit gracefully...")

            try:
                process.stdin.close()  # type: ignore[union-attr]
                process.wait(timeout=30)
            except OSError, subprocess.TimeoutExpired:
                logger.info("Detection process didn't exit. Force killing...")
                process.kill()
                process.wait()

        if self._supervisor is not None:
            self._supervisor.join(timeout=5)

        logger.info("Detection process has exited...")

        try:
            os.unlink(self.stats_path)
        except OSError:
            pass
