"""Metrics shared between a camera's tracker and the rest of Frigate."""

import mmap
import os
import struct
from multiprocessing.managers import SyncManager, ValueProxy

# where a camera's PTZ metrics are shared with its tracker in frigate-detector
PTZ_METRICS_DIR = "/dev/shm"

# start, stop and frame times and the zoom levels as little endian f64s, then
# the motor stopped and reset flags as a byte each (see host.rs)
PTZ_METRICS_SIZE = 64
_PTZ_VALUES = {
    "start_time": 0,
    "stop_time": 8,
    "frame_time": 16,
    "zoom_level": 24,
    "max_zoom": 32,
    "min_zoom": 40,
}
_PTZ_MOTOR_STOPPED = 48
_PTZ_RESET = 49


class CameraMetrics:
    camera_fps: ValueProxy[float]
    detection_fps: ValueProxy[float]
    detection_frame: ValueProxy[float]
    process_fps: ValueProxy[float]
    skipped_fps: ValueProxy[float]
    dropped_fps: ValueProxy[float]
    detect_cpu: ValueProxy[float]
    stream_cpu: ValueProxy[float]
    read_start: ValueProxy[float]
    audio_rms: ValueProxy[float]
    audio_dBFS: ValueProxy[float]

    process_pid: ValueProxy[int]
    capture_process_pid: ValueProxy[int]
    ffmpeg_pid: ValueProxy[int]
    reconnects_last_hour: ValueProxy[int]
    stalls_last_hour: ValueProxy[int]

    def __init__(self, manager: SyncManager):
        self.camera_fps = manager.Value("d", 0)
        self.detection_fps = manager.Value("d", 0)
        self.detection_frame = manager.Value("d", 0)
        self.process_fps = manager.Value("d", 0)
        self.skipped_fps = manager.Value("d", 0)
        self.dropped_fps = manager.Value("d", 0)
        # cpu use of the camera's tracker thread in its detector, in percent
        self.detect_cpu = manager.Value("d", 0)
        # cpu use of the camera's threads in the stream server, in percent
        self.stream_cpu = manager.Value("d", 0)
        self.read_start = manager.Value("d", 0)
        self.audio_rms = manager.Value("d", 0)
        self.audio_dBFS = manager.Value("d", 0)

        self.process_pid = manager.Value("i", 0)
        self.capture_process_pid = manager.Value("i", 0)
        self.ffmpeg_pid = manager.Value("i", 0)
        self.reconnects_last_hour = manager.Value("i", 0)
        self.stalls_last_hour = manager.Value("i", 0)


class _SharedValue:
    """A float in the shared block, with the `.value` of a `mp.Value`."""

    def __init__(self, block: mmap.mmap, offset: int) -> None:
        self._block = block
        self._offset = offset

    @property
    def value(self) -> float:
        return float(struct.unpack_from("<d", self._block, self._offset)[0])

    @value.setter
    def value(self, value: float) -> None:
        struct.pack_into("<d", self._block, self._offset, float(value))


class _SharedFlag:
    """A flag in the shared block, with the methods of a `mp.Event`."""

    def __init__(self, block: mmap.mmap, offset: int) -> None:
        self._block = block
        self._offset = offset

    def is_set(self) -> bool:
        return self._block[self._offset] != 0

    def set(self) -> None:
        self._block[self._offset] = 1

    def clear(self) -> None:
        self._block[self._offset] = 0


def ptz_metrics_path(camera: str) -> str:
    return os.path.join(PTZ_METRICS_DIR, f"frigate_ptz_{camera}")


class PTZMetrics:
    """A camera's PTZ state, shared by the autotracker and the camera's
    tracker, which runs in frigate-detector.

    With a camera name the values live in a file the tracker maps; without
    one (in tests) they live in anonymous memory.
    """

    def __init__(self, camera: str | None = None) -> None:
        self.path: str | None = None

        if camera is None:
            self._block = mmap.mmap(-1, PTZ_METRICS_SIZE)
        else:
            self.path = ptz_metrics_path(camera)

            with open(self.path, "w+b") as f:
                f.truncate(PTZ_METRICS_SIZE)
                self._block = mmap.mmap(f.fileno(), PTZ_METRICS_SIZE)

        self.start_time = _SharedValue(self._block, _PTZ_VALUES["start_time"])
        self.stop_time = _SharedValue(self._block, _PTZ_VALUES["stop_time"])
        self.frame_time = _SharedValue(self._block, _PTZ_VALUES["frame_time"])
        self.zoom_level = _SharedValue(self._block, _PTZ_VALUES["zoom_level"])
        self.max_zoom = _SharedValue(self._block, _PTZ_VALUES["max_zoom"])
        self.min_zoom = _SharedValue(self._block, _PTZ_VALUES["min_zoom"])

        self.motor_stopped = _SharedFlag(self._block, _PTZ_MOTOR_STOPPED)
        self.reset = _SharedFlag(self._block, _PTZ_RESET)

        self.motor_stopped.set()

    def close(self) -> None:
        """Remove the shared file of a camera that is gone."""
        if self.path is not None:
            try:
                os.unlink(self.path)
            except OSError:
                pass
