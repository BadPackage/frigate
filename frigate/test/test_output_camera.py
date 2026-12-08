"""Tests for lazy JSMpeg camera FFmpeg lifecycle."""

import os
import shutil
import threading
import time
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from frigate.output.camera import JsmpegCamera


class _FakePipeProcess:
    """In-memory subprocess.Popen stand-in backed by real OS pipes.

    Echoes stdin chunks to stdout so FFMpegConverter and BroadcastThread run
    their real blocking pipe and thread lifecycle logic.
    """

    def __init__(self, cmd: list[str], **_kwargs: Any) -> None:
        self.cmd = cmd
        in_r, in_w = os.pipe()
        out_r, out_w = os.pipe()
        self._in_r = os.fdopen(in_r, "rb", buffering=0)
        self.stdin = os.fdopen(in_w, "wb", buffering=0)
        self.stdout = os.fdopen(out_r, "rb")
        self._out_w = os.fdopen(out_w, "wb", buffering=0)
        self._exit_code: int | None = None
        self._exit_event = threading.Event()
        self.received_frames: list[bytes] = []
        self.terminated = False
        self.killed = False
        self._worker = threading.Thread(target=self._pump, daemon=True)
        self._worker.start()

    def _pump(self) -> None:
        try:
            while not self._exit_event.is_set():
                chunk = self._in_r.read(65536)
                if not chunk:
                    break
                self.received_frames.append(chunk)
                try:
                    self._out_w.write(b"ts:" + chunk)
                except OSError:
                    break
        except OSError:
            pass
        finally:
            if self._exit_code is None:
                self._exit_code = 0
            for handle in (self._in_r, self._out_w):
                try:
                    handle.close()
                except OSError:
                    pass
            self._exit_event.set()

    def poll(self) -> int | None:
        return self._exit_code

    def terminate(self) -> None:
        self.terminated = True
        if self._exit_code is None:
            self._exit_code = -15
        try:
            self.stdin.close()
        except OSError:
            pass
        self._exit_event.set()
        try:
            self._out_w.close()
        except OSError:
            pass

    def kill(self) -> None:
        self.killed = True
        self.terminate()
        self._exit_code = -9

    def wait(self, timeout: float | None = None) -> int:
        self._worker.join(timeout=timeout)
        return self._exit_code if self._exit_code is not None else 0


class _FakeWebSocket:
    def __init__(self, path: str, role: str = "admin", terminated: bool = False):
        self.environ = {"PATH_INFO": path, "HTTP_REMOTE_ROLE": role}
        self.terminated = terminated
        self.sent: list[tuple[bytes, bool]] = []
        self.received_event = threading.Event()

    def send(self, data: bytes, binary: bool = False) -> None:
        self.sent.append((data, binary))
        self.received_event.set()


class _FakeWebSocketServer:
    def __init__(self) -> None:
        self.manager = SimpleNamespace(
            lock=threading.Lock(),
            websockets={},
        )

    def add_client(self, key: str, ws: _FakeWebSocket) -> None:
        with self.manager.lock:
            self.manager.websockets[key] = ws

    def remove_client(self, key: str) -> None:
        with self.manager.lock:
            self.manager.websockets.pop(key, None)


def _make_camera_config(name: str = "front_door") -> Any:
    return SimpleNamespace(
        name=name,
        ffmpeg=SimpleNamespace(ffmpeg_path="ffmpeg"),
        detect=SimpleNamespace(fps=5),
        live=SimpleNamespace(height=720, quality=8),
        frame_shape=(1080, 1920),
    )


def _wait_until(predicate: Any, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


class TestJsmpegCameraLazySpawning(unittest.TestCase):
    def setUp(self) -> None:
        self.stop_event = threading.Event()
        self.ws_server = _FakeWebSocketServer()
        self.camera_config = _make_camera_config("front_door")
        self.frigate_config = SimpleNamespace()
        self.spawned: list[_FakePipeProcess] = []

    def _popen_factory(self, cmd: list[str], **kwargs: Any) -> _FakePipeProcess:
        proc = _FakePipeProcess(cmd, **kwargs)
        self.spawned.append(proc)
        return proc

    @staticmethod
    def _allow_admin(ws: Any, _camera: str, _config: Any) -> bool:
        return ws.environ.get("HTTP_REMOTE_ROLE") == "admin"

    def test_no_ffmpeg_spawned_without_connected_clients(self) -> None:
        with (
            patch("frigate.output.camera.sp.Popen", side_effect=self._popen_factory),
            patch(
                "frigate.output.camera.ws_has_camera_access",
                side_effect=self._allow_admin,
            ),
        ):
            cam = JsmpegCamera(
                self.camera_config,
                self.frigate_config,
                self.stop_event,  # type: ignore[arg-type]
                self.ws_server,
                idle_timeout=0.1,
            )

            # No client connected at all
            self.assertEqual(len(self.spawned), 0)
            self.assertFalse(cam.is_running)

            cam.write_frame(b"frame-1")
            self.assertEqual(len(self.spawned), 0)

            # Client on a different camera or unauthorized role does not start FFmpeg
            self.ws_server.add_client("other", _FakeWebSocket("/back_door", "admin"))
            self.ws_server.add_client("unauth", _FakeWebSocket("/front_door", "guest"))
            self.ws_server.add_client(
                "closed", _FakeWebSocket("/front_door", "admin", terminated=True)
            )
            cam.write_frame(b"frame-2")
            self.assertEqual(len(self.spawned), 0)

            # stop() succeeds cleanly even when converter was never started
            cam.stop()
            cam.stop()

    def test_starts_on_client_connect_forwards_frames_and_stops_on_stop(self) -> None:
        with (
            patch("frigate.output.camera.sp.Popen", side_effect=self._popen_factory),
            patch(
                "frigate.output.camera.ws_has_camera_access",
                side_effect=self._allow_admin,
            ),
        ):
            cam = JsmpegCamera(
                self.camera_config,
                self.frigate_config,
                self.stop_event,  # type: ignore[arg-type]
                self.ws_server,
                idle_timeout=0.5,
            )

            viewer = _FakeWebSocket("/front_door", "admin")
            other_viewer = _FakeWebSocket("/back_door", "admin")
            self.ws_server.add_client("v1", viewer)
            self.ws_server.add_client("v2", other_viewer)

            cam.write_frame(b"hello-yuv")

            self.assertEqual(len(self.spawned), 1)
            self.assertTrue(cam.is_running)
            self.assertTrue(viewer.received_event.wait(timeout=2.0))
            self.assertEqual(viewer.sent, [(b"ts:hello-yuv", True)])
            self.assertEqual(other_viewer.sent, [])

            cam.stop()
            self.assertFalse(cam.is_running)
            self.assertIsNotNone(self.spawned[0].poll())

    def test_grace_period_and_idle_shutdown_then_restart(self) -> None:
        with (
            patch("frigate.output.camera.sp.Popen", side_effect=self._popen_factory),
            patch(
                "frigate.output.camera.ws_has_camera_access",
                side_effect=self._allow_admin,
            ),
        ):
            cam = JsmpegCamera(
                self.camera_config,
                self.frigate_config,
                self.stop_event,  # type: ignore[arg-type]
                self.ws_server,
                idle_timeout=0.15,
            )

            viewer = _FakeWebSocket("/front_door", "admin")
            self.ws_server.add_client("v1", viewer)
            cam.write_frame(b"frame-a")
            self.assertEqual(len(self.spawned), 1)
            self.assertTrue(viewer.received_event.wait(timeout=2.0))

            # Disconnect and quickly reconnect before grace period expires
            self.ws_server.remove_client("v1")
            time.sleep(0.03)
            self.assertTrue(cam.is_running)
            self.assertIsNone(self.spawned[0].poll())

            viewer2 = _FakeWebSocket("/front_door", "admin")
            self.ws_server.add_client("v2", viewer2)
            cam.write_frame(b"frame-b")
            # Reused existing FFmpeg process instead of spawning a new one
            self.assertEqual(len(self.spawned), 1)
            self.assertTrue(viewer2.received_event.wait(timeout=2.0))

            # Disconnect and wait past grace period without writing more frames
            self.ws_server.remove_client("v2")
            self.assertTrue(
                _wait_until(lambda: self.spawned[0].poll() is not None, timeout=2.0),
                "FFmpeg process did not shut down after idle grace period",
            )
            cam.check_idle()
            self.assertFalse(cam.is_running)

            # New viewer connecting later cleanly starts a fresh FFmpeg process
            viewer3 = _FakeWebSocket("/front_door", "admin")
            self.ws_server.add_client("v3", viewer3)
            cam.write_frame(b"frame-c")
            self.assertEqual(len(self.spawned), 2)
            self.assertTrue(viewer3.received_event.wait(timeout=2.0))
            self.assertEqual(viewer3.sent, [(b"ts:frame-c", True)])

            cam.stop()
            self.assertIsNotNone(self.spawned[1].poll())


class _SlowWebSocket(_FakeWebSocket):
    """Viewer whose sends take a while, so FFmpeg output backs up in the pipe."""

    def __init__(self, path: str, delay: float) -> None:
        super().__init__(path)
        self.delay = delay

    def send(self, data: bytes, binary: bool = False) -> None:
        time.sleep(self.delay)
        super().send(data, binary)


class _StuckWebSocket(_FakeWebSocket):
    """Viewer whose send never returns until released."""

    def __init__(self, path: str) -> None:
        super().__init__(path)
        self.release = threading.Event()

    def send(self, data: bytes, binary: bool = False) -> None:
        self.received_event.set()
        self.release.wait()


@unittest.skipIf(shutil.which("ffmpeg") is None, "ffmpeg is not installed")
class TestJsmpegCameraShutdownWithRealFfmpeg(unittest.TestCase):
    """Stopping a camera must not hang while FFmpeg has frames in flight."""

    def setUp(self) -> None:
        self.stop_event = threading.Event()
        self.ws_server = _FakeWebSocketServer()
        self.camera_config = _make_camera_config("front_door")
        self.camera_config.ffmpeg.ffmpeg_path = shutil.which("ffmpeg")
        # Random noise compresses badly, so each frame produces plenty of
        # mpeg1video output and fills the stdout pipe quickly
        height, width = self.camera_config.frame_shape
        self.frame = os.urandom(width * height * 3 // 2)

    def _camera(self) -> JsmpegCamera:
        return JsmpegCamera(
            self.camera_config,
            SimpleNamespace(),  # type: ignore[arg-type]
            self.stop_event,  # type: ignore[arg-type]
            self.ws_server,
        )

    def _feed_until_backed_up(self, cam: JsmpegCamera, viewer: Any) -> None:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            cam.write_frame(self.frame)
            time.sleep(0.02)
        self.assertTrue(viewer.received_event.is_set())

    def _assert_stop_returns(self, cam: JsmpegCamera, timeout: float) -> None:
        stopper = threading.Thread(target=cam.stop, daemon=True)
        stopper.start()
        stopper.join(timeout=timeout)
        self.assertFalse(stopper.is_alive(), "JsmpegCamera.stop() deadlocked")

    def test_stop_with_slow_viewer_drains_output_and_returns(self) -> None:
        with patch(
            "frigate.output.camera.ws_has_camera_access", return_value=True
        ):
            cam = self._camera()
            viewer = _SlowWebSocket("/front_door", delay=0.2)
            self.ws_server.add_client("slow", viewer)
            self._feed_until_backed_up(cam, viewer)
            converter = cam._converter
            assert converter is not None

            self._assert_stop_returns(cam, timeout=8.0)
            self.assertIsNotNone(converter.process.poll())

    def test_stop_with_stuck_viewer_is_bounded(self) -> None:
        with (
            patch("frigate.output.camera.ws_has_camera_access", return_value=True),
            patch("frigate.output.camera.SHUTDOWN_TIMEOUT_SECONDS", 1.0),
        ):
            cam = self._camera()
            viewer = _StuckWebSocket("/front_door")
            self.ws_server.add_client("stuck", viewer)
            self.addCleanup(viewer.release.set)
            self._feed_until_backed_up(cam, viewer)
            converter = cam._converter
            assert converter is not None

            self._assert_stop_returns(cam, timeout=8.0)
            self.assertIsNotNone(converter.process.poll())


if __name__ == "__main__":
    unittest.main()
