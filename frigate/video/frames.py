"""Frames for a camera's tracker, announced by the stream server.

The stream server decodes each camera once, writes the frames into the
camera's shared memory slots, and announces each one on a Unix socket: the
slot index (u32) and the frame time (f64), little endian. The tracker answers
every announcement it takes with one byte, and the server skips frames while
two are unanswered, as the old frame queue held two.
"""

import os
import queue
import select
import socket
import struct
import time

from frigate.const import CACHE_DIR

MESSAGE = struct.Struct("<Id")


def frame_socket_path(camera: str) -> str:
    return os.path.join(CACHE_DIR, f"frames_{camera}.sock")


class FrameReceiver:
    """Takes a camera's frames like the queue it replaces.

    `get` returns `(frame_name, frame_time)` and raises `queue.Empty`;
    the connection is made, and remade after the server restarts, as needed.
    """

    def __init__(self, camera: str, path: str | None = None) -> None:
        self.camera = camera
        self.path = path or frame_socket_path(camera)
        self._socket: socket.socket | None = None
        self._buffer = b""

    def _connect(self) -> bool:
        if self._socket is not None:
            return True

        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)

        try:
            sock.connect(self.path)
        except OSError:
            sock.close()
            return False

        self._socket = sock
        self._buffer = b""
        return True

    def _disconnect(self) -> None:
        if self._socket is not None:
            self._socket.close()

        self._socket = None
        self._buffer = b""

    def _read(self, timeout: float) -> None:
        """Wait up to timeout for more of the next announcement."""
        assert self._socket is not None
        readable, _, _ = select.select([self._socket], [], [], max(timeout, 0))

        if not readable:
            return

        try:
            data = self._socket.recv(4096)
        except OSError:
            data = b""

        if not data:
            # the server went away; its replacement makes a new socket
            self._disconnect()
            return

        self._buffer += data

    def get(
        self, block: bool = True, timeout: float | None = None
    ) -> tuple[str, float]:
        deadline = time.monotonic() + (timeout if timeout is not None else 1e9)

        while True:
            if len(self._buffer) >= MESSAGE.size:
                slot, frame_time = MESSAGE.unpack_from(self._buffer)
                self._buffer = self._buffer[MESSAGE.size :]

                try:
                    self._socket.sendall(b"\x01")  # type: ignore[union-attr]
                except OSError:
                    self._disconnect()

                return f"{self.camera}_frame{slot}", frame_time

            remaining = deadline - time.monotonic() if block else 0

            if not self._connect():
                if remaining <= 0:
                    raise queue.Empty

                # the server hasn't made the socket yet
                time.sleep(min(remaining, 0.25))
                continue

            self._read(remaining)

            if remaining <= 0 and len(self._buffer) < MESSAGE.size:
                raise queue.Empty

    def empty(self) -> bool:
        if len(self._buffer) >= MESSAGE.size:
            return False

        if self._connect():
            self._read(0)

        return len(self._buffer) < MESSAGE.size

    def close(self) -> None:
        self._disconnect()
