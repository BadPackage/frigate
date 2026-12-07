"""Where the stream server announces a camera's frames to its tracker.

The stream server decodes each camera once, writes the frames into the
camera's shared memory slots, and announces each one on a Unix socket: the
slot index (u32) and the frame time (f64), little endian. The tracker, in
frigate-detector, answers every announcement it takes with one byte, and the
server skips frames while two are unanswered.
"""

import os

from frigate.const import CACHE_DIR


def frame_socket_path(camera: str) -> str:
    return os.path.join(CACHE_DIR, f"frames_{camera}.sock")
