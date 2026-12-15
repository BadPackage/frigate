# In log.py
import atexit
import logging
import os
import re
import sys
import threading
from collections import deque
from collections.abc import Callable
from datetime import datetime
from enum import Enum
from logging.handlers import QueueHandler, QueueListener
from multiprocessing.managers import SyncManager
from queue import Queue
from typing import Any, TypeVar

from frigate.util.builtin import clean_camera_user_pass

# lets a decorator keep the signature of the function it wraps
_F = TypeVar("_F", bound=Callable[..., Any])

ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")

_LEVELS = {
    logging.DEBUG: ("DEBUG", "34"),
    logging.INFO: ("INFO", "32"),
    logging.WARNING: ("WARN", "33"),
    logging.ERROR: ("ERROR", "31"),
    logging.CRITICAL: ("ERROR", "1;31"),
}


def strip_ansi(text: str) -> str:
    return ANSI_ESCAPE.sub("", text)


class RustFormatter(logging.Formatter):
    """Formats records the way tracing-subscriber prints them by default.

    `2026-12-15T10:42:01.123456+01:00  INFO frigate.app: message`
    """

    def __init__(self, color: bool) -> None:
        super().__init__()
        self.color = color

    def _paint(self, code: str, text: str) -> str:
        return f"\x1b[{code}m{text}\x1b[0m" if self.color else text

    def format(self, record: logging.LogRecord) -> str:
        level, code = _LEVELS.get(
            record.levelno, (record.levelname, "35" if record.levelno < 10 else "0")
        )
        timestamp = (
            datetime.fromtimestamp(record.created)
            .astimezone()
            .isoformat("T", "microseconds")
        )
        message = record.getMessage()

        if record.exc_info and not record.exc_text:
            record.exc_text = self.formatException(record.exc_info)

        if record.exc_text:
            message = f"{message}\n{record.exc_text}"

        if record.stack_info:
            message = f"{message}\n{self.formatStack(record.stack_info)}"

        return (
            f"{self._paint('2', timestamp)} {self._paint(code, f'{level:>5}')} "
            f"{self._paint('2', f'{record.name}:')} {message}"
        )


def _use_color() -> bool:
    if os.environ.get("NO_COLOR"):
        return False

    return os.environ.get("FRIGATE_LOG_COLOR", "1").lower() not in ("0", "false", "no")


LOG_HANDLER = logging.StreamHandler()
LOG_HANDLER.setFormatter(RustFormatter(_use_color()))


class LogLevel(str, Enum):
    debug = "debug"
    info = "info"
    warning = "warning"
    error = "error"
    critical = "critical"


log_listener: QueueListener | None = None
log_queue: Queue | None = None


def setup_logging(manager: SyncManager) -> None:
    global log_listener, log_queue
    log_queue = manager.Queue()
    log_listener = QueueListener(log_queue, LOG_HANDLER, respect_handler_level=True)

    atexit.register(_stop_logging)
    log_listener.start()

    logging.basicConfig(
        level=logging.INFO,
        handlers=[],
        force=True,
    )

    logging.getLogger().addHandler(QueueHandler(log_listener.queue))


def _stop_logging() -> None:
    global log_listener
    if log_listener is not None:
        log_listener.stop()
        log_listener = None


def apply_log_levels(default: str, log_levels: dict[str, LogLevel]) -> None:
    logging.getLogger().setLevel(default)

    log_levels = {
        "httpx": LogLevel.error,
        "httpx2": LogLevel.error,
        "matplotlib": LogLevel.error,
        "werkzeug": LogLevel.error,
        "ws4py": LogLevel.error,
        "PIL": LogLevel.warning,
        "numba": LogLevel.warning,
        "google_genai.models": LogLevel.warning,
        **log_levels,
    }

    for log, level in log_levels.items():
        logging.getLogger(log).setLevel(level.value.upper())


# When a multiprocessing.Process exits, python tries to flush stdout and stderr. However, if the
# process is created after a thread (for example a logging thread) is created and the process fork
# happens while an internal lock is held, the stdout/err flush can cause a deadlock.
#
# https://github.com/python/cpython/issues/91776
def reopen_std_streams() -> None:
    sys.stdout = os.fdopen(1, "w")
    sys.stderr = os.fdopen(2, "w")


os.register_at_fork(after_in_child=reopen_std_streams)


# based on https://codereview.stackexchange.com/a/17959
class LogPipe(threading.Thread):
    def __init__(self, log_name: str, level: int = logging.ERROR):
        """Setup the object with a logger and start the thread"""
        super().__init__(daemon=False)
        self.logger = logging.getLogger(log_name)
        self.level = level
        self.deque: deque[str] = deque(maxlen=100)
        self.fdRead, self.fdWrite = os.pipe()
        self.pipeReader = os.fdopen(self.fdRead)
        self.start()

    def cleanup_log(self, log: str) -> str:
        """Cleanup the log line to remove sensitive info and string tokens."""
        log = clean_camera_user_pass(log).strip("\n")
        return log

    def fileno(self) -> int:
        """Return the write file descriptor of the pipe"""
        return self.fdWrite

    def run(self) -> None:
        """Run the thread, logging everything."""
        for line in iter(self.pipeReader.readline, ""):
            self.deque.append(self.cleanup_log(line))

        self.pipeReader.close()

    def dump(self) -> None:
        if not self.deque:
            return

        self.logger.log(
            self.level,
            "The following ffmpeg logs include the last 100 lines prior to exit.",
        )

        while len(self.deque) > 0:
            self.logger.log(self.level, self.deque.popleft())

    def close(self) -> None:
        """Close the write end of the pipe."""
        os.close(self.fdWrite)
