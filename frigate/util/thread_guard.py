"""Run a maintainer thread in the main process and restart it when it crashes."""

import logging
import threading
import time
from collections.abc import Callable
from multiprocessing.synchronize import Event as MpEvent
from typing import Protocol

logger = logging.getLogger(__name__)

INITIAL_BACKOFF_S = 1.0
MAX_BACKOFF_S = 60.0
# a worker that ran this long before it crashed starts the backoff over
HEALTHY_RUN_S = 60.0


class GuardedWorker(Protocol):
    def run(self) -> None: ...


class ThreadGuard(threading.Thread):
    """Run a worker's run() in this thread and restart it with backoff.

    A worker that moved from its own process into the main process loses the
    watchdog that restarted the process, and an uncaught exception in a thread
    only ends that thread. The guard builds a fresh worker from the factory for
    every run, so the worker opens its sockets in the thread that uses them and
    a restart never reuses state from the run that crashed. Exiting while
    Frigate keeps running counts as a crash.
    """

    def __init__(
        self,
        name: str,
        factory: Callable[[], GuardedWorker],
        stop_event: MpEvent,
        initial_backoff: float = INITIAL_BACKOFF_S,
        max_backoff: float = MAX_BACKOFF_S,
        healthy_run: float = HEALTHY_RUN_S,
    ) -> None:
        super().__init__(name=name, daemon=True)
        self.factory = factory
        self.stop_event = stop_event
        self.initial_backoff = initial_backoff
        self.max_backoff = max_backoff
        self.healthy_run = healthy_run
        self.restarts = 0

    def run(self) -> None:
        backoff = self.initial_backoff

        while not self.stop_event.is_set():
            started = time.monotonic()

            try:
                self.factory().run()
            except Exception:
                logger.exception("%s crashed", self.name)
            else:
                if self.stop_event.is_set():
                    break

                logger.error("%s exited while Frigate is running", self.name)

            if time.monotonic() - started >= self.healthy_run:
                backoff = self.initial_backoff

            logger.info("Restarting %s in %.1f seconds", self.name, backoff)

            if self.stop_event.wait(backoff):
                break

            self.restarts += 1
            backoff = min(backoff * 2, self.max_backoff)
