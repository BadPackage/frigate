import threading
import unittest

from frigate.util.thread_guard import ThreadGuard


class FlakyWorker:
    """Fails a set number of runs, then runs until stopped."""

    def __init__(
        self, state: dict[str, int], fail_runs: int, stop_event: threading.Event
    ) -> None:
        self.state = state
        self.fail_runs = fail_runs
        self.stop_event = stop_event

    def run(self) -> None:
        self.state["runs"] += 1

        if self.state["runs"] <= self.fail_runs:
            raise RuntimeError("worker failed")

        self.stop_event.wait()


class TestThreadGuard(unittest.TestCase):
    def make_guard(self, fail_runs: int, stop_event: threading.Event, **kwargs):
        state = {"runs": 0}
        factory_calls: list[FlakyWorker] = []

        def factory() -> FlakyWorker:
            worker = FlakyWorker(state, fail_runs, stop_event)
            factory_calls.append(worker)
            return worker

        guard = ThreadGuard(
            "test_worker",
            factory,
            stop_event,  # type: ignore[arg-type]
            initial_backoff=0.01,
            max_backoff=0.05,
            **kwargs,
        )
        return guard, state, factory_calls

    def test_restarts_crashed_worker_with_fresh_instance(self):
        stop_event = threading.Event()
        guard, state, workers = self.make_guard(2, stop_event)

        with self.assertLogs("frigate.util.thread_guard", level="ERROR") as logs:
            guard.start()

            for _ in range(200):
                if state["runs"] == 3:
                    break
                stop_event.wait(0.01)

            stop_event.set()
            guard.join(timeout=2)

        self.assertFalse(guard.is_alive())
        self.assertEqual(state["runs"], 3)
        self.assertEqual(guard.restarts, 2)
        self.assertEqual(len({id(w) for w in workers}), 3)
        # the traceback is logged, not just the message
        self.assertTrue(any("RuntimeError: worker failed" in o for o in logs.output))

    def test_clean_exit_on_stop_does_not_restart(self):
        stop_event = threading.Event()
        guard, state, _ = self.make_guard(0, stop_event)
        guard.start()

        for _ in range(200):
            if state["runs"] == 1:
                break
            stop_event.wait(0.01)

        stop_event.set()
        guard.join(timeout=2)

        self.assertFalse(guard.is_alive())
        self.assertEqual(state["runs"], 1)
        self.assertEqual(guard.restarts, 0)

    def test_exit_while_running_counts_as_crash(self):
        stop_event = threading.Event()
        runs: list[int] = []

        class ReturningWorker:
            def run(self) -> None:
                runs.append(1)

                if len(runs) >= 3:
                    stop_event.set()

        guard = ThreadGuard(
            "returning_worker",
            ReturningWorker,
            stop_event,  # type: ignore[arg-type]
            initial_backoff=0.01,
        )

        with self.assertLogs("frigate.util.thread_guard", level="ERROR") as logs:
            guard.start()
            guard.join(timeout=2)

        self.assertFalse(guard.is_alive())
        self.assertEqual(len(runs), 3)
        self.assertEqual(len(logs.records), 2)

    def test_backoff_doubles_up_to_max(self):
        stop_event = threading.Event()
        waits: list[float] = []

        class RecordingEvent:
            def is_set(self) -> bool:
                return stop_event.is_set()

            def wait(self, timeout: float) -> bool:
                waits.append(timeout)

                if len(waits) >= 5:
                    stop_event.set()

                return stop_event.is_set()

        def factory():
            raise RuntimeError("factory failed")

        guard = ThreadGuard(
            "backoff_worker",
            factory,
            RecordingEvent(),  # type: ignore[arg-type]
            initial_backoff=1.0,
            max_backoff=4.0,
        )

        with self.assertLogs("frigate.util.thread_guard", level="ERROR"):
            guard.run()

        self.assertEqual(waits, [1.0, 2.0, 4.0, 4.0, 4.0])


if __name__ == "__main__":
    unittest.main()
