import logging
import unittest

from frigate.log import RustFormatter, strip_ansi
from frigate.util.services import process_logs


class TestRustFormatter(unittest.TestCase):
    def _record(self, level: int, msg: str) -> logging.LogRecord:
        return logging.LogRecord("frigate.app", level, "", 0, msg, None, None)

    def test_plain_line_matches_tracing_layout(self):
        line = RustFormatter(color=False).format(
            self._record(logging.WARNING, "front_door: fell behind")
        )
        timestamp, rest = line.split(" ", 1)

        self.assertRegex(timestamp, r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}")
        self.assertEqual(rest, " WARN frigate.app: front_door: fell behind")

    def test_colored_line_strips_to_plain_line(self):
        record = self._record(logging.ERROR, "disk full")
        colored = RustFormatter(color=True).format(record)

        self.assertIn("\x1b[31mERROR\x1b[0m", colored)
        self.assertEqual(strip_ansi(colored), RustFormatter(color=False).format(record))


class TestProcessLogs(unittest.TestCase):
    def test_deduplicates_stream_logs_with_and_without_s6_prefix(self):
        contents = (
            "2026-12-15 03:03:19.100  2026-12-15T03:03:19.100000+01:00  INFO frigate.stream: reconnect\n"
            "2026-12-15 03:03:20.200  2026-12-15T03:03:20.200000+01:00  INFO frigate.stream: reconnect\n"
            "2026-12-15T03:03:21.300000+01:00  INFO frigate.stream: reconnect\n"
        )
        for service in ("frigate", "stream", "go2rtc"):
            total, lines = process_logs(contents, service)
            self.assertEqual(total, 2, service)
            self.assertEqual(
                lines[1],
                "2026-12-15 03:03:19.100  [LOGGING] Last message repeated 2 times",
            )

    def test_traceback_inherits_latest_timestamp_even_after_repeats(self):
        contents = (
            "2026-12-15T03:00:00Z ERROR frigate.app: failed\n"
            "2026-12-15T03:00:01Z ERROR frigate.app: failed\n"
            "Traceback (most recent call last):\n"
            "    fail()\n"
        )
        _, lines = process_logs(contents, "frigate", start=2)
        self.assertEqual(
            lines,
            [
                "2026-12-15 03:00:01  Traceback (most recent call last):",
                "2026-12-15 03:00:01  fail()",
            ],
        )

    def test_non_s6_info_and_warn_keep_distinct_levels_and_timestamp(self):
        contents = (
            "2026-12-15T03:03:19.100000+01:00  INFO frigate.app: same message\n"
            "2026-12-15T03:03:20.100000+01:00  WARN frigate.app: same message\n"
            "2026-12-15T03:03:21.100000+01:00  WARN frigate.app: same message\n"
        )
        total, lines = process_logs(contents, "frigate")
        self.assertEqual(total, 3)
        self.assertEqual(
            lines[0],
            "2026-12-15T03:03:19.100000+01:00  INFO frigate.app: same message",
        )
        self.assertEqual(
            lines[1],
            "2026-12-15T03:03:20.100000+01:00  WARN frigate.app: same message",
        )
        self.assertEqual(
            lines[2],
            "2026-12-15 03:03:20  [LOGGING] Last message repeated 1 times",
        )


if __name__ == "__main__":
    unittest.main()
