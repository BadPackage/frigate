import logging
import unittest

from frigate.log import RustFormatter, strip_ansi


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


if __name__ == "__main__":
    unittest.main()
