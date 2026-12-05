"""Tests for the review timeline motion activity resample.

The expected values are the output of the pandas resample this replaced, run
on the same rows. Multi-camera buckets list their cameras in sorted order,
where pandas joined them in set order.
"""

import unittest

from frigate.util.motion_activity import resample_motion_activity

# midnight UTC, where buckets are counted from
DAY_START = 1733356800


def _rows(*rows: tuple[float, int, str]) -> list[dict]:
    return [
        {"start_time": DAY_START + offset, "motion": motion, "camera": camera}
        for offset, motion, camera in rows
    ]


def _expected(*rows: tuple[int, float, str]) -> list[dict]:
    return [
        {"start_time": DAY_START + offset, "motion": motion, "camera": camera}
        for offset, motion, camera in rows
    ]


class TestResampleMotionActivity(unittest.TestCase):
    def test_empty_input(self):
        self.assertEqual(resample_motion_activity(iter([]), 30), [])

    def test_single_row(self):
        # a lone bucket has nothing to scale against
        self.assertEqual(
            resample_motion_activity(_rows((12.5, 7, "front")), 30),
            _expected((0, 0.0, "front")),
        )

    def test_gaps_count_as_zero_within_each_hour(self):
        result = resample_motion_activity(
            _rows(
                (1.2, 10, "front"),
                (2.7, 20, "front"),
                (500.0, 30, "front"),
                (4000.5, 40, "front"),
                (9000.1, 50, "front"),
                (9001.9, 60, "front"),
            ),
            1,
        )
        self.assertEqual(
            result,
            _expected(
                (1, 33.333335876464844, "front"),
                (2, 66.66667175292969, "front"),
                (500, 100.0, "front"),
                (4000, 100.0, "front"),
                (9000, 83.33332824707031, "front"),
                (9001, 100.0, "front"),
            ),
        )

    def test_gaps_with_wider_buckets(self):
        result = resample_motion_activity(
            _rows(
                (5, 40, "front"),
                (20, 10, "front"),
                (95, 25, "front"),
                (3700, 80, "front"),
            ),
            30,
        )
        self.assertEqual(
            result,
            _expected(
                (0, 100.0, "front"),
                (90, 62.5, "front"),
                (3690, 100.0, "front"),
            ),
        )

    def test_multiple_cameras(self):
        result = resample_motion_activity(
            _rows(
                (1, 10, "back"),
                (2, 20, "front"),
                (3, 5, "side"),
                (45, 30, "front"),
                (100, 70, "back"),
                (100.5, 1, "back"),
            ),
            30,
        )
        self.assertEqual(
            result,
            _expected(
                (0, 28.571430206298828, "back,front,side"),
                (30, 42.85714340209961, "front"),
                (90, 100.0, "back"),
            ),
        )

    def test_buckets_continue_from_the_first_day_across_midnight(self):
        # 7 does not divide a day, so the bucket after midnight starts at 1s
        result = resample_motion_activity(
            _rows((-0.5, 3, "front"), (0.5, 9, "front"), (6.0, 6, "front")),
            7,
        )
        self.assertEqual(
            result,
            _expected((-6, 100.0, "front"), (1, 0.0, "front")),
        )


if __name__ == "__main__":
    unittest.main()
