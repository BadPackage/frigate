"""Unit tests for pure-Python/NumPy LPR polygon expansion and string metrics."""

import ast
import math
import unittest
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

MIXIN_PATH = (
    Path(__file__).resolve().parents[1]
    / "data_processing"
    / "common"
    / "license_plate"
    / "mixin.py"
)


def _load_lpr_helpers() -> tuple[
    Callable[..., np.ndarray],
    Callable[..., float],
    Callable[[str, str], int],
]:
    """Load the LPR geometry and string-matching helpers from mixin.py.

    Uses a normal module import when container dependencies (such as cv2 and
    pydantic) are available, and falls back to compiling the exact function
    definitions from mixin.py's AST when running on minimal host Python.
    """
    try:
        from frigate.data_processing.common.license_plate.mixin import (
            LicensePlateProcessingMixin,
            jaro_winkler_similarity,
            levenshtein_distance,
        )

        return (
            LicensePlateProcessingMixin._expand_box,
            jaro_winkler_similarity,
            levenshtein_distance,
        )
    except ModuleNotFoundError:
        tree = ast.parse(
            MIXIN_PATH.read_text(encoding="utf-8"), filename=str(MIXIN_PATH)
        )
        selected: list[ast.stmt] = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in {
                "jaro_winkler_similarity",
                "levenshtein_distance",
            }:
                selected.append(node)
            elif (
                isinstance(node, ast.ClassDef)
                and node.name == "LicensePlateProcessingMixin"
            ):
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "_expand_box":
                        # Strip @staticmethod so the extracted function is directly callable
                        standalone = ast.FunctionDef(
                            name=item.name,
                            args=item.args,
                            body=item.body,
                            decorator_list=[],
                            returns=item.returns,
                            type_params=item.type_params,
                        )
                        ast.copy_location(standalone, item)
                        selected.append(standalone)

        module_ast = ast.Module(body=selected, type_ignores=[])
        ast.fix_missing_locations(module_ast)
        namespace: dict[str, object] = {
            "Sequence": Sequence,
            "np": np,
        }
        exec(compile(module_ast, str(MIXIN_PATH), "exec"), namespace)
        return (
            namespace["_expand_box"],  # type: ignore[return-value]
            namespace["jaro_winkler_similarity"],  # type: ignore[return-value]
            namespace["levenshtein_distance"],  # type: ignore[return-value]
        )


_expand_box, jaro_winkler_similarity, levenshtein_distance = _load_lpr_helpers()


def _polygon_area(pts: np.ndarray) -> float:
    x = pts[:, 0].astype(np.float64)
    y = pts[:, 1].astype(np.float64)
    return 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))


def _rotated_rectangle(
    cx: float, cy: float, width: float, height: float, angle_deg: float
) -> np.ndarray:
    rad = math.radians(angle_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    hw, hh = width / 2.0, height / 2.0
    local = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], dtype=np.float32)
    rot = np.array([[cos_a, sin_a], [-sin_a, cos_a]], dtype=np.float32)
    return local @ rot + np.array([cx, cy], dtype=np.float32)


class TestExpandBox(unittest.TestCase):
    def test_axis_aligned_rectangle_cw_and_ccw(self) -> None:
        rect = np.array([[10, 20], [110, 20], [110, 50], [10, 50]], dtype=np.float32)
        width, height = 100.0, 30.0
        distance = (width * height) * 1.5 / (2.0 * (width + height))

        for pts in (rect, rect[::-1]):
            expanded = _expand_box(pts)
            self.assertEqual(expanded.dtype, np.float32)
            self.assertEqual(expanded.shape, (4, 2))

            exp_w = float(expanded[:, 0].max() - expanded[:, 0].min())
            exp_h = float(expanded[:, 1].max() - expanded[:, 1].min())
            center = expanded.mean(axis=0)

            self.assertAlmostEqual(exp_w, width + 2.0 * distance, places=4)
            self.assertAlmostEqual(exp_h, height + 2.0 * distance, places=4)
            self.assertAlmostEqual(float(center[0]), 60.0, places=4)
            self.assertAlmostEqual(float(center[1]), 35.0, places=4)

    def test_rotated_rectangles_preserve_center_and_dimensions(self) -> None:
        for angle in (15.0, 30.0, 45.0, -60.0):
            for reverse in (False, True):
                width, height = 80.0, 20.0
                cx, cy = 100.0, 50.0
                rect = _rotated_rectangle(cx, cy, width, height, angle)
                if reverse:
                    rect = rect[::-1]

                distance = (width * height) * 1.5 / (2.0 * (width + height))
                expanded = _expand_box(rect)

                self.assertEqual(expanded.shape, (4, 2))
                center = expanded.mean(axis=0)
                self.assertAlmostEqual(float(center[0]), cx, places=3)
                self.assertAlmostEqual(float(center[1]), cy, places=3)

                edge_lengths = sorted(
                    float(np.linalg.norm(expanded[(i + 1) % 4] - expanded[i]))
                    for i in range(4)
                )
                self.assertAlmostEqual(
                    edge_lengths[0], height + 2.0 * distance, places=3
                )
                self.assertAlmostEqual(
                    edge_lengths[1], height + 2.0 * distance, places=3
                )
                self.assertAlmostEqual(
                    edge_lengths[2], width + 2.0 * distance, places=3
                )
                self.assertAlmostEqual(
                    edge_lengths[3], width + 2.0 * distance, places=3
                )

                # Adjacent edges remain perpendicular
                e0 = expanded[1] - expanded[0]
                e1 = expanded[2] - expanded[1]
                self.assertAlmostEqual(float(np.dot(e0, e1)), 0.0, places=2)

    def test_custom_unclip_ratio_and_zero_ratio(self) -> None:
        rect = np.array([[0, 0], [20, 0], [20, 20], [0, 20]], dtype=np.float32)

        unchanged = _expand_box(rect, unclip_ratio=0.0)
        np.testing.assert_allclose(unchanged, rect, atol=1e-5)

        expanded = _expand_box(rect, unclip_ratio=2.0)
        # Square 20x20: area=400, perimeter=80, distance = 5 * 2.0 = 10 -> 40x40
        exp_w = float(expanded[:, 0].max() - expanded[:, 0].min())
        exp_h = float(expanded[:, 1].max() - expanded[:, 1].min())
        self.assertAlmostEqual(exp_w, 40.0, places=4)
        self.assertAlmostEqual(exp_h, 40.0, places=4)

    def test_closed_ring_with_repeated_endpoint(self) -> None:
        open_rect = np.array(
            [[10, 20], [110, 20], [110, 50], [10, 50]], dtype=np.float32
        )
        closed_rect = np.vstack([open_rect, open_rect[:1]])
        np.testing.assert_allclose(
            _expand_box(closed_rect), _expand_box(open_rect), atol=1e-5
        )

    def test_sharp_acute_triangle_is_bounded(self) -> None:
        triangle = np.array([[0, 0], [100, 10], [100, 20]], dtype=np.float32)
        orig_area = _polygon_area(triangle)
        edges = np.roll(triangle, -1, axis=0) - triangle
        perimeter = float(np.sum(np.linalg.norm(edges, axis=1)))
        distance = orig_area * 1.5 / perimeter

        expanded = _expand_box(triangle)
        self.assertGreater(_polygon_area(expanded), orig_area)

        # Every expanded vertex stays within a tight bound of the original triangle
        # (an unclamped miter on the 5.6-degree tip would shoot ~72px past x=0).
        self.assertGreater(float(expanded[:, 0].min()), -distance * 1.5)
        self.assertLess(float(expanded[:, 0].max()), 100.0 + distance * 1.5)
        self.assertGreater(float(expanded[:, 1].min()), -distance * 1.5)
        self.assertLess(float(expanded[:, 1].max()), 20.0 + distance * 1.5)

    def test_general_convex_and_concave_polygons(self) -> None:
        angles = np.linspace(0.0, 2.0 * np.pi, 6)[:-1]
        pentagon = np.column_stack(
            (50.0 + 30.0 * np.cos(angles), 50.0 + 15.0 * np.sin(angles))
        ).astype(np.float32)
        exp_pentagon = _expand_box(pentagon)
        self.assertGreater(_polygon_area(exp_pentagon), _polygon_area(pentagon))
        self.assertLess(float(exp_pentagon[:, 0].min()), float(pentagon[:, 0].min()))
        self.assertGreater(float(exp_pentagon[:, 0].max()), float(pentagon[:, 0].max()))

        # Concave L-shape
        l_shape = np.array(
            [[0, 0], [60, 0], [60, 20], [20, 20], [20, 50], [0, 50]], dtype=np.float32
        )
        orig_area = _polygon_area(l_shape)
        edges = np.roll(l_shape, -1, axis=0) - l_shape
        distance = orig_area * 1.5 / float(np.sum(np.linalg.norm(edges, axis=1)))

        exp_l = _expand_box(l_shape)
        self.assertAlmostEqual(float(exp_l[:, 0].min()), -distance, places=3)
        self.assertAlmostEqual(float(exp_l[:, 0].max()), 60.0 + distance, places=3)
        self.assertAlmostEqual(float(exp_l[:, 1].min()), -distance, places=3)
        self.assertAlmostEqual(float(exp_l[:, 1].max()), 50.0 + distance, places=3)

    def test_degenerate_polygons_do_not_crash(self) -> None:
        collinear = np.array([[0, 0], [5, 0], [10, 0]], dtype=np.float32)
        out_collinear = _expand_box(collinear)
        self.assertEqual(out_collinear.dtype, np.float32)
        np.testing.assert_allclose(out_collinear, collinear)

        collapsed = np.array([[5, 5], [5, 5], [5, 5], [5, 5]], dtype=np.float32)
        out_collapsed = _expand_box(collapsed)
        self.assertEqual(out_collapsed.dtype, np.float32)

        two_pts = np.array([[0, 0], [10, 10]], dtype=np.float32)
        out_two = _expand_box(two_pts)
        self.assertEqual(out_two.shape, (2, 2))

        empty = np.empty((0, 2), dtype=np.float32)
        out_empty = _expand_box(empty)
        self.assertEqual(out_empty.shape, (0, 2))

    def test_min_area_rect_integration_when_cv2_installed(self) -> None:
        try:
            import cv2
        except ModuleNotFoundError:
            self.skipTest("cv2 is not installed in this Python environment")

        rect = _rotated_rectangle(100.0, 50.0, 80.0, 20.0, 30.0)
        distance = (80.0 * 20.0) * 1.5 / (2.0 * (80.0 + 20.0))
        expanded = _expand_box(rect)

        (cx, cy), (w, h), _ = cv2.minAreaRect(expanded.reshape(-1, 1, 2))
        long_side, short_side = max(w, h), min(w, h)
        self.assertAlmostEqual(cx, 100.0, places=2)
        self.assertAlmostEqual(cy, 50.0, places=2)
        self.assertAlmostEqual(long_side, 80.0 + 2.0 * distance, places=2)
        self.assertAlmostEqual(short_side, 20.0 + 2.0 * distance, places=2)


class TestJaroWinklerSimilarity(unittest.TestCase):
    def test_edge_cases(self) -> None:
        self.assertEqual(jaro_winkler_similarity("", ""), 1.0)
        self.assertEqual(jaro_winkler_similarity("", "A"), 0.0)
        self.assertEqual(jaro_winkler_similarity("A", ""), 0.0)
        self.assertEqual(jaro_winkler_similarity("A", "A"), 1.0)
        self.assertEqual(jaro_winkler_similarity("A", "B"), 0.0)
        self.assertEqual(jaro_winkler_similarity("ABC1234", "ABC1234"), 1.0)

    def test_reference_pairs(self) -> None:
        expected_pairs = [
            ("MARTHA", "MARHTA", 0.9611111111111111),
            ("DIXON", "DICKSONX", 0.8133333333333332),
            ("DWAYNE", "DUANE", 0.84),
            ("CRATE", "TRACE", 0.7333333333333334),
            ("AB", "BA", 0.0),
            ("ABC", "ACB", 5.0 / 9.0),
            ("ABCD", "ABDC", 14.0 / 15.0),
            # Jaro = 2/3 < 0.7 -> no Winkler prefix boost
            ("ABCDEF", "ABCXYZ", 2.0 / 3.0),
            # Prefix length capped at 4 even when 5 leading characters match
            ("ABCDE1", "ABCDE2", 14.0 / 15.0),
            # Odd raw transposition count uses floor division (transpositions // 2)
            ("3CBA12333", "B1CCBB", 0.5),
            # Realistic license plate pairs
            ("ABC1234", "ABC1235", 0.9428571428571428),
            ("ABC123", "ABC321", 0.9611111111111111),
        ]
        for s1, s2, expected in expected_pairs:
            with self.subTest(s1=s1, s2=s2):
                self.assertAlmostEqual(
                    jaro_winkler_similarity(s1, s2), expected, places=9
                )
                self.assertAlmostEqual(
                    jaro_winkler_similarity(s2, s1), expected, places=9
                )


class TestLevenshteinDistance(unittest.TestCase):
    def test_edge_cases_and_edits(self) -> None:
        cases = [
            ("", "", 0),
            ("", "ABC", 3),
            ("ABC", "", 3),
            ("ABC", "ABC", 0),
            ("A", "B", 1),
            ("KITTEN", "SITTING", 3),
            ("ABC1234", "ABD1234", 1),
            ("ABC1234", "ABC124", 1),
            ("ABC1234", "ABC12345", 1),
            ("ABC1234", "XYZ9876", 7),
        ]
        for s1, s2, expected in cases:
            with self.subTest(s1=s1, s2=s2):
                self.assertEqual(levenshtein_distance(s1, s2), expected)
                self.assertEqual(levenshtein_distance(s2, s1), expected)


class TestMixinDependenciesRemoved(unittest.TestCase):
    def test_no_pyclipper_shapely_rapidfuzz_imports(self) -> None:
        tree = ast.parse(
            MIXIN_PATH.read_text(encoding="utf-8"), filename=str(MIXIN_PATH)
        )
        forbidden = {"pyclipper", "shapely", "rapidfuzz"}
        found: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in forbidden:
                        found.add(top)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in forbidden:
                    found.add(top)
        self.assertEqual(found, set())


if __name__ == "__main__":
    unittest.main()
