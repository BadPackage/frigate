"""Tests for the detection collector."""

import unittest

from frigate.analytics.collectors import detection
from frigate.analytics.schema import ModelSource
from frigate.test.analytics_helpers import make_config, make_context


class TestDetectionCollector(unittest.TestCase):
    def test_reports_each_model_with_its_mean_inference_speed(self):
        config = make_config({"models": [{"devices": ["cpu", "cpu"]}]})
        stats = {
            "detectors": {
                "cpu": {"inference_speed": 10.0},
                "cpu#2": {"inference_speed": 20.0},
            },
            "detection_fps": 12.346,
            "skipped_fps": 0,
        }

        section = detection.collect(make_context(config, stats))

        [model] = section.models
        self.assertTrue(model.default)
        self.assertEqual(model.detector, "cpu")
        self.assertEqual(model.devices, 2)
        self.assertEqual(model.model_type, "ssd")
        self.assertEqual(model.input, "320x320")
        self.assertEqual(model.source, ModelSource.default)
        self.assertEqual(model.inference_ms, 15.0)
        self.assertEqual(section.detection_fps, 12.35)
        self.assertEqual(section.skipped_fps, 0.0)

    def test_idle_detector_reports_no_speed(self):
        config = make_config({"models": [{"devices": ["cpu"]}]})
        stats = {"detectors": {"cpu": {"inference_speed": 0.0}}}

        [model] = detection.collect(make_context(config, stats)).models
        self.assertIsNone(model.inference_ms)

    def test_named_scene_reports_no_name(self):
        config = make_config(
            {
                "models": [
                    {"devices": ["cpu"]},
                    {
                        "scene": "backyard_thermal",
                        "devices": ["cpu"],
                        "path": "/thermal.tflite",
                    },
                ]
            }
        )

        section = detection.collect(make_context(config))

        self.assertEqual([m.default for m in section.models], [True, False])
        self.assertNotIn("backyard_thermal", section.model_dump_json())

    def test_inference_is_null_before_the_first_stats(self):
        section = detection.collect(make_context())

        self.assertIsNone(section.models[0].inference_ms)

    def test_model_source(self):
        self.assertEqual(detection.model_source(None), ModelSource.default)
        self.assertEqual(
            detection.model_source("/cpu_model.tflite"), ModelSource.default
        )
        self.assertEqual(
            detection.model_source("/config/yolo.onnx"), ModelSource.custom
        )
