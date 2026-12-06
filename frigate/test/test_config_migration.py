"""Tests for migrating detectors and model into the models list."""

import errno
import logging
import os
import tempfile
import unittest
from unittest.mock import patch

from ruamel.yaml import YAML

from frigate.util.config import (
    CURRENT_CONFIG_VERSION,
    migrate_frigate_config,
    migrate_models,
    migrate_onnx_detectors,
    remove_analytics,
    rename_go2rtc_section,
)


class TestMigrateModels(unittest.TestCase):
    def test_single_cpu_detector(self):
        migrated = migrate_models({"detectors": {"cpu": {"type": "cpu"}}})

        self.assertEqual(migrated["models"], [{"scene": "default", "devices": ["cpu"]}])
        self.assertNotIn("detectors", migrated)

    def test_model_settings_are_carried_over(self):
        migrated = migrate_models(
            {
                "detectors": {"ov": {"type": "openvino", "device": "CPU"}},
                "model": {"path": "/config/model_cache/abc.onnx", "width": 320},
            }
        )

        self.assertEqual(
            migrated["models"],
            [
                {
                    "scene": "default",
                    "path": "/config/model_cache/abc.onnx",
                    "width": 320,
                    "devices": ["openvino:CPU"],
                }
            ],
        )
        self.assertNotIn("model", migrated)

    def test_multiple_gpus_become_multiple_devices(self):
        migrated = migrate_models(
            {
                "detectors": {
                    "onnx1": {"type": "onnx", "device": "0"},
                    "onnx2": {"type": "onnx", "device": "1"},
                }
            }
        )

        self.assertEqual(migrated["models"][0]["devices"], ["onnx:0", "onnx:1"])

    def test_unknown_onnx_devices_run_on_the_best_hardware(self):
        with self.assertLogs("frigate.util.config", level="WARNING"):
            migrated = migrate_models(
                {
                    "detectors": {
                        "gpu": {"type": "onnx", "device": "cuda"},
                        "trt": {"type": "onnx", "device": "Tensorrt"},
                        "first": {"type": "onnx", "device": 0},
                    }
                }
            )

        self.assertEqual(
            migrated["models"][0]["devices"], ["onnx", "onnx:Tensorrt", "onnx:0"]
        )

    def test_several_detectors_on_one_device_stay_separate(self):
        # a repeated device is now what running two inference processes on one
        # piece of hardware looks like
        migrated = migrate_models(
            {
                "detectors": {
                    "ov_0": {"type": "openvino", "device": "GPU"},
                    "ov_1": {"type": "openvino", "device": "GPU"},
                }
            }
        )

        self.assertEqual(
            migrated["models"][0]["devices"], ["openvino:GPU", "openvino:GPU"]
        )

    def test_detectors_that_named_the_device_field_differently(self):
        migrated = migrate_models(
            {
                "detectors": {
                    "cpu": {"type": "cpu", "num_threads": 2},
                }
            }
        )

        self.assertEqual(migrated["models"][0]["devices"], ["cpu:2"])

    def test_model_path_overrides_the_model(self):
        migrated = migrate_models(
            {
                "detectors": {"cpu": {"type": "cpu", "model_path": "/custom.tflite"}},
                "model": {"path": "/ignored.tflite", "width": 320},
            }
        )

        self.assertEqual(migrated["models"][0]["path"], "/custom.tflite")

    def test_no_detectors_falls_back_to_cpu(self):
        migrated = migrate_models({"model": {"width": 320}})

        self.assertEqual(migrated["models"][0]["devices"], ["cpu"])

    def test_dropped_remote_detector_options_are_logged(self):
        with self.assertLogs("frigate.util.config", level=logging.ERROR) as logs:
            migrated = migrate_models(
                {
                    "detectors": {
                        "remote": {
                            "type": "zmq",
                            "endpoint": "tcp://host:5555",
                            "request_timeout_ms": 200,
                        }
                    }
                }
            )

        self.assertEqual(
            migrated["models"][0]["devices"],
            ["zmq:tcp://host:5555"],
        )
        self.assertTrue(any("request_timeout_ms" in message for message in logs.output))

    def test_other_keys_are_untouched(self):
        migrated = migrate_models(
            {"mqtt": {"host": "mqtt"}, "detectors": {"cpu": {"type": "cpu"}}}
        )

        self.assertEqual(migrated["mqtt"], {"host": "mqtt"})


class TestMigrateOnnxDetectors(unittest.TestCase):
    def test_cpu_and_openvino_devices_run_on_the_onnx_cpu(self):
        migrated = migrate_onnx_detectors(
            {
                "models": [
                    {"devices": ["cpu", "cpu:4", "openvino", "openvino:CPU"]},
                    {"scene": "gpu", "path": "/m.onnx", "devices": ["onnx:0"]},
                ]
            }
        )

        self.assertEqual(migrated["models"][0]["devices"], ["onnx:CPU"] * 4)
        self.assertEqual(migrated["models"][1]["devices"], ["onnx:0"])

    def test_openvino_gpu_is_logged_and_moved_to_the_cpu(self):
        with self.assertLogs("frigate.util.config", level=logging.WARNING) as logs:
            migrated = migrate_onnx_detectors(
                {"models": [{"devices": ["openvino:GPU"]}]}
            )

        self.assertEqual(migrated["models"][0]["devices"], ["onnx:CPU"])
        self.assertTrue(any("openvino:GPU" in message for message in logs.output))

    def test_legacy_default_models_switch_to_the_new_default(self):
        migrated = migrate_onnx_detectors(
            {
                "models": [
                    {
                        "devices": ["openvino:CPU"],
                        "width": 300,
                        "height": 300,
                        "input_tensor": "nhwc",
                        "input_pixel_format": "bgr",
                        "path": "/openvino-model/ssdlite_mobilenet_v2.xml",
                        "labelmap_path": "/openvino-model/coco_91cl_bkgr.txt",
                        "labelmap": {7: "truck"},
                    },
                    {
                        "scene": "thermal",
                        "devices": ["cpu"],
                        "path": "/cpu_model.tflite",
                    },
                ]
            }
        )

        self.assertEqual(
            migrated["models"],
            [
                {"devices": ["onnx:CPU"], "labelmap": {7: "truck"}},
                {"scene": "thermal", "devices": ["onnx:CPU"]},
            ],
        )

    def test_custom_tflite_and_ir_models_are_kept_and_logged(self):
        with self.assertLogs("frigate.util.config", level=logging.ERROR) as logs:
            migrated = migrate_onnx_detectors(
                {"models": [{"devices": ["cpu"], "path": "/config/custom.tflite"}]}
            )

        self.assertEqual(migrated["models"][0]["path"], "/config/custom.tflite")
        self.assertTrue(any("only ONNX" in message for message in logs.output))


class TestRemoveAnalytics(unittest.TestCase):
    def test_the_analytics_key_is_dropped(self):
        migrated = remove_analytics(
            {"telemetry": {"analytics": False, "version_check": False}}
        )

        self.assertEqual(migrated["telemetry"], {"version_check": False})

    def test_an_emptied_telemetry_section_is_dropped(self):
        self.assertNotIn(
            "telemetry", remove_analytics({"telemetry": {"analytics": True}})
        )

    def test_a_config_without_analytics_is_left_alone(self):
        self.assertEqual(
            remove_analytics({"telemetry": {"version_check": False}}),
            {"telemetry": {"version_check": False}},
        )


class TestRenameGo2rtcSection(unittest.TestCase):
    def test_the_section_is_renamed_in_place(self):
        migrated = rename_go2rtc_section(
            {"mqtt": {}, "go2rtc": {"streams": {"cam": "rtsp://a"}}, "cameras": {}}
        )

        self.assertEqual(list(migrated), ["mqtt", "restream", "cameras"])
        self.assertEqual(migrated["restream"], {"streams": {"cam": "rtsp://a"}})

    def test_an_existing_restream_section_is_left_alone(self):
        config = {"go2rtc": {"streams": {}}, "restream": {"streams": {}}}

        self.assertEqual(rename_go2rtc_section(config), config)


class TestMigrateConfigFile(unittest.TestCase):
    """The full file migration, which is gated on shape as well as version."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.config_file = os.path.join(self.temp_dir.name, "config.yml")
        patcher = patch("frigate.util.config.CONFIG_DIR", self.temp_dir.name)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _migrate(self, config: str) -> dict:
        with open(self.config_file, "w") as f:
            f.write(config)

        migrate_frigate_config(self.config_file)

        with open(self.config_file) as f:
            return YAML().load(f)

    def test_a_failed_write_leaves_the_original_config(self):
        original = "mqtt:\n  enabled: false\ncameras: {}\n"
        with open(self.config_file, "w") as f:
            f.write(original)

        with (
            patch.object(YAML, "dump", side_effect=RuntimeError),
            self.assertRaises(RuntimeError),
        ):
            migrate_frigate_config(self.config_file)

        with open(self.config_file) as f:
            self.assertEqual(f.read(), original)

    def test_a_file_bind_mount_is_written_in_place(self):
        with patch(
            "frigate.util.config.os.replace",
            side_effect=OSError(errno.EBUSY, "Device or resource busy"),
        ):
            migrated = self._migrate("mqtt:\n  enabled: false\ncameras: {}\n")

        self.assertEqual(migrated["version"], CURRENT_CONFIG_VERSION)
        self.assertFalse(os.path.exists(f"{self.config_file}.tmp"))

    def test_a_symlinked_config_migrates_its_target(self):
        target = os.path.join(self.temp_dir.name, "frigate.yml")
        with open(target, "w") as f:
            f.write("mqtt:\n  enabled: false\ncameras: {}\n")
        os.symlink(target, self.config_file)

        migrate_frigate_config(self.config_file)

        self.assertTrue(os.path.islink(self.config_file))
        with open(target) as f:
            self.assertEqual(YAML().load(f)["version"], CURRENT_CONFIG_VERSION)

    def test_migrates_a_config_already_stamped_with_the_current_version(self):
        # 0.19 is unreleased, so a dev config can be current and still use
        # the pre-models keys
        migrated = self._migrate(
            "mqtt:\n"
            "  enabled: false\n"
            "detectors:\n"
            "  ov:\n"
            "    type: openvino\n"
            "    device: GPU\n"
            "cameras: {}\n"
            f"version: {CURRENT_CONFIG_VERSION}\n"
        )

        # openvino GPUs are no longer supported, so it runs on the CPU
        self.assertEqual(migrated["models"][0]["devices"], ["onnx:CPU"])
        self.assertNotIn("detectors", migrated)

    def test_top_level_changes_survive_later_steps(self):
        # 0.16 adds detect and 0.17 splits genai, both at the top level
        migrated = self._migrate(
            "mqtt:\n"
            "  enabled: false\n"
            "genai:\n"
            "  provider: ollama\n"
            "  model: llava\n"
            "  prompt: describe it\n"
            "cameras: {}\n"
            "version: 0.15-1\n"
        )

        self.assertEqual(migrated["version"], CURRENT_CONFIG_VERSION)
        self.assertTrue(migrated["detect"]["enabled"])
        self.assertEqual(migrated["objects"]["genai"], {"prompt": "describe it"})
        self.assertEqual(
            migrated["genai"]["default"],
            {
                "provider": "ollama",
                "model": "llava",
                "roles": ["descriptions", "chat"],
            },
        )

    def test_migrates_cpu_and_openvino_models_at_the_current_version(self):
        migrated = self._migrate(
            "mqtt:\n"
            "  enabled: false\n"
            "models:\n"
            "  - devices:\n"
            "      - openvino:CPU\n"
            "    width: 300\n"
            "    height: 300\n"
            "    input_tensor: nhwc\n"
            "    input_pixel_format: bgr\n"
            "    path: /openvino-model/ssdlite_mobilenet_v2.xml\n"
            "    labelmap_path: /openvino-model/coco_91cl_bkgr.txt\n"
            "cameras: {}\n"
            f"version: {CURRENT_CONFIG_VERSION}\n"
        )

        self.assertEqual(migrated["models"], [{"devices": ["onnx:CPU"]}])
        self.assertTrue(
            os.path.exists(os.path.join(self.temp_dir.name, "backup_config.yaml"))
        )

    def test_a_config_without_detectors_runs_onnx_on_the_cpu(self):
        migrated = self._migrate(
            "mqtt:\n"
            "  enabled: false\n"
            "model:\n"
            "  width: 320\n"
            "cameras: {}\n"
            "version: 0.17-0\n"
        )

        # the width described the old default model
        self.assertEqual(
            migrated["models"], [{"scene": "default", "devices": ["onnx:CPU"]}]
        )

    def test_a_migrated_config_is_left_alone(self):
        migrated = self._migrate(
            "mqtt:\n"
            "  enabled: false\n"
            "models:\n"
            "  - scene: default\n"
            "    devices:\n"
            "      - onnx:0\n"
            "cameras: {}\n"
            f"version: {CURRENT_CONFIG_VERSION}\n"
        )

        self.assertEqual(
            migrated["models"], [{"scene": "default", "devices": ["onnx:0"]}]
        )
        self.assertFalse(
            os.path.exists(os.path.join(self.temp_dir.name, "backup_config.yaml"))
        )

    def test_analytics_is_removed_at_the_current_version(self):
        migrated = self._migrate(
            "mqtt:\n"
            "  enabled: false\n"
            "telemetry:\n"
            "  analytics: false\n"
            "  version_check: false\n"
            "cameras: {}\n"
            f"version: {CURRENT_CONFIG_VERSION}\n"
        )

        self.assertEqual(migrated["telemetry"], {"version_check": False})


if __name__ == "__main__":
    unittest.main(verbosity=2)

    def test_a_current_config_with_a_go2rtc_section_is_renamed(self):
        with open(self.config_file, "w") as f:
            f.write(
                f"version: {CURRENT_CONFIG_VERSION}\n"
                "mqtt:\n"
                "  enabled: false\n"
                "# live view restreams\n"
                "go2rtc:\n"
                "  streams:\n"
                "    # the front camera\n"
                "    front: rtsp://a\n"
                "cameras: {}\n"
            )

        migrate_frigate_config(self.config_file)

        with open(self.config_file) as f:
            text = f.read()

        self.assertNotIn("go2rtc", text)
        self.assertIn("# live view restreams\nrestream:\n", text)
        self.assertIn("    # the front camera\n    front: rtsp://a\n", text)
