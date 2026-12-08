"""Tests for config driven hardware stats collection."""

import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from frigate.config import FrigateConfig
from frigate.detectors.device import DeviceSpec
from frigate.detectors.hardware import DetectionHardware
from frigate.stats import hardware
from frigate.stats.hardware import (
    HardwarePollResult,
    HardwareStats,
    _gpu_device_nodes_exist,
    _hwaccel_hardware,
)


def found(key: str) -> DetectionHardware:
    """A probe result carrying only the fields the scanners read."""
    return DetectionHardware(
        key=key,
        detector=key.partition(":")[0],
        name=key,
        units=[],
        count=0,
        unlimited=True,
    )


class HardwareStatsTestCase(unittest.TestCase):
    def setUp(self):
        subscriber = patch("frigate.stats.hardware.CameraConfigUpdateSubscriber")
        self.subscriber = subscriber.start()
        self.addCleanup(subscriber.stop)
        self.subscriber.return_value.check_for_updates.return_value = {}

        # probed hardware is treated as passed into the container by default
        device_nodes = patch(
            "frigate.stats.hardware._gpu_device_nodes_exist", return_value=True
        )
        self.device_nodes = device_nodes.start()
        self.addCleanup(device_nodes.stop)

    def make_config(self, hwaccel_args: str = "", **overrides) -> FrigateConfig:
        config = {
            "mqtt": {"host": "mqtt"},
            "cameras": {
                "back": {
                    "ffmpeg": {
                        "hwaccel_args": hwaccel_args,
                        "inputs": [
                            {"path": "rtsp://10.0.0.1:554/video", "roles": ["detect"]}
                        ],
                    },
                },
            },
            **overrides,
        }

        with patch("frigate.config.config.auto_detect_hwaccel", return_value=""):
            return FrigateConfig(**config)

    def make_stats(
        self, config: FrigateConfig | None = None, present: tuple[str, ...] = ()
    ) -> HardwareStats:
        # kept for the whole test: a later config update probes again, and the
        # real prober would report the host's GPUs through /proc and /sys
        probe = patch.object(
            hardware.hardware_prober,
            "probe",
            return_value=[found(key) for key in present],
        )
        probe.start()
        self.addCleanup(probe.stop)

        stats = HardwareStats(config or self.make_config())
        self.addCleanup(stats.stop)
        return stats


class TestHwaccelHardware(HardwareStatsTestCase):
    def test_preset_and_raw_args(self):
        cases = {
            "preset-nvidia": "nvidia",
            "-c:v h264_cuvid": "nvidia",
            "preset-amd-amf": "amd_gpu",
            "preset-vaapi": "amd_gpu",
            "-hwaccel vaapi": "amd_gpu",
            "": None,
            "-hwaccel none": None,
        }

        for args, expected in cases.items():
            self.assertEqual(_hwaccel_hardware(args), expected, args)

    def test_vulkan_resolves_to_present_gpu(self):
        with patch.object(
            hardware.hardware_prober,
            "probe",
            return_value=[found("cpu"), found("onnx:amd")],
        ):
            self.assertEqual(_hwaccel_hardware("preset-vulkan"), "amd_gpu")

        with patch.object(
            hardware.hardware_prober, "probe", return_value=[found("cpu")]
        ):
            self.assertIsNone(_hwaccel_hardware("preset-vulkan"))


class TestGpuDeviceNodes(HardwareStatsTestCase):
    def test_host_gpu_without_device_nodes_is_skipped(self):
        # /proc and /sys show the host's nvidia card even when it is not
        # passed into the container, so resolution falls to the AMD GPU
        self.device_nodes.side_effect = lambda name: name != "nvidia"

        with patch.object(
            hardware.hardware_prober,
            "probe",
            return_value=[found("onnx:nvidia"), found("onnx:amd")],
        ):
            self.assertEqual(hardware._present_gpu(), "amd_gpu")

    def test_device_node_globs(self):
        with patch("frigate.stats.hardware.glob", return_value=[]):
            self.assertFalse(_gpu_device_nodes_exist("nvidia"))
            self.assertFalse(_gpu_device_nodes_exist("amd_gpu"))

        with patch(
            "frigate.stats.hardware.glob", return_value=["/dev/nvidia0"]
        ) as dev_glob:
            self.assertTrue(_gpu_device_nodes_exist("nvidia"))
            dev_glob.assert_called_with("/dev/nvidia*")


class TestScanFfmpeg(HardwareStatsTestCase):
    def test_camera_and_input_args(self):
        config = self.make_config("preset-nvidia")
        config.cameras["back"].ffmpeg.inputs[0].hwaccel_args = "-hwaccel vaapi"
        stats = self.make_stats(config)

        self.assertEqual(stats._scan_ffmpeg(), {"nvidia", "amd_gpu"})

    def test_no_hwaccel(self):
        stats = self.make_stats(self.make_config())
        self.assertEqual(stats._scan_ffmpeg(), set())


class TestScanDetectors(HardwareStatsTestCase):
    def scan(self, specs: list[DeviceSpec], present: tuple[str, ...] = ()) -> set[str]:
        stats = self.make_stats()
        model = SimpleNamespace()
        stats.config = SimpleNamespace(
            models=[model], devices_for_model=lambda m: specs
        )

        with patch.object(
            hardware.hardware_prober,
            "probe",
            return_value=[found(key) for key in present],
        ):
            return stats._scan_detectors()

    def test_cpu_detectors_demand_no_gpu(self):
        for device in ("CPU", "OpenVINO"):
            with self.subTest(device=device):
                self.assertEqual(
                    self.scan(
                        [DeviceSpec(f"onnx:{device}", "onnx", device)],
                        ("onnx:nvidia",),
                    ),
                    set(),
                )

    def test_onnx_resolves_to_present_gpu(self):
        spec = DeviceSpec("onnx", "onnx", None)
        self.assertEqual(self.scan([spec], ("onnx:nvidia",)), {"nvidia"})
        self.assertEqual(self.scan([spec], ("onnx:amd",)), {"amd_gpu"})
        self.assertEqual(self.scan([spec], ("cpu",)), set())


class TestScanEnrichments(HardwareStatsTestCase):
    def scan(self, config: FrigateConfig, present: tuple[str, ...]) -> set[str]:
        stats = self.make_stats(config)

        with patch.object(
            hardware.hardware_prober,
            "probe",
            return_value=[found(key) for key in present],
        ):
            return stats._scan_enrichments()

    def test_semantic_search_large_demands_gpu(self):
        config = self.make_config(
            semantic_search={"enabled": True, "model_size": "large"}
        )
        self.assertEqual(self.scan(config, ("onnx:nvidia",)), {"nvidia"})

    def test_semantic_search_small_stays_cpu(self):
        config = self.make_config(
            semantic_search={"enabled": True, "model_size": "small"}
        )
        self.assertEqual(self.scan(config, ("onnx:nvidia",)), set())

    def test_semantic_search_explicit_cpu_device(self):
        config = self.make_config(
            semantic_search={"enabled": True, "model_size": "large", "device": "CPU"}
        )
        self.assertEqual(self.scan(config, ("onnx:nvidia",)), set())

    def test_face_recognition_defaults_to_gpu(self):
        config = self.make_config(face_recognition={"enabled": True})
        self.assertEqual(self.scan(config, ("onnx:amd",)), {"amd_gpu"})

    def test_lpr_defaults_to_auto(self):
        config = self.make_config(lpr={"enabled": True})
        self.assertEqual(self.scan(config, ("onnx:amd",)), {"amd_gpu"})

    def test_no_gpu_present_means_no_demand(self):
        config = self.make_config(
            semantic_search={"enabled": True, "model_size": "large"}
        )
        self.assertEqual(self.scan(config, ("cpu",)), set())

    def test_audio_transcription_gpu_is_cuda_only(self):
        config = self.make_config()
        config.audio_transcription.enabled = True
        config.audio_transcription.device = "GPU"
        self.assertEqual(self.scan(config, ("onnx:nvidia",)), {"nvidia"})
        self.assertEqual(self.scan(config, ("onnx:amd",)), set())


class TestUpdateConfig(HardwareStatsTestCase):
    def test_catalog_from_hwaccel(self):
        stats = self.make_stats(self.make_config("preset-nvidia"))
        self.assertEqual(set(stats._monitored), {"nvidia"})

    def test_telemetry_gates(self):
        config = self.make_config(
            "preset-vaapi",
            telemetry={"stats": {"amd_gpu_stats": False}},
        )
        stats = self.make_stats(config)
        self.assertEqual(set(stats._monitored), set())

    def test_recalculated_on_config_update(self):
        config = self.make_config()
        stats = self.make_stats(config)
        self.assertEqual(set(stats._monitored), set())

        config.cameras["back"].ffmpeg.hwaccel_args = "preset-vaapi"
        self.subscriber.return_value.check_for_updates.return_value = {
            "ffmpeg": ["back"]
        }

        with patch("frigate.stats.hardware.get_cpu_stats", return_value={}):
            stats.update_stats({})

        self.assertEqual(set(stats._monitored), {"amd_gpu"})

    def test_follows_a_runtime_config_swap(self):
        stats = self.make_stats(self.make_config())
        self.assertEqual(set(stats._monitored), set())

        swapped = self.make_config("preset-vaapi")
        stats.set_config(swapped)

        self.assertEqual(set(stats._monitored), {"amd_gpu"})
        self.assertIs(self.subscriber.return_value.config, swapped)
        self.assertIs(self.subscriber.return_value.camera_configs, swapped.cameras)


class TestUpdateStats(HardwareStatsTestCase):
    def run_stats(self, stats: HardwareStats) -> dict:
        all_stats: dict = {}

        with patch("frigate.stats.hardware.get_cpu_stats", return_value={}):
            stats.update_stats(all_stats)

        return all_stats

    def test_polls_once_and_formats_legacy_shape(self):
        stats = self.make_stats(self.make_config("preset-nvidia"))
        usage = {
            0: {"name": "RTX", "gpu": 12.5, "mem": 25.0, "enc": 1, "dec": 2, "temp": 60}
        }

        with patch(
            "frigate.stats.hardware.get_nvidia_gpu_stats", return_value=usage
        ) as nvidia:
            all_stats = self.run_stats(stats)

        nvidia.assert_called_once()
        self.assertEqual(
            all_stats["gpu_usages"],
            {
                "RTX": {
                    "vendor": "nvidia",
                    "gpu": "12.5%",
                    "mem": "25.0%",
                    "enc": "1.0%",
                    "dec": "2.0%",
                    "temp": "60",
                }
            },
        )

    def test_failure_emits_fallback_and_latches_cooldown(self):
        stats = self.make_stats(self.make_config("preset-nvidia"))

        with patch(
            "frigate.stats.hardware.get_nvidia_gpu_stats", return_value={}
        ) as nvidia:
            all_stats = self.run_stats(stats)

            self.assertEqual(
                all_stats["gpu_usages"],
                {"nvidia-gpu": {"vendor": "nvidia", "gpu": "", "mem": ""}},
            )
            self.assertIn("nvidia", stats._errors)

            # in cooldown, the second cycle skips the poll
            all_stats = self.run_stats(stats)
            nvidia.assert_called_once()
            self.assertNotIn("gpu_usages", all_stats)

            # an expired cooldown is retried
            stats._errors["nvidia"] -= hardware.HARDWARE_ERROR_COOLDOWN_SECONDS + 1
            self.run_stats(stats)
            self.assertEqual(nvidia.call_count, 2)

    def test_pollers_run_concurrently(self):
        stats = self.make_stats(self.make_config())

        def slow_poll() -> HardwarePollResult:
            time.sleep(0.2)
            return HardwarePollResult()

        stats._monitored = {"nvidia": slow_poll, "amd_gpu": slow_poll}
        start = time.monotonic()
        self.run_stats(stats)

        self.assertLess(time.monotonic() - start, 0.35)
