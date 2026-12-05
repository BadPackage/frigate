"""Tests for detection hardware discovery."""

import os
import tempfile
import unittest
from unittest.mock import patch

from frigate.detectors import hardware
from frigate.detectors.detector_types import config_types
from frigate.detectors.hardware import HardwareProber


def write(path: str, content: str = "") -> None:
    """Create a file and any parent directories."""
    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w") as f:
        f.write(content)


class HardwareProbeTestCase(unittest.TestCase):
    """Points every probe at an empty fixture tree, so nothing is found by default."""

    def setUp(self):
        self.root = tempfile.TemporaryDirectory()
        self.addCleanup(self.root.cleanup)

        for name in ("DEV_ROOT", "PROC_ROOT"):
            sub = os.path.join(self.root.name, name.split("_")[0].lower())
            os.makedirs(sub, exist_ok=True)
            patcher = patch.object(hardware, name, sub)
            patcher.start()
            self.addCleanup(patcher.stop)
            setattr(self, name.lower(), sub)

        drm = patch.object(hardware, "enumerate_drm_devices", return_value={})
        self.drm = drm.start()
        self.addCleanup(drm.stop)

    def probe(self) -> dict[str, hardware.DetectionHardware]:
        return {found.key: found for found in HardwareProber().probe()}


class TestNoHardware(HardwareProbeTestCase):
    def test_only_the_cpu_is_reported(self):
        self.assertEqual(list(self.probe()), ["cpu"])

    def test_the_cpu_is_unlimited(self):
        self.assertTrue(self.probe()["cpu"].unlimited)


class TestGpus(HardwareProbeTestCase):
    def test_non_gpu_drm_devices_are_ignored(self):
        self.drm.return_value = {"0000:00:02.0": "virtio-mmio"}

        self.assertNotIn("onnx:amd", self.probe())

    def test_amd_gpus_run_through_onnx(self):
        self.drm.return_value = {"0000:03:00.0": "amdgpu"}

        self.assertEqual(self.probe()["onnx:amd"].units[0].device, "onnx")


class TestNvidia(HardwareProbeTestCase):
    def _add_gpu(self, address: str, model: str) -> None:
        write(
            os.path.join(
                self.proc_root, "driver", "nvidia", "gpus", address, "information"
            ),
            f"Model: \t {model}\nIRQ:   \t 62\n",
        )

    def test_the_model_name_is_read_from_proc(self):
        self._add_gpu("0000:01:00.0", "NVIDIA GeForce RTX 3060")

        gpu = self.probe()["onnx:nvidia"]

        self.assertEqual(gpu.name, "NVIDIA GeForce RTX 3060")
        self.assertEqual(gpu.units[0].device, "onnx:0")

    def test_multiple_gpus_are_indexed(self):
        self._add_gpu("0000:01:00.0", "NVIDIA GeForce RTX 3060")
        self._add_gpu("0000:02:00.0", "NVIDIA GeForce RTX 4090")

        gpu = self.probe()["onnx:nvidia"]

        self.assertEqual(gpu.name, "NVIDIA GPU")
        self.assertEqual([unit.device for unit in gpu.units], ["onnx:0", "onnx:1"])
        self.assertEqual(gpu.units[1].label, "NVIDIA GeForce RTX 4090")


class TestProber(HardwareProbeTestCase):
    def test_the_result_is_cached_until_refreshed(self):
        prober = HardwareProber()
        self.assertNotIn("onnx:amd", {found.key for found in prober.probe()})

        self.drm.return_value = {"0000:03:00.0": "amdgpu"}

        self.assertNotIn("onnx:amd", {found.key for found in prober.probe()})
        self.assertIn("onnx:amd", {found.key for found in prober.probe(refresh=True)})

    def test_a_failing_probe_does_not_break_the_rest(self):
        with patch.object(hardware, "detect_amd_gpu", side_effect=OSError("boom")):
            self.assertIn("cpu", self.probe())

    def test_unlimited_tracks_the_detector_shareable_flag(self):
        write(
            os.path.join(
                self.proc_root,
                "driver",
                "nvidia",
                "gpus",
                "0000:01:00.0",
                "information",
            ),
            "Model: \t NVIDIA GeForce RTX 4060\n",
        )
        self.drm.return_value = {"0000:03:00.0": "amdgpu"}

        for found in self.probe().values():
            config_class = config_types.get(found.detector)

            if config_class is None:
                continue

            with self.subTest(hardware=found.key):
                self.assertEqual(found.unlimited, config_class.shareable)


if __name__ == "__main__":
    unittest.main(verbosity=2)
