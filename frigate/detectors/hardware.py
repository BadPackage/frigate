"""Discovery of object detection hardware attached to the system.

Every probe here is a filesystem read. Nothing shells out, initializes a
runtime, or opens a device, so this is cheap enough to run from the API process
while detector children hold the hardware.

Hardware is reported whether or not this image ships a detector that can drive
it. Matching hardware to an image is a separate concern.
"""

import logging
import os
from glob import glob

from pydantic import BaseModel, Field

from frigate.detectors.detector_types import config_types
from frigate.util.services import enumerate_drm_devices

logger = logging.getLogger(__name__)

# roots the probes read from, so tests can point them at a fixture tree
DEV_ROOT = "/dev"
PROC_ROOT = "/proc"

AMD_DRM_DRIVERS = ("amdgpu",)


class HardwareUnit(BaseModel):
    """One physical piece of hardware."""

    device: str = Field(
        title="Device string",
        description="The value to put in a model's devices list, for example 'onnx:0'.",
    )
    label: str = Field(
        title="Unit label",
        description="How to identify this unit among others of the same kind, for example 'GPU 1'.",
    )


class DetectionHardware(BaseModel):
    """A kind of detection hardware, and every unit of it that was found."""

    key: str = Field(
        title="Hardware key",
        description="Stable identifier for this kind of hardware.",
    )
    detector: str = Field(
        title="Detector type",
        description="The detector that drives this hardware.",
    )
    name: str = Field(
        title="Hardware name",
        description="Human readable name for this kind of hardware.",
    )
    units: list[HardwareUnit] = Field(
        title="Units",
        description="Each physical piece of this hardware that was found.",
    )
    count: int = Field(
        title="Unit count",
        description="How many units were found.",
    )
    unlimited: bool = Field(
        title="Unlimited detectors",
        description="Whether this hardware can run more inference processes than there are units.",
    )


def _read(path: str) -> str | None:
    """Read a small file, returning None if it cannot be read."""
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def _is_shareable(detector: str) -> bool:
    """Whether a detector lets the same device run more than one process."""
    config_class = config_types.get(detector)

    # a detector missing from this image is assumed to behave like most of them
    return config_class.shareable if config_class else True


def _hardware(
    key: str, detector: str, name: str, units: list[HardwareUnit]
) -> DetectionHardware:
    return DetectionHardware(
        key=key,
        detector=detector,
        name=name,
        units=units,
        count=len(units),
        unlimited=_is_shareable(detector),
    )


def _drm_devices(drivers: tuple[str, ...]) -> list[str]:
    """PCI addresses of DRM devices bound to one of the given drivers."""
    return sorted(
        pdev for pdev, driver in enumerate_drm_devices().items() if driver in drivers
    )


def detect_amd_gpu() -> DetectionHardware | None:
    """Find AMD GPUs through their DRM driver."""
    pdevs = _drm_devices(AMD_DRM_DRIVERS)

    if not pdevs:
        return None

    # ROCm runs through onnx, whose MIGraphX provider takes no device index, so
    # only one is addressable
    units = [HardwareUnit(device="onnx", label=pdevs[0])]
    return _hardware("onnx:amd", "onnx", "AMD GPU", units)


def detect_nvidia_gpu() -> DetectionHardware | None:
    """Find discrete Nvidia GPUs through the nvidia driver's proc entries."""
    units = []

    for index, gpu_dir in enumerate(sorted(glob(f"{PROC_ROOT}/driver/nvidia/gpus/*"))):
        information = _read(os.path.join(gpu_dir, "information")) or ""
        name = f"GPU {index}"

        for line in information.splitlines():
            if line.startswith("Model:"):
                name = line.split(":", 1)[1].strip()
                break

        units.append(HardwareUnit(device=f"onnx:{index}", label=name))

    if not units:
        return None

    # the model name is more useful as the hardware name when there is only one
    name = units[0].label if len(units) == 1 else "NVIDIA GPU"
    return _hardware("onnx:nvidia", "onnx", name, units)


def detect_cpu() -> DetectionHardware:
    """The CPU, which is always available."""
    units = [HardwareUnit(device="cpu", label="CPU")]
    return _hardware("cpu", "cpu", "CPU", units)


# ordered so accelerators are offered ahead of the CPU fallback
PROBES = (
    detect_nvidia_gpu,
    detect_amd_gpu,
    detect_cpu,
)


class HardwareProber:
    """Probes for detection hardware, caching the result for the process."""

    _hardware: list[DetectionHardware] | None = None

    def probe(self, refresh: bool = False) -> list[DetectionHardware]:
        """Get the detection hardware attached to this system.

        Args:
            refresh: Probe again instead of using the cached result

        Returns:
            Every kind of detection hardware that was found
        """
        if self._hardware is not None and not refresh:
            return self._hardware

        found = []

        for probe in PROBES:
            try:
                hardware = probe()
            except Exception:
                logger.warning("Failed to probe for %s", probe.__name__, exc_info=True)
                continue

            if hardware is not None:
                found.append(hardware)

        logger.debug("Detected hardware: %s", [h.key for h in found])
        self._hardware = found
        return found


hardware_prober = HardwareProber()
