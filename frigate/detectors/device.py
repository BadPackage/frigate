"""Parsing of detection hardware device strings."""

import logging
from dataclasses import dataclass

from pydantic import ValidationError

from frigate.detectors.detector_config import DETECTOR_TYPE, DetectorConfig, ModelConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DeviceSpec:
    """A parsed `<detector>` or `<detector>:<device>` string."""

    raw: str
    detector: str
    device: str | None


class DeviceParseError(ValueError):
    pass


def parse_device(raw: str) -> DeviceSpec:
    """Parse a device string into its detector type and detector specific device.

    Args:
        raw: The configured device string, for example 'onnx:0'

    Returns:
        The parsed spec

    Raises:
        DeviceParseError: If the detector type is unknown or the device is not
            valid for that detector
    """
    detector, separator, device = raw.partition(":")

    if detector != DETECTOR_TYPE:
        raise DeviceParseError(
            f"'{raw}' does not name a known detector. The only detector is {DETECTOR_TYPE}, with devices such as '{DETECTOR_TYPE}:CPU' or '{DETECTOR_TYPE}:0'"
        )

    spec = DeviceSpec(raw=raw, detector=detector, device=device if separator else None)

    # surface a bad device now rather than when the detection process starts
    build_detector_config(spec, None)
    return spec


def build_detector_config(
    spec: DeviceSpec, model: ModelConfig | None
) -> DetectorConfig:
    """Build the detector config a device string describes.

    Args:
        spec: The parsed device spec
        model: The model this detector runs, if it has been resolved yet

    Returns:
        The validated detector config

    Raises:
        DeviceParseError: If the device is not valid for this detector type
    """
    config: dict[str, object] = {"type": spec.detector, "model": model}

    if spec.device is not None:
        config["device"] = spec.device

    try:
        return DetectorConfig.model_validate(config)
    except ValidationError as err:
        raise DeviceParseError(
            f"'{spec.raw}' is not a valid device. Use AUTO, CPU, OpenVINO, Tensorrt or a GPU index"
        ) from err


def runner_names(devices: list[DeviceSpec]) -> list[str]:
    """Build a unique name for each device, since a device may repeat.

    Args:
        devices: Every device spec across every configured model, in config order

    Returns:
        A name per device, suffixed with '#2', '#3', etc. on repeats
    """
    names: list[str] = []
    seen: dict[str, int] = {}

    for spec in devices:
        count = seen.get(spec.raw, 0) + 1
        seen[spec.raw] = count
        names.append(spec.raw if count == 1 else f"{spec.raw}#{count}")

    return names
