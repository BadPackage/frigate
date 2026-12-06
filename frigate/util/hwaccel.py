"""Recommendation of ffmpeg hwaccel presets from the hardware on the system.

Every check is a filesystem read, like the detection hardware probes, so this
is cheap enough to serve from the API process.

Presets are grouped into families because some of them only decode the codec
they name. A family hides that: callers pick the family their hardware needs
and resolve it per camera against that camera's detect stream.
"""

import logging

from pydantic import BaseModel, Field

from frigate.const import FFMPEG_HWACCEL_NVIDIA, FFMPEG_HWACCEL_VAAPI
from frigate.detectors.hardware import hardware_prober

logger = logging.getLogger(__name__)

ANY_CODEC = "any"

# ffprobe names h265 streams hevc
CODEC_ALIASES = {"hevc": "h265"}

# decode capable detection hardware, in recommendation priority order
DECODE_HARDWARE = ("onnx:nvidia", "onnx:amd")


class HwaccelFamily(BaseModel):
    """A kind of hardware decoding, and the presets that drive it."""

    key: str = Field(
        title="Family key",
        description="Stable identifier for this kind of hardware decoding.",
    )
    presets: dict[str, str] = Field(
        title="Presets",
        description="The ffmpeg preset for each codec this family decodes, or a single 'any' preset when it decodes every codec.",
    )


class HwaccelRecommendation(BaseModel):
    """The hardware decoding this system can do."""

    recommended: str = Field(
        title="Recommended family",
        description="Key of the family that fits this system best, or an empty string when none does.",
    )
    available: list[HwaccelFamily] = Field(
        default_factory=list,
        title="Available families",
        description="Every family this system's hardware can use, best first.",
    )


FAMILY_NVIDIA = HwaccelFamily(key="nvidia", presets={ANY_CODEC: FFMPEG_HWACCEL_NVIDIA})
FAMILY_VAAPI = HwaccelFamily(key="vaapi", presets={ANY_CODEC: FFMPEG_HWACCEL_VAAPI})


def _families(key: str) -> list[HwaccelFamily]:
    """Every family that can decode on this hardware, best first."""
    if key == "onnx:nvidia":
        return [FAMILY_NVIDIA]

    if key == "onnx:amd":
        return [FAMILY_VAAPI]

    return []


def _decodes(family: HwaccelFamily, codecs: set[str]) -> bool:
    """Whether a family can decode every codec that is in use."""
    if ANY_CODEC in family.presets:
        return True

    return all(codec in family.presets for codec in codecs)


def _decode_hardware(detector_key: str | None) -> list[str]:
    """Decode capable hardware on this system, best first.

    Args:
        detector_key: Hardware key of the detection hardware in use, whose GPU
            is preferred over any other

    Returns:
        The hardware keys that can decode video, in recommendation order
    """
    present = {found.key for found in hardware_prober.probe()}
    ordered = [key for key in DECODE_HARDWARE if key in present]

    if detector_key in ordered:
        ordered.remove(detector_key)
        ordered.insert(0, detector_key)

    return ordered


def hwaccel_options(
    detector_key: str | None = None, codecs: set[str] | None = None
) -> tuple[str, list[HwaccelFamily]]:
    """Get the hardware decoding this system can do.

    Args:
        detector_key: Hardware key of the detection hardware in use, which
            biases the recommendation toward that hardware's GPU
        codecs: Codecs of the streams that will be decoded, used to drop
            families that cannot decode one of them

    Returns:
        The recommended family key (empty when none fits) and every usable
        family, best first
    """
    wanted = {CODEC_ALIASES.get(codec, codec) for codec in codecs or set()}
    hardware = _decode_hardware(detector_key)

    available: list[HwaccelFamily] = []
    recommended = ""

    for key in hardware:
        usable = [family for family in _families(key) if _decodes(family, wanted)]

        if usable and not recommended:
            recommended = _recommend(usable, bool(wanted))

        for family in usable:
            if family.key not in {entry.key for entry in available}:
                available.append(family)

    return recommended, available


def _recommend(families: list[HwaccelFamily], codecs_known: bool) -> str:
    """Pick the family to default to out of the ones this hardware can use."""
    if not codecs_known:
        # a codec specific family would have to guess a codec for cameras
        # that do not exist yet
        for family in families:
            if ANY_CODEC in family.presets:
                return family.key

    return families[0].key


def recommend_hwaccel(
    detector_key: str | None = None, codecs: set[str] | None = None
) -> str:
    """Recommend a hardware decoding family for this system.

    Args:
        detector_key: Hardware key of the detection hardware in use
        codecs: Codecs of the streams that will be decoded

    Returns:
        The key of the family that fits, or an empty string when none does
    """
    return hwaccel_options(detector_key, codecs)[0]
