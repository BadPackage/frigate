"""Preview frame names and lookups.

The stream server writes the preview frames and hourly preview movies (see
rust/frigate-stream/src/output/preview.rs); the API, exports and review
descriptions read them.
"""

import logging
import os

from frigate.config import RecordQualityEnum
from frigate.const import CACHE_DIR, PREVIEW_FRAME_TYPE

logger = logging.getLogger(__name__)

FOLDER_PREVIEW_FRAMES = "preview_frames"
PREVIEW_CACHE_DIR = os.path.join(CACHE_DIR, FOLDER_PREVIEW_FRAMES)
PREVIEW_QUALITY_WEBP = {
    RecordQualityEnum.very_low: 70,
    RecordQualityEnum.low: 80,
    RecordQualityEnum.medium: 80,
    RecordQualityEnum.high: 80,
    RecordQualityEnum.very_high: 86,
}
PREVIEW_QUALITY_BIT_RATES = {
    RecordQualityEnum.very_low: 7168,
    RecordQualityEnum.low: 8196,
    RecordQualityEnum.medium: 9216,
    RecordQualityEnum.high: 9864,
    RecordQualityEnum.very_high: 10096,
}
# the encoder's qmax keeps it from overly compressing frames while still
# trying to hit the bitrate target; lower values are higher quality. This is
# especially important for initial frames in the segment
PREVIEW_QMAX = {
    RecordQualityEnum.very_low: None,
    RecordQualityEnum.low: None,
    RecordQualityEnum.medium: None,
    RecordQualityEnum.high: 25,
    RecordQualityEnum.very_high: 25,
}


def is_camera_preview_frame(file_name: str, camera: str) -> bool:
    """Check whether a cached preview frame file belongs to the camera."""
    # camera names may contain "-", so a prefix match would include "front-door"
    return file_name.rsplit("-", 1)[0] == f"preview_{camera}"


def get_most_recent_preview_frame(
    camera: str, before: float | None = None
) -> str | None:
    """Get the most recent preview frame for a camera."""
    if not os.path.exists(PREVIEW_CACHE_DIR):
        return None

    try:
        # files are named preview_{camera}-{timestamp}.webp
        # we want the largest timestamp that is less than or equal to before
        preview_files = [
            f
            for f in os.listdir(PREVIEW_CACHE_DIR)
            if is_camera_preview_frame(f, camera)
            and f.endswith(f".{PREVIEW_FRAME_TYPE}")
        ]

        if not preview_files:
            return None

        # sort by timestamp in descending order
        # filenames are like preview_front-1712345678.901234.webp
        preview_files.sort(reverse=True)

        if before is None:
            return os.path.join(PREVIEW_CACHE_DIR, preview_files[0])

        for file_name in preview_files:
            try:
                # Extract timestamp: preview_front-1712345678.901234.webp
                # Split by dash and extension
                timestamp_part = file_name.split("-")[-1].split(
                    f".{PREVIEW_FRAME_TYPE}"
                )[0]
                timestamp = float(timestamp_part)

                if timestamp <= before:
                    return os.path.join(PREVIEW_CACHE_DIR, file_name)
            except ValueError, IndexError:
                continue

        return None
    except Exception as e:
        logger.error(f"Error searching for most recent preview frame: {e}")
        return None
