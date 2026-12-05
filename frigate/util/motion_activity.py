"""Bucket recording motion into the activity series the review timeline shows."""

from collections.abc import Iterable
from typing import Any

import numpy as np

SECONDS_PER_DAY = 86400


def resample_motion_activity(
    rows: Iterable[dict[str, Any]], scale: int
) -> list[dict[str, Any]]:
    """Bucket recording motion by time and scale it per hour of buckets.

    Buckets are scale seconds wide and counted from midnight UTC of the day of
    the earliest recording. Each bucket takes the largest motion value in it,
    and the cameras in it joined in sorted order. Buckets are then normalized
    to 0-100 in runs that cover an hour, where buckets without recordings
    count as 0 motion, and only buckets with recordings are returned.

    Args:
        rows: Recordings as dicts with start_time, motion, and camera
        scale: Bucket width in seconds

    Returns:
        One dict per bucket with recordings, holding the bucket start_time in
        seconds, the normalized motion, and the cameras
    """
    start_times: list[float] = []
    motions: list[float] = []
    cameras: list[str] = []

    for row in rows:
        start_times.append(row["start_time"])
        motions.append(row["motion"])
        cameras.append(row["camera"])

    if not start_times:
        return []

    # bucket edges fall on whole seconds, so the whole seconds of each start
    # time decide its bucket exactly, without float rounding at the edges
    seconds = np.floor(np.array(start_times, dtype=np.float64)).astype(np.int64)
    origin = int(seconds.min()) // SECONDS_PER_DAY * SECONDS_PER_DAY
    buckets = (seconds - origin) // scale
    first_bucket = int(buckets.min())
    index = buckets - first_bucket
    count = int(index.max()) + 1

    # float32 matches the precision of the normalized values this has always
    # returned
    motion = np.full(count, -np.inf, dtype=np.float32)
    np.maximum.at(motion, index, np.array(motions, dtype=np.float32))
    has_rows = np.zeros(count, dtype=bool)
    has_rows[index] = True
    motion[~has_rows] = 0.0

    chunk = int(60 * (60 / scale))

    for i in range(0, count, chunk):
        part = motion[i : i + chunk]
        min_val, max_val = part.min(), part.max()

        if min_val != max_val:
            motion[i : i + chunk] = (part - min_val) / (max_val - min_val) * 100
        else:
            motion[i : i + chunk] = 0.0

    bucket_cameras: dict[int, set[str]] = {}

    for bucket, camera in zip(index.tolist(), cameras):
        bucket_cameras.setdefault(bucket, set()).add(camera)

    return [
        {
            "start_time": origin + (first_bucket + bucket) * scale,
            "motion": float(motion[bucket]),
            "camera": ",".join(sorted(bucket_cameras[bucket])),
        }
        for bucket in sorted(bucket_cameras)
    ]
