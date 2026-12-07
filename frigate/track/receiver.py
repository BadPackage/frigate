"""Receives the cameras' tracked objects from their trackers.

Each camera's tracker runs in a frigate-detector process and pushes the
results of every frame it tracks over ZeroMQ, as JSON. This takes them like
the queue the tracker processes used to put them on.
"""

import json
import queue
from typing import Any

import numpy as np
import zmq

from frigate.object_detection.base import TRACKED_OBJECTS_ENDPOINT

# results the receiver holds before the trackers drop frames, as the old
# queue held two per camera
RECEIVE_HIGH_WATER_MARK = 64

_TUPLE_FIELDS = ("box", "region", "centroid", "estimate")


def _object(data: dict[str, Any]) -> dict[str, Any]:
    """An object as the Python tracker made them: tuples for boxes and a
    numpy array for the velocity estimate."""
    for field in _TUPLE_FIELDS:
        data[field] = tuple(data[field])

    data["estimate_velocity"] = np.array(data["estimate_velocity"], dtype=np.float64)

    for attribute in data["attributes"]:
        attribute["box"] = tuple(attribute["box"])

    return data


def decode(message: bytes) -> tuple[Any, ...]:
    """A tracker's message as the queue item `(camera, frame_name,
    frame_time, objects by id, motion_boxes, regions)`."""
    camera, frame_name, frame_time, objects, motion_boxes, regions = json.loads(message)
    return (
        camera,
        frame_name,
        frame_time,
        {id: _object(obj) for id, obj in objects.items()},
        [tuple(b) for b in motion_boxes],
        [tuple(r) for r in regions],
    )


class TrackedObjectReceiver:
    """The cameras' tracked objects, with the `get` of a queue."""

    def __init__(self, endpoint: str = TRACKED_OBJECTS_ENDPOINT) -> None:
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.PULL)
        self.socket.setsockopt(zmq.RCVHWM, RECEIVE_HIGH_WATER_MARK)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.bind(endpoint)

    def get(self, block: bool = True, timeout: float | None = None) -> tuple[Any, ...]:
        """The next frame's results.

        Raises:
            queue.Empty: if none came within the timeout
        """
        wait_ms = -1 if timeout is None else int(timeout * 1000)

        if not block:
            wait_ms = 0

        if not self.socket.poll(wait_ms, zmq.POLLIN):
            raise queue.Empty

        return decode(self.socket.recv())

    def close(self) -> None:
        self.socket.close()
        self.context.term()
