"""Record Python object-state, activity, and PTZ math fixtures for Rust parity tests.

Run from the repository root inside the Frigate image while the Python object
state pipeline is present:

    python3 rust/frigate-detector/tests/gen_state_fixtures.py

Writes rust/frigate-detector/tests/fixtures/state/*.json.
"""

import json
import os
import sys
from collections import deque
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np

sys.path.insert(0, os.getcwd())

from frigate.camera import PTZMetrics  # noqa: E402
from frigate.camera.activity_manager import CameraActivityManager  # noqa: E402
from frigate.camera.state import CameraState  # noqa: E402
from frigate.config import FrigateConfig  # noqa: E402
from frigate.ptz.autotrack import (  # noqa: E402
    PtzAutoTracker,
    calculate_max_target_box,
    ptz_moving_at_frame_time,
)
from frigate.track.object_processing import TrackedObjectProcessor  # noqa: E402
from frigate.track.tracked_object import TrackedObject  # noqa: E402
from frigate.util.velocity import calculate_real_world_speed  # noqa: E402

OUT = Path(__file__).parent / "fixtures" / "state"


def json_clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_clean(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


class DummyFrameManager:
    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height

    def get(
        self, name: str, shape: tuple[int, int], expected_frame_time: float | None = None
    ) -> np.ndarray:
        frame = np.zeros(shape, dtype=np.uint8)
        frame[: self.height] = 80
        frame[self.height :] = 128
        return frame


def make_config(raw: dict[str, Any]) -> FrigateConfig:
    return FrigateConfig.model_validate(raw)


def record_camera_state_scenario() -> dict[str, Any]:
    """Run a realistic multi-frame object lifecycle through Python CameraState."""
    raw_config = {
        "mqtt": {"host": "mqtt"},
        "ui": {"unit_system": "metric"},
        "models": [
            {
                "devices": ["onnx:CPU"],
                "width": 320,
                "height": 320,
                "labelmap": {0: "person", 2: "car", 5: "package", 10: "amazon", 11: "face"},
                "attributes_map": {
                    "person": ["face"],
                    "package": ["amazon"],
                    "car": ["amazon", "license_plate"],
                },
            }
        ],
        "cameras": {
            "front": {
                "ffmpeg": {"inputs": [{"path": "rtsp://example/front", "roles": ["detect"]}]},
                "detect": {
                    "width": 640,
                    "height": 480,
                    "fps": 5,
                    "stationary": {"interval": 50, "threshold": 5},
                },
                "objects": {
                    "track": ["person", "car", "package"],
                    "filters": {
                        "person": {"threshold": 0.7},
                        "car": {"threshold": 0.7},
                        "package": {"threshold": 0.65},
                    },
                },
                "snapshots": {
                    "enabled": True,
                    "required_zones": ["yard"],
                    "quality": 70,
                },
                "record": {"enabled": True},
                "review": {
                    "alerts": {"enabled": True, "labels": ["person", "car"], "required_zones": ["yard"]},
                    "detections": {"enabled": True, "labels": ["person", "car", "package"], "required_zones": []},
                },
                "mqtt": {"enabled": True, "required_zones": []},
                "zones": {
                    "yard": {
                        "coordinates": "0.0,0.0,0.5,0.0,0.5,1.0,0.0,1.0",
                        "inertia": 2,
                        "loitering_time": 0,
                        "objects": ["person", "car", "package"],
                    },
                    "porch": {
                        "coordinates": "0.0,0.0,0.3,0.0,0.3,0.6,0.0,0.6",
                        "inertia": 1,
                        "loitering_time": 1,
                        "objects": ["person"],
                    },
                    "road": {
                        "coordinates": "0.5,0.0,1.0,0.0,1.0,1.0,0.5,1.0",
                        "inertia": 1,
                        "distances": "10,20,10,20",
                        "speed_threshold": 5.0,
                        "objects": ["car"],
                    },
                },
            }
        },
    }
    config = make_config(raw_config)
    cam_cfg = config.cameras["front"]
    frame_mgr = DummyFrameManager(640, 480)
    ptz = MagicMock()
    ptz.autotracker_init = {}
    ptz.tracked_object = {}

    processor = TrackedObjectProcessor.__new__(TrackedObjectProcessor)
    state = CameraState("front", config, frame_mgr, ptz)

    recorded_steps: list[dict[str, Any]] = []
    step_events: list[dict[str, Any]] = []

    def on_start(
        camera: str, obj: TrackedObject, frame_name: str, frame_time: float
    ) -> None:
        step_events.append(
            {
                "kind": "start",
                "camera": camera,
                "frame_name": frame_name,
                "frame_time": frame_time,
                "obj": obj.to_dict(),
            }
        )

    def on_update(
        camera: str, obj: TrackedObject, frame_name: str, frame_time: float
    ) -> None:
        obj.has_snapshot = processor.should_save_snapshot(cam_cfg, obj)
        obj.has_clip = processor.should_retain_recording(cam_cfg, obj)
        after = obj.to_dict()
        mqtt_evt = {
            "before": obj.previous,
            "after": after,
            "type": "new" if obj.previous["false_positive"] else "update",
        }
        obj.previous = after
        step_events.append(
            {
                "kind": "update",
                "camera": camera,
                "frame_name": frame_name,
                "frame_time": frame_time,
                "mqtt_event": mqtt_evt,
                "obj": after,
            }
        )

    def on_end(
        camera: str, obj: TrackedObject, frame_name: str, frame_time: float
    ) -> None:
        obj.has_snapshot = processor.should_save_snapshot(cam_cfg, obj)
        obj.has_clip = processor.should_retain_recording(cam_cfg, obj)
        after = obj.to_dict()
        mqtt_evt = None
        if not obj.false_positive:
            mqtt_evt = {
                "before": obj.previous,
                "after": after,
                "type": "end",
            }
        step_events.append(
            {
                "kind": "end",
                "camera": camera,
                "frame_name": frame_name,
                "frame_time": frame_time,
                "mqtt_event": mqtt_evt,
                "obj": after,
            }
        )

    def on_snapshot(camera: str, obj: TrackedObject) -> None:
        step_events.append(
            {
                "kind": "snapshot",
                "camera": camera,
                "id": obj.obj_data["id"],
                "label": obj.obj_data["label"],
                "should_mqtt": processor.should_mqtt_snapshot(cam_cfg.mqtt, obj),
                "sub_label": obj.obj_data.get("sub_label"),
            }
        )

    def on_activity(camera: str, activity: dict[str, Any]) -> None:
        step_events.append(
            {
                "kind": "camera_activity",
                "camera": camera,
                "activity": activity,
            }
        )

    state.on("start", on_start)
    state.on("update", on_update)
    state.on("end", on_end)
    state.on("snapshot", on_snapshot)
    state.on("camera_activity", on_activity)

    t0 = 1700000000.0

    def det(
        oid: str,
        label: str,
        score: float,
        box: list[int],
        ft: float,
        start_time: float,
        motionless: int = 0,
        pos_changes: int = 1,
        vel: list[list[float]] | None = None,
        attrs: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        x1, y1, x2, y2 = box
        area = (x2 - x1) * (y2 - y1)
        ratio = (x2 - x1) / max(1, (y2 - y1))
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        return {
            "id": oid,
            "label": label,
            "score": score,
            "box": tuple(box),
            "area": area,
            "ratio": ratio,
            "region": (0, 0, 320, 320),
            "frame_time": ft,
            "centroid": (cx, cy),
            "estimate": tuple(box),
            "estimate_velocity": np.array(vel or [[0.0, 0.0], [0.0, 0.0]], dtype=np.float64),
            "start_time": start_time,
            "motionless_count": motionless,
            "position_changes": pos_changes,
            "score_history": [score],
            "attributes": attrs or [],
        }

    # Build a 14-frame sequence exercising:
    # - person starting below threshold (false positive), becoming true positive,
    #   entering yard (inertia=2) and porch (loitering=0.6s -> 3 frames at 5fps),
    #   getting face attribute (better thumbnail), going stationary, and ending.
    # - car driving in road speed zone with amazon logo attribute.
    # - package starting in yard and ending.
    frames_input: list[dict[str, Any]] = []
    for i in range(14):
        ft = round(t0 + i * 0.2, 6)
        objs: dict[str, dict[str, Any]] = {}
        motion_boxes: list[tuple[int, int, int, int]] = []

        # Person lifecycle
        if i == 0:
            # Below threshold (0.6 < 0.7), inside porch/yard bottom_center=(100, 200)
            objs["p1"] = det("p1", "person", 0.60, [60, 100, 140, 200], ft, t0, 0, 0)
            motion_boxes.append((60, 100, 140, 200))
        elif i == 1:
            # Still median 0.65 < 0.7? score_history=[0.6, 0.8] -> median 0.7 -> true positive!
            objs["p1"] = det("p1", "person", 0.80, [65, 100, 145, 200], ft, t0, 0, 1)
            motion_boxes.append((65, 100, 145, 200))
        elif i == 2:
            # Second frame in yard (inertia=2 met!) & porch loitering count=2
            objs["p1"] = det("p1", "person", 0.82, [100, 100, 180, 200], ft, t0, 0, 2)
            motion_boxes.append((100, 100, 180, 200))
        elif i == 3:
            # Lost frame (frame_time stays previous ft) - stays in zones, score appends 0.0
            objs["p1"] = det("p1", "person", 0.82, [100, 100, 180, 200], round(t0 + 2 * 0.2, 6), t0, 0, 2)
        elif i == 4:
            # Detected again with face attribute -> better thumbnail + attribute change!
            objs["p1"] = det(
                "p1",
                "person",
                0.85,
                [105, 100, 185, 200],
                ft,
                t0,
                0,
                2,
                attrs=[{"label": "face", "score": 0.9, "box": (125, 105, 155, 135)}],
            )
            motion_boxes.append((105, 100, 185, 200))
        elif 5 <= i <= 10:
            # Loitering completes on porch and goes stationary (motionless_count reaches 6 > 5)
            mc = i - 4
            objs["p1"] = det("p1", "person", 0.86, [105, 100, 185, 200], ft, t0, mc, 2)
        # i >= 11: p1 disappears -> ends on frame 11

        # Car in speed zone "road" (x > 320) with amazon logo attribute
        if 2 <= i <= 7:
            x1 = 360 + (i - 2) * 20
            objs["c1"] = det(
                "c1",
                "car",
                0.90,
                [x1, 200, x1 + 100, 320],
                ft,
                round(t0 + 2 * 0.2, 6),
                0,
                i - 1,
                vel=[[15.0, 0.0], [15.0, 0.0]],
                attrs=[{"label": "amazon", "score": 0.88, "box": (x1 + 20, 230, x1 + 60, 260)}]
                if i >= 4
                else [],
            )
            motion_boxes.append((x1, 200, x1 + 100, 320))

        # Package stationary with position_changes=0 (never gets snapshot or clip)
        if 1 <= i <= 4:
            objs["k1"] = det("k1", "package", 0.78, [20, 250, 80, 310], ft, round(t0 + 0.2, 6), 0, 0)

        step_events = []
        frame_name = f"front_frame{i % 4}"
        frames_input.append(
            {
                "frame_name": frame_name,
                "frame_time": ft,
                "detections": json_clean(objs),
                "motion_boxes": json_clean(motion_boxes),
                "regions": [[0, 0, 320, 320]],
            }
        )
        state.update(frame_name, ft, objs, motion_boxes, [(0, 0, 320, 320)])

        # Simulate EventProcessor finalizing ended objects immediately on next step
        finalized = [e["obj"]["id"] for e in step_events if e["kind"] == "end"]
        for oid in finalized:
            state.finished(oid)

        recorded_steps.append(
            {
                "frame_time": ft,
                "events": json_clean(step_events),
                "tracked_objects": json_clean(
                    {k: v.to_dict() for k, v in state.tracked_objects.items()}
                ),
                "best_objects": sorted(list(state.best_objects.keys())),
                "frame_cache_times": sorted(list(state.frame_cache.keys())),
            }
        )

    return {
        "frames": frames_input,
        "steps": recorded_steps,
    }


def record_activity_manager_scenario() -> dict[str, Any]:
    raw_config = {
        "mqtt": {"host": "mqtt"},
        "cameras": {
            "front": {
                "ffmpeg": {"inputs": [{"path": "rtsp://example/front", "roles": ["detect"]}]},
                "detect": {"width": 640, "height": 480},
                "objects": {"track": ["person", "car", "face"]},
                "zones": {
                    "yard": {"coordinates": "0,0,1,0,1,1,0,1", "objects": ["person", "car"]},
                    "shared": {"coordinates": "0,0,1,0,1,1,0,1"},
                },
            },
            "back": {
                "ffmpeg": {"inputs": [{"path": "rtsp://example/back", "roles": ["detect"]}]},
                "detect": {"width": 640, "height": 480},
                "objects": {"track": ["person", "dog"]},
                "zones": {
                    "shared": {"coordinates": "0,0,1,0,1,1,0,1"},
                },
            },
        },
    }
    config = make_config(raw_config)
    published: list[tuple[str, Any]] = []
    mgr = CameraActivityManager(config, lambda topic, payload: published.append((topic, payload)))
    mgr.config_subscriber.stop()
    mgr.config_subscriber = MagicMock()
    mgr.config_subscriber.check_for_updates.return_value = {}

    inputs = [
        {
            "front": {
                "motion": True,
                "objects": [
                    {
                        "id": "1",
                        "label": "person-verified",
                        "stationary": False,
                        "area": 1000,
                        "ratio": 0.5,
                        "score": 0.9,
                        "sub_label": None,
                        "current_zones": ["yard", "shared"],
                    },
                    {
                        "id": "2",
                        "label": "car",
                        "stationary": True,
                        "area": 5000,
                        "ratio": 1.5,
                        "score": 0.85,
                        "sub_label": None,
                        "current_zones": ["yard"],
                    },
                ],
            },
            "back": {"motion": False, "objects": []},
        },
        {
            "front": {
                "motion": True,
                "objects": [
                    {
                        "id": "1",
                        "label": "person",
                        "stationary": True,
                        "area": 1000,
                        "ratio": 0.5,
                        "score": 0.9,
                        "sub_label": None,
                        "current_zones": ["yard", "shared"],
                    },
                ],
            },
            "back": {
                "motion": True,
                "objects": [
                    {
                        "id": "3",
                        "label": "dog",
                        "stationary": False,
                        "area": 800,
                        "ratio": 1.0,
                        "score": 0.8,
                        "sub_label": None,
                        "current_zones": ["shared"],
                    }
                ],
            },
        },
        {
            "front": {"motion": False, "objects": []},
            "back": {"motion": False, "objects": []},
        },
    ]

    steps = []
    for activity in inputs:
        published.clear()
        mgr.update_activity(activity)
        steps.append(
            {
                "input": activity,
                "published": [[t, p] for t, p in published],
            }
        )

    return {"steps": steps}


def record_velocity_and_ptz_fixtures() -> dict[str, Any]:
    # Velocity cases
    contour = np.array([[320, 0], [640, 0], [640, 480], [320, 480]], dtype=np.int32)
    speed1, angle1 = calculate_real_world_speed(
        contour, [10.0, 20.0, 10.0, 20.0], [[10.0, 0.0], [10.0, 0.0]], (480, 240), 5.0
    )
    speed2, angle2 = calculate_real_world_speed(
        np.array([[320, 480], [640, 480], [640, 0], [320, 0]], dtype=np.int32),
        [10.0, 20.0, 10.0, 20.0],
        [[-5.0, 5.0], [-7.0, 3.0]],
        (400, 120),
        10.0,
    )

    # PTZ AutoTracker math fixture
    raw_config = {
        "mqtt": {"host": "mqtt"},
        "cameras": {
            "ptz_cam": {
                "ffmpeg": {"inputs": [{"path": "rtsp://example/ptz", "roles": ["detect"]}]},
                "detect": {"width": 1280, "height": 720, "fps": 5},
                "zones": {
                    "yard": {"coordinates": "0,0,1,0,1,1,0,1"},
                },
                "onvif": {
                    "host": "127.0.0.1",
                    "autotracking": {
                        "enabled": True,
                        "enabled_in_config": True,
                        "required_zones": ["yard"],
                        "track": ["person"],
                        "zooming": "relative",
                        "zoom_factor": 0.3,
                        "movement_weights": [0.0, 1.0, 0.2, 0.2, 0.8, 1.5],
                    },
                },
            }
        },
    }
    config = make_config(raw_config)
    cam_cfg = config.cameras["ptz_cam"]

    ptz = PtzAutoTracker.__new__(PtzAutoTracker)
    ptz.config = config
    ptz.dispatcher = MagicMock()
    ptz.onvif = MagicMock()
    ptz.ptz_metrics = {"ptz_cam": PTZMetrics()}
    ptz.ptz_metrics["ptz_cam"].min_zoom.value = 0.0
    ptz.ptz_metrics["ptz_cam"].max_zoom.value = 1.0
    ptz.ptz_metrics["ptz_cam"].zoom_level.value = 0.2
    ptz.tracked_object = {"ptz_cam": None}
    ptz.tracked_object_history = {"ptz_cam": deque(maxlen=round(cam_cfg.detect.fps * 1.5))}
    ptz.tracked_object_metrics = {"ptz_cam": {}}
    ptz.autotracker_init = {"ptz_cam": True}
    ptz.calibrating = {"ptz_cam": False}
    ptz.intercept = {"ptz_cam": 0.2}
    ptz.move_coefficients = {"ptz_cam": [0.2, 0.8]}
    ptz.zoom_time = {"ptz_cam": 1.5}

    moves: list[dict[str, Any]] = []

    def capture_enqueue(camera: str, frame_time: float, pan: float, tilt: float, zoom: float) -> None:
        moves.append(
            {
                "camera": camera,
                "frame_time": float(frame_time),
                "pan": float(np.clip(pan, -1, 1)),
                "tilt": float(np.clip(tilt, -1, 1)),
                "zoom": float(np.clip(zoom, -1, 1)),
            }
        )

    ptz._enqueue_move = capture_enqueue  # type: ignore[method-assign]

    ptz_steps = []
    t0 = 1700000100.0
    seq = [
        # New object far right
        ("obj1", [900, 260, 1020, 480], [[0.0, 0.0], [0.0, 0.0]], t0),
        # Moving right
        ("obj1", [920, 260, 1040, 480], [[10.0, 0.0], [10.0, 0.0]], t0 + 0.4),
        # Centered small object -> zoom only
        ("obj1", [590, 310, 690, 410], [[0.0, 0.0], [0.0, 0.0]], t0 + 0.8),
        # Moving fast -> invalid velocity or move
        ("obj1", [200, 150, 420, 550], [[12.0, -4.0], [14.0, -2.0]], t0 + 1.2),
    ]
    for oid, box, vel, ft in seq:
        moves.clear()
        obj = MagicMock()
        obj.camera_config = cam_cfg
        obj.entered_zones = ["yard"]
        obj.false_positive = False
        obj.previous = {"false_positive": False}
        obj.active = True
        cx = int((box[0] + box[2]) / 2)
        cy = int((box[1] + box[3]) / 2)
        obj.obj_data = {
            "id": oid,
            "label": "person",
            "box": tuple(box),
            "centroid": (cx, cy),
            "region": (0, 0, 1280, 720),
            "frame_time": ft,
            "estimate_velocity": np.array(vel, dtype=np.float64),
        }
        ptz.autotrack_object("ptz_cam", obj)
        ptz_steps.append(
            {
                "input": {"id": oid, "box": box, "centroid": [cx, cy], "vel": vel, "frame_time": ft},
                "moves": json_clean(moves),
                "metrics": json_clean(ptz.tracked_object_metrics["ptz_cam"]),
            }
        )

    return {
        "velocity": [
            {"speed": float(speed1), "angle": float(angle1)},
            {"speed": float(speed2), "angle": float(angle2)},
        ],
        "max_target_box_03": float(calculate_max_target_box(0.3)),
        "ptz_moving_cases": [
            {"args": [10.0, 0.0, 0.0], "result": ptz_moving_at_frame_time(10.0, 0.0, 0.0)},
            {"args": [10.0, 5.0, 0.0], "result": ptz_moving_at_frame_time(10.0, 5.0, 0.0)},
            {"args": [10.0, 5.0, 12.0], "result": ptz_moving_at_frame_time(10.0, 5.0, 12.0)},
            {"args": [13.0, 5.0, 12.0], "result": ptz_moving_at_frame_time(13.0, 5.0, 12.0)},
        ],
        "ptz_steps": ptz_steps,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "camera_state.json").write_text(
        json.dumps(record_camera_state_scenario(), indent=2) + "\n"
    )
    (OUT / "activity_manager.json").write_text(
        json.dumps(record_activity_manager_scenario(), indent=2) + "\n"
    )
    (OUT / "velocity_ptz.json").write_text(
        json.dumps(record_velocity_and_ptz_fixtures(), indent=2) + "\n"
    )
    print(f"Wrote state fixtures to {OUT}")


if __name__ == "__main__":
    main()
