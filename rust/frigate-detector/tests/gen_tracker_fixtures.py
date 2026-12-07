"""Record the Python tracker's results for the Rust tracker's parity tests.

Run it from the repository root, in the Frigate image, against the last commit
that had the Python tracker (78c6f8e47, "Port the object tracker and camera
pipeline to Rust"):

    python3 rust/frigate-detector/tests/gen_tracker_fixtures.py

It writes rust/frigate-detector/tests/fixtures/tracker/*.json. Frames are not
stored: both sides draw them from the same recipe (see `synth_frame`).
"""

import base64
import importlib
import json
import os
import queue
import sys
from pathlib import Path
from typing import Any
from unittest import mock

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, os.getcwd())

from frigate.camera import PTZMetrics  # noqa: E402
from frigate.config import FrigateConfig  # noqa: E402
from frigate.motion.improved_motion import ImprovedMotionDetector  # noqa: E402
from frigate.track.norfair_tracker import NorfairTracker  # noqa: E402
from frigate.track.stationary_classifier import (  # noqa: E402
    StationaryMotionClassifier,
)
from frigate.util.builtin import EventsPerSecond  # noqa: E402
from frigate.util.image import get_histogram  # noqa: E402
from frigate.util.object import (  # noqa: E402
    create_tensor_input,
    get_cluster_candidates,
    get_cluster_region,
    get_cluster_region_from_grid,
    get_startup_regions,
    reduce_detections,
)
detect_module = importlib.import_module("frigate.video.detect")

OUT = Path(__file__).parent / "fixtures" / "tracker"
MASK32 = 0xFFFFFFFF


def b64(array: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode()


def rle(mask: np.ndarray) -> list[int]:
    """Run lengths of a 0/1 mask, starting with a run of zeros."""
    flat = (mask.ravel() != 0).astype(np.int8)
    runs = []
    current = 0
    count = 0

    for value in flat:
        if value == current:
            count += 1
        else:
            runs.append(count)
            current = value
            count = 1

    runs.append(count)
    return runs


def hash_noise(width: int, height: int, t: int) -> np.ndarray:
    """A per pixel hash, the same as the Rust tests compute."""
    x = np.arange(width, dtype=np.uint32)[None, :]
    y = np.arange(height, dtype=np.uint32)[:, None]
    h = (
        (x * np.uint32(73856093))
        ^ (y * np.uint32(19349663))
        ^ np.uint32((t * 83492791) & MASK32)
    )
    h = h ^ (h >> np.uint32(13))
    h = h * np.uint32(0x5BD1E995)
    h = h ^ (h >> np.uint32(15))
    return h


def synth_frame(spec: dict[str, Any], t: int) -> np.ndarray:
    """Draw frame t of a scenario as an I420 frame."""
    width = spec["width"]
    height = spec["height"]
    x = np.arange(width, dtype=np.int64)[None, :]
    y = np.arange(height, dtype=np.int64)[:, None]
    amp = spec["noise"]
    noise = (hash_noise(width, height, t) % np.uint32(2 * amp + 1)).astype(
        np.int64
    ) - amp
    base = 40 + (x * 100) // width + (y * 60) // height + spec["brightness"][t]
    luma = np.clip(base + noise, 0, 255)

    for obj in spec["frames"][t]:
        _, x1, y1, x2, y2, _, intensity = obj
        patch_x = np.arange(x1, x2, dtype=np.int64)[None, :]
        patch_y = np.arange(y1, y2, dtype=np.int64)[:, None]
        luma[y1:y2, x1:x2] = np.clip(
            intensity + ((patch_x + patch_y) % 3) * 6, 0, 255
        )

    frame = np.zeros((height * 3 // 2, width), np.uint8)
    frame[:height] = luma.astype(np.uint8)
    uv = np.arange(height // 2 * width, dtype=np.int64).reshape(height // 2, width)
    frame[height:] = (128 + ((uv + t) % 9) - 4).astype(np.uint8)
    return frame


def fake_detect(gt: list, region: tuple[int, int, int, int]) -> list:
    """What the stand in detector reports for a region: the objects whose
    centers lie in it, clipped to it, as a detector reports them."""
    size = region[2] - region[0]
    found = []

    for label, x1, y1, x2, y2, score, _ in gt:
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        if not (region[0] <= cx < region[2] and region[1] <= cy < region[3]):
            continue

        box = (
            np.float32(max(0.0, (y1 - region[1]) / size)),
            np.float32(max(0.0, (x1 - region[0]) / size)),
            np.float32(min(1.0, (y2 - region[1]) / size)),
            np.float32(min(1.0, (x2 - region[0]) / size)),
        )
        found.append((label, float(np.float32(score)), box))

    found.sort(key=lambda d: d[1], reverse=True)
    return found[:20]


class FakeDetector:
    def __init__(self) -> None:
        self.fps = EventsPerSecond()
        self.gt: list = []

    def detect(self, region: Any, threshold: float = 0.4) -> list:
        return fake_detect(self.gt, tuple(region))


class FakeFrames:
    def __init__(self) -> None:
        self.frames: dict[str, np.ndarray] = {}

    def get(self, name: str, shape: Any, frame_time: Any = None) -> np.ndarray:
        return self.frames[name]


class ListQueue:
    def __init__(self, items: list) -> None:
        self.items = list(items)

    def get(self, block: bool = True, timeout: Any = None) -> Any:
        if not self.items:
            raise queue.Empty
        return self.items.pop(0)

    def empty(self) -> bool:
        return not self.items


class Value:
    def __init__(self) -> None:
        self.value: Any = 0


class Metrics:
    def __getattr__(self, name: str) -> Value:
        value = Value()
        self.__dict__[name] = value
        return value


class Requestor:
    def stop(self) -> None:
        pass

    def send_data(self, topic: str, payload: Any) -> None:
        return None


def normalize(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [normalize(v) for v in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [normalize(v) for v in value]
    if isinstance(value, dict):
        return {k: normalize(v) for k, v in value.items()}
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def region_grid(width_cells: dict[tuple[int, int], list[float]]) -> list:
    grid = [[{"sizes": []} for _ in range(8)] for _ in range(8)]

    for (x, y), sizes in width_cells.items():
        cell = grid[x][y]
        cell["sizes"] = sizes
        cell["x"] = x
        cell["y"] = y
        cell["std_dev"] = float(np.std(sizes))
        cell["mean"] = float(np.mean(sizes))

    return grid


def scenario_frames(count: int, width: int, height: int) -> tuple[list, list]:
    """Objects per frame: a walking person, a car that parks with a plate, a
    dog nobody tracks, a person who stops, and a lightning flash."""
    frames = []
    brightness = []

    for t in range(count):
        objects = []

        # a person walks across
        if 15 <= t < 75:
            x = 20 + (t - 15) * 9
            objects.append(["person", x, 150, x + 30, 230, 0.82 + (t % 5) * 0.02, 215])

        # a car drives in and parks with its plate, then leaves
        if 25 <= t:
            k = min(t - 25, 20)
            x = 600 - k * 10 - max(0, t - 105) * 14
            if x - 110 >= 0:
                objects.append(["car", x - 110, 230, x, 290, 0.9 - (t % 3) * 0.05, 25])
                objects.append(
                    ["license_plate", x - 70, 270, x - 46, 280, 0.71, 250]
                )

        # a dog nobody tracks
        if 30 <= t < 60:
            objects.append(["dog", 450, 80, 474, 100, 0.77, 220])

        # a person walks in and stops
        if 50 <= t:
            k = min(t - 50, 12)
            x = 520 - k * 8
            objects.append(["person", x, 40, x + 24, 100, 0.66 + (t % 4) * 0.03, 235])

        frames.append(objects)
        brightness.append(70 if t in (90, 91) else (t // 20) % 3)

    return frames, brightness


def camera_config(spec: dict[str, Any]) -> Any:
    camera: dict[str, Any] = {
        "ffmpeg": {
            "inputs": [{"path": "rtsp://10.0.0.1:554/video", "roles": ["detect"]}]
        },
        "detect": {
            "width": spec["width"],
            "height": spec["height"],
            "fps": 5,
            "enabled": True,
            **spec.get("detect", {}),
        },
        "objects": spec.get("objects", {"track": ["person", "car"]}),
        "motion": spec.get("motion", {}),
    }
    config = FrigateConfig(
        **{
            "mqtt": {"enabled": False},
            "models": [{"devices": ["onnx:CPU"], **spec.get("model", {})}],
            "cameras": {"cam": camera},
        }
    )
    return config, config.cameras["cam"]


def tracker_config(config: Any, camera: Any) -> dict[str, Any]:
    """The camera settings the Rust tracker is given, as Frigate sends them."""
    model = config.model_for_camera("cam")
    motion = camera.motion
    height = camera.frame_shape[0]
    frame_height = motion.frame_height or height
    motion_size = (frame_height, frame_height * camera.frame_shape[1] // height)
    resized = cv2.resize(
        motion.rasterized_mask,
        dsize=(motion_size[1], motion_size[0]),
        interpolation=cv2.INTER_AREA,
    )
    filters = {}

    for label, f in camera.objects.filters.items():
        filters[label] = {
            "min_area": f.min_area,
            "max_area": f.max_area,
            "min_score": f.min_score,
            "min_ratio": f.min_ratio,
            "max_ratio": f.max_ratio,
            "mask": None if f.rasterized_mask is None else rle(f.rasterized_mask),
        }

    return {
        "width": camera.detect.width,
        "height": camera.detect.height,
        "model_width": model.width,
        "model_height": model.height,
        "detect_enabled": camera.detect.enabled,
        "min_initialized": camera.detect.min_initialized,
        "max_disappeared": camera.detect.max_disappeared,
        "stationary_interval": camera.detect.stationary.interval,
        "stationary_threshold": camera.detect.stationary.threshold,
        "max_frames_default": camera.detect.stationary.max_frames.default,
        "max_frames_objects": camera.detect.stationary.max_frames.objects,
        "stationary_classifier": camera.detect.stationary.classifier,
        "track": camera.objects.track,
        "filters": filters,
        "attributes_map": model.attributes_map,
        "all_attributes": sorted(model.all_attributes),
        "motion": {
            "enabled": motion.enabled,
            "threshold": motion.threshold,
            "lightning_threshold": motion.lightning_threshold,
            "skip_motion_threshold": motion.skip_motion_threshold,
            "improve_contrast": motion.improve_contrast,
            "contour_area": motion.contour_area,
            "frame_alpha": motion.frame_alpha,
            "frame_height": motion.frame_height,
            "mask": rle(resized == 0),
        },
    }


def run_scenario(spec: dict[str, Any]) -> dict[str, Any]:
    config, camera = camera_config(spec)
    model = config.model_for_camera("cam")
    frames_store = FakeFrames()
    detector = FakeDetector()
    ptz = PTZMetrics()
    motion = ImprovedMotionDetector(
        camera.frame_shape, camera.motion, camera.detect.fps, name="cam", ptz_metrics=ptz
    )
    tracker = NorfairTracker(camera, ptz)
    tracker.frame_manager = frames_store
    out_queue: queue.Queue = queue.Queue()
    items = []
    gts = {}

    for t in range(len(spec["frames"])):
        name = f"cam_frame{t}"
        frame_time = 1700000000.0 + t * 0.2
        frames_store.frames[name] = synth_frame(spec, t)
        items.append((name, frame_time))
        gts[name] = spec["frames"][t]

    class Frames(ListQueue):
        def get(self, block: bool = True, timeout: Any = None) -> Any:
            item = super().get(block, timeout)
            detector.gt = gts[item[0]]
            return item

    with mock.patch.object(
        detect_module, "create_tensor_input", lambda frame, model, region: region
    ):
        detect_module.process_frames(
            Requestor(),
            Frames(items),
            camera.frame_shape,
            model,
            camera,
            frames_store,
            motion,
            detector,
            tracker,
            out_queue,
            Metrics(),
            mock.MagicMock(is_set=lambda: False),
            ptz,
            spec["grid"],
            exit_on_empty=True,
        )

    results = []

    while not out_queue.empty():
        _, frame_name, frame_time, detections, motion_boxes, regions = out_queue.get()
        objects = []

        for obj in detections.values():
            o = normalize(obj)
            o["id"] = None
            objects.append(o)

        results.append(
            {
                "frame": frame_name,
                "frame_time": frame_time,
                "objects": objects,
                "motion_boxes": normalize(motion_boxes),
                "regions": normalize(regions),
            }
        )

    return {
        "spec": {k: v for k, v in spec.items() if k not in ("detect", "objects", "motion", "model")},
        "config": tracker_config(config, camera),
        "results": results,
    }


def scenarios() -> dict[str, Any]:
    frames, brightness = scenario_frames(130, 640, 360)
    grid = region_grid({(1, 4): [0.3, 0.32, 0.29], (6, 5): [0.4, 0.45], (3, 3): [0.25]})
    base = {
        "width": 640,
        "height": 360,
        "noise": 3,
        "frames": frames,
        "brightness": brightness,
        "grid": grid,
        "model": {"width": 160, "height": 160, "labelmap": {90: "license_plate"}},
    }
    out = {}
    out["default"] = run_scenario(
        {
            **base,
            "detect": {
                "min_initialized": 2,
                "max_disappeared": 8,
                "stationary": {"threshold": 8, "interval": 4},
            },
            "objects": {
                "track": ["person", "car", "license_plate"],
                "filters": {"person": {"min_area": 1500, "min_score": 0.5}},
            },
        }
    )
    out["classifier_max_frames"] = run_scenario(
        {
            **base,
            "noise": 6,
            "detect": {
                "min_initialized": 3,
                "max_disappeared": 6,
                "stationary": {
                    "threshold": 6,
                    "interval": 3,
                    "classifier": True,
                    "max_frames": {"default": 40, "objects": {"person": 20}},
                },
            },
            "objects": {
                "track": ["person", "car"],
                "filters": {
                    "car": {
                        "min_ratio": 0.5,
                        "mask": {"m": {"coordinates": "0,0,0.2,0,0.2,0.3,0,0.3"}},
                    },
                },
            },
            "motion": {
                "threshold": 25,
                "contour_area": 15,
                "improve_contrast": False,
                "mask": {"m": {"coordinates": "0.8,0,1,0,1,0.2,0.8,0.2"}},
            },
        }
    )
    out["skip_motion"] = run_scenario(
        {
            **base,
            "detect": {"min_initialized": 2, "max_disappeared": 5},
            "motion": {"skip_motion_threshold": 0.3, "lightning_threshold": 0.5,
                       "frame_height": 80},
        }
    )
    return out


def noise(width: int, height: int, seed: int) -> np.ndarray:
    """Pseudo random bytes, the same as the Rust tests compute."""
    return (hash_noise(width, height, seed) & np.uint32(0xFF)).astype(np.uint8)


def fnv(array: np.ndarray) -> str:
    """64 bit FNV-1a of an array's bytes."""
    value = 0xCBF29CE484222325

    for byte in np.ascontiguousarray(array).tobytes():
        value ^= byte
        value = (value * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF

    return f"{value:016x}"


def smooth(width: int, height: int, seed: int) -> np.ndarray:
    """A smooth picture with some texture, for the stationary classifier."""
    x = np.arange(width, dtype=np.int64)[None, :]
    y = np.arange(height, dtype=np.int64)[:, None]
    luma = (x * x // 53 + y * y // 71 + x * y // 97 + seed * 31) % 200 + 20
    luma = luma + (noise(width, height, seed).astype(np.int64) % 7) - 3
    return np.clip(luma, 0, 255).astype(np.uint8)


def unit_fixtures() -> dict[str, Any]:
    rng = np.random.default_rng(7)
    out: dict[str, Any] = {}

    tensors = []
    for i in range(40):
        width = int(rng.integers(8, 60)) * 4
        height = int(rng.integers(8, 40)) * 4
        frame = noise(width, height * 3 // 2, 1000 + i)
        size = int(rng.integers(4, 80)) * 4
        x = int(rng.integers(-8, width - 8))
        y = int(rng.integers(-8, height - 8))
        region = (x, y, x + size, y + size)
        model = int(rng.choice([96, 128, 160, 200, 64]))
        fmt = ["rgb", "bgr", "yuv"][i % 3]
        model_config = mock.MagicMock(
            width=model, height=model, input_pixel_format=fmt
        )
        try:
            tensor = create_tensor_input(frame, model_config, region)
        except Exception:
            continue
        tensors.append(
            {
                "seed": 1000 + i,
                "width": width,
                "height": height,
                "region": list(region),
                "model": model,
                "format": fmt,
                "len": int(tensor.size),
                "fnv": fnv(tensor),
            }
        )
    out["tensors"] = tensors

    resizes = []
    for i in range(90):
        sw = int(rng.integers(1, 120))
        sh = int(rng.integers(1, 120))
        dw = int(rng.integers(1, 130))
        dh = int(rng.integers(1, 130))
        channels = 1 if i % 2 else 3
        src = noise(sw * channels, sh, 2000 + i).reshape(sh, sw, channels)
        mode = ["linear", "nearest", "area"][i % 3]
        interp = {
            "linear": cv2.INTER_LINEAR,
            "nearest": cv2.INTER_NEAREST,
            "area": cv2.INTER_AREA,
        }[mode]
        dst = cv2.resize(
            src if channels == 3 else src[:, :, 0], (dw, dh), interpolation=interp
        )
        resizes.append(
            {
                "seed": 2000 + i,
                "mode": mode,
                "channels": channels,
                "src": [sw, sh],
                "dst": [dw, dh],
                "fnv": fnv(dst),
            }
        )
    out["resizes"] = resizes

    contours = []
    for i in range(80):
        w = int(rng.integers(3, 60))
        h = int(rng.integers(3, 60))
        density = int(rng.integers(10, 150))
        img = ((noise(w, h, 3000 + i) < density) * 255).astype(np.uint8)
        dilate = i % 4 == 0
        if dilate:
            img = cv2.dilate(img, None, iterations=1)
        ring = i % 5 == 0
        if ring:
            img[:] = 0
            img[2 : h - 2, 2 : w - 2] = 255
            if h > 8 and w > 8:
                img[4 : h - 4, 4 : w - 4] = 0
                if h > 12 and w > 12:
                    img[6 : h - 6, 6 : w - 6] = 255
        found = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        contours.append(
            {
                "seed": 3000 + i,
                "width": w,
                "height": h,
                "density": density,
                "dilate": dilate,
                "ring": ring,
                "contours": sorted(
                    [
                        [float(cv2.contourArea(c)), *[int(v) for v in cv2.boundingRect(c)]]
                        for c in found
                    ]
                ),
            }
        )
    out["contours"] = contours

    gaussians = []
    for i in range(12):
        sigma, radius = ((1.0, 1), (0.5, None))[i % 2]
        w = int(rng.integers(2, 30))
        h = int(rng.integers(2, 30))
        img = noise(w, h, 4000 + i)
        kwargs = {"radius": radius} if radius is not None else {}
        gaussians.append(
            {
                "seed": 4000 + i,
                "sigma": sigma,
                "width": w,
                "height": h,
                "output": b64(gaussian_filter(img, sigma=sigma, **kwargs)),
            }
        )
    out["gaussians"] = gaussians

    percentiles = []
    for _ in range(60):
        n = int(rng.integers(1, 40))
        values = [int(v) for v in rng.integers(0, 1000, n)]
        q = float(rng.choice([4, 15, 85, 96, 50, 0, 100]))
        percentiles.append(
            {"values": values, "q": q, "result": float(np.percentile(values, q))}
        )
    out["percentiles"] = percentiles

    byte_percentiles = []
    for i in range(20):
        n = int(rng.integers(1, 5000))
        values = noise(n, 1, 5000 + i)
        byte_percentiles.append(
            {
                "seed": 5000 + i,
                "len": n,
                "low": float(np.percentile(values, 4)),
                "high": float(np.percentile(values, 96)),
            }
        )
    out["byte_percentiles"] = byte_percentiles

    reductions = []
    for _ in range(60):
        frame_shape = (360, 640)
        dets: list = []
        for _ in range(int(rng.integers(1, 12))):
            label = str(rng.choice(["person", "car", "face"]))
            x = int(rng.integers(0, 560))
            y = int(rng.integers(0, 300))
            w = int(rng.integers(5, 80))
            h = int(rng.integers(5, 60))
            if rng.random() < 0.4 and dets:
                bx = dets[-1][2]
                x = bx[0] + int(rng.integers(-5, 5))
                y = bx[1] + int(rng.integers(-5, 5))
            box = (max(0, x), max(0, y), min(639, x + w), min(359, y + h))
            rx = int(rng.integers(0, 320))
            region = (rx, 0, rx + 320, 320)
            area = (box[2] - box[0]) * (box[3] - box[1])
            score = float(np.float32(rng.uniform(0.3, 0.99)))
            dets.append(
                (label, score, box, area, (box[2] - box[0]) / max(1, box[3] - box[1]), region)
            )
        reduced = reduce_detections(frame_shape, dets)
        reductions.append({"detections": normalize(dets), "reduced": normalize(reduced)})
    out["reductions"] = reductions

    clusters = []
    grid = region_grid(
        {(1, 4): [0.3, 0.32, 0.29], (6, 5): [0.4, 0.45], (3, 3): [0.25], (0, 0): [0.1]}
    )
    for _ in range(60):
        frame_shape = (360, 640)
        min_region = int(rng.choice([160, 320, 128]))
        boxes = []
        for _ in range(int(rng.integers(1, 10))):
            x = int(rng.integers(0, 600))
            y = int(rng.integers(0, 330))
            boxes.append(
                (
                    x,
                    y,
                    min(640, x + int(rng.integers(2, 120))),
                    min(360, y + int(rng.integers(2, 90))),
                )
            )
        candidates = get_cluster_candidates(frame_shape, min_region, boxes)
        clusters.append(
            {
                "min_region": min_region,
                "boxes": normalize(boxes),
                "candidates": sorted(sorted(c) for c in candidates),
                "regions": sorted(
                    normalize(
                        [get_cluster_region(frame_shape, min_region, c, boxes) for c in candidates]
                    )
                ),
                "grid_regions": sorted(
                    normalize(
                        [
                            get_cluster_region_from_grid(frame_shape, min_region, c, boxes, grid)
                            for c in candidates
                        ]
                    )
                ),
            }
        )
    out["clusters"] = {
        "grid": grid,
        "cases": clusters,
        "startup": normalize(get_startup_regions((360, 640), 160, grid)),
    }

    classifier = StationaryMotionClassifier()
    stationary = []
    for i in range(30):
        width, height = 320, 240
        base = np.full((height * 3 // 2, width), 128, np.uint8)
        base[:height] = smooth(width, height, 6000 + i)
        x1 = int(rng.integers(0, 200))
        y1 = int(rng.integers(0, 150))
        box = (x1, y1, x1 + int(rng.integers(10, 120)), y1 + int(rng.integers(10, 90)))
        dx, dy = int(rng.integers(-6, 7)), int(rng.integers(-6, 7))
        moved = base.copy()
        if i % 3:
            moved[:height] = np.roll(np.roll(base[:height], dy, axis=0), dx, axis=1)
        if i % 5 == 0:
            jitter = noise(width, height, 7000 + i).astype(np.int64) % 81 - 40
            moved[:height] = np.clip(
                moved[:height].astype(np.int64) + jitter, 0, 255
            ).astype(np.uint8)
        anchor = classifier._extract_y_crop(base, box)
        current = classifier._extract_y_crop(moved, box)
        ncc = float(cv2.matchTemplate(current, anchor, cv2.TM_CCOEFF_NORMED)[0, 0])
        a64 = anchor.astype(np.float64) * classifier._hann2d
        c64 = current.astype(np.float64) * classifier._hann2d
        (sx, sy), _ = cv2.phaseCorrelate(a64, c64)
        stationary.append(
            {
                "seed": 6000 + i,
                "jitter_seed": 7000 + i,
                "box": list(box),
                "shift_by": [dx if i % 3 else 0, dy if i % 3 else 0],
                "jitter": i % 5 == 0,
                "anchor_fnv": fnv(anchor),
                "current_fnv": fnv(current),
                "ncc": ncc,
                "shift": [float(sx), float(sy)],
            }
        )
    out["stationary"] = stationary

    histograms = []
    for i in range(8):
        width, height = 160, 120
        frame = noise(width, height * 3 // 2, 8000 + i)
        x1 = int(rng.integers(-5, 150))
        y1 = int(rng.integers(-5, 110))
        box = (x1, y1, x1 + int(rng.integers(0, 60)), y1 + int(rng.integers(0, 50)))
        hist = get_histogram(frame, *box)
        other = get_histogram(frame, 10, 10, 90, 70)
        histograms.append(
            {
                "seed": 8000 + i,
                "width": width,
                "height": height,
                "box": list(box),
                "histogram": [float(v) for v in hist],
                "correlation": float(cv2.compareHist(hist, other, cv2.HISTCMP_CORREL)),
            }
        )
    out["histograms"] = histograms
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    for name, data in unit_fixtures().items():
        (OUT / f"{name}.json").write_text(json.dumps(data))

    for name, data in scenarios().items():
        (OUT / f"scenario-{name}.json").write_text(json.dumps(data))

    print(f"wrote fixtures to {OUT}")


if __name__ == "__main__":
    main()
