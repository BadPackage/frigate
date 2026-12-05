"""Record decoder parity fixtures from Frigate's original Python detectors.

The Rust decoders must reproduce what the Python detector plugins returned, so
this feeds fixed, seeded model outputs through the Python code as it was before
the detectors moved to Rust and stores inputs and results as JSON.

It has to run against a checkout that still has the Python detectors
(commit 8fe990710 or earlier), from that checkout's root:

    git worktree add /tmp/frigate-py 8fe990710
    cd /tmp/frigate-py
    python3 /path/to/rust/frigate-detector/tests/gen_fixtures.py \
        /path/to/rust/frigate-detector/tests/fixtures
"""

import json
import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

sys.path.insert(0, os.getcwd())

from frigate.detectors.detector_config import ModelTypeEnum  # noqa: E402
from frigate.detectors.detector_utils import TFLiteDetectionModel  # noqa: E402
from frigate.detectors.plugins.onnx import ONNXDetector  # noqa: E402
from frigate.detectors.plugins.openvino import OvDetector  # noqa: E402

SEEDS = (1, 2, 3)


def f32(array: np.ndarray) -> np.ndarray:
    # rounded so the fixtures stay small; the decoders see exactly these values
    return np.ascontiguousarray(np.round(array, 4), dtype=np.float32)


def tensor(array: np.ndarray) -> dict:
    return {
        "shape": list(array.shape),
        # the shortest decimal that reads back as the same float32
        "data": [float(str(v)) for v in np.asarray(array, dtype=np.float32).ravel()],
    }


def onnx_detector(model_type: ModelTypeEnum, width: int, height: int) -> ONNXDetector:
    """An ONNXDetector whose runner returns canned outputs."""
    detector = object.__new__(ONNXDetector)
    detector.width = width
    detector.height = height
    detector.onnx_model_type = model_type
    detector.runner = MagicMock()
    detector.runner.get_input_names.return_value = ["images"]

    if model_type == ModelTypeEnum.yolox:
        detector.calculate_grids_strides()

    return detector


def run_onnx(model_type: ModelTypeEnum, width: int, height: int, outputs: list):
    detector = onnx_detector(model_type, width, height)
    # the decoders may modify the outputs in place, so hand them copies
    detector.runner.run.return_value = [o.copy() for o in outputs]
    return detector.detect_raw(np.zeros((1, height, width, 3), np.uint8))


def boxes_xyxy(rng, n: int, width: int, height: int) -> np.ndarray:
    """Pixel boxes clustered around a few centers so NMS has work to do."""
    centers = rng.uniform(0.2, 0.8, (4, 2)) * [width, height]
    center = centers[rng.integers(0, 4, n)] + rng.normal(0, 3, (n, 2))
    size = rng.uniform(0.1, 0.4, (n, 2)) * [width, height]
    return f32(np.concatenate([center - size / 2, center + size / 2], axis=1))


def gen_dfine(rng):
    width = height = 320
    n = 60
    labels = rng.integers(0, 80, (1, n)).astype(np.int64)
    boxes = boxes_xyxy(rng, n, width, height)[np.newaxis]
    scores = f32(rng.uniform(0, 1, (1, n)))
    outputs = [labels, boxes, scores]
    return width, height, outputs, run_onnx(ModelTypeEnum.dfine, width, height, outputs)


def gen_rfdetr(rng):
    width = height = 320
    n, classes = 60, 8
    xyxy = boxes_xyxy(rng, n, 1, 1)
    cxcywh = np.concatenate(
        [(xyxy[:, :2] + xyxy[:, 2:]) / 2, xyxy[:, 2:] - xyxy[:, :2]], axis=1
    )
    logits = rng.normal(0, 1, (n, classes + 1))
    peaked = rng.random(n) < 0.5
    logits[peaked, rng.integers(1, classes + 1, peaked.sum())] += 6
    outputs = [f32(cxcywh[np.newaxis]), f32(logits[np.newaxis])]
    return (
        width,
        height,
        outputs,
        run_onnx(ModelTypeEnum.rfdetr, width, height, outputs),
    )


def gen_yolonas(rng):
    width, height = 320, 256
    n = 30
    rows = np.zeros((n, 7))
    rows[:, 1:5] = boxes_xyxy(rng, n, width, height)
    rows[:, 5] = np.sort(rng.uniform(0, 1, n))[::-1]
    rows[:, 6] = rng.integers(0, 80, n)
    # the GPU export pads unused rows with a class id of -1
    rows[25:, 6] = -1
    outputs = [f32(rows)]
    return (
        width,
        height,
        outputs,
        run_onnx(ModelTypeEnum.yolonas, width, height, outputs),
    )


def gen_yolo_nms(rng, transposed: bool):
    width, height = 320, 320
    n, classes = 200, 6
    xyxy = boxes_xyxy(rng, n, width, height)
    cxcywh = np.concatenate(
        [(xyxy[:, :2] + xyxy[:, 2:]) / 2, xyxy[:, 2:] - xyxy[:, :2]], axis=1
    )
    scores = rng.uniform(0, 0.3, (n, classes))
    hot = rng.random(n) < 0.3
    scores[hot, rng.integers(0, classes, hot.sum())] = rng.uniform(0.3, 1, hot.sum())
    predictions = np.concatenate([cxcywh, scores], axis=1)

    # ultralytics exports (1, 4 + classes, anchors), others the transpose
    predictions = predictions[np.newaxis] if transposed else predictions.T[np.newaxis]
    outputs = [f32(predictions)]
    return (
        width,
        height,
        outputs,
        run_onnx(ModelTypeEnum.yologeneric, width, height, outputs),
    )


def gen_yolo_multipart(rng):
    width = height = 32
    outputs = []

    for stride in (8, 16, 32):
        ny, nx = height // stride, width // stride
        raw = rng.uniform(0, 1, (1, 3, 85, ny, nx))
        # mostly low objectness, with a few confident cells
        raw[:, :, 4] *= 0.3
        hot = rng.random((1, 3, ny, nx)) < 0.25
        raw[:, :, 4][hot] = rng.uniform(0.7, 1, hot.sum())
        raw[:, :, 5:] *= 0.3
        cls = rng.integers(0, 80, (1, 3, ny, nx))

        for b, a, y, x in zip(*np.nonzero(hot)):
            raw[b, a, 5 + cls[b, a, y, x], y, x] = rng.uniform(0.7, 1)

        outputs.append(f32(raw.reshape(1, 255, ny, nx)))

    return (
        width,
        height,
        outputs,
        run_onnx(ModelTypeEnum.yologeneric, width, height, outputs),
    )


def gen_yolox(rng):
    width = height = 64
    classes = 6
    anchors = sum((width // s) * (height // s) for s in (8, 16, 32))
    raw = np.zeros((1, anchors, 5 + classes))
    raw[..., :2] = rng.uniform(-0.5, 1.5, (1, anchors, 2))
    raw[..., 2:4] = rng.uniform(-1, 1.5, (1, anchors, 2))
    raw[..., 4] = rng.uniform(0, 1, anchors) ** 2
    raw[..., 5:] = rng.uniform(0, 1, (1, anchors, classes)) ** 3
    outputs = [f32(raw)]
    return width, height, outputs, run_onnx(ModelTypeEnum.yolox, width, height, outputs)


def gen_ssd(rng):
    """OpenVINO DetectionOutput style: one [1, 1, N, 7] output."""
    width = height = 300
    n = 30
    rows = np.zeros((1, 1, n, 7))
    xyxy = boxes_xyxy(rng, n, 1, 1)
    rows[0, 0, :, 1] = rng.integers(0, 90, n)
    rows[0, 0, :, 2] = np.sort(rng.uniform(0, 1, n))[::-1]
    rows[0, 0, :, 3:7] = xyxy
    outputs = [f32(rows)]

    detector = object.__new__(OvDetector)
    detector.ov_model_type = ModelTypeEnum.ssd
    detector.model_invalid = False
    detector.h, detector.w = height, width
    detector.runner = MagicMock()
    detector.runner.get_input_names.return_value = ["image"]
    detector.runner.run.return_value = [o.copy() for o in outputs]
    result = detector.detect_raw(np.zeros((1, height, width, 3), np.uint8))
    return width, height, outputs, result


def gen_ssd_postprocess(rng):
    """TFLite_Detection_PostProcess style: boxes, classes, scores and count."""
    width = height = 320
    n = 25
    yxyx = boxes_xyxy(rng, n, 1, 1)[:, [1, 0, 3, 2]]
    classes = rng.integers(0, 90, (1, n)).astype(np.float32)
    scores = np.sort(rng.uniform(0, 1, n))[::-1][np.newaxis]
    count = np.array([n - 2], np.float32)
    outputs = [f32(yxyx[np.newaxis]), f32(classes), f32(scores), f32(count)]

    model = object.__new__(TFLiteDetectionModel)
    model.min_score = 0.4
    model.max_detections = 20
    model.tensor_output_details = [{"index": i} for i in range(4)]
    model.interpreter = SimpleNamespace(
        tensor=lambda index: lambda: outputs[index].copy()
    )
    return width, height, outputs, model._post_process_ssd()


GENERATORS = {
    "dfine": gen_dfine,
    "rfdetr": gen_rfdetr,
    "yolonas": gen_yolonas,
    "yolo-generic-nms": lambda rng: gen_yolo_nms(rng, transposed=False),
    "yolo-generic-nms-transposed": lambda rng: gen_yolo_nms(rng, transposed=True),
    "yolo-generic-multipart": gen_yolo_multipart,
    "yolox": gen_yolox,
    "ssd": gen_ssd,
    "ssd-postprocess": gen_ssd_postprocess,
}

MODEL_TYPES = {
    "yolo-generic-nms": "yolo-generic",
    "yolo-generic-nms-transposed": "yolo-generic",
    "yolo-generic-multipart": "yolo-generic",
    "ssd-postprocess": "ssd",
}


def main() -> None:
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)

    for name, generator in GENERATORS.items():
        cases = []

        for seed in SEEDS:
            width, height, outputs, expected = generator(np.random.default_rng(seed))
            expected = np.asarray(expected, dtype=np.float32)
            assert expected.shape == (20, 6), (name, expected.shape)
            cases.append(
                {
                    "seed": seed,
                    "width": width,
                    "height": height,
                    "outputs": [tensor(o) for o in outputs],
                    "expected": tensor(expected),
                    "detections": int((expected[:, 1] > 0).sum()),
                }
            )

        fixture = {"model_type": MODEL_TYPES.get(name, name), "cases": cases}

        with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
            json.dump(fixture, f, separators=(",", ":"))

        print(name, [case["detections"] for case in cases])


if __name__ == "__main__":
    main()
