"""Training and inference must give a classification model the same input.

The realtime processor saves the crop at its own size for the user to
categorise, and sends the same crop to frigate-detector for inference.
Training later loads the saved crop from the dataset, and frigate-detector
resizes both to the model input with one function. If the processor sent other
pixels than it saved, the model would learn pixels it never sees live.
"""

import math
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from frigate.data_processing.real_time.custom_classification import (
    CustomStateClassificationProcessor,
)

CAMERA = "cam"
MODEL_NAME = "parity"
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
# Below, near and above the 224 px model input, so crops are both upscaled
# and downscaled. 79 px is the crop size this was found on.
CROP_SIZES = (64, 79, 224, 600)


def _frame() -> np.ndarray:
    """A fixed random I420 frame."""
    return np.random.default_rng(0).integers(
        0, 256, (FRAME_HEIGHT * 3 // 2, FRAME_WIDTH), dtype=np.uint8
    )


def _square_crop(size: int, x: int = 100, y: int = 60) -> list[float]:
    """Relative crop coordinates for a size x size px crop at (x, y).

    The half pixel keeps the processor's int() truncation on the intended
    pixel.
    """
    return [
        (x + 0.5) / FRAME_WIDTH,
        (y + 0.5) / FRAME_HEIGHT,
        (x + size + 0.5) / FRAME_WIDTH,
        (y + size + 0.5) / FRAME_HEIGHT,
    ]


def _inference_input_and_saved_crop(
    frame: np.ndarray, crop: list[float]
) -> tuple[np.ndarray, np.ndarray]:
    """Run the state processor on a frame.

    Returns the RGB crop it classifies and the BGR crop it saves for training.
    """
    height = frame.shape[0] * 2 // 3
    width = frame.shape[1]

    config = MagicMock()
    config.cameras[CAMERA].detect.width = width
    config.cameras[CAMERA].detect.height = height
    model_config = MagicMock()
    model_config.name = MODEL_NAME
    model_config.state_config.cameras = {CAMERA: MagicMock(crop=crop)}
    model_config.state_config.interval = 1

    with tempfile.TemporaryDirectory() as model_cache:
        with patch(
            "frigate.data_processing.real_time.custom_classification.MODEL_CACHE_DIR",
            model_cache,
        ):
            processor = CustomStateClassificationProcessor(
                config, model_config, MagicMock(), None
            )

    try:
        tasks = []
        processor._enqueue_task = tasks.append
        processor.last_run = -math.inf
        processor.process_frame({"camera": CAMERA, "motion": []}, frame)
    finally:
        processor.shutdown()

    assert len(tasks) == 1, "processor did not classify the frame"
    _, _, _, crop_rgb, crop_bgr = tasks[0]
    return crop_rgb, crop_bgr


class TestTrainingMatchesInference(unittest.TestCase):
    def test_classified_crop_is_the_saved_crop(self):
        frame = _frame()
        full_rgb = cv2.cvtColor(frame, cv2.COLOR_YUV2RGB_I420)

        for size in CROP_SIZES:
            with self.subTest(crop_size=size):
                crop_rgb, saved_crop = _inference_input_and_saved_crop(
                    frame, _square_crop(size)
                )

                self.assertEqual(crop_rgb.shape, (size, size, 3))
                np.testing.assert_array_equal(
                    crop_rgb, cv2.cvtColor(saved_crop, cv2.COLOR_BGR2RGB)
                )
                # Converting only the crop gives the pixels of the whole frame
                np.testing.assert_array_equal(
                    crop_rgb, full_rgb[60 : 60 + size, 100 : 100 + size]
                )

    def test_odd_crop_origin_matches_the_whole_frame(self):
        frame = _frame()
        full_rgb = cv2.cvtColor(frame, cv2.COLOR_YUV2RGB_I420)
        crop_rgb, _ = _inference_input_and_saved_crop(frame, _square_crop(79, 101, 61))
        np.testing.assert_array_equal(crop_rgb, full_rgb[61:140, 101:180])


if __name__ == "__main__":
    unittest.main()
