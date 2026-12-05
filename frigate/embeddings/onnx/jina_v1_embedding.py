"""JinaV1 Embeddings."""

import json
import logging
import os
import threading
from typing import Any

import numpy as np
from PIL import Image

from frigate.comms.inter_process import InterProcessRequestor
from frigate.const import MODEL_CACHE_DIR
from frigate.detectors.detection_runners import BaseModelRunner, get_optimized_runner
from frigate.embeddings.types import EnrichmentModelTypeEnum
from frigate.types import ModelStatusTypesEnum
from frigate.util.downloader import ModelDownloader

from .base_embedding import (
    TOKENIZER_FILE,
    BaseEmbedding,
    load_tokenizer,
    migrate_legacy_tokenizer,
)

logger = logging.getLogger(__name__)

RESAMPLE_FILTERS = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}


class JinaV1TextEmbedding(BaseEmbedding):
    def __init__(
        self,
        model_size: str,
        requestor: InterProcessRequestor,
        device: str = "AUTO",
    ):
        HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
        super().__init__(
            model_name="jinaai/jina-clip-v1",
            model_file="text_model_fp16.onnx",
            download_urls={
                "text_model_fp16.onnx": f"{HF_ENDPOINT}/jinaai/jina-clip-v1/resolve/main/onnx/text_model_fp16.onnx",
                TOKENIZER_FILE: f"{HF_ENDPOINT}/jinaai/jina-clip-v1/resolve/main/{TOKENIZER_FILE}",
            },
        )
        self.requestor = requestor
        self.model_size = model_size
        self.device = device
        self.download_path = os.path.join(MODEL_CACHE_DIR, self.model_name)
        self.tokenizer = None
        self.runner = None
        self._lock = threading.Lock()
        files_names = list(self.download_urls.keys())
        migrate_legacy_tokenizer(self.download_path)

        if not all(
            os.path.exists(os.path.join(self.download_path, n)) for n in files_names
        ):
            logger.debug(f"starting model download for {self.model_name}")
            self.downloader = ModelDownloader(
                model_name=self.model_name,
                download_path=self.download_path,
                file_names=files_names,
                download_func=self._download_model,
            )
            self.downloader.ensure_model_files()
        else:
            self.downloader = None
            ModelDownloader.mark_files_state(
                self.requestor,
                self.model_name,
                files_names,
                ModelStatusTypesEnum.downloaded,
            )
            self._load_model_and_utils()
            logger.debug(f"models are already downloaded for {self.model_name}")

    def _load_model_and_utils(self):
        if self.runner is None:
            if self.downloader:
                self.downloader.wait_for_download()

            self.tokenizer = load_tokenizer(
                os.path.join(self.download_path, TOKENIZER_FILE),
                pad_to_longest=True,
            )

            self.runner = get_optimized_runner(
                os.path.join(self.download_path, self.model_file),
                self.device,
                model_type=EnrichmentModelTypeEnum.jina_v1.value,
            )

    def _preprocess_inputs(self, raw_inputs):
        with self._lock:
            encodings = self.tokenizer.encode_batch(raw_inputs)

        return [
            {
                "input_ids": np.array([encoding.ids], dtype=np.int64),
                "token_type_ids": np.array([encoding.type_ids], dtype=np.int64),
                "attention_mask": np.array([encoding.attention_mask], dtype=np.int64),
            }
            for encoding in encodings
        ]


class JinaV1ImageEmbedding(BaseEmbedding):
    def __init__(
        self,
        model_size: str,
        requestor: InterProcessRequestor,
        device: str = "AUTO",
    ):
        model_file = (
            "vision_model_fp16.onnx"
            if model_size == "large"
            else "vision_model_quantized.onnx"
        )
        HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
        super().__init__(
            model_name="jinaai/jina-clip-v1",
            model_file=model_file,
            download_urls={
                model_file: f"{HF_ENDPOINT}/jinaai/jina-clip-v1/resolve/main/onnx/{model_file}",
                "preprocessor_config.json": f"{HF_ENDPOINT}/jinaai/jina-clip-v1/resolve/main/preprocessor_config.json",
            },
        )
        self.requestor = requestor
        self.model_size = model_size
        self.device = device
        self.download_path = os.path.join(MODEL_CACHE_DIR, self.model_name)
        self.preprocessor_config: dict[str, Any] = {}
        self.runner: BaseModelRunner | None = None
        self._lock = threading.Lock()
        files_names = list(self.download_urls.keys())
        if not all(
            os.path.exists(os.path.join(self.download_path, n)) for n in files_names
        ):
            logger.debug(f"starting model download for {self.model_name}")
            self.downloader = ModelDownloader(
                model_name=self.model_name,
                download_path=self.download_path,
                file_names=files_names,
                download_func=self._download_model,
            )
            self.downloader.ensure_model_files()
            # Avoid lazy loading in worker threads: block until downloads complete
            # and load the model on the main thread during initialization.
            self._load_model_and_utils()
        else:
            self.downloader = None
            ModelDownloader.mark_files_state(
                self.requestor,
                self.model_name,
                files_names,
                ModelStatusTypesEnum.downloaded,
            )
            self._load_model_and_utils()
            logger.debug(f"models are already downloaded for {self.model_name}")

    def _load_model_and_utils(self):
        if self.runner is None:
            if self.downloader:
                self.downloader.wait_for_download()

            with open(
                os.path.join(self.download_path, "preprocessor_config.json")
            ) as f:
                self.preprocessor_config = json.load(f)

            self.runner = get_optimized_runner(
                os.path.join(self.download_path, self.model_file),
                self.device,
                model_type=EnrichmentModelTypeEnum.jina_v1.value,
            )

    def _preprocess_image(self, image: Image.Image) -> np.ndarray:
        """Resize, center crop, and normalize an image for the vision model.

        Follows the model's preprocessor config: the shortest edge is resized
        to the config size, the center is cropped to a square of that size,
        and pixels are scaled to [0, 1] and normalized with the config mean
        and std.

        Args:
            image: The image to preprocess

        Returns:
            Pixel values shaped (1, 3, size, size)
        """
        config = self.preprocessor_config

        if config.get("resize_mode", "shortest") != "shortest":
            raise ValueError(f"Unsupported resize_mode {config['resize_mode']}")

        size = config["size"]

        # transparent areas become white rather than whatever color the
        # transparent pixels happen to hold
        if "A" in image.getbands() or image.info.get("transparency") is not None:
            background = Image.new("RGBA", image.size, (255, 255, 255, 255))
            image = Image.alpha_composite(background, image.convert("RGBA"))

        image = image.convert("RGB")

        # the long edge is truncated, not rounded
        width, height = image.size
        if width <= height:
            new_size = (size, int(size * height / width))
        else:
            new_size = (int(size * width / height), size)

        image = image.resize(
            new_size, resample=RESAMPLE_FILTERS[config["interpolation"]]
        )

        pixels = np.asarray(image)
        top = (pixels.shape[0] - size) // 2
        left = (pixels.shape[1] - size) // 2
        pixels = pixels[top : top + size, left : left + size]

        # scaled in float64 and normalized in float32, the same precision the
        # transformers CLIP image processor this replaces used
        pixels = (pixels.astype(np.float64) * (1 / 255)).astype(np.float32)
        mean = np.array(config["mean"], dtype=np.float32)
        std = np.array(config["std"], dtype=np.float32)
        pixels = (pixels - mean) / std

        return pixels.transpose(2, 0, 1)[np.newaxis]

    def _preprocess_inputs(self, raw_inputs):
        with self._lock:
            processed_images = [self._process_image(img) for img in raw_inputs]
            return [
                {"pixel_values": self._preprocess_image(image)}
                for image in processed_images
            ]
