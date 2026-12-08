"""Base class for onnx embedding implementations."""

import json
import logging
import os
import shutil
from abc import ABC, abstractmethod
from io import BytesIO
from typing import Any

import httpx
import numpy as np
from PIL import Image

from frigate.const import UPDATE_MODEL_STATE
from frigate.types import ModelStatusTypesEnum
from frigate.util.downloader import ModelDownloader

logger = logging.getLogger(__name__)

TOKENIZER_FILE = "tokenizer.json"


def migrate_legacy_tokenizer(download_path: str) -> None:
    """Reuse the tokenizer.json earlier versions saved, then remove their copy.

    Earlier versions saved the tokenizer through transformers into a tokenizer
    directory, next to a second copy of the HuggingFace cache. Moving its
    tokenizer.json into place spares existing installs, including offline
    ones, a download.
    """
    legacy_dir = os.path.join(download_path, "tokenizer")

    if not os.path.isdir(legacy_dir):
        return

    target = os.path.join(download_path, TOKENIZER_FILE)
    legacy_file = os.path.join(legacy_dir, TOKENIZER_FILE)

    if not os.path.exists(target) and os.path.exists(legacy_file):
        # an interrupted save leaves a file that does not parse, which is
        # downloaded again instead
        try:
            with open(legacy_file, encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict) or not isinstance(data.get("model"), dict):
                raise ValueError("missing tokenizer model definition")
        except OSError, UnicodeDecodeError, ValueError:
            logger.warning("Ignoring unreadable saved tokenizer in %s", legacy_dir)
        else:
            os.replace(legacy_file, target)

    shutil.rmtree(legacy_dir)


class BaseEmbedding(ABC):
    """Base embedding class."""

    def __init__(self, model_name: str, model_file: str, download_urls: dict[str, str]):
        self.model_name = model_name
        self.model_file = model_file
        self.download_urls = download_urls
        self.downloader: ModelDownloader = None

    def _download_model(self, path: str):
        try:
            file_name = os.path.basename(path)

            if file_name in self.download_urls:
                ModelDownloader.download_from_url(self.download_urls[file_name], path)

            self.downloader.requestor.send_data(
                UPDATE_MODEL_STATE,
                {
                    "model": f"{self.model_name}-{file_name}",
                    "state": ModelStatusTypesEnum.downloaded,
                },
            )
        except Exception:
            self.downloader.requestor.send_data(
                UPDATE_MODEL_STATE,
                {
                    "model": f"{self.model_name}-{file_name}",
                    "state": ModelStatusTypesEnum.error,
                },
            )

    @abstractmethod
    def _load_model_and_utils(self):
        pass

    @abstractmethod
    def _preprocess_inputs(self, raw_inputs: Any) -> Any:
        pass

    @staticmethod
    def _bgr_to_rgb(frame: Any) -> Any:
        if isinstance(frame, np.ndarray) and frame.ndim == 3:
            return np.ascontiguousarray(frame[:, :, ::-1])
        return frame

    def _process_image(self, image, output: str = "RGB") -> Image.Image:
        if isinstance(image, str):
            if image.startswith("http"):
                response = httpx.get(image, timeout=None, follow_redirects=True)
                image = Image.open(BytesIO(response.content)).convert(output)
        elif isinstance(image, bytes):
            image = Image.open(BytesIO(image)).convert(output)
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image)

        return image

    def _image_to_bytes(self, image: Any) -> bytes:
        """Convert supported image inputs into encoded bytes for Rust preprocessing."""
        if isinstance(image, bytes):
            return image
        if isinstance(image, bytearray):
            return bytes(image)
        if isinstance(image, memoryview):
            return image.tobytes()
        if isinstance(image, str):
            if image.startswith("http"):
                response = httpx.get(image, timeout=None, follow_redirects=True)
                return response.content
            with open(image, "rb") as f:
                return f.read()
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        if isinstance(image, Image.Image):
            if (
                image.info.get("transparency") is not None
                and "A" not in image.getbands()
            ):
                image = image.convert("RGBA")
            buf = BytesIO()
            image.save(buf, format="PNG")
            return buf.getvalue()
        raise TypeError(f"Unsupported image input type: {type(image).__name__}")

    def _postprocess_outputs(self, outputs: Any) -> Any:
        return outputs

    def __call__(
        self, inputs: list[str] | list[Image.Image] | list[str]
    ) -> list[np.ndarray]:
        self._load_model_and_utils()
        processed = self._preprocess_inputs(inputs)
        input_names = self.runner.get_input_names()
        onnx_inputs = {name: [] for name in input_names}
        input: dict[str, Any]
        for input in processed:
            for key, value in input.items():
                if key in input_names:
                    onnx_inputs[key].append(value[0])

        for key in input_names:
            if onnx_inputs.get(key):
                onnx_inputs[key] = np.stack(onnx_inputs[key])
            else:
                logger.warning(f"Expected input '{key}' not found in onnx_inputs")

        outputs = self.runner.run(onnx_inputs)[0]
        embeddings = self._postprocess_outputs(outputs)

        return [embedding for embedding in embeddings]
