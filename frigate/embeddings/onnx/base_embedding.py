"""Base class for onnx embedding implementations."""

import logging
import os
import shutil
from abc import ABC, abstractmethod
from io import BytesIO
from typing import Any

import httpx
import numpy as np
from PIL import Image
from tokenizers import Tokenizer

from frigate.const import UPDATE_MODEL_STATE
from frigate.types import ModelStatusTypesEnum
from frigate.util.downloader import ModelDownloader

logger = logging.getLogger(__name__)

TOKENIZER_FILE = "tokenizer.json"


def load_tokenizer(path: str, pad_to_longest: bool = False) -> Tokenizer:
    """Load a tokenizer.json without the truncation and padding saved in it.

    The file carries the settings it was exported with, which the embedding
    models never used: they encode without truncation, either unpadded or
    padded to the longest text in the batch.

    Args:
        path: Path to the tokenizer.json file
        pad_to_longest: Pad each batch to its longest encoding with the pad
            token the file defines

    Returns:
        The configured tokenizer
    """
    tokenizer = Tokenizer.from_file(path)
    padding = tokenizer.padding
    tokenizer.no_truncation()
    tokenizer.no_padding()

    if pad_to_longest:
        tokenizer.enable_padding(
            direction=padding["direction"],
            pad_id=padding["pad_id"],
            pad_type_id=padding["pad_type_id"],
            pad_token=padding["pad_token"],
        )

    return tokenizer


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
            Tokenizer.from_file(legacy_file)
        except Exception:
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
