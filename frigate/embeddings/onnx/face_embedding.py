"""ArcFace face embedding model metadata and download management."""

import logging
import os
from collections.abc import Callable

import numpy as np

from frigate.const import MODEL_CACHE_DIR
from frigate.detectors.detection_runners import get_optimized_runner
from frigate.embeddings.types import EnrichmentModelTypeEnum
from frigate.util.downloader import ModelDownloader

from ...config import FaceRecognitionConfig
from .base_embedding import BaseEmbedding

logger = logging.getLogger(__name__)

ARCFACE_INPUT_SIZE = 112

# model file, download URL, model type, and the device it runs on by default.
# The small model is the MobileFaceNet of InsightFace's buffalo_s pack, trained
# with the ArcFace loss on WebFace600K, which runs well on a CPU. The large one
# is a ResNet-100 trained on Glint360K that wants a GPU.
ARCFACE_MODELS = {
    "small": (
        "mobilefacenet.onnx",
        "{hf}/immich-app/buffalo_s/resolve/0ff1751885575e62e084dff70549ce24a11fa5dc/recognition/model.onnx",
        EnrichmentModelTypeEnum.mobilefacenet,
        "CPU",
    ),
    "large": (
        "arcface.onnx",
        "{github}/NickM-27/facenet-onnx/releases/download/v1.0/arcface.onnx",
        EnrichmentModelTypeEnum.arcface,
        "GPU",
    ),
}


class ArcfaceEmbedding(BaseEmbedding):
    """Manages ArcFace/MobileFaceNet model files and device selection.

    In normal operation face inference runs natively inside frigate-detector via
    the `face_configure` RPC. The standalone runner path is loaded lazily only if
    the instance is invoked directly.
    """

    def __init__(
        self,
        config: FaceRecognitionConfig,
        on_ready: Callable[[], None] | None = None,
    ):
        model_file, url, self.model_type, self.default_device = ARCFACE_MODELS[
            config.model_size
        ]
        super().__init__(
            model_name="facedet",
            model_file=model_file,
            download_urls={
                model_file: url.format(
                    hf=os.environ.get("HF_ENDPOINT", "https://huggingface.co"),
                    github=os.environ.get("GITHUB_ENDPOINT", "https://github.com"),
                ),
            },
        )
        self.config = config
        self.on_ready = on_ready
        self.download_path = os.path.join(MODEL_CACHE_DIR, self.model_name)
        self.model_path = os.path.join(self.download_path, self.model_file)
        # the small model is meant for the CPU, the device override only
        # applies to the large one
        self.device = (
            self.config.device
            if self.config.model_size == "large" and self.config.device
            else self.default_device
        )
        self.tokenizer = None
        self.feature_extractor = None
        self.runner = None
        self._ready = False
        files_names = list(self.download_urls.keys())

        if not all(
            os.path.exists(os.path.join(self.download_path, n)) for n in files_names
        ):
            logger.debug("starting model download for %s", self.model_name)
            self.downloader = ModelDownloader(
                model_name=self.model_name,
                download_path=self.download_path,
                file_names=files_names,
                download_func=self._download_model,
                complete_func=self._mark_ready,
            )
            self.downloader.ensure_model_files()
        else:
            self.downloader = None
            self._mark_ready()
            logger.debug("models are already downloaded for %s", self.model_name)

    def _mark_ready(self) -> None:
        self._ready = True
        if self.on_ready is not None:
            self.on_ready()

    @property
    def is_ready(self) -> bool:
        """Whether the embedding model file has finished downloading."""
        return self._ready

    def _load_model_and_utils(self):
        if self.runner is None:
            if self.downloader:
                self.downloader.wait_for_download()

            self.runner = get_optimized_runner(
                self.model_path,
                device=self.device,
                model_type=self.model_type.value,
            )

    def _preprocess_inputs(self, raw_inputs):
        # faces arrive aligned to the 112x112 template, so this only converts
        # BGR to normalized RGB in NCHW order
        frame = self._bgr_to_rgb(raw_inputs[0]).astype(np.float32)
        frame = (frame / 127.5) - 1.0
        frame = np.transpose(frame, (2, 0, 1))[None]
        return [{self.runner.get_input_names()[0]: frame}]
