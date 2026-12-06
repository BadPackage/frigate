"""ArcFace face embeddings."""

import logging
import os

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
    """Embeds faces aligned to the ArcFace template."""

    def __init__(self, config: FaceRecognitionConfig):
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
        self.download_path = os.path.join(MODEL_CACHE_DIR, self.model_name)
        self.tokenizer = None
        self.feature_extractor = None
        self.runner = None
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
        else:
            self.downloader = None
            self._load_model_and_utils()
            logger.debug(f"models are already downloaded for {self.model_name}")

    def _load_model_and_utils(self):
        if self.runner is None:
            if self.downloader:
                self.downloader.wait_for_download()

            # the small model is meant for the CPU, the device override only
            # applies to the large one
            device = self.default_device

            if self.config.model_size == "large" and self.config.device:
                device = self.config.device

            self.runner = get_optimized_runner(
                os.path.join(self.download_path, self.model_file),
                device=device,
                model_type=self.model_type.value,
            )

    def _preprocess_inputs(self, raw_inputs):
        # faces arrive aligned to the 112x112 template, so this only converts
        # BGR to normalized RGB in NCHW order
        frame = self._bgr_to_rgb(raw_inputs[0]).astype(np.float32)
        frame = (frame / 127.5) - 1.0
        frame = np.transpose(frame, (2, 0, 1))[None]
        return [{self.runner.get_input_names()[0]: frame}]
