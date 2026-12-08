"""JinaV1 Embeddings backed by native Rust preprocessing and ONNX inference."""

import logging
import os
import threading
from typing import Any

import numpy as np
from PIL import Image

from frigate.comms.inter_process import InterProcessRequestor
from frigate.const import MODEL_CACHE_DIR
from frigate.detectors.detection_runners import record_loaded_device
from frigate.detectors.enrichment_client import (
    EnrichmentClient,
    EnrichmentError,
    SemanticModel,
    get_enrichment_client,
    is_unknown_model_error,
)
from frigate.embeddings.types import EnrichmentModelTypeEnum
from frigate.types import ModelStatusTypesEnum
from frigate.util.downloader import ModelDownloader

from .base_embedding import (
    TOKENIZER_FILE,
    BaseEmbedding,
    migrate_legacy_tokenizer,
)

logger = logging.getLogger(__name__)


class JinaV1TextEmbedding(BaseEmbedding):
    def __init__(
        self,
        model_size: str,
        requestor: InterProcessRequestor,
        device: str = "AUTO",
        client: EnrichmentClient | None = None,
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
        self._client = client
        self._model: SemanticModel | None = None
        self._load_generation = 0
        self._lock = threading.Lock()
        files_names = list(self.download_urls.keys())
        migrate_legacy_tokenizer(self.download_path)

        if not all(
            os.path.exists(os.path.join(self.download_path, n)) for n in files_names
        ):
            logger.debug("starting model download for %s", self.model_name)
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
            logger.debug("models are already downloaded for %s", self.model_name)

    def _enrichment_client(self) -> EnrichmentClient:
        if self._client is None:
            self._client = get_enrichment_client()
        return self._client

    def _load_remote(self) -> SemanticModel:
        model_path = os.path.join(self.download_path, self.model_file)
        tokenizer_path = os.path.join(self.download_path, TOKENIZER_FILE)
        loaded = self._enrichment_client().semantic_load(
            kind="jina_v1_text",
            model_path=model_path,
            device=self.device,
            tokenizer_path=tokenizer_path,
        )
        record_loaded_device(
            model_path, EnrichmentModelTypeEnum.jina_v1.value, loaded.device
        )
        return loaded

    def _load_model_and_utils(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            if self.downloader:
                self.downloader.wait_for_download()
            self._model = self._load_remote()

    def _reload_if_stale(self, failed_generation: int) -> int:
        with self._lock:
            if self._model is not None and self._load_generation != failed_generation:
                return self._model.model_id
            self._model = self._load_remote()
            self._load_generation += 1
            return self._model.model_id

    def _preprocess_inputs(self, raw_inputs: Any) -> Any:
        return list(raw_inputs)

    def __call__(self, inputs: list[str] | str) -> list[np.ndarray]:
        self._load_model_and_utils()
        texts = [inputs] if isinstance(inputs, str) else list(inputs)

        with self._lock:
            assert self._model is not None
            model_id = self._model.model_id
            generation = self._load_generation

        client = self._enrichment_client()
        try:
            embeddings = client.semantic_embed_text(model_id, texts)
        except (OSError, EOFError) as err:
            logger.warning(
                "Enrichment connection lost running jina_v1 text (%s), reloading model",
                err,
            )
            model_id = self._reload_if_stale(generation)
            embeddings = client.semantic_embed_text(model_id, texts)
        except EnrichmentError as err:
            if not is_unknown_model_error(err):
                raise
            logger.warning(
                "Enrichment model jina_v1 text missing on server (%s), reloading model",
                err,
            )
            model_id = self._reload_if_stale(generation)
            embeddings = client.semantic_embed_text(model_id, texts)

        return [embedding for embedding in embeddings]


class JinaV1ImageEmbedding(BaseEmbedding):
    def __init__(
        self,
        model_size: str,
        requestor: InterProcessRequestor,
        device: str = "AUTO",
        client: EnrichmentClient | None = None,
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
        self._client = client
        self._model: SemanticModel | None = None
        self._load_generation = 0
        self._lock = threading.Lock()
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
            logger.debug("models are already downloaded for %s", self.model_name)

    def _enrichment_client(self) -> EnrichmentClient:
        if self._client is None:
            self._client = get_enrichment_client()
        return self._client

    def _load_remote(self) -> SemanticModel:
        model_path = os.path.join(self.download_path, self.model_file)
        preprocessor_path = os.path.join(self.download_path, "preprocessor_config.json")
        loaded = self._enrichment_client().semantic_load(
            kind="jina_v1_vision",
            model_path=model_path,
            device=self.device,
            preprocessor_config_path=preprocessor_path,
        )
        record_loaded_device(
            model_path, EnrichmentModelTypeEnum.jina_v1.value, loaded.device
        )
        return loaded

    def _load_model_and_utils(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            if self.downloader:
                self.downloader.wait_for_download()
            self._model = self._load_remote()

    def _reload_if_stale(self, failed_generation: int) -> int:
        with self._lock:
            if self._model is not None and self._load_generation != failed_generation:
                return self._model.model_id
            self._model = self._load_remote()
            self._load_generation += 1
            return self._model.model_id

    def _preprocess_inputs(self, raw_inputs: Any) -> list[bytes]:
        return [self._image_to_bytes(img) for img in raw_inputs]

    def __call__(
        self, inputs: list[bytes] | list[Image.Image] | list[str] | list[np.ndarray]
    ) -> list[np.ndarray]:
        self._load_model_and_utils()
        raw_images = self._preprocess_inputs(inputs)

        with self._lock:
            assert self._model is not None
            model_id = self._model.model_id
            generation = self._load_generation

        client = self._enrichment_client()
        try:
            embeddings = client.semantic_embed_images(model_id, raw_images)
        except (OSError, EOFError) as err:
            logger.warning(
                "Enrichment connection lost running jina_v1 vision (%s), reloading model",
                err,
            )
            model_id = self._reload_if_stale(generation)
            embeddings = client.semantic_embed_images(model_id, raw_images)
        except EnrichmentError as err:
            if not is_unknown_model_error(err):
                raise
            logger.warning(
                "Enrichment model jina_v1 vision missing on server (%s), reloading model",
                err,
            )
            model_id = self._reload_if_stale(generation)
            embeddings = client.semantic_embed_images(model_id, raw_images)

        return [embedding for embedding in embeddings]
