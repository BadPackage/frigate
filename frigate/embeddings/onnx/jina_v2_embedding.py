"""JinaV2 Embeddings backed by native Rust preprocessing and ONNX inference."""

import logging
import os
import threading
from typing import Any

import numpy as np
from PIL import Image

from frigate.comms.inter_process import InterProcessRequestor
from frigate.const import MODEL_CACHE_DIR, UPDATE_MODEL_STATE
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


class JinaV2Embedding(BaseEmbedding):
    def __init__(
        self,
        model_size: str,
        requestor: InterProcessRequestor,
        device: str = "AUTO",
        embedding_type: str | None = None,
        client: EnrichmentClient | None = None,
    ):
        model_file = (
            "model_fp16.onnx" if model_size == "large" else "model_quantized.onnx"
        )
        HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
        super().__init__(
            model_name="jinaai/jina-clip-v2",
            model_file=model_file,
            download_urls={
                model_file: f"{HF_ENDPOINT}/jinaai/jina-clip-v2/resolve/main/onnx/{model_file}",
                "preprocessor_config.json": f"{HF_ENDPOINT}/jinaai/jina-clip-v2/resolve/main/preprocessor_config.json",
                TOKENIZER_FILE: f"{HF_ENDPOINT}/jinaai/jina-clip-v2/resolve/main/{TOKENIZER_FILE}",
            },
        )
        self.embedding_type = embedding_type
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

    def _download_model(self, path: str):
        try:
            file_name = os.path.basename(path)

            if file_name in self.download_urls:
                ModelDownloader.download_from_url(self.download_urls[file_name], path)
            self.requestor.send_data(
                UPDATE_MODEL_STATE,
                {
                    "model": f"{self.model_name}-{file_name}",
                    "state": ModelStatusTypesEnum.downloaded,
                },
            )
        except Exception:
            self.requestor.send_data(
                UPDATE_MODEL_STATE,
                {
                    "model": f"{self.model_name}-{file_name}",
                    "state": ModelStatusTypesEnum.error,
                },
            )

    def _enrichment_client(self) -> EnrichmentClient:
        if self._client is None:
            self._client = get_enrichment_client()
        return self._client

    def _load_remote(self) -> SemanticModel:
        model_path = os.path.join(self.download_path, self.model_file)
        tokenizer_path = os.path.join(self.download_path, TOKENIZER_FILE)
        loaded = self._enrichment_client().semantic_load(
            kind="jina_v2",
            model_path=model_path,
            device=self.device,
            tokenizer_path=tokenizer_path,
        )
        record_loaded_device(
            model_path, EnrichmentModelTypeEnum.jina_v2.value, loaded.device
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
        return raw_inputs

    def __call__(
        self,
        inputs: list[str] | list[Image.Image] | list[bytes] | str | Image.Image | bytes,
        embedding_type: str | None = None,
    ) -> list[np.ndarray]:
        resolved_type = embedding_type or self.embedding_type
        if not resolved_type:
            raise ValueError(
                "embedding_type must be specified either in __init__ or __call__"
            )

        self._load_model_and_utils()
        items = inputs if isinstance(inputs, list) else [inputs]

        with self._lock:
            assert self._model is not None
            model_id = self._model.model_id
            generation = self._load_generation

        client = self._enrichment_client()

        if resolved_type == "text":
            texts = [str(item) for item in items]

            def run_once(mid: int) -> np.ndarray:
                return client.semantic_embed_text(mid, texts)
        elif resolved_type == "vision":
            raw_images = [self._image_to_bytes(img) for img in items]

            def run_once(mid: int) -> np.ndarray:
                return client.semantic_embed_images(mid, raw_images)
        else:
            raise ValueError(
                f"Invalid embedding_type: {resolved_type}. Must be 'text' or 'vision'."
            )

        try:
            embeddings = run_once(model_id)
        except (OSError, EOFError) as err:
            logger.warning(
                "Enrichment connection lost running jina_v2 %s (%s), reloading model",
                resolved_type,
                err,
            )
            model_id = self._reload_if_stale(generation)
            embeddings = run_once(model_id)
        except EnrichmentError as err:
            if not is_unknown_model_error(err):
                raise
            logger.warning(
                "Enrichment model jina_v2 %s missing on server (%s), reloading model",
                resolved_type,
                err,
            )
            model_id = self._reload_if_stale(generation)
            embeddings = run_once(model_id)

        return [embedding for embedding in embeddings]
