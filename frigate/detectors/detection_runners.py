"""Model runners for enrichment ONNX models hosted by frigate-detector."""

import logging
import threading
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from frigate.detectors.enrichment_client import (
    EnrichmentClient,
    EnrichmentError,
    LoadedModel,
    get_enrichment_client,
    is_unknown_model_error,
)

logger = logging.getLogger(__name__)

# model file path -> (model type, device the runner actually loaded on); the
# embeddings maintainer folds this per enrichment for the stats endpoint.
# Models load on several threads (reindex, lazy first use), so writes and
# snapshots go through the lock.
loaded_devices: dict[str, tuple[str, str]] = {}
_loaded_devices_lock = threading.Lock()


def record_loaded_device(model_path: str, model_type: str, device: str) -> None:
    """Record the device a model loaded on, for the enrichment stats."""
    with _loaded_devices_lock:
        loaded_devices[model_path] = (model_type, device)

    logger.info("Loaded %s model on %s", model_type, device)


def snapshot_loaded_devices() -> dict[str, tuple[str, str]]:
    """Return a copy that is safe to iterate while other threads load models."""
    with _loaded_devices_lock:
        return dict(loaded_devices)


def clear_loaded_devices() -> None:
    """Clear the recorded enrichment model devices."""
    with _loaded_devices_lock:
        loaded_devices.clear()


class BaseModelRunner(ABC):
    """Abstract base class for enrichment model runners."""

    def __init__(self, model_path: str, device: str, **kwargs: Any) -> None:
        self.model_path = model_path
        self.device = device

    @abstractmethod
    def get_input_names(self) -> list[str]:
        """Get input names for the model."""
        pass

    @abstractmethod
    def get_input_width(self) -> int | str:
        """Get the input width of the model."""
        pass

    @abstractmethod
    def run(self, input: dict[str, Any]) -> Any | None:
        """Run inference with the model."""
        pass

    @property
    @abstractmethod
    def device_name(self) -> str:
        """Short label of the device the model actually loaded on."""
        pass


class RemoteOnnxRunner(BaseModelRunner):
    """Run an ONNX enrichment model remotely inside frigate-detector."""

    def __init__(
        self,
        model_path: str,
        device: str | None = "AUTO",
        model_type: str = "generic",
        client: EnrichmentClient | None = None,
    ) -> None:
        super().__init__(model_path, device or "AUTO")
        self.model_type = model_type
        self._client = client or get_enrichment_client()
        self._reload_lock = threading.Lock()
        self._load_generation = 0
        self._model: LoadedModel = self._load()

    def _load(self) -> LoadedModel:
        loaded = self._client.load_model(self.model_path, self.device, self.model_type)
        record_loaded_device(self.model_path, self.model_type, loaded.device)
        return loaded

    def _reload_if_stale(self, failed_generation: int) -> int:
        with self._reload_lock:
            if self._load_generation != failed_generation:
                return self._model.model_id

            self._model = self._load()
            self._load_generation += 1
            return self._model.model_id

    @property
    def model_id(self) -> int:
        """Server-assigned identifier for the currently loaded model."""
        return self._model.model_id

    @property
    def device_name(self) -> str:
        """Short label of the device the model loaded on."""
        return self._model.device

    def get_input_names(self) -> list[str]:
        """Get input names for the model in session order."""
        return [spec.name for spec in self._model.inputs]

    def get_input_width(self) -> int | str:
        """Get the static input width of the model, or 'x' when dynamic."""
        inputs = self._model.inputs
        if inputs and len(inputs[0].shape) > 3:
            width = inputs[0].shape[3]
            if isinstance(width, int) and width > 0:
                return width

        return "x"

    def run(self, input: dict[str, Any]) -> list[np.ndarray]:
        """Run inference, reconnecting and reloading once if the server restarted."""
        with self._reload_lock:
            model_id = self._model.model_id
            generation = self._load_generation

        try:
            return self._client.run(model_id, input)
        except (OSError, EOFError) as err:
            logger.warning(
                "Enrichment connection lost running %s (%s), reloading model",
                self.model_type,
                err,
            )
            model_id = self._reload_if_stale(generation)
            return self._client.run(model_id, input)
        except EnrichmentError as err:
            if not is_unknown_model_error(err):
                raise

            logger.warning(
                "Enrichment model %s missing on server (%s), reloading model",
                self.model_type,
                err,
            )
            model_id = self._reload_if_stale(generation)
            return self._client.run(model_id, input)

    def unload(self) -> None:
        """Explicitly unload this model from the enrichment server."""
        with self._reload_lock:
            model_id = self._model.model_id

        self._client.unload_model(model_id)


def get_optimized_runner(
    model_path: str,
    device: str | None = "AUTO",
    model_type: str = "generic",
    **kwargs: Any,
) -> BaseModelRunner:
    """Get a model runner backed by the frigate-detector enrichment server."""
    client: EnrichmentClient | None = kwargs.get("client")
    return RemoteOnnxRunner(
        model_path,
        device=device or "AUTO",
        model_type=model_type,
        client=client,
    )
