"""ONNX Runtime model runners for the enrichment models."""

import logging
import os
import platform
import threading
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import onnxruntime as ort

from frigate.const import MODEL_CACHE_DIR
from frigate.util.model import get_ort_providers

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
    """A copy that is safe to iterate while other threads load models."""
    with _loaded_devices_lock:
        return dict(loaded_devices)


_PROVIDER_LABELS = {
    "CUDAExecutionProvider": "CUDA",
    "TensorrtExecutionProvider": "TensorRT",
    "MIGraphXExecutionProvider": "MIGraphX",
    "OpenVINOExecutionProvider": "OpenVINO",
    "CPUExecutionProvider": "CPU",
}

# AMD's MIGraphX plugin execution provider, installed in the ROCm image
MIGRAPHX_EP_NAME = "MIGraphXExecutionProvider"


def get_migraphx_devices() -> list[Any]:
    """Get the AMD GPU devices the MIGraphX provider offers, registering it once.

    Returns:
        The provider's ONNX Runtime devices, or an empty list outside the ROCm
        image or without an AMD GPU
    """
    # Import here to avoid circular imports
    from frigate.detectors.hardware import detect_amd_gpu

    try:
        import onnxruntime_ep_migraphx
    except ImportError:
        return []

    # ONNX Runtime finds the provider's GPUs in the same /sys/class/drm entries,
    # so an AMD GPU here means the provider lists it once registered
    if detect_amd_gpu() is None:
        return []

    devices = [d for d in ort.get_ep_devices() if d.ep_name == MIGRAPHX_EP_NAME]

    if not devices:
        try:
            ort.register_execution_provider_library(
                MIGRAPHX_EP_NAME, onnxruntime_ep_migraphx.get_library_path()
            )
        except Exception as e:
            logger.warning("Failed to load the MIGraphX provider: %s", e)
            return []

        devices = [d for d in ort.get_ep_devices() if d.ep_name == MIGRAPHX_EP_NAME]

    return devices


def is_arm64_platform() -> bool:
    """Check if we're running on an ARM platform."""
    machine = platform.machine().lower()
    return machine in ("aarch64", "arm64", "armv8", "armv7l")


def get_ort_session_options(
    model_type: str | None = None, cpu: bool = False
) -> ort.SessionOptions | None:
    """Get ONNX Runtime session options with appropriate settings.

    Args:
        model_type: Model being loaded, used to pin its graph optimization level.
        cpu: Whether the session runs on the CPU execution provider.

    Returns:
        SessionOptions for enrichment models, or None for default settings.
    """
    # Import here to avoid circular imports
    from frigate.embeddings.types import (
        ENRICHMENT_FOR_MODEL_TYPE,
        EnrichmentModelTypeEnum,
    )

    if model_type not in ENRICHMENT_FOR_MODEL_TYPE:
        return None

    sess_options = ort.SessionOptions()

    if cpu:
        # ORT reads the CPU arena flag from session options, not provider options.
        sess_options.enable_cpu_mem_arena = False
        # idle intra-op threads otherwise spin for ~1s after every run, keeping
        # most cores busy while an enrichment runs even once a second
        sess_options.add_session_config_entry("session.intra_op.allow_spinning", "0")

    if model_type == EnrichmentModelTypeEnum.jina_v2.value:
        # below EXTENDED the CUDA EP returns an identical vector for every image,
        # and ORT_ENABLE_ALL fails to build on CPU with a SimplifiedLayerNormFusion error
        sess_options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        )
    elif model_type == EnrichmentModelTypeEnum.jina_v1.value:
        # aggressive optimizations create or expect nodes that don't exist
        sess_options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        )

    return sess_options


class BaseModelRunner(ABC):
    """Abstract base class for model runners."""

    def __init__(self, model_path: str, device: str, **kwargs):
        self.model_path = model_path
        self.device = device

    @abstractmethod
    def get_input_names(self) -> list[str]:
        """Get input names for the model."""
        pass

    @abstractmethod
    def get_input_width(self) -> int:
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


class ONNXModelRunner(BaseModelRunner):
    """Run ONNX models using ONNX Runtime."""

    @staticmethod
    def is_migraphx_complex_model(model_type: str) -> bool:
        # Import here to avoid circular imports
        from frigate.embeddings.types import EnrichmentModelTypeEnum

        return model_type in [
            EnrichmentModelTypeEnum.paddleocr.value,
            EnrichmentModelTypeEnum.jina_v2.value,
        ]

    @staticmethod
    def is_concurrent_model(model_type: str | None) -> bool:
        """Check if model requires thread locking for concurrent inference.

        Some models (like JinaV2) share one runner between text and vision embeddings
        called from different threads, requiring thread synchronization.
        """
        if not model_type:
            return False

        # Import here to avoid circular imports
        from frigate.embeddings.types import EnrichmentModelTypeEnum

        return model_type == EnrichmentModelTypeEnum.jina_v2.value

    def __init__(self, ort: ort.InferenceSession, model_type: str | None = None):
        self.ort = ort
        self.model_type = model_type

        # Thread lock to prevent concurrent inference (needed for JinaV2 which shares
        # one runner between text and vision embeddings called from different threads)
        if self.is_concurrent_model(model_type):
            self._inference_lock = threading.Lock()
        else:
            self._inference_lock = None

    def get_input_names(self) -> list[str]:
        return [input.name for input in self.ort.get_inputs()]

    def get_input_width(self) -> int:
        """Get the input width of the model."""
        return self.ort.get_inputs()[0].shape[3]

    def run(self, input: dict[str, Any]) -> Any | None:
        if self._inference_lock:
            with self._inference_lock:
                return self.ort.run(None, input)

        return self.ort.run(None, input)

    @property
    def device_name(self) -> str:
        providers = self.ort.get_providers()

        if not providers:
            return "CPU"

        provider = providers[0]
        return _PROVIDER_LABELS.get(
            provider, provider.removesuffix("ExecutionProvider")
        )


class CudaGraphRunner(BaseModelRunner):
    """Encapsulates CUDA Graph capture and replay using ONNX Runtime IOBinding.

    This runner assumes a single tensor input and binds all model outputs.

    NOTE: CUDA Graphs limit supported model operations, so they are not usable
    for more complex models like CLIP or PaddleOCR.
    """

    @staticmethod
    def is_model_supported(model_type: str) -> bool:
        # Import here to avoid circular imports
        from frigate.embeddings.types import EnrichmentModelTypeEnum

        return model_type not in [
            EnrichmentModelTypeEnum.paddleocr.value,
            EnrichmentModelTypeEnum.jina_v1.value,
            EnrichmentModelTypeEnum.jina_v2.value,
            EnrichmentModelTypeEnum.yolov9_license_plate.value,
        ]

    # ORT performs two regular runs before it starts capturing, but on some
    # driver / cuDNN combinations the arena still has to extend on the run that
    # captures, and cudaMalloc is not allowed during capture. Running with
    # capture disabled first keeps those allocations outside of the capture.
    GRAPH_FREE_WARMUP_RUNS = 2

    def __init__(self, session: ort.InferenceSession, cuda_device_id: int):
        self._session = session
        self._cuda_device_id = cuda_device_id
        self._prepared = False
        self._io_binding: ort.IOBinding | None = None
        self._input_name: str | None = None
        self._output_names: list[str] | None = None
        self._input_ortvalue: ort.OrtValue | None = None

    def get_input_names(self) -> list[str]:
        """Get input names for the model."""
        return [input.name for input in self._session.get_inputs()]

    def get_input_width(self) -> int:
        """Get the input width of the model."""
        return self._session.get_inputs()[0].shape[3]

    def _prepare(self, input_name: str, tensor_input: np.ndarray) -> None:
        """Bind CUDA buffers and warm the session up with capture disabled."""
        self._io_binding = self._session.io_binding()
        self._input_name = input_name
        self._output_names = [o.name for o in self._session.get_outputs()]

        self._input_ortvalue = ort.OrtValue.ortvalue_from_numpy(
            tensor_input, "cuda", self._cuda_device_id
        )
        self._io_binding.bind_ortvalue_input(self._input_name, self._input_ortvalue)

        for name in self._output_names:
            # Bind outputs to CUDA and allow ORT to allocate appropriately
            self._io_binding.bind_output(name, "cuda", self._cuda_device_id)

        # gpu_graph_id -1 disables capture and replay for the run
        warmup_options = ort.RunOptions()
        warmup_options.add_run_config_entry("gpu_graph_id", "-1")

        for _ in range(self.GRAPH_FREE_WARMUP_RUNS):
            self._session.run_with_iobinding(self._io_binding, warmup_options)

        self._prepared = True

    def run(self, input: dict[str, Any]):
        # Extract the single tensor input (assuming one input)
        input_name = list(input.keys())[0]
        tensor_input = np.ascontiguousarray(input[input_name])

        if not self._prepared:
            self._prepare(input_name, tensor_input)
        else:
            # Replay using updated input
            self._input_ortvalue.update_inplace(tensor_input)

        ro = ort.RunOptions()
        self._session.run_with_iobinding(self._io_binding, ro)
        return self._io_binding.copy_outputs_to_cpu()

    @property
    def device_name(self) -> str:
        return "CUDA"


def _record_runner(
    model_path: str, model_type: str, runner: BaseModelRunner
) -> BaseModelRunner:
    """Record the device a freshly loaded runner ended up on."""
    record_loaded_device(model_path, model_type, runner.device_name)
    return runner


def get_optimized_runner(
    model_path: str, device: str | None, model_type: str, **kwargs
) -> BaseModelRunner:
    """Get an optimized runner for the hardware."""
    device = device or "AUTO"

    if (
        device != "CPU"
        and not ONNXModelRunner.is_migraphx_complex_model(model_type)
        and (migraphx_devices := get_migraphx_devices())
    ):
        migraphx_cache_dir = os.path.join(MODEL_CACHE_DIR, "migraphx/ort")
        os.makedirs(migraphx_cache_dir, exist_ok=True)
        sess_options = get_ort_session_options(model_type) or ort.SessionOptions()
        # only the first AMD GPU is used, matching detect_amd_gpu
        sess_options.add_provider_for_devices(
            migraphx_devices[:1], {"cache_dir": migraphx_cache_dir}
        )

        try:
            session = ort.InferenceSession(model_path, sess_options=sess_options)
        except Exception as e:
            logger.warning(
                "Failed to load %s with MIGraphX, using the default providers: %s",
                model_path,
                e,
            )
        else:
            return _record_runner(
                model_path,
                model_type,
                ONNXModelRunner(session, model_type=model_type),
            )

    providers, options = get_ort_providers(device == "CPU", device, **kwargs)

    if (
        CudaGraphRunner.is_model_supported(model_type)
        and providers[0] == "CUDAExecutionProvider"
    ):
        options[0] = {
            **options[0],
            "enable_cuda_graph": True,
        }
        return _record_runner(
            model_path,
            model_type,
            CudaGraphRunner(
                ort.InferenceSession(
                    model_path,
                    providers=providers,
                    provider_options=options,
                ),
                options[0]["device_id"],
            ),
        )

    return _record_runner(
        model_path,
        model_type,
        ONNXModelRunner(
            ort.InferenceSession(
                model_path,
                sess_options=get_ort_session_options(
                    model_type, cpu=providers[0] == "CPUExecutionProvider"
                ),
                providers=providers,
                provider_options=options,
            ),
            model_type=model_type,
        ),
    )
