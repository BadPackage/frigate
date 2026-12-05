"""Model Utils"""

import logging
import os
from typing import Any

import onnxruntime as ort

from frigate.const import MODEL_CACHE_DIR

logger = logging.getLogger(__name__)


### ONNX Utilities


def get_ort_providers(
    force_cpu: bool = False,
    device: str | None = "AUTO",
) -> tuple[list[str], list[dict[str, Any]]]:
    if force_cpu:
        return ["CPUExecutionProvider"], [{}]

    providers = []
    options = []

    for provider in ort.get_available_providers():
        if provider == "CUDAExecutionProvider":
            device_id = 0 if (not device or not device.isdigit()) else int(device)
            providers.append(provider)
            options.append(
                {
                    "arena_extend_strategy": "kSameAsRequested",
                    "use_ep_level_unified_stream": True,
                    "device_id": device_id,
                }
            )
        elif provider == "TensorrtExecutionProvider":
            # TensorrtExecutionProvider uses too much memory without options to control it
            # so it is not enabled by default
            if device == "Tensorrt":
                os.makedirs(
                    os.path.join(MODEL_CACHE_DIR, "tensorrt/ort/trt-engines"),
                    exist_ok=True,
                )
                device_id = 0 if not device.isdigit() else int(device)
                providers.append(provider)
                options.append(
                    {
                        "device_id": device_id,
                        "trt_fp16_enable": os.environ.get("USE_FP16", "False").lower()
                        == "true",
                        "trt_timing_cache_enable": True,
                        "trt_engine_cache_enable": True,
                        "trt_timing_cache_path": os.path.join(
                            MODEL_CACHE_DIR, "tensorrt/ort"
                        ),
                        "trt_engine_cache_path": os.path.join(
                            MODEL_CACHE_DIR, "tensorrt/ort/trt-engines"
                        ),
                    }
                )
            else:
                continue
        elif provider == "OpenVINOExecutionProvider":
            # OpenVINO is used directly
            if device == "OpenVINO":
                os.makedirs(
                    os.path.join(MODEL_CACHE_DIR, "openvino/ort"), exist_ok=True
                )
                providers.append(provider)
                options.append(
                    {
                        "cache_dir": os.path.join(MODEL_CACHE_DIR, "openvino/ort"),
                        "device_type": device,
                    }
                )
        elif provider == "MIGraphXExecutionProvider":
            # MIGraphX is a plugin provider, which ONNX Runtime can't create by
            # name, so get_optimized_runner selects it through its devices
            continue
        elif provider == "CPUExecutionProvider":
            providers.append(provider)
            options.append({})
        elif provider == "AzureExecutionProvider":
            # Skip Azure provider - not typically available on local hardware
            # and prevents fallback to OpenVINO when it's the first provider
            continue
        else:
            providers.append(provider)
            options.append({})

    return (providers, options)
