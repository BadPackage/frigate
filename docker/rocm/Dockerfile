# syntax=docker/dockerfile:1.4

# https://askubuntu.com/questions/972516/debian-frontend-environment-variable
ARG DEBIAN_FRONTEND=noninteractive
ARG HSA_OVERRIDE_GFX_VERSION
ARG HSA_OVERRIDE

#######################################################################
# Unpack ROCm, MIGraphX, and ONNX Runtime shared libraries in a builder
# stage so zero Python enters the final runtime image.
FROM wget AS rocm-libs
ARG DEBIAN_FRONTEND
ARG ORT_ROCM_VERSION="1.29.*"
ARG ORT_MIGRAPHX_EP_WHEEL="https://stable.repo.amd.com/rocm/onnxruntime/whl-next/onnxruntime-ep-migraphx/onnxruntime_ep_migraphx-1.0.0%2Brocm10.1.0-cp314-cp314-manylinux_2_28_x86_64.whl"

COPY docker/rocm/requirements-wheels-rocm.txt /requirements.txt
RUN --mount=type=bind,from=uv,source=/uv,target=/usr/local/bin/uv \
    --mount=type=bind,source=docker/rocm/prune_rocm.sh,target=/deps/prune_rocm.sh \
    apt-get update && apt-get install -qq -y --no-install-recommends unzip \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /rocm-rootfs/opt/rocm-sdk /rocm-rootfs/usr/local/lib/onnxruntime /tmp/ort-rocm \
    && UV_CACHE_DIR=/tmp/uv-cache \
        uv pip install --target /rocm-rootfs/opt/rocm-sdk \
        --python-version 3.14 --python-platform x86_64-manylinux_2_28 \
        --only-binary :all: --no-deps \
        -r /requirements.txt \
    && /deps/prune_rocm.sh /rocm-rootfs/opt/rocm-sdk \
    && find /rocm-rootfs/opt/rocm-sdk -maxdepth 1 -name '*.dist-info' -exec rm -rf {} + \
    && UV_CACHE_DIR=/tmp/uv-cache \
        uv pip install --target /tmp/ort-rocm \
        --python-version 3.14 --python-platform x86_64-manylinux_2_28 \
        --only-binary :all: --no-deps \
        "onnxruntime==${ORT_ROCM_VERSION}" \
    && cp -a /tmp/ort-rocm/onnxruntime/capi/libonnxruntime*.so* \
        /rocm-rootfs/usr/local/lib/onnxruntime/ \
    && set -- /rocm-rootfs/usr/local/lib/onnxruntime/libonnxruntime.so.* \
    && [ -f "$1" ] \
    && ln -sf "$(basename "$1")" /rocm-rootfs/usr/local/lib/onnxruntime/libonnxruntime.so \
    && wget -qO /tmp/ort-rocm/migraphx-ep.whl "${ORT_MIGRAPHX_EP_WHEEL}" \
    && unzip -j /tmp/ort-rocm/migraphx-ep.whl \
        'onnxruntime_ep_migraphx/libmigraphx-ep.so' \
        -d /rocm-rootfs/usr/local/lib/onnxruntime \
    && chmod -R a+rX /rocm-rootfs \
    && rm -rf /tmp/ort-rocm /tmp/uv-python /tmp/uv-cache /requirements.txt

#######################################################################
FROM deps AS deps-prelim

RUN apt-get update && \
    apt-get install -qq -y --no-install-recommends libnuma1 libstdc++-14-dev && \
    rm -rf /var/lib/apt/lists/*


RUN ln -s /opt/rocm-sdk/_rocm_sdk_core /opt/rocm \
    && printf '%s\n%s\n' \
        "/usr/local/lib/onnxruntime" \
        "/opt/rocm-sdk/migraphx_libs" \
        > /etc/ld.so.conf.d/rocm.conf \
    && ldconfig

RUN --mount=type=bind,source=docker/main/assemble_runtime.sh,target=/assemble \
    bash /assemble && mkdir -p /runtime/opt && cp -a /opt/rocm /runtime/opt/

# HIPRTC discovers the C++ standard headers through the GCC installation.
RUN cp -a /usr/include /runtime/usr/ \
    && cp -a /usr/lib/gcc /runtime/usr/lib/ \
    && test -f /runtime/usr/include/c++/14/vector

FROM runtime AS rocm-runtime
COPY --from=deps-prelim /runtime/ /
COPY --from=rocm-libs /rocm-rootfs/ /
ENV LD_LIBRARY_PATH=/usr/local/lib/onnxruntime:/opt/rocm-sdk/migraphx_libs
COPY --from=rootfs / /
ENV FRIGATE_IMAGE_VARIANT=rocm
ENV ORT_DYLIB_PATH=/usr/local/lib/onnxruntime/libonnxruntime.so
ENV MIGRAPHX_DYLIB_PATH=/usr/local/lib/onnxruntime/libmigraphx-ep.so

#######################################################################
FROM rocm-runtime AS rocm-prelim-hsa-override0
ENV MIGRAPHX_DISABLE_MIOPEN_FUSION=1
ENV MIGRAPHX_DISABLE_SCHEDULE_PASS=1
ENV MIGRAPHX_DISABLE_REDUCE_FUSION=1
ENV MIOPEN_CUSTOM_CACHE_DIR=/config/model_cache/migraphx
ENV MIOPEN_USER_DB_PATH=/config/model_cache/migraphx
ENV AMD_COMGR_CACHE=1
ENV AMD_COMGR_CACHE_DIR=/config/model_cache/migraphx

#######################################################################
FROM rocm-prelim-hsa-override0 AS rocm-prelim-hsa-override1

ARG HSA_OVERRIDE_GFX_VERSION
ENV HSA_OVERRIDE_GFX_VERSION=$HSA_OVERRIDE_GFX_VERSION

#######################################################################
FROM rocm-prelim-hsa-override$HSA_OVERRIDE AS rocm-deps
