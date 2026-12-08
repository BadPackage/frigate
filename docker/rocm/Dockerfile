# syntax=docker/dockerfile:1.4

# https://askubuntu.com/questions/972516/debian-frontend-environment-variable
ARG DEBIAN_FRONTEND=noninteractive
ARG HSA_OVERRIDE_GFX_VERSION
ARG HSA_OVERRIDE

#######################################################################
FROM deps AS deps-prelim

# Debian 13's Mesa is recent enough for current AMD GPUs, so deps already has
# the VA-API and Vulkan drivers
RUN apt-get update && \
    apt-get install -qq -y libnuma1 libstdc++-14-dev && \
    rm -rf /var/lib/apt/lists/*

RUN wget -q https://bootstrap.pypa.io/get-pip.py -O get-pip.py \
    && sed -i 's/args.append("setuptools")/args.append("setuptools==77.0.3")/' get-pip.py \
    && python3 get-pip.py "pip" --break-system-packages
RUN python3 -m pip config set global.break-system-packages true

ARG ORT_ROCM_VERSION="1.29.*"
ARG ORT_MIGRAPHX_EP_WHEEL="https://stable.repo.amd.com/rocm/onnxruntime/whl-next/onnxruntime-ep-migraphx/onnxruntime_ep_migraphx-1.0.0%2Brocm10.1.0-cp314-cp314-manylinux_2_28_x86_64.whl"

# ROCm installs from AMD's wheels ahead of Frigate's code so code changes
# reuse this layer, and is pruned in the same layer so the removed files never
# reach the image. Native ONNX Runtime and the MIGraphX EP plugin are unpacked
# directly into /usr/local/lib/onnxruntime instead of installing Python wheels.
# /opt/rocm links to the runtime for rocminfo and HIP headers.
COPY docker/rocm/requirements-wheels-rocm.txt /requirements.txt
RUN --mount=type=bind,source=docker/rocm/prune_rocm.sh,target=/deps/prune_rocm.sh \
    pip3 install --no-cache-dir -r /requirements.txt \
    && ROCM_SDK_CORE="$(python3 -c 'import _rocm_sdk_core, os; print(os.path.dirname(_rocm_sdk_core.__file__))')" \
    && SITE_PACKAGES="$(dirname "${ROCM_SDK_CORE}")" \
    && /deps/prune_rocm.sh "${SITE_PACKAGES}" \
    && ln -s "${ROCM_SDK_CORE}" /opt/rocm \
    && mkdir -p /usr/local/lib/onnxruntime /tmp/ort-rocm \
    && pip3 download --no-deps --only-binary=:all: --dest /tmp/ort-rocm \
        "onnxruntime==${ORT_ROCM_VERSION}" \
    && unzip -j /tmp/ort-rocm/onnxruntime-*.whl \
        'onnxruntime/capi/libonnxruntime*.so*' \
        -d /usr/local/lib/onnxruntime \
    && set -- /usr/local/lib/onnxruntime/libonnxruntime.so.* \
    && [ -f "$1" ] \
    && ln -s "$(basename "$1")" /usr/local/lib/onnxruntime/libonnxruntime.so \
    && wget -qO /tmp/ort-rocm/migraphx-ep.whl "${ORT_MIGRAPHX_EP_WHEEL}" \
    && unzip -j /tmp/ort-rocm/migraphx-ep.whl \
        'onnxruntime_ep_migraphx/libmigraphx-ep.so' \
        -d /usr/local/lib/onnxruntime \
    && chmod -R a+rX /usr/local/lib/onnxruntime \
    && printf '%s\n%s\n' \
        "/usr/local/lib/onnxruntime" \
        "${SITE_PACKAGES}/migraphx_libs" \
        > /etc/ld.so.conf.d/rocm.conf \
    && ldconfig \
    && rm -rf /tmp/ort-rocm

WORKDIR /opt/frigate
COPY --from=rootfs / /
ENV FRIGATE_IMAGE_VARIANT=rocm
ENV ORT_DYLIB_PATH=/usr/local/lib/onnxruntime/libonnxruntime.so
ENV MIGRAPHX_DYLIB_PATH=/usr/local/lib/onnxruntime/libmigraphx-ep.so

#######################################################################
FROM deps-prelim AS rocm-prelim-hsa-override0
ENV MIGRAPHX_DISABLE_MIOPEN_FUSION=1
ENV MIGRAPHX_DISABLE_SCHEDULE_PASS=1
ENV MIGRAPHX_DISABLE_REDUCE_FUSION=1
ENV MIOPEN_CUSTOM_CACHE_DIR=/config/model_cache/migraphx
ENV MIOPEN_USER_DB_PATH=/config/model_cache/migraphx
ENV AMD_COMGR_CACHE=1
ENV AMD_COMGR_CACHE_DIR=/config/model_cache/migraphx

#######################################################################
FROM rocm-prelim-hsa-override0 as rocm-prelim-hsa-override1

ARG HSA_OVERRIDE_GFX_VERSION
ENV HSA_OVERRIDE_GFX_VERSION=$HSA_OVERRIDE_GFX_VERSION

#######################################################################
FROM rocm-prelim-hsa-override$HSA_OVERRIDE as rocm-deps

