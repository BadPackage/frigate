# syntax=docker/dockerfile:1.6

# https://askubuntu.com/questions/972516/debian-frontend-environment-variable
ARG DEBIAN_FRONTEND=noninteractive

# Globally set pip break-system-packages option to avoid having to specify it every time
ARG PIP_BREAK_SYSTEM_PACKAGES=1

ARG BASE_IMAGE=debian:13
ARG SLIM_BASE=debian:13-slim

# A hook that allows us to inject commands right after the base images
ARG BASE_HOOK=

# uv installs the python-build-standalone CPython Frigate runs on
FROM ghcr.io/astral-sh/uv:0.13.13 AS uv

FROM ${BASE_IMAGE} AS base
ARG PIP_BREAK_SYSTEM_PACKAGES
ARG BASE_HOOK

RUN sh -c "$BASE_HOOK"

FROM ${SLIM_BASE} AS slim-base
ARG PIP_BREAK_SYSTEM_PACKAGES
ARG BASE_HOOK

RUN sh -c "$BASE_HOOK"

FROM slim-base AS wget
ARG DEBIAN_FRONTEND
RUN apt-get update \
    && apt-get install -y wget xz-utils \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /rootfs

FROM base AS nginx
ARG DEBIAN_FRONTEND
ENV CCACHE_DIR /root/.ccache
ENV CCACHE_MAXSIZE 2G

RUN --mount=type=bind,source=docker/main/build_nginx.sh,target=/deps/build_nginx.sh \
    /deps/build_nginx.sh

FROM wget AS sqlite-vec
ARG DEBIAN_FRONTEND

# Build sqlite_vec from source
COPY docker/main/build_sqlite_vec.sh /deps/build_sqlite_vec.sh
RUN --mount=type=tmpfs,target=/tmp --mount=type=tmpfs,target=/var/cache/apt \
    --mount=type=bind,source=docker/main/build_sqlite_vec.sh,target=/deps/build_sqlite_vec.sh \
    --mount=type=cache,target=/root/.ccache \
    /deps/build_sqlite_vec.sh

FROM wget AS tempio
ARG TARGETARCH
RUN --mount=type=bind,source=docker/main/install_tempio.sh,target=/deps/install_tempio.sh \
    /deps/install_tempio.sh

####
#
# Rust processes
#
# frigate-detector runs the detection model with ONNX Runtime. Every image
# loads its own ONNX Runtime build at runtime, so one binary serves them all.
#
# frigate-stream reads every camera once and serves detection, recording,
# audio detection and the live view. It links the same shared FFmpeg the image
# ships, found at runtime through its rpath.
#
####
FROM rust:1-trixie AS rust
ARG TARGETARCH
ARG DEBIAN_FRONTEND
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
# bindgen generates the FFmpeg bindings with libclang
RUN apt-get update \
    && apt-get install -y --no-install-recommends libclang-dev \
    && rm -rf /var/lib/apt/lists/*
RUN --mount=type=bind,source=docker/main/fetch_ffmpeg.sh,target=/deps/fetch_ffmpeg.sh \
    source /deps/fetch_ffmpeg.sh \
    && fetch_ffmpeg /tmp/ffmpeg.tar.xz \
    && mkdir -p /opt/ffmpeg \
    && tar -xf /tmp/ffmpeg.tar.xz -C /opt/ffmpeg --strip-components 1 \
        "${ffmpeg_name}/include" "${ffmpeg_name}/lib" \
    && rm /tmp/ffmpeg.tar.xz \
    && echo "/usr/lib/ffmpeg/${ffmpeg_version}/lib" > /opt/ffmpeg/runtime-lib-dir
WORKDIR /build
COPY rust/ ./
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/build/target \
    FFMPEG_DIR=/opt/ffmpeg \
    FRIGATE_STREAM_FFMPEG_RPATH="$(cat /opt/ffmpeg/runtime-lib-dir)" \
    cargo build --release --locked \
    && install -D -m 755 target/release/frigate-detector /rootfs/usr/local/bin/frigate-detector \
    && install -D -m 755 target/release/frigate-stream /rootfs/usr/local/bin/frigate-stream

# Native ONNX Runtime libraries for the standard image (no Python wheel at
# runtime). On amd64 this extracts ONNX Runtime with the OpenVINO execution
# provider, which runs on x86 CPUs faster than ONNX Runtime's own CPU provider;
# Intel only publishes it for x86_64 as a Python wheel, and only the libraries
# the CPU needs are kept. On arm64 it extracts the standard CPU ONNX Runtime
# shared libraries from the official aarch64 wheel. The GPU images (CUDA, ROCm)
# build from deps and unpack their own native ONNX Runtime libraries.
FROM wget AS onnxruntime-lib
ARG TARGETARCH
ARG ORT_OPENVINO_WHEEL=https://files.pythonhosted.org/packages/08/07/f225999919f56506b603aaa3ff837ad563ab26f86906ed7fa7e5abcd849e/onnxruntime_openvino-1.24.1-cp313-cp313-manylinux_2_28_x86_64.whl
ARG ORT_OPENVINO_SHA256=2c3bb73e68ac27f4891af8a595c1faf574ec68b772e6583c90a0b997a1822782
ARG ORT_ARM64_WHEEL=https://files.pythonhosted.org/packages/04/69/325c7e39e7000eadbbbfe39c07b42a3d2958a095cd46eeeb44cc235b2ed9/onnxruntime-1.32.0-cp314-cp314-manylinux_2_28_aarch64.whl
ARG ORT_ARM64_SHA256=4135431395c1f37de0811f452c20a8b774f51812fda6c49611ed9899bbdbeeb4
RUN apt-get update && apt-get install -y --no-install-recommends unzip && rm -rf /var/lib/apt/lists/* \
    && if [ "$TARGETARCH" = "amd64" ]; then \
        mkdir -p /rootfs/usr/local/lib/onnxruntime-openvino \
        && wget -qO /tmp/ort.whl "$ORT_OPENVINO_WHEEL" \
        && echo "$ORT_OPENVINO_SHA256  /tmp/ort.whl" | sha256sum -c - \
        && unzip -j /tmp/ort.whl -d /rootfs/usr/local/lib/onnxruntime-openvino \
            onnxruntime/capi/libonnxruntime.so.1.24.1 \
            onnxruntime/capi/libonnxruntime_providers_shared.so \
            onnxruntime/capi/libonnxruntime_providers_openvino.so \
            onnxruntime/capi/libopenvino.so.2541 \
            onnxruntime/capi/libopenvino_onnx_frontend.so.2541 \
            onnxruntime/capi/libopenvino_intel_cpu_plugin.so \
            onnxruntime/capi/libopenvino_auto_plugin.so \
            onnxruntime/capi/libtbb.so.12 \
            onnxruntime/capi/libtbbmalloc.so \
        && ln -s libonnxruntime.so.1.24.1 /rootfs/usr/local/lib/onnxruntime-openvino/libonnxruntime.so \
        && rm /tmp/ort.whl; \
    elif [ "$TARGETARCH" = "arm64" ]; then \
        mkdir -p /rootfs/usr/local/lib/onnxruntime \
        && wget -qO /tmp/ort.whl "$ORT_ARM64_WHEEL" \
        && echo "$ORT_ARM64_SHA256  /tmp/ort.whl" | sha256sum -c - \
        && unzip -j /tmp/ort.whl -d /rootfs/usr/local/lib/onnxruntime \
            onnxruntime/capi/libonnxruntime.so.1.32.0 \
            onnxruntime/capi/libonnxruntime_providers_shared.so \
        && ln -s libonnxruntime.so.1.32.0 /rootfs/usr/local/lib/onnxruntime/libonnxruntime.so \
        && rm /tmp/ort.whl; \
    else \
        echo "Unsupported TARGETARCH: $TARGETARCH" >&2; exit 1; \
    fi \
    && chmod -R a+rX /rootfs

# The audio classifier: Google's int8 YAMNet, which is only published as
# TFLite, converted to ONNX for frigate-stream. The converter reads the
# flatbuffer itself, so this needs neither TensorFlow nor LiteRT.
FROM wget AS audio-model
ARG YAMNET_TFLITE_SHA256=10c95ea3eb9a7bb4cb8bddf6feb023250381008177ac162ce169694d05c317de
RUN --mount=type=bind,from=uv,source=/uv,target=/usr/local/bin/uv \
    --mount=type=bind,source=docker/main/build_audio_model.py,target=/deps/build_audio_model.py \
    wget -qO - https://www.kaggle.com/api/v1/models/google/yamnet/tfLite/classification-tflite/1/download | tar -xz -C /tmp \
    && echo "$YAMNET_TFLITE_SHA256  /tmp/1.tflite" | sha256sum -c - \
    && UV_PYTHON_INSTALL_DIR=/tmp/uv-python UV_CACHE_DIR=/tmp/uv-cache uv run --no-project --python 3.14 \
        --with onnx==1.23.2 --with tflite==2.18.0 --with flatbuffers==25.12.19 --with numpy==2.5.5 \
        python /deps/build_audio_model.py /tmp/1.tflite /rootfs/cpu_audio_model.onnx \
    && rm -rf /tmp/1.tflite /tmp/uv-python /tmp/uv-cache \
    && chmod a+r /rootfs/cpu_audio_model.onnx

FROM wget AS models

# Default detection model: YOLOX nano (Apache-2.0) from Megvii's release
RUN wget -qO yolox_nano.onnx https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx \
    && echo "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d  yolox_nano.onnx" | sha256sum -c -

COPY labelmap.txt .
# Audio labels; the audio-model stage converts the model itself to ONNX
COPY audio-labelmap.txt .

RUN chmod -R a+rX /rootfs


FROM wget AS s6-overlay
ARG TARGETARCH
RUN --mount=type=bind,source=docker/main/install_s6_overlay.sh,target=/deps/install_s6_overlay.sh \
    /deps/install_s6_overlay.sh


FROM base AS wheels
ARG DEBIAN_FRONTEND
ARG TARGETARCH
ARG DEBUG=false

# Use a separate container to build wheels to prevent build dependencies in final image
RUN apt-get -qq update \
    && apt-get -qq install -y \
    apt-transport-https wget unzip \
    && apt-get -qq update \
    && apt-get -qq install -y \
    # opencv dependencies
    build-essential cmake git pkg-config libgtk-3-dev \
    libavcodec-dev libavformat-dev libswscale-dev libv4l-dev \
    libxvidcore-dev libx264-dev libjpeg-dev libpng-dev libtiff-dev \
    openexr libssl-dev \
    libtbbmalloc2 libtbb-dev libdc1394-dev libopenexr-dev \
    libgstreamer-plugins-base1.0-dev libgstreamer1.0-dev \
    # sqlite3 dependencies
    tclsh && \
    rm -rf /var/lib/apt/lists/*

RUN --mount=type=bind,from=uv,source=/uv,target=/deps/uv \
    --mount=type=bind,source=docker/main/install_python.sh,target=/deps/install_python.sh \
    /deps/install_python.sh

RUN wget -q https://bootstrap.pypa.io/get-pip.py -O get-pip.py \
    && sed -i 's/args.append("setuptools")/args.append("setuptools==77.0.3")/' get-pip.py \
    && python3 get-pip.py "pip"

COPY docker/main/requirements.txt /requirements.txt
COPY docker/main/requirements-dev.txt /requirements-dev.txt

RUN pip3 install -r /requirements.txt

# Build pysqlite3 from source
COPY docker/main/build_pysqlite3.sh /build_pysqlite3.sh
RUN /build_pysqlite3.sh

COPY docker/main/requirements-wheels.txt /requirements-wheels.txt
RUN pip3 wheel --wheel-dir=/wheels -r /requirements-wheels.txt && \
    if [ "$DEBUG" = "true" ]; then \
        pip3 wheel --wheel-dir=/wheels -r /requirements-dev.txt; \
    fi

# Collect deps in a single layer
FROM scratch AS deps-rootfs
COPY --from=nginx /usr/local/nginx/ /usr/local/nginx/
COPY --from=sqlite-vec /usr/local/lib/ /usr/local/lib/
COPY --from=tempio /rootfs/ /
COPY --from=s6-overlay /rootfs/ /
COPY --from=models /rootfs/ /
COPY --from=audio-model /rootfs/ /
COPY --from=rust /rootfs/ /
COPY docker/main/rootfs/ /


# Frigate deps (ffmpeg, python, nginx, s6-overlay, etc)
FROM slim-base AS deps
LABEL org.opencontainers.image.source="https://github.com/BadPackage/frigate" \
      org.opencontainers.image.url="https://github.com/BadPackage/frigate" \
      org.opencontainers.image.authors="BadPackage" \
      org.opencontainers.image.title="frigate" \
      org.opencontainers.image.description="BadPackage fork of Frigate NVR with a Rust camera and detection path"

ARG TARGETARCH
ARG BASE_IMAGE

ARG DEBIAN_FRONTEND
# http://stackoverflow.com/questions/48162574/ddg#49462622
ARG APT_KEY_DONT_WARN_ON_DANGEROUS_USAGE=DontWarn

# https://github.com/NVIDIA/nvidia-docker/wiki/Installation-(Native-GPU-Support)
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES="compute,video,utility"

# Set OpenCV ffmpeg loglevel to fatal: https://ffmpeg.org/doxygen/trunk/log_8h.html
ENV OPENCV_FFMPEG_LOGLEVEL=8

# Set NumPy to ignore getlimits warning
ENV PYTHONWARNINGS="ignore:::numpy.core.getlimits"

# Disable ONNX Runtime's usage telemetry to Microsoft
ENV ORT_DISABLE_TELEMETRY=1

# TensorFlow C++ logging suppression (must be set before import)
# TF_CPP_MIN_LOG_LEVEL: 0=all, 1=INFO+, 2=WARNING+, 3=ERROR+ (we use 3 for errors only)
ENV TF_CPP_MIN_LOG_LEVEL=3
# Suppress verbose logging from TensorFlow C++ code
ENV TF_CPP_MIN_VLOG_LEVEL=3
# Disable oneDNN optimization messages ("optimized with oneDNN...")
ENV TF_ENABLE_ONEDNN_OPTS=0
# Suppress AutoGraph verbosity during conversion
ENV AUTOGRAPH_VERBOSITY=0
# Google Logging (GLOG) suppression for TensorFlow components
ENV GLOG_minloglevel=3
ENV GLOG_logtostderr=0

# Console scripts of pip installed packages land in the Python install's bin
ENV PATH="/usr/local/python/current/bin:/usr/local/tempio/bin:/usr/local/nginx/sbin:${PATH}"

# Install dependencies
RUN --mount=type=bind,source=docker/main/install_deps.sh,target=/deps/install_deps.sh \
    --mount=type=bind,source=docker/main/fetch_ffmpeg.sh,target=/deps/fetch_ffmpeg.sh \
    /deps/install_deps.sh

RUN --mount=type=bind,from=uv,source=/uv,target=/deps/uv \
    --mount=type=bind,source=docker/main/install_python.sh,target=/deps/install_python.sh \
    /deps/install_python.sh

# Runtime users. frigate may be remapped at start via PUID/PGID (init-usermod)
# or replaced entirely with docker's --user. The stream server runs as a
# child of frigate, as the same user.
# -o tolerates variant base images that already contain uid/gid 1000.
RUN groupadd -o --gid 1000 frigate \
    && useradd -o --uid 1000 --gid frigate --no-create-home --shell /usr/sbin/nologin frigate \
    && for grp in video render plugdev audio; do \
         if getent group "$grp" >/dev/null; then \
           usermod -aG "$grp" frigate; \
         fi; \
       done

ENV DEFAULT_FFMPEG_VERSION="9.1"
ENV INCLUDED_FFMPEG_VERSIONS="${DEFAULT_FFMPEG_VERSION}"

RUN wget -q https://bootstrap.pypa.io/get-pip.py -O get-pip.py \
    && sed -i 's/args.append("setuptools")/args.append("setuptools==77.0.3")/' get-pip.py \
    && python3 get-pip.py "pip"

RUN --mount=type=bind,from=wheels,source=/wheels,target=/deps/wheels \
    pip3 install -U /deps/wheels/*.whl

COPY --from=deps-rootfs / /

RUN ldconfig

EXPOSE 5000
EXPOSE 8554
EXPOSE 8555/tcp 8555/udp

# Configure logging to prepend timestamps, log to stdout, keep 0 archives and rotate on 10MB
ENV S6_LOGGING_SCRIPT="T 1 n0 s10000000 T"
# Do not fail on long-running download scripts
ENV S6_CMD_WAIT_FOR_SERVICES_MAXTIME=0
# Allow running with a read-only root filesystem: s6 copies its scan dir into
# /run and executes service scripts from there, so /run must allow exec
ENV S6_READ_ONLY_ROOT=1

ENTRYPOINT ["/init"]
CMD []

HEALTHCHECK --start-period=300s --start-interval=5s --interval=15s --timeout=5s --retries=3 \
    CMD test -f /dev/shm/.frigate-is-stopping && exit 0; curl --fail --silent --show-error http://127.0.0.1:5000/api/version || exit 1

# Standard image deps with native ONNX Runtime (amd64 OpenVINO, arm64 CPU).
# GPU images inherit directly from deps instead of this stage.
FROM deps AS deps-ort-amd64
COPY --from=onnxruntime-lib /rootfs/ /
ENV ORT_DYLIB_PATH=/usr/local/lib/onnxruntime-openvino/libonnxruntime.so

FROM deps AS deps-ort-arm64
COPY --from=onnxruntime-lib /rootfs/ /
RUN echo "/usr/local/lib/onnxruntime" > /etc/ld.so.conf.d/onnxruntime.conf \
    && ldconfig
ENV ORT_DYLIB_PATH=/usr/local/lib/onnxruntime/libonnxruntime.so

# Frigate deps with Node.js and NPM for devcontainer
FROM deps-ort-${TARGETARCH} AS devcontainer

# /config here is the developer's bind-mounted checkout, not a data volume, so
# the prepare ownership sweep must not run: it would chown the source tree to
# the runtime uid and lock out any container user that isn't 1000.
ENV FRIGATE_RUN_AS_ROOT=true

# Do not start the actual Frigate service on devcontainer as it will be started by VS Code
# But start a fake service for simulating the logs
COPY docker/main/fake_frigate_run /etc/s6-overlay/s6-rc.d/frigate/run

# Create symbolic link to the frigate source code
RUN mkdir -p /opt/frigate \
    && ln -svf /workspace/frigate/frigate /opt/frigate/frigate

# Install Node 26
RUN curl -SLO https://deb.nodesource.com/nsolid_setup_deb.sh && \
    chmod 500 nsolid_setup_deb.sh && \
    ./nsolid_setup_deb.sh 26 && \
    apt-get install nodejs -y \
    && rm -rf /var/lib/apt/lists/* \
    && npm install -g npm@12

WORKDIR /workspace/frigate

RUN apt-get update \
    && apt-get install make -y \
    && rm -rf /var/lib/apt/lists/*

RUN --mount=type=bind,source=./docker/main/requirements-dev.txt,target=/workspace/frigate/requirements-dev.txt \
    pip3 install -r requirements-dev.txt

HEALTHCHECK NONE

CMD ["sleep", "infinity"]


# Frigate web build
# This should be architecture agnostic, so speed up the build on multiarch by not using QEMU.
FROM --platform=$BUILDPLATFORM node:26 AS web-build

WORKDIR /work
COPY web/package.json web/package-lock.json ./
RUN npm install

COPY web/ ./
RUN npm run build

# Collect final files in a single layer
FROM scratch AS rootfs

WORKDIR /opt/frigate/
COPY frigate frigate/
COPY migrations migrations/
COPY --from=web-build /work/dist/ web/

# Frigate final container
FROM deps-ort-${TARGETARCH} AS frigate

WORKDIR /opt/frigate/
COPY --from=rootfs / /
ENV FRIGATE_IMAGE_VARIANT=standard

# Pre-compile bytecode so a read-only rootfs doesn't force re-parsing the
# source tree on every boot (pip-installed packages are already compiled)
RUN python3 -m compileall -q -j0 /opt/frigate/frigate
