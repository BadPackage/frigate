#!/bin/bash

set -euxo pipefail

apt-get -qq update

apt-get -qq install --no-install-recommends -y \
    apt-transport-https \
    ca-certificates \
    gnupg \
    wget \
    lbzip2 \
    procps vainfo acl \
    unzip locales tzdata libxml2 xz-utils \
    curl \
    lsof \
    jq \
    nethogs \
    libgl1 \
    libglib2.0-0

mkdir -p -m 600 /root/.gnupg

# shellcheck source=docker/main/fetch_ffmpeg.sh
source /deps/fetch_ffmpeg.sh
mkdir -p "/usr/lib/ffmpeg/${ffmpeg_version}"
fetch_ffmpeg ffmpeg.tar.xz
tar -xf ffmpeg.tar.xz -C "/usr/lib/ffmpeg/${ffmpeg_version}" --strip-components 1 \
    --wildcards "${ffmpeg_name}/bin/ffmpeg" "${ffmpeg_name}/bin/ffprobe" \
    "${ffmpeg_name}/lib/lib*.so.*"
rm -f ffmpeg.tar.xz

apt-get -qq install --no-install-recommends --no-install-suggests -y \
    libva-drm2 libvulkan1 radeontop

# The Mesa VA-API and Vulkan drivers pull in LLVM; AMD GPUs are only
# supported on amd64
if [[ "${TARGETARCH}" == "amd64" ]]; then
    apt-get -qq install --no-install-recommends --no-install-suggests -y \
        mesa-va-drivers mesa-vulkan-drivers
fi

apt-get purge gnupg apt-transport-https xz-utils -y
apt-get clean autoclean -y
apt-get autoremove --purge -y
rm -rf /var/lib/apt/lists/*

# Install yq, for frigate-prepare
curl -fsSL \
    "https://github.com/mikefarah/yq/releases/download/v4.48.2/yq_linux_$(dpkg --print-architecture)" \
    --output /usr/local/bin/yq
chmod +x /usr/local/bin/yq
