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

# Python is installed separately by install_python.sh

mkdir -p -m 600 /root/.gnupg

# A single FFmpeg, the shared-library build from BtbN (libav* stored once
# instead of linked into both ffmpeg and ffprobe). Pinned to a month-end
# autobuild because BtbN prunes the dailies but keeps those. Upstream publishes
# no checksums; these digests come from the release asset metadata and guard
# against later substitution. Update both when bumping the build.
ffmpeg_version="9.1"
ffmpeg_release="autobuild-2026-11-30-12-45"
ffmpeg_build="ffmpeg-n9.1-7-gb19b76de55"
declare -A ffmpeg_targets=(
    ["amd64"]="linux64"
    ["arm64"]="linuxarm64"
)
declare -A ffmpeg_checksums=(
    ["amd64"]="85073619134aceab23f39b27e60fc7fed27a59e15b40ad12555b172bf4b595a5"
    ["arm64"]="f7eafbd3f87f37ebf07e4185c1e69132476eb9f9640d36873f999307ad0be32a"
)

ffmpeg_name="${ffmpeg_build}-${ffmpeg_targets[${TARGETARCH}]}-gpl-shared-${ffmpeg_version}"
mkdir -p "/usr/lib/ffmpeg/${ffmpeg_version}"
wget -qO ffmpeg.tar.xz \
    "https://github.com/BtbN/FFmpeg-Builds/releases/download/${ffmpeg_release}/${ffmpeg_name}.tar.xz"
echo "${ffmpeg_checksums[${TARGETARCH}]}  ffmpeg.tar.xz" | sha256sum -c -
# the binaries find the libraries through their $ORIGIN/../lib rpath; skip
# ffplay, headers, pkg-config files and the unversioned .so links
tar -xf ffmpeg.tar.xz -C "/usr/lib/ffmpeg/${ffmpeg_version}" --strip-components 1 \
    --wildcards "${ffmpeg_name}/bin/ffmpeg" "${ffmpeg_name}/bin/ffprobe" \
    "${ffmpeg_name}/lib/lib*.so.*"
rm -f ffmpeg.tar.xz

# VA-API loader and the AMD GPU stats tool. FFmpeg dlopens libva and libdrm
# from the system.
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

# Install yq, for frigate-prepare and go2rtc echo source
curl -fsSL \
    "https://github.com/mikefarah/yq/releases/download/v4.48.2/yq_linux_$(dpkg --print-architecture)" \
    --output /usr/local/bin/yq
chmod +x /usr/local/bin/yq
