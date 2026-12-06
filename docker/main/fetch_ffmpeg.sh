#!/bin/bash
# FFmpeg's shared-library build from BtbN, shared by the image (libraries and
# the ffmpeg and ffprobe binaries) and the Rust build (headers to compile
# frigate-stream against). Pinned to a month-end autobuild because BtbN
# prunes the dailies but keeps those. Upstream publishes no checksums; these
# digests come from the release asset metadata and guard against later
# substitution. Update both when bumping the build.
#
# Source this file, then call: fetch_ffmpeg <archive path>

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

function fetch_ffmpeg() {
    wget -qO "$1" \
        "https://github.com/BtbN/FFmpeg-Builds/releases/download/${ffmpeg_release}/${ffmpeg_name}.tar.xz"
    echo "${ffmpeg_checksums[${TARGETARCH}]}  $1" | sha256sum -c -
}
