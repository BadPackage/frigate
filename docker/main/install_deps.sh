#!/bin/bash
# These packages are installed in the Debian assembly stage only.
set -euo pipefail

packages=(ca-certificates tzdata libacl1 libstdc++6 libgomp1 libva-drm2 libvulkan1)
case "${1:?missing runtime variant}" in
    standard)
        if [[ "$TARGETARCH" == amd64 ]]; then
            packages+=(mesa-va-drivers mesa-vulkan-drivers)
        fi
        ;;
    cuda) ;;
    *) exit 2 ;;
esac
apt-get update
apt-get install -y --no-install-recommends "${packages[@]}"
rm -rf /var/lib/apt/lists/*
