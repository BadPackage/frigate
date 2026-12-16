#!/bin/bash
# Assemble a glibc runtime. Include dynamically opened libraries and driver
# modules as well as the libraries visible in the executable dependency graph.
set -euo pipefail
out=/runtime
mkdir -p "$out"/{etc/letsencrypt/www,usr/{lib,share,local},tmp,run,root,media,opt/frigate}
chmod 1777 "$out/tmp"
chmod 700 "$out/root"
cp -a /usr/local/{bin,lib} "$out/usr/local/"
cp -a /usr/lib/*-linux-gnu /usr/lib/ffmpeg "$out/usr/lib/"
ln -s usr/lib "$out/lib"
# AArch64 names the interpreter directly under /lib.
if [[ -e /usr/lib/ld-linux-aarch64.so.1 ]]; then
    cp -a /usr/lib/ld-linux-aarch64.so.1 "$out/usr/lib/"
fi
if [[ -d /usr/lib64 ]]; then
    cp -a /usr/lib64 "$out/usr/"
    ln -s usr/lib64 "$out/lib64"
fi
cp -a /etc/{passwd,group,nsswitch.conf,ssl,ld.so.conf,ld.so.conf.d,localtime} "$out/etc/"
cp -a /usr/share/{ca-certificates,zoneinfo} "$out/usr/share/"
for dir in /usr/share/{vulkan,drirc.d,libdrm}; do
    if [[ -d "$dir" ]]; then cp -a "$dir" "$out/usr/share/"; fi
done
cp -a /*.onnx /*labelmap.txt "$out/"
echo /usr/lib/ffmpeg/9.1/lib > "$out/etc/ld.so.conf.d/ffmpeg.conf"
ldconfig -r "$out"
# Verify the actual runtime tree without installing a shell or ldd into it.
chroot "$out" /usr/lib/ffmpeg/9.1/bin/ffmpeg -version
chroot "$out" /usr/lib/ffmpeg/9.1/bin/ffprobe -version
chroot "$out" /usr/local/bin/frigate-core http-settings
FRIGATE_DEVICE_ACLS=false chroot "$out" /usr/local/bin/frigate-init init-devices
