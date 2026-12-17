#!/bin/bash
# Run inspection tools on the Linux runner. Production images have no shell.
container_root() {
    local pid
    pid=$(docker inspect -f '{{.State.Pid}}' "$1") || return 1
    [[ "$pid" =~ ^[1-9][0-9]*$ ]] || return 1
    printf '/proc/%s/root' "$pid"
}

check_runtime_access() {
    local root
    root=$(container_root "$1")
    sudo python3 - "$root" <<'PY'
import os, sys
os.chroot(sys.argv[1])
os.chdir("/")
os.setgroups([])
os.setgid(1000)
os.setuid(1000)
for directory in ["/media/frigate", "/tmp/cache"]:
    path = directory + "/.write-probe"
    with open(path, "x"):
        pass
    os.unlink(path)
for path in ["/yolox_nano.onnx", "/cpu_audio_model.onnx", "/labelmap.txt", "/audio-labelmap.txt"]:
    with open(path, "rb") as model:
        assert model.read(1)
PY
}

check_device_acl() {
    local root
    root=$(container_root "$1")
    sudo mknod "$root/dev/nvidia9" c 195 9
    docker exec "$1" frigate-init init-devices
    sudo getfacl -np "$root/dev/nvidia9" | grep -q 'user:1000:rw-'
}
