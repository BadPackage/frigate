variable "ARCH" {
  default = "amd64"
}
variable "BASE_IMAGE" {
  default = null
}
variable "SLIM_BASE" {
  default = null
}
target "_build_args" {
  args = {
    BASE_IMAGE = BASE_IMAGE,
    SLIM_BASE = SLIM_BASE
  }
  platforms = ["linux/${ARCH}"]
}

target uv {
  dockerfile = "docker/main/Dockerfile"
  target = "uv"
  inherits = ["_build_args"]
}

target wget {
  dockerfile = "docker/main/Dockerfile"
  target = "wget"
  inherits = ["_build_args"]
}

target deps {
  dockerfile = "docker/main/Dockerfile"
  target = "cuda-deps"
  inherits = ["_build_args"]
}

target runtime {
  dockerfile = "docker/main/Dockerfile"
  target = "runtime"
  platforms = ["linux/amd64"]
}

target rootfs {
  dockerfile = "docker/main/Dockerfile"
  target = "rootfs"
  inherits = ["_build_args"]
}

target devcontainer {
  dockerfile = "docker/main/Dockerfile"
  platforms = ["linux/amd64"]
  target = "devcontainer"
}

target "cuda" {
  dockerfile = "docker/cuda/Dockerfile.${ARCH}"
  context = "."
  contexts = {
    uv = "target:uv",
    wget = "target:wget",
    deps = "target:deps",
    runtime = "target:runtime",
    rootfs = "target:rootfs"
  }
  target = "frigate-cuda"
  inherits = ["_build_args"]
}

target "devcontainer-cuda" {
  dockerfile = "docker/cuda/Dockerfile.amd64"
  context = "."
  contexts = {
    uv = "target:uv",
    wget = "target:wget",
    devcontainer = "target:devcontainer"
  }
  platforms = ["linux/amd64"]
  target = "devcontainer-cuda"
}
