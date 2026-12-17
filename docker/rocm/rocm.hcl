variable "HSA_OVERRIDE_GFX_VERSION" {
  default = ""
}
variable "HSA_OVERRIDE" {
  default = "1"
}

target uv {
  dockerfile = "docker/main/Dockerfile"
  platforms = ["linux/amd64"]
  target = "uv"
}

target wget {
  dockerfile = "docker/main/Dockerfile"
  platforms = ["linux/amd64"]
  target = "wget"
}

target deps {
  dockerfile = "docker/main/Dockerfile"
  platforms = ["linux/amd64"]
  target = "deps"
}

target runtime {
  dockerfile = "docker/main/Dockerfile"
  target = "runtime"
  platforms = ["linux/amd64"]
}

target rootfs {
  dockerfile = "docker/main/Dockerfile"
  platforms = ["linux/amd64"]
  target = "rootfs"
}

target rocm {
  dockerfile = "docker/rocm/Dockerfile"
  contexts = {
    uv = "target:uv",
    wget = "target:wget",
    deps = "target:deps",
    runtime = "target:runtime",
    rootfs = "target:rootfs"
  }
  platforms = ["linux/amd64"]
  args = {
    HSA_OVERRIDE_GFX_VERSION = HSA_OVERRIDE_GFX_VERSION,
    HSA_OVERRIDE = HSA_OVERRIDE
  }
}
