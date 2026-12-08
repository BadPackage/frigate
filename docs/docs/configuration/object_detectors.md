---
id: object_detectors
title: Object Detectors
---

import ModelConfigDropdown from '@site/src/components/ModelConfigDropdown';
import NavPath from '@site/src/components/NavPath';
import objectDetectorsModels from '@site/data/object_detectors_models.yaml';

### Supported hardware

Object detection is what allows Frigate to identify _what_ is in your camera's view (people, cars, animals, and more) rather than just reacting to pixel changes. When Frigate's motion detection finds activity in a frame, that region is sent to an **object detector**, which returns the objects it recognizes along with their location and a confidence score. These detections are what drive tracked objects, alerts, detections, and notifications.

Frigate runs object detection with [ONNX Runtime](https://onnxruntime.ai) in a dedicated detector process, using ONNX models. Which hardware it can use depends on the Frigate image:

:::info

- **CPU** (standard image, x86_64 and arm64): on x86_64 the model runs through OpenVINO, which is the most efficient choice when no GPU is available. On arm64 it runs on ONNX Runtime's own CPU provider, as it does in the GPU images.
- **Nvidia GPU** (`-cuda` image): the model runs with CUDA.
- **AMD GPU** (`-rocm` image): the model runs with [MIGraphX](#amdrocm-gpu-detector).

:::

Out of the box, Frigate runs the bundled [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) nano model (Apache-2.0) on the best hardware it finds. Only ONNX models are supported; TensorFlow Lite and OpenVINO IR models must be converted to ONNX first.

This does not affect using hardware for accelerating other tasks such as [semantic search](./semantic_search.md).

### Configuring models and hardware

Object detection is configured with a `models` list. Each entry describes one model and the hardware it runs on:

```yaml
models:
  - devices:
      - onnx:0
    path: /config/model_cache/yolov9-s.onnx
    model_type: yolo-generic
    width: 320
    height: 320
```

Each entry in `devices` is `onnx`, optionally followed by a colon and the hardware to run on:

| Device          | Runs on                                                                                       |
| --------------- | --------------------------------------------------------------------------------------------- |
| `onnx`          | The best hardware the image supports: the GPU when there is one, otherwise the CPU (`AUTO`)   |
| `onnx:CPU`      | The CPU, through OpenVINO in the standard x86_64 image and ONNX Runtime's CPU provider otherwise |
| `onnx:OpenVINO` | The CPU through OpenVINO, standard x86_64 image                                               |
| `onnx:0`        | The GPU with that index: CUDA in the `-cuda` image, MIGraphX in the `-rocm` image         |
| `onnx:Tensorrt` | TensorRT on the first Nvidia GPU when its libraries are present, otherwise CUDA. Set `USE_FP16=true` to build fp16 engines |

A device that the image or the host can't provide falls back to the CPU, and the detector's log says so. Listing several devices runs the model on all of them, and listing the **same** device more than once runs additional inference processes against it, which can improve throughput on hardware that keeps up with more than one stream:

```yaml
models:
  - devices:
      - onnx:0
      - onnx:0
```

### Running more than one model

Cameras can be split across models by scene, which is useful when some cameras benefit from a differently trained model, such as thermal cameras. Each model declares the `scene` it is for, and each camera picks one with `detect -> scene`:

```yaml
models:
  - scene: default
    path: /config/model_cache/your-model.onnx
    model_type: yolo-generic
    devices:
      - onnx:0
  - scene: thermal
    path: /config/model_cache/thermal.onnx
    model_type: yolo-generic
    devices:
      - onnx:CPU

cameras:
  driveway:
    ...
  backyard_thermal:
    detect:
      scene: thermal
    ...
```

A scene is any name made up of letters, numbers, `_`, and `-`. The model with a scene of `default` is used by every camera that does not set one (or sets a scene that no model is configured for), and `default` is used when a model does not declare a scene. Changing a camera's scene requires a restart.

:::warning

Scenes are for running **different** models. Do not configure the same model under several scenes to dedicate a detector to specific cameras: every detector of a model already serves every camera using it, and splitting them only leaves some detectors idle while others fall behind. Frigate detects models that use the same model file, even under a different path or file name, combines them into one model with all of their hardware, and logs a warning.

:::

### Choosing a model size

Along with picking a detector for your hardware, you will choose a model's **input resolution** (such as `320x320` or `640x640`) and, for model families like YOLOv9, a **variant size** (`tiny`, `small`, etc.). Both affect the balance between accuracy and the inference time your hardware can sustain.

**Resolution (320x320 vs 640x640):** Frigate is optimized for `320x320` models, and `320x320` is the best choice for the vast majority of setups. Frigate is specifically designed to compensate for the smaller model by cropping a region of motion from the full frame and zooming into it before running detection, so a `320x320` model is actually _better_ at small and distant objects, not worse. A `640x640` model is slower and uses more resources, and its main benefit is fitting more objects into a single inference when many objects are spread across a large area. Recent versions of Frigate have improved support for `640x640` models, but `320x320` remains the recommended starting point for nearly all setups.

**Variant size (tiny/small/medium):** Larger variants are gradually more accurate but slower. Whether the difference is noticeable depends on your specific cameras and scenes. A good rule of thumb is to use the largest model your hardware can run without skipping detections, which you can monitor on the <NavPath path="Health and Metrics > Cameras" /> page in the UI. Better accuracy only helps if your detector keeps up with the detection load across all cameras.

**Acceptable inference time depends on your hardware.** Inference time alone does not tell the whole story, because different hardware has different capacity. A GPU can run multiple instances of the same model concurrently, so an inference time around 30ms can still keep up with several cameras. A CPU has far less headroom, so it needs a lower inference time to keep up with the same load.

:::tip

The best detection accuracy comes from a model trained on images that look like what Frigate actually sees: security camera footage cropped to regions of interest. You can train or fine-tune your own model on images like this and run it as a custom model (see [ONNX](#onnx) below). For YOLOv9, the `s` (small) variant at `320x320` resolution is a good place to start, and the larger `c` variant is available for more powerful hardware.

:::

# Running detection

Each of a model's devices runs in a dedicated `frigate-detector` process. Every camera assigned to the model is tracked by one of those processes, the one tracking the fewest cameras when the camera starts: a thread in it takes the camera's frames from the stream server, detects motion, runs the model on the regions that need it and tracks the objects it finds, then hands them to Frigate. The detector's log lines appear in Frigate's log under `frigate.detector.<device>`, and its inference speed on the <NavPath path="Health and Metrics > System" /> page, where each camera's detect CPU is the CPU use of its thread.

If a detector process exits, Frigate starts it again and gives it its cameras back. Their tracked objects start over, as they do when Frigate restarts.

## CPU

Without a GPU, detection runs on the CPU. In the standard image on x86_64 CPUs from Intel and AMD the model runs through OpenVINO, and on arm64 through ONNX Runtime's CPU provider.

:::note

Frigate does not ship the Intel GPU or NPU drivers, so OpenVINO can only use the CPU. Use an Nvidia or AMD GPU for accelerated detection.

:::

:::tip

When using many cameras one detector may not be enough to keep up. Multiple detectors can be defined assuming CPU resources are available. An example configuration would be:

```yaml
models:
  - devices:
      - onnx:CPU
      - onnx:CPU
```

:::

## Nvidia GPU

Use a Frigate image with the `-cuda` suffix, for example `ghcr.io/blakeblackshear/frigate:stable-cuda`, and pass the GPU to the container. `onnx` and `onnx:0` run the model with CUDA on the first GPU, and `onnx:1` on the second. The `-cuda` image does not ship the TensorRT libraries, to keep the image small, so `onnx:Tensorrt` runs with CUDA there. With TensorRT available, it builds an engine for the model on first start, which can take several minutes, and caches it in `/config/model_cache/tensorrt`.

---

## AMD/ROCm GPU detector

### Setup {#setup-rocm}

Support for AMD GPUs is provided using the [ONNX detector](#onnx). In order to utilize the AMD GPU for object detection use a frigate docker image with `-rocm` suffix, for example `ghcr.io/blakeblackshear/frigate:stable-rocm`.

### Supported GPUs {#supported-gpus-rocm}

The `-rocm` image includes ROCm support for these GPU chipsets, which work without any chipset override:

| Chipset                                      | Example GPUs                                                             |
| -------------------------------------------- | ------------------------------------------------------------------------ |
| gfx1030 (RDNA2)                              | Radeon RX 6800 / 6800 XT / 6900 XT / 6950 XT, Radeon PRO W6800           |
| gfx1100, gfx1101, gfx1102 (RDNA3)            | Radeon RX 7900 / 7800 / 7700 / 7600 series, Radeon PRO W7000 series      |
| gfx1103 (RDNA3 integrated)                   | Radeon 780M / 760M in Ryzen 7040, 8040, 8000G, and 200 series processors |
| gfx1150, gfx1151, gfx1152, gfx1153 (RDNA3.5) | Integrated GPUs in Ryzen AI 300 / 400 series and Ryzen AI Max processors |
| gfx1200, gfx1201 (RDNA4)                     | Radeon RX 9060 / 9070 series, Radeon AI PRO R9700                        |

Other RDNA2 GPUs (gfx1031 through gfx1036), such as the Radeon RX 6700 / 6600 / 6500 series and the Radeon 680M / 660M integrated GPUs, run on the gfx1030 support by [overriding the chipset](#docker-settings-for-overriding-the-gpu-chipset) to `10.3.0`.

Older GPUs, including RDNA1 (Radeon RX 5000 series) and Vega based dedicated and integrated GPUs, are not supported.

### Docker settings for GPU access

ROCm needs access to the `/dev/kfd` and `/dev/dri` devices. When docker or frigate is not run under root then also `video` (and possibly `render` and `ssl/_ssl`) groups should be added.

When running docker directly the following flags should be added for device access:

```bash
$ docker run --device=/dev/kfd --device=/dev/dri  \
    ...
```

When using Docker Compose:

```yaml {4-6}
services:
  frigate:
    ...
    devices:
      - /dev/dri
      - /dev/kfd
```

For reference on recommended settings see [running ROCm/pytorch in Docker](https://rocm.docs.amd.com/projects/install-on-linux/en/develop/how-to/3rd-party/pytorch-install.html#using-docker-with-pytorch-pre-installed).

### Docker settings for overriding the GPU chipset

A GPU whose chipset isn't in the [supported GPUs](#supported-gpus-rocm) list can run on the support for a closely related chipset by setting the `HSA_OVERRIDE_GFX_VERSION` environment variable. RDNA2 GPUs other than gfx1030 (gfx1031 through gfx1036) need this, using `10.3.0`:

```bash
$ docker run -e HSA_OVERRIDE_GFX_VERSION=10.3.0 \
    ...
```

When using Docker Compose:

```yaml {4-5}
services:
  frigate:
    ...
    environment:
      HSA_OVERRIDE_GFX_VERSION: "10.3.0"
```

GPUs in the supported list don't need an override. An override that was set for the Radeon 780M / 760M (gfx1103) on an earlier version of Frigate is no longer needed and can be removed.

You can't tell the chipset from the AMD brand name, so check it in the container:

- first make sure that the ROCm environment is running properly by running `/opt/rocm/bin/rocminfo` in the Frigate container. It should list both the CPU and the GPU with their properties
- find the chipset version you have (gfxNNN) from the output of `rocminfo` (see below)
- if the chipset isn't in the supported list, set `HSA_OVERRIDE_GFX_VERSION` to the closest supported chipset, written as major.minor.stepping (for example gfx1030 is `10.3.0`)
- if things are not working check the Frigate docker logs

#### Figuring out if AMD/ROCm is working and found your GPU

```bash
$ docker exec -it frigate /opt/rocm/bin/rocminfo
```

#### Figuring out your AMD GPU chipset version:

We unset the `HSA_OVERRIDE_GFX_VERSION` to prevent an existing override from messing up the result:

```bash
$ docker exec -it frigate /bin/bash -c '(unset HSA_OVERRIDE_GFX_VERSION && /opt/rocm/bin/rocminfo |grep gfx)'
```

### Configuration {#configuration-rocm}

:::tip

The AMD GPU kernel is known problematic especially when converting models to mxr format. The recommended approach is:

1. Disable object detection in the config.
2. Startup Frigate with the onnx detector configured, the main object detection model will be converted to mxr format and cached in the config directory.
3. Once this is finished as indicated by the logs, enable object detection in the UI and confirm that it is working correctly.
4. Re-enable object detection in the config.

:::

See [ONNX supported models](#onnx) for supported models, there are some caveats:

- D-FINE / DEIMv2 models are not supported
- YOLO-NAS models are known to not run well on integrated GPUs

<ModelConfigDropdown detectorTitle="AMD ROCm" models={objectDetectorsModels.onnx.models} />

## ONNX

The models below run on any of the hardware above.

:::tip

When using many cameras one detector may not be enough to keep up. Multiple detectors can be defined assuming GPU resources are available. An example configuration would be:

```yaml
models:
  - devices:
      - onnx
      - onnx
```

:::

### Configuration {#configuration-onnx}

<ModelConfigDropdown detectorTitle="ONNX" models={objectDetectorsModels.onnx.models} />

---

## Measuring inference speed

The detector can time a model on its own, which is useful to compare devices or to check a model before configuring it. Run it inside the container, with the same keys a model takes:

```bash
docker exec -it frigate frigate-detector bench 1000 device=0 \
  path=/config/model_cache/yolov9-t.onnx model_type=yolo-generic \
  width=320 height=320 input_tensor=nchw input_dtype=float
```

Without keys it times the bundled default model on the best hardware available. With `path`, the other keys default as they do in a model's config (`model_type: ssd`, 320x320, `input_tensor: nhwc`, `input_dtype: int`), so pass the same ones your model's config sets, except `input_pixel_format`, which the benchmark does not use. It prints the hardware the model loaded on and the mean, p50, p90 and p99 time of one detection, including the conversion of the frame and the decoding of the results. That is the same span the inference speed on the <NavPath path="Health and Metrics > System" /> page measures, averaged over recent detections, so the two can be compared directly. Stop Frigate's own detectors first, or the benchmark shares the hardware with them.
