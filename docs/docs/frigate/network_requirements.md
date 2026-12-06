---
id: network_requirements
title: Network Requirements
---

# Network Requirements

Frigate is designed to run locally and does not require a persistent internet connection for core functionality. However, certain features need internet access for initial setup or ongoing operation. This page describes what connects to the internet, when, and how to control it.

## How Frigate Uses the Internet

Frigate's internet usage falls into three categories:

1. **One-time model downloads**: ML models are downloaded the first time a feature is enabled, then cached locally. No internet is needed on subsequent startups.
2. **Optional cloud services**: Features like Generative AI connect to external APIs only when explicitly configured.
3. **Build-time dependencies**: Components bundled into the Docker image during the build process. These require no internet at runtime.

:::tip

After initial setup, Frigate can run fully offline as long as all required models have been downloaded and no cloud-dependent features are enabled.

:::

## One-Time Model Downloads

The following models are downloaded automatically the first time their associated feature is enabled. Once cached in `/config/model_cache/`, they do not require internet again.

| Feature                                                                                       | Models Downloaded                                                          | Source               |
| --------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- | -------------------- |
| [Semantic search](/configuration/semantic_search)                                             | Jina CLIP v1 or v2 (ONNX) + tokenizer                                      | HuggingFace          |
| [Face recognition](/configuration/face_recognition)                                           | SCRFD face detector, MobileFaceNet or ArcFace                              | HuggingFace, GitHub  |
| [License plate recognition](/configuration/license_plate_recognition)                         | PaddleOCR (detection, classification, recognition) + YOLOv9 plate detector | GitHub               |
| [Bird classification](/configuration/bird_classification)                                     | MobileNetV2 bird model + label map                                         | GitHub               |
| [Custom classification](/configuration/custom_classification/state_classification) (training) | MobileNetV2 ImageNet base weights (via Keras)                              | Google storage       |
| [Audio transcription](/configuration/advanced/system)                                         | Whisper or Sherpa-ONNX streaming model                                     | HuggingFace / OpenAI |

:::note

The MobileNetV2 base weights are the one exception to the `/config/model_cache/` rule. They are also the only entry that is not downloaded when the feature is enabled: Frigate fetches them when a training run actually starts.

:::

### Detector Models

The default object detection model is bundled into the Docker image and does not require any download at runtime.

### Preventing Model Downloads

If you have already downloaded all required models and want to prevent the HuggingFace Hub client from attempting any outbound connections, set the following environment variable on your Frigate container:

```yaml
environment:
  HF_HUB_OFFLINE: "1"
```

:::warning

Setting this variable without having the correct model files already cached in `/config/model_cache/` will cause failures. Only use it after a successful initial setup with internet access.

:::

### Mirror Support

If your Frigate instance has restricted internet access, you can point model downloads at internal mirrors using environment variables:

| Environment Variable                | Default                             | Used By                                       |
| ----------------------------------- | ----------------------------------- | --------------------------------------------- |
| `HF_ENDPOINT`                       | `https://huggingface.co`            | Semantic search, Sherpa-ONNX                  |
| `GITHUB_ENDPOINT`                   | `https://github.com`                | Face recognition, LPR                         |
| `GITHUB_RAW_ENDPOINT`               | `https://raw.githubusercontent.com` | Bird classification                           |
| `TF_KERAS_MOBILENET_V2_WEIGHTS_URL` | Unset (Keras uses its own default)  | Custom classification training                |

## Optional Cloud Services

These features connect to external services during normal operation and require internet whenever they are active.

### Generative AI

When a Generative AI provider is configured, Frigate sends images and prompts to the configured provider for the various features that are enabled. Available providers:

| Provider      | Internet Required                                               |
| ------------- | --------------------------------------------------------------- |
| OpenAI        | Yes, connects to OpenAI API (or custom base URL)                |
| Google Gemini | Yes, connects to Google Generative AI API                       |
| Azure OpenAI  | Yes, connects to your Azure endpoint                            |
| Ollama        | Depends: typically local (`localhost:11434`), but can be remote |
| llama.cpp     | No, runs entirely locally                                       |

Disable Generative AI by removing the `genai` configuration from your cameras. See [Generative AI](/configuration/genai/genai_config) for details.

### Version Check

Frigate checks GitHub for the latest release version on startup by querying `https://api.github.com`. This can be disabled:

```yaml
telemetry:
  version_check: false
```

### Push Notifications

When [notifications](/configuration/notifications) are enabled and users have registered for push notifications in the web UI, Frigate sends push messages through the browser vendor's push service (e.g., Google FCM, Mozilla autopush). This requires internet access from the Frigate server to these push endpoints.

### MQTT

If an [MQTT broker](/integrations/mqtt) is configured, Frigate maintains a connection to the broker's host and port. This is typically a local network connection, but will require internet if you use a cloud-hosted MQTT broker.

## WebRTC (STUN)

For [WebRTC live streaming](/configuration/live), Frigate uses STUN for NAT traversal:

- **The stream server** offers the addresses of the device's network interfaces. With the default candidates (`stun:8555`) it also asks Google's public STUN server (`stun.l.google.com:19302`) for its public address, which requires internet access from Frigate. Set `restream.webrtc.candidates` to your LAN address only (for example `192.168.1.10:8555`) to avoid this.
- **The web UI** uses the servers in `restream.webrtc.ice_servers` for its WebRTC player and for the WebRTC connectivity check it runs when the Live view loads. If none are set, it uses Google's public STUN server (`stun:stun.l.google.com:19302`), which requires internet access from the browser. Set `ice_servers` to a STUN or TURN server on your network to avoid this.

## Home Assistant Supervisor

When running as a Home Assistant App, Frigate queries the local Supervisor API (`http://supervisor/`) to discover the host IP address and WebRTC port. This is a local network call to the Home Assistant host, not an internet connection.

## What Does NOT Require Internet

- **Object detection**: The default detection model is included in the Docker image.
- **Recording and playback**: All video is stored and served locally.
- **Live streaming**: Camera streams are pulled over your local network. MSE and HLS streaming work without any external connections.
- **The web interface**: Fully self-contained with no external fonts, scripts, analytics, or CDN dependencies. All translations are bundled locally.
- **Custom classification inference**: After training, custom models run entirely locally.
- **Audio detection**: The YAMNet audio classification model is bundled in the Docker image.

## Running Frigate Offline

To run Frigate in an air-gapped or offline environment:

1. **Pre-download models**: Start Frigate with internet access once with all desired features enabled. Models will be cached in `/config/model_cache/`.
2. **Pre-download the training base weights**: If you plan to train custom classification models, set `TF_KERAS_MOBILENET_V2_WEIGHTS_URL` before training, then run one training job while online. Without this variable the base weights are cached outside `/config/` and are lost whenever the container is recreated, so a later training run will fail offline. If the machine never has internet access, copy the weights in manually as described below.
3. **Disable version check**: Set `telemetry.version_check: false` in your configuration.
4. **Block outbound model requests**: Set the `HF_HUB_OFFLINE=1` environment variable to prevent the HuggingFace Hub client from attempting any network requests.
5. **Avoid cloud features**: Do not configure Generative AI providers that require internet, or cloud MQTT brokers.
6. **Use local model mirrors**: If limited internet is available, set the `HF_ENDPOINT`, `GITHUB_ENDPOINT`, `GITHUB_RAW_ENDPOINT`, and `TF_KERAS_MOBILENET_V2_WEIGHTS_URL` environment variables to point to local mirrors.

After these steps, Frigate will operate with no outbound internet connections.

### Manually Copying the Training Base Weights

On a machine with internet access, download the weights:

```bash
curl -L -o mobilenet_v2_weights.h5 \
  "https://storage.googleapis.com/tensorflow/keras-applications/mobilenet_v2/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_0.35_224_no_top.h5"
```

Copy the file into your Frigate config volume as `/config/model_cache/MobileNet/mobilenet_v2_weights.h5`, keeping that exact filename, then set the environment variable `TF_KERAS_MOBILENET_V2_WEIGHTS_URL` in your Docker compose file to the URL above and restart Frigate.

The variable must be set even though the URL is never contacted. If it is unset, Frigate ignores the copied file and asks Keras to download the weights instead.
