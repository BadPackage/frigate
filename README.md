# Frigate NVR (fork)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A personal fork of [Frigate](https://github.com/blakeblackshear/frigate) — a complete and local NVR with realtime AI object detection for IP cameras. It uses OpenCV and TensorFlow/ONNX to perform object detection locally, with an emphasis on minimal resource usage and realtime performance.

Use of a GPU or AI accelerator is highly recommended. See the upstream [object detectors](https://docs.frigate.video/configuration/object_detectors/) docs.

## Fork notes

- **Frigate+ removed.** All Frigate+ cloud functionality (model submission, snapshot/false-positive upload, hosted model download via `plus://`, and the related UI/API/config) has been stripped out. This fork runs entirely on local and custom models.
- **Newer dependencies.** Python and npm dependencies are kept more up to date than upstream, and CUDA has been upgraded (CUDA 13). Compatibility with older setups is not a priority; images are built locally.
- **Rust migration planned.** The backend is being migrated away from Python. Expect the `frigate/` Python tree to be progressively replaced.

## Work in progress: `slim-deps` branch

> **WIP.** The Rust migration happens on the [`slim-deps`](../../tree/slim-deps) branch. It runs on real cameras but is still changing quickly and has not been merged into `dev`. The full plan and progress live in [`GOAL.md`](../../blob/slim-deps/GOAL.md) on that branch.

The goal is minimal RAM, VRAM, CPU, image size and dependencies, with a few larger services instead of many small processes:

1. **`frigate-stream` (Rust):** ingests each camera once and serves live view (MSE, WebRTC, RTSP, JSMpeg), recording, detect frames, audio detection and live transcription
2. **`frigate-detector` (Rust):** one process for all object detectors and ONNX enrichments, with one ONNX Runtime environment and one CUDA context per GPU
3. **Python control plane:** API, database, MQTT, GenAI glue and orchestration, with no ML runtimes (planned to move to Rust later)

### Done so far

- **nginx replaced** by `frigate-stream serve`: web UI, auth gate, API/WebSocket proxying, media files, TLS with certificate reload and its own HLS VOD packager
- **go2rtc and per-camera ffmpeg replaced** by one ingest per camera that fans out to live, record, detect and audio
- **Lower live latency:** WebRTC is the default once it connects (MSE otherwise), key frame requests replay from the latest key frame, stalled players reconnect in place, and JSMpeg ffmpeg only runs while someone is watching
- **Live at the end of the recording timeline:** playback goes live in place when it passes the newest recording
- **All detectors and enrichments in `frigate-detector`:** native Rust semantic search (Jina), face recognition, Whisper transcription, and bird and custom classification (including training)
- **No ML runtime left in Python:** dropped TensorFlow, LiteRT, the `onnxruntime` wheels, faster-whisper, scipy, tokenizers and other heavy wheels; native ONNX Runtime libraries ship in the image
- **FFmpeg 9.1**, and the `-tensorrt` image variant is now `-cuda`
- Tested on real cameras, including an RTX 4060 (2026-12-13)

### Next steps

1. Fold the recording, review and output processes into existing services (media work into `frigate-stream`, bookkeeping into the main Python process)
2. Process and footprint polish
3. Media stack hardening
4. Upstream sync
5. Container verification

Only amd64/arm64 with AMD and NVIDIA GPUs are targeted on this branch.

## Features

- Designed to minimize resource use by only running object detection when and where it is necessary
- Low-overhead motion detection to decide where to run object detection
- Object detection runs in separate processes for maximum FPS
- Communicates over MQTT for easy integration into other systems
- Records video with object-based retention settings, plus 24/7 recording
- Re-streaming via RTSP and WebRTC/MSE for low-latency live view

## Documentation

Upstream documentation: https://docs.frigate.video

## License

This project is licensed under the [MIT License](LICENSE). It is derived from the upstream Frigate project. The "Frigate" name and logo are trademarks of Frigate, Inc. and are not covered by the MIT License.
