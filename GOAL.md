# Frigate Fork Goals (`rust-stream`)

## North Star
- Minimal RAM, VRAM, CPU, image size, and dependency footprint
- Few bigger services instead of many tiny processes or one giant monolith:
  1. `frigate-stream` (Rust): ingest once -> live (MSE/WebRTC/RTSP), record, detect frames, audio detect, live transcription
  2. `frigate-detector` (Rust): ONE process for all object detection + ONNX enrichments/embeddings/audio/classification; ONE ORT `Environment`, ONE CUDA context per GPU
  3. Python control plane: API, DB, MQTT, GenAI glue, config/orchestration (zero ML runtimes) (planed migration to rust)
- Avoid: duplicate runtimes/CUDA contexts, idle/unnecessary `ffmpeg` processes, reprocessing the same stream multiple times, bloated Python ML wheels

## Done
- **Live stream latency & idle ffmpeg**:
  - `PtsSanitizer`, anchored audio transcode, bounded `-max_interleave_delta 100000` + `aresample=async=1`, MSE near-live catch-up
  - Lazy JSMpeg `ffmpeg` (spawns only while WS viewers connected)
  - WebRTC AAC playback + viewer host ICE candidate
  - Live delay: WebRTC places the key frame backlog a viewer joins on at the live edge and drops stale audio (`LiveClock` in `webrtc.rs`), asks the browser for a 0 ms jitter buffer target; WebRTC is the default live technology once the connectivity probe connects (MSE otherwise, a saved per-camera choice wins); the MSE player's buffer target starts at 0.3 s (0.75 s Safari) and grows only on stalls; the stats overlay shows the player delay
  - WebRTC picture loss: a key frame request (PLI/FIR) or a lagging viewer replays from the latest key frame instead of freezing until the camera's next one; a stalled WebRTC player reconnects in place twice a minute before falling back to a lower stream or jsmpeg. A stall is a connection that decodes no frame for 3 s (`getStats`), not the video element's progress events, which a MediaStream fires once; a connection that never shows a frame falls back at 5 s. A peer whose signaling ended no longer spins a core polling the closed candidate channel
- **Unified `frigate-detector` + enrichment RPC**:
  - Single process for all detectors + enrichments (`rust/frigate-detector/src/enrichment/`, Unix socket binary framing, process-tagged model IDs)
  - Native Rust Jina v1/v2 semantic search (`semantic.rs`)
  - Native Rust Face recognition (`face/`: SCRFD, LMEDS align, yaw/blur check, ArcFace/MobileFaceNet, gallery, zero-copy `/dev/shm` I420 crop)
  - Shared `rust/frigate-whisper/` crate; live (`frigate-stream` -> RPC) + post-event (`audio_transcription.py` -> RPC) share one Whisper session; `frigate-stream` dropped ORT CUDA
  - Pure-NumPy/Python LPR geometry & Jaro-Winkler/Levenshtein (`mixin.py`); dead `PaddleOCRClassification` removed; duplicate SQLite cache trimmed (512 MB -> 32 MB)
- **Native ORT packaging & wheel cleanup**:
  - Native `libonnxruntime.so*` (+ OpenVINO / CUDA / MIGraphX EP) unpacked in Dockerfiles
  - Dropped Python wheels: `onnxruntime`, `onnxruntime-gpu`, `onnxruntime-ep-migraphx`, `faster-whisper` (+ `ctranslate2`, `huggingface-hub`, `av`), `scipy`, `tokenizers`, `pyclipper`, `shapely`, `rapidfuzz`, `gfortran`/`openblas`/`lapack`
- **Live at the end of the recording timeline**: the recording view goes live in place (main player + camera tiles) when playback passes the newest recording, Live is pressed or the handlebar is dragged to the newest end (within a segment, so it follows the zoom); timeline gestures return to recordings. Live modes and the WebRTC check resolve before going live, and the paused recording stays on screen until the live stream plays
- **nginx replaced by `frigate-stream serve`** (`rust/frigate-stream/src/http/`, `src/vod/`):
  - HTTP server started by s6 (`http` service): web UI with base path filling, `/auth` gate, API/WS/JSMpeg/stream proxying, 5 s per-user JSON cache, media files with ranges and listings, TLS 1.3 with certificate reload (certsync gone), nginx-format access log (logs page "HTTP")
  - Own HLS VOD packager from the API mapping JSON: native timescales, keyframe cuts on a 1/2/4/10 s ladder, per-clip init in discontinuity mappings, no clip cap; segments of the current hour reuse the plan of the last playlist (no API call per segment)
  - Fast playback: hls.js forward buffer scales with the rate but is capped at 60 MB (30 MB behind), under the SourceBuffer quota; a stall above 1x with media buffered (the decoder can't keep up, as with 4K at 16x), or any stall from 4x up, switches to keyframes-only segments (`keyframes=1` in `vod/package.rs`, each keyframe stretched to the next) until the rate drops; the auto quality governor measures bandwidth against the bitrate times the playback rate
  - Camera sessions: Frigate connects to `/tmp/frigate-stream/control.sock`; each connection runs a `frigate-stream session` child (crash isolation, ports and children released when it ends)
  - Removed: `build_nginx.sh`, the nginx Dockerfile stage, nginx confs/templates, tempio, certsync
- **Code health**:
  - `av.rs` range-checks FFmpeg pixel/sample format values before converting them to Rust enums (no UB on formats newer than the bindings)
  - `face.rs` split into `face/` modules (`detect`, `align`, `quality`, `embedding`, `crop`, `params`, `engine`, `tests/`)

## Next Steps

### 0. Real-camera verification (gates everything below)
Nothing merged since 2026-12-07 has run against a real camera yet:
- HTTP server leftovers: exports, HA ingress, TLS with a mounted certificate (login, logout, recording playback at speed and live passed on 2026-12-12)
- Audio detection: MQTT topics and audio events from `frigate-stream`
- Rust trackers in `frigate-detector`: tracking quality, PTZ autotracking
- Live transcription: zipformer, Whisper (CPU and CUDA) and GenAI backends
- WebRTC: AAC streams and the viewer-host ICE candidate behind the proxy
- Live delay: MSE against the camera's own web view, using the stats overlay's player delay (WebRTC at ~100 ms on 2026-12-12)
- WebRTC stalls gone with the key frame replay; 16x recording playback without stalls
- RTX 4060 GPU run (detector, enrichments, Whisper on CUDA, VRAM per context); its results unblock step 1

Build `make local-cuda`, boot check, publish, then test on the host.

### 1. Drop TensorFlow & LiteRT (zero ML runtimes in Python)
Waits on the RTX 4060 results from step 0.
- **Bird classification (`bird.py`)**: TFLite -> ONNX (`mobilenet_v2_1.0_224_inat_bird_quant`, extending `build_audio_model.py` pattern), run in `frigate-detector` with zero-copy `/dev/shm` crop
- **Custom classification inference (`custom_classification.py`)**: ONE shared frozen MobileNetV2-0.35 ONNX backbone in `frigate-detector` + per-model compact head weights (`classify_load`/`unload`/`predict_shm`), zero-copy `/dev/shm` crop; old `.tflite` models keep loading
- **Custom classification training (`util/classification.py`)**: extract 1280-D features once via shared MobileNetV2 ONNX + pure-Rust Adam 2-layer MLP trainer (`1280 -> 128 ReLU -> Dropout 0.3 -> C Softmax`) in `frigate-detector` (`classify_train`), preserving `UPDATE_MODEL_STATE`, `labelmap.txt`, `.training_metadata.json`; this also removes `ClassificationTrainingProcess`
- **Cleanup**: remove `tensorflow`, `tensorflow-cpu`, `ai-edge-litert` from `docker/main/requirements-wheels.txt`; remove TF/GLOG env vars from `docker/main/Dockerfile` and TF/TFLite log filters from `frigate/log.py`; update classification tests; scan `frigate/` imports against the image for transitive wheels that disappear

### 2. Recording metadata from the stream server (first recording step)
- `frigate-stream` already writes every segment (`record.rs`), yet `RecordingMaintainer` runs `ffprobe` on each one (`record/maintainer.py:614`, `get_video_properties`): one process spawn per segment per stream
- Have `frigate-stream` report each closed segment (path, start, duration, codecs, audio duration, keyframes) over its IPC, and let the maintainer use that instead of probing; keep `ffprobe` only for files it didn't write
- Later: move the rest of `RecordingMaintainer` (cache moves, retention decisions) into Rust once this is proven

### 3. Idle ffmpeg audit
- `output/birdseye.py:180`: the mpeg1 encoder runs whenever Birdseye is on; make it lazy like the JSMpeg converters (only while viewers or the restream need it)
- `output/preview.py:221,232`: preview clip encodes; check whether `frigate-stream` can produce them from frames it already decodes
- On-demand spawns in `api/media.py`, `record/export.py`, `jobs/` are fine as they are (user-triggered)

### 4. Process & footprint polish
- Evaluate folding the remaining lightweight `EmbeddingMaintainer` DB/GenAI glue into the main Python process once all local ML lives in `frigate-detector` (one fewer Python process + RSS); same question for `ReviewProcess`
- Measure real container image size, idle RSS, active RSS, and GPU VRAM vs stock Frigate (`standard`, `cuda`, `rocm`)

### 5. Media stack hardening (ongoing)
The fork owns its RTSP, WebRTC, MP4 and FFmpeg FFI code now, so camera quirks are its bug tail:
- Long soak: 24h+ latency stability, VRAM stability, camera restarts and network drops
- Collect camera samples (RTSP SDPs, odd timestamps, H.265, audio codecs) as regression fixtures for `rtsp.rs`, `mp4.rs` and the depacketizers
- `retina` is pinned to `=0.4.22` for its hidden `Depacketizer`/`testutil::DepacketizeBuf`; check each retina release and re-test before bumping. `ort` stays on the newest RC (no stable 2.0 exists)

### 6. Upstream sync
`rust-stream` is 734 files away from `dev` (merge base 2026-12-05). Fetch and merge upstream `dev` on a regular cadence (for example weekly) so conflicts stay small, especially in `frigate/record/`, `frigate/video/`, `frigate/api/` and `web/`.

### 7. Container verification
- Build and test Docker images (`standard`, `cuda`, `rocm`)
- Run full container `python3 -u -m frigate.test` and full-repo `mypy`

## Guardrails (`AGENTS.md`)
- Rust: `cargo fmt --check`, `cargo clippy --offline --locked --all-targets -- -D warnings`, `cargo test --offline --locked`; offline crates only; keep `frigate-stream` free of ORT CUDA
- Python: `ruff check`, `ruff format --check`, `mypy`, `unittest`; no em dashes in code/docs/comments
- Preserve existing HTTP/WS APIs, MQTT topics, UI model states, and config migrations (`generate_api_auth_spec.py` if any route/auth changes)
