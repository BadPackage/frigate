# Frigate Fork Goals (`rust-stream`)

## North Star
- Minimal RAM, VRAM, CPU, image size, and dependency footprint
- Few bigger services instead of many tiny processes or one giant monolith:
  1. `frigate-stream` (Rust): ingest once -> live (MSE/WebRTC/RTSP/JSMpeg), record, detect frames, audio detect, live transcription, Birdseye, previews
  2. `frigate-detector` (Rust): ONE process for all object detection + ONNX enrichments/embeddings/audio/classification; ONE ORT `Environment`, ONE CUDA context per GPU
  3. Python control plane: API, DB, MQTT, GenAI glue, recording and review bookkeeping, config/orchestration (zero ML runtimes) (planed migration to rust)
- Avoid: duplicate runtimes/CUDA contexts, idle/unnecessary `ffmpeg` processes, reprocessing the same stream multiple times, bloated Python ML wheels

## Done
- **Live stream latency & idle ffmpeg**:
  - `PtsSanitizer`, anchored audio transcode, bounded `-max_interleave_delta 100000` + `aresample=async=1`, MSE near-live catch-up
  - Lazy JSMpeg (encodes only while WS viewers are connected; in process since 1.4)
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
- **TensorFlow & LiteRT dropped** (no ML runtime left in Python):
  - `build_classification_models.py` builds both models at image build: Google's uint8 bird classifier as an ONNX QDQ graph (normalized scores identical to TFLite) and the frozen MobileNetV2-0.35 backbone from the Keras weights (within 4e-5 of Keras); both ship in the image, nothing downloads at runtime
  - `frigate-detector` `classify/`: bird and custom classification over RPC (`classify_load`/`predict`/`train`), crops read from `/dev/shm` or sent as RGB; one backbone session for every custom model, each model only a small head (`model.head`); heads of old `model.tflite` models are read from the flatbuffer and run on the shared backbone (within 0.002 of the Keras float model)
  - Training: features computed once, then the 128-unit head trained with Adam in Rust on every dataset image (Keras held 20% back and never used it); `ClassificationTrainingProcess` gone
  - Removed `tensorflow`, `tensorflow-cpu`, `ai-edge-litert`, the TF/GLOG env vars, TF log filters and dead stderr helpers, the `TF_*` `environment_vars` and `TF_KERAS_MOBILENET_V2_WEIGHTS_URL`
- **Real-camera verification** (2026-12-13): the whole app tested clean on the user's cameras, including the RTX 4060
- **Code health**:
  - `av.rs` range-checks FFmpeg pixel/sample format values before converting them to Rust enums (no UB on formats newer than the bindings)
  - `face.rs` split into `face/` modules (`detect`, `align`, `quality`, `embedding`, `crop`, `params`, `engine`, `tests/`)

## Next Steps

### 1. Fold recording, review and output into existing services
Three Python processes go away without adding a new one: each part moves to the service that already holds its inputs. Media work goes to `frigate-stream` and bookkeeping goes to the main Python process. Python stays the only SQLite writer until the control plane itself moves to Rust.

| Was | Now in | Removed | Status |
|---|---|---|---|
| `frigate.review_segment_manager` (`review/`) | thread in the main process (`start_review_segment_maintainer`) | one Python process | code done (1.2) |
| `frigate.recording_manager` (`record/record.py`) | `frigate-stream` writes faststart segments and reports their facts (`record.rs`); keep/drop, copy and DB rows in a main-process thread (`start_recording_maintainer`) | one Python process; the `ffprobe` and `ffmpeg -c copy` per kept segment (only an unreported segment is still probed) | code done (1.3) |
| `frigate.output` (`output/`) | `frigate-stream` session (`src/output/`: JSMpeg, previews, Birdseye and its restream); config pushed by a main-process thread (`video/output_sync.py`) | one Python process, the 8082 WS server, the JSMpeg/Birdseye `ffmpeg` children, the Birdseye FIFO + `exec:` restream `ffmpeg`, the shared-memory frame read-back in Python | code done (1.4) |

**1.0 Baseline** (before any change, on the test host): RSS and CPU per process, process count, `ffmpeg`/`ffprobe` spawns over 10 min, API p95 latency (for example `/api/review` and `/api/events`). Only 1.5 measures against it; the steps in between get unit tests and a boot check, and the user runs the images as usual. Script: `testing-scripts/footprint_baseline.py` (stdlib only, run in the container: `ssh <host> 'docker exec -i -u 0 frigate python3 - --minutes 10' < testing-scripts/footprint_baseline.py > baseline.json`). Baseline (2026-12-13, 1 camera, image before 1.2, 10 min): 26 processes, 42% CPU total (main Python 10.6%, `frigate-stream session` 18.6%, `frigate-detector` 8.1%, `frigate.embeddings_manager` 3.3%, `frigate.output` 0.9%, review 0.2%, recording 0.1%); spawns 99 `ffprobe` + 50 `ffmpeg` from `frigate.recording_manager`; API p50/p95 `/review` 7.9/9.3 ms, `/events` 7.7/10.1 ms, `/stats` 2.0/2.6 ms, `/config` 2.6/3.3 ms; 49 `Recordings` rows (588.8 s), 6 alert review segments. Anonymous RSS (1 min run; PSS unreadable even as root): 4352 MB total, `frigate-detector` 3074, main Python 418, `frigate.recording_manager` 206, `frigate-stream session` 151, `frigate.review_segment_manager` 110, second `python3 -m frigate` 102, `frigate.output` 93, `frigate.embeddings_manager` 82, Birdseye/JSMpeg `ffmpeg` 24, `frigate-stream serve` 26

**1.1 Shared thread guard** (`frigate/util/`): runs a maintainer thread, logs a crash with its traceback and restarts it with backoff. It takes over the watchdog's job for anything moved into the main process; without it a crashed thread dies silently. Unit test it. Done: `ThreadGuard` in `frigate/util/thread_guard.py` builds a fresh worker from a factory per run (exiting while Frigate runs counts as a crash), backoff 1 s doubling to 60 s, reset after a 60 s healthy run; `test_thread_guard.py`

**1.2 Review into the main process**
- Start `ReviewSegmentMaintainer` from `app.py` under the guard; drop `ReviewProcess` (`review/review.py`), its watchdog spec and `processes["review_segment"]`; check the System page copes with the missing key
- Keep its ZMQ detection subscription: audio detections (`frigate-stream`) and `EmbeddingMaintainer` publish on the same proxy, so an in-process feed from `TrackedObjectProcessor` alone would miss them
- Done when: review tests pass, review segments, thumbnails and MQTT `reviews` match the baseline on the host, API p95 within baseline
- Status: code done (`start_review_segment_maintainer` in `app.py`, started after the dispatcher since the maintainer clears ongoing segments through it on start; `ReviewSegmentMaintainer.run` closes its sockets in `finally` so a guarded restart leaks nothing; `review/review.py` removed). Booted clean (no review process, thread exits on stop); published for normal use

**1.3 Recording**
1. Move `RecordingMaintainer` into the main process under the guard (it is already a thread; `record/record.py` only wraps it with its own DB handle). Drop `RecordProcess`, its watchdog spec and `processes["recording"]`
2. Segment reports: when `record.rs` closes a segment it sends camera, stream type, cache path, start, duration, video/audio codec, audio rate, audio duration and keyframes as a structured line on the session's control connection (Python already reads that connection's lines in `StreamServer._forward_logs`). The maintainer takes these from a queue instead of `get_video_properties` (`record/maintainer.py:614`); `ffprobe` stays only for a cache file with no report (lost report, leftover from before a restart)
3. Faststart at close: `record.rs` writes `moov` before `mdat` (rewrite within the tmpfs cache at close) and sets `creation_time`, so keeping a segment is a file copy instead of `ffmpeg -c copy -movflags +faststart` (`move_segment`, `record/maintainer.py:978`). Check the VOD packager, exports and `motion_search.py` on the new layout
- Done when: zero `ffprobe`/`ffmpeg` spawns from recording over 10 min, `Recordings` rows (start chains, durations, keyframes, audio fields) match the baseline, playback and exports work
- Status: code done. `RecordingMaintainer` runs under `ThreadGuard` from `app.py` (started after the review maintainer; `record/record.py` removed). `record.rs` writes the moov in front of the mdat at close (one copy within the tmpfs cache, sample offsets shifted by the moov size) with the mvhd creation time, then sends a `SEGMENT {json}` line (name, start, duration, codecs, audio rate and duration, keyframe ms) before the rename; `StreamServer` keeps the reports for `take_segment_report`. A reported segment is copied (hidden name, then rename) instead of remuxed; a file with no report waits `REPORT_GRACE_S` (10 s) and is then probed and remuxed as before
- Later, once proven: retention decisions and the cross-filesystem copy into `frigate-stream`

**1.4 Output into `frigate-stream`** (Birdseye last, it is the largest port)
1. Activity feed: `frigate-stream` subscribes to the detection proxy's video topic (JSON `<topic> <payload>`, `ipc.rs` already talks to the proxy). The frame name is `{camera}_frame{slot}` (`frigate-detector` `track/camera.rs:545`), a slot `frigate-stream` owns; it skips a frame whose slot time no longer matches, as `SharedMemoryFrameManager.get` does
2. JSMpeg: serve `/live/jsmpeg/<camera>` WebSockets directly instead of proxying to 8082; same per-camera access as `output/ws_auth.py` (Birdseye only for unrestricted roles) through the existing `/auth` check. mpeg1video through libavcodec (`-q` from config, no B-frames, output size from `camera.live`) in an MPEG-TS stream, the encoder alive only while a viewer is connected (as today). Then drop `upstream.jsmpeg` in `http/`
3. Previews: port `PreviewRecorder` (write rate 1 fps, 2 fps with an active car, motion gating, offline and disabled-camera frames) writing WebP frames under the same names in `cache/preview_frames` (hidden name, then rename; the API, exports and review descriptions read them), plus the restart holdover move (`move_preview_frames`). Encode the hourly preview MP4 in process with the camera's hwaccel encoder, then request the `Previews` row through the same IPC request the dispatcher handles today. Check the FFmpeg build has a WebP encoder; else encode with the `image` crate
4. Birdseye: port `BirdsEyeFrameManager` (layout, `objects`/`motion`/`continuous` modes, inactivity threshold, review updates over the proxy). The compositor runs only while a Birdseye JSMpeg viewer or a restream consumer is connected (`frigate-stream` knows both); the restream encodes H.264 in process into the hub as `birdseye`, replacing the FIFO and `exec:` ffmpeg (`video/stream_server.py:226`)
5. Remove `OutputProcess` and `output/{output,camera,birdseye}.py`; move the preview helpers the API imports (`is_camera_preview_frame`, `get_most_recent_preview_frame`) to `frigate/util/`. Port the moved Python tests to Rust tests (layout, preview write rate, access)
- Done when: no `ffmpeg` runs while nobody watches, JSMpeg and Birdseye e2e specs pass, the Birdseye restream plays over RTSP and in HA, preview scrubbing and review descriptions work
- Status: code done. `frigate-stream/src/output/` runs one "output" thread per session on the proxy's `detection/video` and `review/` topics, reading frames from the shm slots through the ledger seqlock (`frames.rs`). JSMpeg (`jsmpeg.rs`, `ts.rs`): mpeg1video plus a minimal TS muxer, served at the session's `/api/jsmpeg/<name>`, which `serve` proxies `/live/jsmpeg/` to (8082 and `upstream.jsmpeg` gone); `/auth` checks the camera through `deny_response_for_jsmpeg` (same rules as `util/ws_auth.py`). Previews (`preview.rs`): the same write rules, file names and holdover move; WebP through libwebp, the hourly MP4 through libx264 (Frigate's preview preset was libx264 already) written faststart, then the `insert_preview` IPC request. Birdseye (`birdseye.rs`): layout, modes, `max_cameras` hold and the idle heartbeat ported with their tests; it composites only while a Birdseye JSMpeg viewer or the restream is connected. The restream is the `birdseye:` source, encoded in process with libx264 (not the hwaccel encoder, so it takes no NVENC session) into the hub; the FIFO and `exec:` ffmpeg are gone. Python sends the outputs' config as the `output` command (`OutputConfigSync`, a guarded main-process thread, about 1 s after a change). `OutputProcess` and `frigate/output/` removed; preview and canvas helpers live in `frigate/util/{preview,birdseye}.py`

**1.5 Measure** against 1.0, record the result in Done

**Risks**
- Main process load: review thumbnails (cv2 convert, resize, WebP) and recording bookkeeping now share the GIL with the API. If p95 regresses, move the review and recording threads together into one helper process (still two fewer processes)
- Upstream sync: `frigate/output/` and `frigate/record/maintainer.py` stop tracking upstream; port their upstream fixes by hand (see step 4)

### 2. Process & footprint polish
- Evaluate folding the remaining lightweight `EmbeddingMaintainer` DB/GenAI glue into the main Python process once all local ML lives in `frigate-detector` (one fewer Python process + RSS)
- Measure real container image size, idle RSS, active RSS, and GPU VRAM vs stock Frigate (`standard`, `cuda`, `rocm`)
- On-demand `ffmpeg` spawns in `api/media.py`, `record/export.py`, `jobs/` are fine as they are (user-triggered)

### 3. Media stack hardening (ongoing)
The fork owns its RTSP, WebRTC, MP4 and FFmpeg FFI code now, so camera quirks are its bug tail:
- Long soak: 24h+ latency stability, VRAM stability, camera restarts and network drops
- Collect camera samples (RTSP SDPs, odd timestamps, H.265, audio codecs) as regression fixtures for `rtsp.rs`, `mp4.rs` and the depacketizers
- `retina` is pinned to `=0.4.22` for its hidden `Depacketizer`/`testutil::DepacketizeBuf`; check each retina release and re-test before bumping. `ort` stays on the newest RC (no stable 2.0 exists)

### 4. Upstream sync
`rust-stream` is 734 files away from `dev` (merge base 2026-12-05). Fetch and merge upstream `dev` on a regular cadence (for example weekly) so conflicts stay small, especially in `frigate/record/`, `frigate/video/`, `frigate/api/` and `web/`.

### 5. Container verification
- Build and test Docker images (`standard`, `cuda`, `rocm`)
- Run full container `python3 -u -m frigate.test` and full-repo `mypy`

## Guardrails (`AGENTS.md`)
- Rust: `cargo fmt --check`, `cargo clippy --offline --locked --all-targets -- -D warnings`, `cargo test --offline --locked`; offline crates only; keep `frigate-stream` free of ORT CUDA
- Python: `ruff check`, `ruff format --check`, `mypy`, `unittest`; no em dashes in code/docs/comments
- Preserve existing HTTP/WS APIs, MQTT topics, UI model states, and config migrations (`generate_api_auth_spec.py` if any route/auth changes)
