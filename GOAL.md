# Frigate Fork Goals (`slim-deps`)

## North Star
- Minimal RAM, VRAM, CPU, image size and dependency footprint
- No Python at run time. Four Rust processes, each owning the work whose inputs it already holds:
  1. `frigate-stream serve`: the front door on 5000/8971 (web UI, auth gate, proxying, media files, TLS, HLS VOD)
  2. `frigate-stream session`: one ingest per camera fanned out to detect, record, live (MSE/WebRTC/RTSP/JSMpeg), audio, transcription, previews and Birdseye
  3. `frigate-detector`: all ML (detection, tracking, object state, embeddings, faces, plates, classification, Whisper) with one ORT environment and one CUDA context per GPU
  4. `frigate-core` (new): the control plane: config, SQLite, API, MQTT/WebSocket/WebPush, events, recording and review bookkeeping, GenAI, ONVIF, supervision
- Nothing a user or Home Assistant sees changes: the HTTP and WebSocket APIs (`docs/static/frigate-api.yaml`, auth levels included), MQTT topics and payloads, the config file format and its migrations, the database schema (existing and stock Frigate databases upgrade in place) and the web UI
- Avoid: duplicate runtimes or CUDA contexts, idle `ffmpeg`, reading a stream twice, heavy dependencies

## Where it stands (2026-12-15)
133 commits on `dev` (merge base 2026-12-05, 1023 files changed; `dev` has 1 commit not merged yet). Python in `frigate/` is 79,622 lines (95,229 on `dev`), Rust is 54,347.

Running processes: `frigate-stream serve`, one `frigate-stream session`, one `frigate-detector`, the Python main process and its multiprocessing metrics manager. No long-running `ffmpeg`.

Done so far, in short:
- Slimmed Python deps, Python 3.14, Debian 13, one FFmpeg 9.1; only amd64/arm64 with AMD or NVIDIA
- `frigate-stream` replaced go2rtc, the per-camera ffmpeg capture, the audio process and nginx; live delay, WebRTC recovery and fast VOD playback tuned
- `frigate-detector` replaced the detector and tracker processes and the ML half of the embeddings process; TensorFlow, LiteRT, onnxruntime, faster-whisper and scipy left the image
- Step 1 fold-in: review and recording bookkeeping are guarded threads in the main process (`ThreadGuard`), `frigate-stream` writes faststart segments with reports and took over JSMpeg, previews and Birdseye; the output, recording and review processes are gone
- Shakedown (14 to 15 Dec): output fixes, ingest isolated from viewers, drifting cameras reconnected, recordings flushed and previews recovered at shutdown
- Real cameras tested clean on 2026-12-13, RTX 4060 included

Baseline for measuring (2026-12-13, 1 camera, before the fold-in, 10 min, `testing-scripts/footprint_baseline.py` run in the container): 26 processes, 42% CPU (main Python 10.6%, session 18.6%, detector 8.1%, embeddings 3.3%), 99 `ffprobe` + 50 `ffmpeg` spawns, API p50/p95 `/review` 7.9/9.3 ms, `/events` 7.7/10.1 ms, `/stats` 2.0/2.6 ms, `/config` 2.6/3.3 ms; anonymous RSS 4352 MB (detector 3074, main Python 418, recording 206, session 151, review 110, second `python3 -m frigate` 102, output 93, embeddings 82, ffmpeg 24, serve 26).

## Next Steps

### 0. Land what is in flight
- **Embeddings maintainer in `frigate-detector`** (uncommitted): `maintainer/`, `embeddings/` and `lpr/` replace the Python embeddings process; `EmbeddingsConfigSync` and `GenAiMaintainer` run as guarded main-process threads. Rust and Python tests, boot check, then delete what nothing uses anymore (`embeddings/maintainer.py`, `embeddings/embeddings.py`, `embeddings/onnx/`, `data_processing/real_time/`, about 4,300 lines; check `data_processing/common/` and the tests that import them) and commit
- `frigate-detector` now writes the sqlite-vec tables in the same `frigate.db` the main process writes (WAL, two writers). Check both sides use a busy timeout; 1.3 settles who owns the database
- Measure once against the baseline on the test host and record the result above

### 1. Main process to Rust (`frigate-core`)
Same method as step 1 and the nginx move: each piece moves to the Rust service that already holds its inputs, Python shrinks every sub-step and always boots, and `serve` already fronts every request so API routes move one at a time. Until 1.5, Python parses the config and sends each Rust service its part, as it does today for outputs and embeddings. Each sub-step ports its Python tests to Rust, records golden fixtures from the Python version where behavior must match (as for the trackers), and gets unit tests plus a boot check; the host is measured at the end of the step, not per sub-step.

**Decisions** (taken unless revisited before the sub-step that needs them)
- `frigate-core` is its own binary in `rust/frigate-core`, started by s6 in place of `python3 -m frigate`. Not inside `serve`, so a control-plane crash can't take down the front door. Config types shared by all binaries go in a `frigate-config` crate once 1.5 starts
- `frigate-core` ends as the only SQLite writer (rusqlite, as the detector uses). The detector sends embeddings to it instead of writing sqlite-vec itself, once 1.3 lands
- The 43 peewee migrations are frozen and the chain ported to SQL, so any older Frigate database (stock included) still upgrades in place
- GenAI is ported, not kept in a Python sidecar: one OpenAI-compatible client covers OpenAI, Azure OpenAI, Ollama and llama.cpp; Gemini gets its own

**1.1 Object state into `frigate-detector`**
- Move `TrackedObjectProcessor`, `CameraState`, `TrackedObject` and `camera/activity_manager.py` (zones, loitering, stationary state, best frame and thumbnails, snapshots, attributes, object counts, camera activity) into the detector's camera threads, which hold the tracks and the frames already
- The detector publishes event start/update/end and camera activity instead of every frame's object list; `EventProcessor`, the dispatcher and review keep their inputs
- `PtzAutoTracker`: its motion math moves with the object state (the detector already estimates PTZ motion); ONVIF calls stay in Python until 1.5
- Done when: events, snapshots, thumbnails and the MQTT `events`/`tracked_object` payloads match fixtures recorded from Python, and main-process CPU drops

**1.2 `frigate-core` skeleton and comms**
- New binary and s6 service next to Python; joins the ZMQ proxy and comms like the other services
- Takes over MQTT, the WebSocket (`serve` proxies `/ws` to core), WebPush, the dispatcher's command handling and `runtime_state`. Python's remaining senders go through the existing inter-process requestor
- Port the fail-closed per-camera WebSocket classifier (`comms/ws.py`) with its tests
- Done when: every MQTT topic and payload over a recorded session matches Python's, and HA works unchanged

**1.3 Bookkeeping and the database**
- Move `EventProcessor`, `TimelineProcessor`, `EventCleanup`, `RecordingMaintainer`, `RecordingCleanup`, `StorageMaintainer`, `ReviewSegmentMaintainer` and `StatsEmitter` into core, each under a restart guard like `ThreadGuard`
- Core owns `frigate.db`: schema check and migrations at start, the detector's embedding writes routed through it. The Python API still reads, and writes only through its own routes until 1.4 moves them
- Done when: `Recordings`, `Event`, `Timeline` and `ReviewSegment` rows over a recorded session match the Python version, and retention and storage cleanup behave the same

**1.4 API, route by route**
- `/auth`, login, users and JWT first (it runs on every request; pbkdf2-hmac hashes must keep verifying), then the hot reads (`/stats`, `/config`, `/events`, `/review`, recordings, media, previews), then the writes
- Shadow mode in `serve`: mirror a moved GET to both backends, compare, log differences and return Python's answer until the route is clean, then switch it
- The contract is `docs/static/frigate-api.yaml` and its auth levels (admin, any, camera, public). The spec generator moves to Rust (from the core's route table) when the last route moves
- Long tail last: chat, classification, exports, debug replay, motion search jobs, notifications
- Done when: e2e specs pass against core alone and Python serves no route

**1.5 Config, supervision and the rest**
- Config in serde + schemars: validation with the same messages, the config migrations in `util/config.py`, profiles, save and validate. `/config/schema.json` must match the pydantic schema (the settings UI is built from it) and `generate_config_translations.py` moves to the Rust schema
- Supervision: core runs `frigate-detector` and holds the session's control socket (today `InferenceServer` and `StreamServer` in Python), plus the watchdog
- GenAI providers, descriptions, summaries and chat with tools; ONVIF and the PTZ commands
- Remove Python from the image: python-build-standalone, the wheels, `frigate/`, `migrations/`, the Python CI jobs
- Done when: the image has no Python, all e2e specs pass, HA works, and the host measurement beats step 0's

**Risks**
- Upstream sync: `api/`, `config/`, `comms/` and `track/` are upstream's busiest code. From 1.4 on, upstream fixes there are ported by hand; merge upstream `dev` before each sub-step while Python still mirrors it
- Exact payloads: HA and third-party clients depend on API and MQTT details nobody wrote down; fixtures and shadow mode are the guard
- The settings UI and translations come from the config schema; a schema that drifts breaks them silently
- Security: auth, sessions, rate limiting, file serving and path handling get a security review when they move

### 2. Full polish and final review
- Review every crate (`frigate-stream`, `frigate-detector`, `frigate-core`, `frigate-whisper`) for correctness and security; fix the findings
- Remove dead code, unused config options and dependencies; latest versions everywhere (`retina` stays pinned to `=0.4.22` for its hidden `Depacketizer`; `ort` on the newest RC)
- Comments trimmed to the non-obvious; docs, `AGENTS.md` and `CLAUDE.md` rewritten for the Rust architecture
- Full runs: Rust tests, web and e2e, the standard, cuda and rocm images built and booted
- 24 h+ soak: latency, RSS, VRAM, camera restarts and network drops; camera samples (SDPs, odd timestamps, H.265, audio codecs) kept as regression fixtures
- Final measurement against the baseline and stock Frigate: image size, idle and active RSS, CPU, VRAM

## Guardrails (`AGENTS.md`)
- Rust: `cargo fmt --check`, `cargo clippy --offline --locked --all-targets -- -D warnings`, `cargo test --offline --locked`; offline crates only; keep `frigate-stream` free of ORT CUDA
- Python, while it lasts: `ruff check`, `ruff format --check`, `mypy`, unittest
- No em dashes in code, docs or comments
- Preserve the HTTP/WS APIs, MQTT topics, UI model states and config migrations; run `generate_api_auth_spec.py` when a route or its auth changes
