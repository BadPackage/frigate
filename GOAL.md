# Frigate Fork Goals (`frigate-core`)

## North Star
- Minimal RAM, VRAM, CPU, image size and dependency footprint
- No Python at run time. Four Rust processes, each owning the work whose inputs it already holds:
  1. `frigate-stream serve`: the front door on 5000/8971 (web UI, auth gate, proxying, media files, TLS, HLS VOD)
  2. `frigate-stream session`: one ingest per camera fanned out to detect, record, live (MSE/WebRTC/RTSP/JSMpeg), audio, transcription, previews and Birdseye
  3. `frigate-detector`: all ML (detection, tracking, object state, embeddings, faces, plates, classification, Whisper) with one ORT environment and one CUDA context per GPU
  4. `frigate-core`: the control plane: config, SQLite, API, MQTT/WebSocket/WebPush, events, recording and review bookkeeping, GenAI, ONVIF, supervision
- Nothing a user or Home Assistant sees changes: the HTTP and WebSocket APIs (`docs/static/frigate-api.yaml`, auth levels included), MQTT topics and payloads, the config file format and its migrations, the database schema (existing and stock Frigate databases upgrade in place) and the web UI
- Avoid: duplicate runtimes or CUDA contexts, idle `ffmpeg`, reading a stream twice, heavy dependencies

## Where it stands (2026-12-16)
The Python runtime migration to Rust (`frigate-core` + `frigate-config`) is complete on branch `frigate-core`. Zero Python remains at runtime in `docker/main/Dockerfile`, `docker/cuda/Dockerfile.amd64`, or `docker/rocm/Dockerfile`; `frigate/` and `migrations/` have been removed.

Completed milestones:
- **Step 0**: Removed dead Python embeddings modules and verified SQLite busy timeouts.
- **Step 1.1**: Moved object state (`TrackedObject`, `CameraState`, `CameraActivityManager`, `PtzAutoTracker` motion math) into `rust/frigate-detector/src/state/` with golden parity fixtures.
- **Step 1.2**: Built `rust/frigate-core` with zero-dependency MQTT 3.1.1, Axum WebSocket server (`127.0.0.1:5002`) with Origin checks and fail-closed per-camera classifier, RFC 8291/8292 WebPush, file-locked `runtime_state`, `CoreDispatcher`, and ZMQ `CoreIpcServer`.
- **Step 1.3**: Built `CoreDb` + frozen 43-step SQL migration chain (full schema/index/migratehistory parity with `peewee_migrate`), routed `frigate-detector` embedding/trigger writes through `frigate-core` (read-only SQLite in detector), and ported all 8 guarded bookkeeping workers (`EventProcessor`, `TimelineProcessor`, `EventCleanup`, `ReviewSegmentMaintainer`, `RecordingMaintainer`, `RecordingCleanup`, `StorageMaintainer`, `StatsEmitter`) with golden parity fixtures.
- **Step 1.4**: Implemented the full Axum HTTP API (`127.0.0.1:5003`, 16 sub-routers, 193 routes matching `docs/static/frigate-api.yaml`), PBKDF2-HMAC-SHA256 (`aws-lc-rs`), HS256 JWT + sliding cookie refresh, `trusted_proxies`, rate limiting, CSRF, URI-level media RBAC, canonical Rust `ROUTE_SPECS` OpenAPI verifier, and shadow-mode/cutover routing in `frigate-stream serve`.
- **Step 1.5**: Added shared `rust/frigate-config` crate (`serde` + `serde-saphyr` + `schemars` Draft 2020-12 schema, 11-step config migrations, atomic YAML editing, `ProfileManager`, `http-settings`, config translations), native Rust GenAI (OpenAI/Azure/Ollama/llama.cpp + Gemini with vision, JSON schema, and chat tools), native ONVIF SOAP 1.2 PTZ controller, `frigate-detector` + `frigate-stream` supervision + watchdogs, `safe-sentinel`, runtime file ownership alignment, s6/Dockerfile/CI cutover, and removal of the Python runtime.
- **Step 2 (code polish)**: Audited all 5 Rust crates (`frigate-config`, `frigate-core`, `frigate-detector`, `frigate-stream`, `frigate-whisper`) for security and dead code, hardened subprocess input validation, removed hybrid Python bridge scaffolding, and rewrote `AGENTS.md` (and symlinked `CLAUDE.md`) for the pure-Rust workspace.
- **Step 2 (review fixes)**: Fixed two code reviews' findings plus cross-service wiring: stream and detector startup payloads now parse in their own crates (tested), detection bus proxy, `core_comms` handles `[topic, payload]` requests, audio activity events, event metadata on the bus, `/config` shaped like Python's `model_dump`, global-to-camera config inheritance, Python defaults (auth on, detect off), classification training, recording retention and safe mode on parse errors. Dependencies upgraded (tokenizers 1.0, schemars 1.2, rusqlite 0.44, serde-saphyr 3, walkdir 3).

Not ported yet (endpoints return 501 or a no-op instead of fake success):
- GenAI description generation (review descriptions and summaries, object descriptions, GenAI embeddings and transcription)
- PTZ autotracking actions from `frigate-detector` (received, not executed)
- LPR `reprocess_plate` in `frigate-detector` (still a stub)

Baseline for measuring (2026-12-13, 1 camera, before the fold-in, 10 min, `testing-scripts/footprint_baseline.py` run in the container): 26 processes, 42% CPU (main Python 10.6%, session 18.6%, detector 8.1%, embeddings 3.3%), 99 `ffprobe` + 50 `ffmpeg` spawns, API p50/p95 `/review` 7.9/9.3 ms, `/events` 7.7/10.1 ms, `/stats` 2.0/2.6 ms, `/config` 2.6/3.3 ms; anonymous RSS 4352 MB (detector 3074, main Python 418, recording 206, session 151, review 110, second `python3 -m frigate` 102, output 93, embeddings 82, ffmpeg 24, serve 26).

## Remaining Host Validation
- Build and boot the `standard`, `cuda`, and `rocm` container images on the target host and verify Home Assistant integration and E2E suites.
- Check that Whisper and semantic search load their real `tokenizer.json` files with tokenizers 1.0 (`convert` feature).
- Run a 24 h+ soak test measuring latency, RSS, VRAM, camera restarts, and network drops against the 2026-12-13 baseline and stock Frigate.

## Guardrails (`AGENTS.md`)
- Rust: `cargo fmt --check`, `cargo clippy --offline --locked --all-targets -- -D warnings`, `cargo test --offline --locked`; offline crates only; keep `frigate-stream` free of ORT CUDA; `retina = "=0.4.22"`; `ort = "=2.0.0-rc.15"`
- No em dashes in code, docs or comments
- Preserve the HTTP/WS APIs, MQTT topics, UI model states and config migrations; run `cargo run --offline --locked -p frigate-core -- openapi-spec --check ../docs/static/frigate-api.yaml` when a route or its auth changes
