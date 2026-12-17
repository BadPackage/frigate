# Agent Instructions for Frigate NVR

This document provides coding guidelines and best practices for contributing to Frigate NVR, a complete and local NVR designed for Home Assistant with AI object detection.

## Project Overview

Frigate NVR runs a pure-Rust runtime with zero Python in the container image:

- **Rust workspace** (`rust/`):
  - `frigate-config`: shared configuration types (`serde` + `serde-saphyr`), Draft 2020-12 JSON Schema (`schemars`), 11-step config migrations, atomic YAML editing, `ProfileManager`, `http-settings`, and config translation generation.
  - `frigate-core`: the control plane (config, SQLite + 43 frozen SQL migrations, Axum HTTP API on `127.0.0.1:5003`, WebSocket hub on `127.0.0.1:5002`, MQTT 3.1.1, RFC 8291/8292 WebPush, event/timeline/review/recording/storage/stats bookkeeping, GenAI OpenAI/Gemini clients, ONVIF SOAP 1.2 PTZ controller, and `frigate-detector` + `frigate-stream` supervision).
  - `frigate-detector`: all ML inference (object detection, tracking, object state + PTZ auto-tracker math, embeddings, face recognition, LPR, classification, Whisper/audio) sharing one ONNX Runtime environment and one GPU context per device.
  - `frigate-stream`: HTTP front door (`frigate-stream serve` on 5000/8971: web UI, auth gate, proxying, media files, TLS, HLS VOD) and per-camera ingest (`frigate-stream session`: RTSP/FFmpeg ingest fanned out to detect, record, live MSE/WebRTC/RTSP/JSMpeg, audio, transcription, previews, and Birdseye).
  - `frigate-whisper`: native ONNX Whisper/Zipformer speech transcription library.
- **Frontend** (`web/`): React with TypeScript, Vite, TailwindCSS.
- **Focus**: Minimal RAM, VRAM, CPU, image size, and dependency footprint while keeping HTTP/WS APIs (`docs/static/frigate-api.yaml`), MQTT topics/payloads, SQLite schema, config format/migrations, and the Web UI compatible with upstream Frigate and Home Assistant.

## Code Review Guidelines

When reviewing code, do NOT comment on:

- Missing imports - Static analysis tooling catches these
- Code formatting - `rustfmt` (Rust) and Prettier (TypeScript/React) handle formatting
- Minor style inconsistencies already enforced by linters

## Rust Backend Standards

### Workspace Rules and Guardrails

- **Formatting**: `cd rust && cargo fmt --check`
- **Linting**: `cd rust && cargo clippy --offline --locked --all-targets -- -D warnings`
- **Testing**: `cd rust && cargo test --offline --locked`
- **Offline locked builds**: Keep `Cargo.lock` consistent; do not add unnecessary dependencies.
- **Pinned versions**:
  - `retina` stays pinned to `=0.4.22` (for its hidden `Depacketizer`).
  - `ort` stays pinned to `=2.0.0-rc.15`.
  - Keep `frigate-stream` free of ORT CUDA features.
- **SQLite ownership**: `frigate-core` is the single SQLite writer (`rust/frigate-core/src/db/`). `frigate-detector` opens SQLite read-only and sends embedding/trigger writes to `frigate-core` over ZMQ (`ipc:///tmp/cache/core_comms`).
- **Language**: American English for all code, comments, and documentation.
- **Punctuation**: Do not use em dashes in documentation, comments, or strings; reword with standard punctuation (commas, colons, parentheses, or separate sentences).

### Logging and Error Handling

- Use the crate logging macros (`debug!`, `info!`, `warning!`, `error!`) without trailing periods and never log secrets, tokens, or passwords.
- Redact credentials in RTSP/HTTP URLs before logging or returning diagnostics.
- Never block Tokio worker threads with synchronous I/O, FFmpeg/ffprobe subprocesses, or blocking HTTP requests (use `tokio::task::spawn_blocking` or dedicated guarded threads).
- Validate user-supplied paths, filenames, and stream URLs before touching the filesystem or spawning subprocesses (reject `..`, path separators, NUL bytes, leading `-` flags, and disallowed schemes).

### OpenAPI Spec and Route Auth

- Every HTTP endpoint in `rust/frigate-core/src/api/` must be registered in the canonical `ROUTE_SPECS` table in `rust/frigate-core/src/api/openapi.rs` with its auth level (`admin`, `any`, `camera`, or `public`).
- Never edit `docs/static/frigate-api.yaml` by hand. After adding, changing, or removing an endpoint or its auth level, verify or regenerate it with:

```bash
cd rust
cargo run --offline --locked -p frigate-core -- openapi-spec --check ../docs/static/frigate-api.yaml
cargo run --offline --locked -p frigate-core -- openapi-spec ../docs/static/frigate-api.yaml
```

### WebSocket Broadcasts

Outbound WebSocket broadcasts go through a per-recipient classifier in `rust/frigate-core/src/ws/classifier.rs` that enforces camera-level access. **The classifier is fail-closed: any topic it does not recognize is dropped for every client.** New outbound topics must be classified there or they will silently disappear.

### Config Schema and Translations

- Shared config structs live in `rust/frigate-config/src/types.rs` (`#[derive(JsonSchema)]`).
- `/config/schema.json` is generated in `rust/frigate-config/src/schema.rs` (Draft 2020-12 with `$defs`).
- Config UI translations (`web/public/locales/en/config/{global,cameras}.json`) can be checked or regenerated via:

```bash
cd rust
cargo run --offline --locked -p frigate-core -- config-translations --check ../web/public/locales/en/config
```

## Frontend (React/TypeScript) Standards

### Internationalization (i18n)

- **User-facing strings**: Never write them directly in components; all UI text goes through react-i18next so it can be translated.
- **Always use react-i18next**: Import and use the `t()` function.

  ```tsx
  import { useTranslation } from "react-i18next";

  function MyComponent() {
    const { t } = useTranslation(["views/live"]);
    return <div>{t("camera_not_found")}</div>;
  }
  ```

- **Translation Files**: Add English strings to the appropriate json files in `web/public/locales/en`.
- **Namespaces**: Organize translations by feature/view (e.g., `views/live`, `common`, `views/system`).

### Code Quality

- **Linting**: ESLint (see `web/eslint.config.js`)
- **Formatting**: Prettier with Tailwind CSS plugin
- **Type Safety**: TypeScript strict mode enabled

### Component Patterns

- **UI Components**: Use Radix UI primitives (in `web/src/components/ui/`)
- **Styling**: TailwindCSS with `cn()` utility for class merging
- **State Management**: React hooks (`useState`, `useEffect`, `useCallback`, `useMemo`)
- **Data Fetching**: Custom hooks with proper loading and error states

### ESLint Rules

Key rules enforced:

- `react-hooks/rules-of-hooks`: error
- `react-hooks/exhaustive-deps`: error
- `no-console`: error (use proper logging or remove)
- `@typescript-eslint/no-explicit-any`: warn (always use proper types instead of `any`)
- Unused variables must be prefixed with `_`
- Comma dangles required for multiline objects/arrays

## Development Commands

### Rust Backend (from `rust/` directory)

```bash
# Check formatting
cargo fmt --check

# Apply formatting
cargo fmt

# Run clippy across all targets
cargo clippy --offline --locked --all-targets -- -D warnings

# Run all workspace tests
cargo test --offline --locked

# Verify OpenAPI auth spec matches docs/static/frigate-api.yaml
cargo run --offline --locked -p frigate-core -- openapi-spec --check ../docs/static/frigate-api.yaml
```

### Frontend (from `web/` directory)

```bash
# Start dev server (AI agents should never run this directly unless asked)
npm run dev

# Build for production
npm run build

# Run linter
npm run lint

# Fix linting issues
npm run lint:fix

# Format code
npm run prettier:write

# E2E: build the app and run all tests
npm run e2e:build && npm run e2e

# Extract i18n keys from source into locale files
npm run i18n:extract
npm run i18n:extract:ci
```

### Docker Development

AI agents should never run these commands directly unless instructed.

```bash
# Build local image
make local

# Build debug image
make debug
```

## Directory Structure

- Rust workspace: `rust/`
  - `rust/frigate-config/` - Shared config parsing, migrations, schema, profiles, YAML editing
  - `rust/frigate-core/` - Control plane, SQLite + migrations, HTTP API, MQTT/WS/WebPush, bookkeeping, GenAI, ONVIF, supervision
  - `rust/frigate-detector/` - ML detection, tracking, object state, embeddings, faces, LPR, classification
  - `rust/frigate-stream/` - HTTP front door (`serve`), HLS VOD, per-camera ingest (`session`), WebRTC/MSE/RTSP/JSMpeg
  - `rust/frigate-whisper/` - Native Whisper/Zipformer transcription
- Frontend code: `web/`
- Dockerfiles and s6 rootfs: `docker/`
- Documentation and OpenAPI spec: `docs/`

## Additional Resources

- Documentation: https://docs.frigate.video
- Main Repository: https://github.com/blakeblackshear/frigate
- Home Assistant Integration: https://github.com/blakeblackshear/frigate-hass-integration
