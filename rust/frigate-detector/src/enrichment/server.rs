use std::io::ErrorKind;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;

use super::protocol::{
    FrameError, MAX_PAYLOAD_BYTES, Request, ResponseHeader, TensorSpec, read_exact_retry,
    read_header_bytes, total_tensor_bytes, write_frame,
};
use super::registry::EnrichmentRegistry;
use crate::error;
use crate::whisper::{WhisperSegmentsRequest, WhisperWavRequest};

type Response = (ResponseHeader, Vec<u8>);

/// Ends a connection, first telling the client why when there is a reason.
/// Used when the stream can no longer be trusted to be at a frame boundary.
struct Close(Option<String>);

fn error_response(error: String) -> Response {
    (ResponseHeader::Error { ok: false, error }, Vec::new())
}

fn respond<T>(result: Result<T, String>, ok: impl FnOnce(T) -> ResponseHeader) -> Response {
    match result {
        Ok(value) => (ok(value), Vec::new()),
        Err(error) => error_response(error),
    }
}

fn respond_tensors(result: Result<(Vec<TensorSpec>, Vec<u8>), String>) -> Response {
    match result {
        Ok((outputs, payload)) => (ResponseHeader::Run { ok: true, outputs }, payload),
        Err(error) => error_response(error),
    }
}

fn read_payload(stream: &mut UnixStream, len: usize, what: &str) -> Result<Vec<u8>, Close> {
    if len > MAX_PAYLOAD_BYTES {
        return Err(Close(Some(format!(
            "{what} payload size {len} exceeds maximum of {MAX_PAYLOAD_BYTES} bytes"
        ))));
    }

    let mut payload = vec![0u8; len];
    if len > 0 {
        read_exact_retry(stream, &mut payload).map_err(|_| Close(None))?;
    }
    Ok(payload)
}

fn non_empty_or(value: Option<String>, default: &str) -> String {
    value
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| default.to_string())
}

fn dispatch(
    stream: &mut UnixStream,
    registry: &EnrichmentRegistry,
    request: Request,
) -> Result<Response, Close> {
    let response = match request {
        Request::Ping => (ResponseHeader::Ok { ok: true }, Vec::new()),
        Request::LoadModel {
            path,
            device,
            model_type,
        } => respond(
            registry.store.load_model(
                path,
                device.unwrap_or_default(),
                model_type.unwrap_or_default(),
            ),
            |result| ResponseHeader::LoadModel { ok: true, result },
        ),
        Request::Run { model_id, inputs } => {
            let len = total_tensor_bytes(&inputs).map_err(|e| Close(Some(e)))?;
            let payload = read_payload(stream, len, "tensor")?;
            respond_tensors(registry.store.run(model_id, &inputs, &payload))
        }
        Request::UnloadModel { model_id } => {
            registry.unload_model(model_id);
            (ResponseHeader::Ok { ok: true }, Vec::new())
        }
        Request::LoadedDevices => (
            ResponseHeader::LoadedDevices {
                ok: true,
                models: registry.store.loaded_devices(),
            },
            Vec::new(),
        ),
        Request::SemanticLoad {
            kind,
            model_path,
            device,
            tokenizer_path,
            preprocessor_config_path,
        } => respond(
            registry.semantic.load(
                kind,
                model_path,
                device.unwrap_or_default(),
                tokenizer_path,
                preprocessor_config_path,
            ),
            |loaded| ResponseHeader::SemanticLoad {
                ok: true,
                model_id: loaded.model_id,
                device: loaded.device,
            },
        ),
        Request::SemanticEmbedText { model_id, texts } => {
            respond_tensors(registry.semantic.embed_text(model_id, texts))
        }
        Request::SemanticEmbedImages { model_id, lengths } => {
            let len = lengths
                .iter()
                .try_fold(0usize, |acc, &len| acc.checked_add(len))
                .ok_or_else(|| Close(Some("image payload size overflowed".to_string())))?;
            let payload = read_payload(stream, len, "image")?;
            respond_tensors(registry.semantic.embed_images(model_id, &lengths, &payload))
        }
        Request::FaceConfigure(params) => respond(registry.face.configure(params), |result| {
            ResponseHeader::FaceConfigure { ok: true, result }
        }),
        Request::FaceProcessShm(params) => {
            let raw_rgb = read_payload(stream, params.raw_rgb_bytes, "raw RGB")?;
            match registry.face.process_shm(params, &raw_rgb) {
                Ok((result, crop)) => (ResponseHeader::FaceProcessShm { ok: true, result }, crop),
                Err(error) => error_response(error),
            }
        }
        Request::FaceRecognize {
            image_bytes,
            threshold,
        } => {
            let image = read_payload(stream, image_bytes, "image")?;
            respond(registry.face.recognize(&image, threshold), |result| {
                ResponseHeader::FaceMatch { ok: true, result }
            })
        }
        Request::FaceDetectCrop {
            image_bytes,
            threshold,
        } => {
            let image = read_payload(stream, image_bytes, "image")?;
            respond(registry.face.detect_crop(&image, threshold), |result| {
                ResponseHeader::FaceDetectCrop { ok: true, result }
            })
        }
        Request::FaceReprocess {
            image_path,
            threshold,
        } => respond(registry.face.reprocess(&image_path, threshold), |result| {
            ResponseHeader::FaceMatch { ok: true, result }
        }),
        Request::FaceClearGallery => {
            registry.face.clear_gallery();
            (ResponseHeader::Ok { ok: true }, Vec::new())
        }
        Request::ClassifyLoad(params) => respond(registry.classify.load(params), |result| {
            ResponseHeader::ClassifyLoad { ok: true, result }
        }),
        Request::ClassifyUnload { name } => {
            registry.classify.unload(&name);
            (ResponseHeader::Ok { ok: true }, Vec::new())
        }
        Request::ClassifyPredict(params) => {
            let raw_rgb = read_payload(stream, params.raw_rgb_bytes, "raw RGB")?;
            respond(registry.classify.predict(params, &raw_rgb), |result| {
                ResponseHeader::ClassifyPredict { ok: true, result }
            })
        }
        Request::ClassifyTrain(params) => respond(registry.classify.train(params), |result| {
            ResponseHeader::ClassifyTrain { ok: true, result }
        }),
        Request::WhisperTranscribeWav {
            language,
            device,
            model_size,
            model_dir,
            wav_bytes,
        } => {
            let wav = read_payload(stream, wav_bytes, "WAV")?;
            let device = non_empty_or(device, "AUTO");
            let model_size = non_empty_or(model_size, "small");
            respond(
                registry.whisper.transcribe_wav(WhisperWavRequest {
                    wav: &wav,
                    language: language.as_deref(),
                    device: &device,
                    model_size: &model_size,
                    model_dir: model_dir.as_deref(),
                }),
                |result| ResponseHeader::WhisperTranscribeWav { ok: true, result },
            )
        }
        Request::WhisperTranscribeSegments {
            prompt,
            language,
            device,
            model_size,
            model_dir,
            audio_bytes,
        } => {
            let payload = read_payload(stream, audio_bytes, "audio")?;
            if !audio_bytes.is_multiple_of(4) {
                return Ok(error_response(format!(
                    "invalid audio payload size {audio_bytes}: must be a multiple of 4 bytes"
                )));
            }

            let audio: Vec<f32> = payload
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            let prompt = prompt.unwrap_or_default();
            let device = non_empty_or(device, "AUTO");
            let model_size = non_empty_or(model_size, "auto");
            respond(
                registry
                    .whisper
                    .transcribe_segments(WhisperSegmentsRequest {
                        audio: &audio,
                        prompt: &prompt,
                        language: language.as_deref(),
                        device: &device,
                        model_size: &model_size,
                        model_dir: model_dir.as_deref(),
                    }),
                |result| ResponseHeader::WhisperTranscribeSegments { ok: true, result },
            )
        }
        Request::StateCurrentFrame {
            camera,
            draw_options,
        } => match registry.state.current_frame(&camera, &draw_options) {
            Some((img, frame_time)) => {
                let bytes = img.data.len();
                (
                    ResponseHeader::StateCurrentFrame {
                        ok: true,
                        found: true,
                        frame_time,
                        width: img.width,
                        height: img.height,
                        channels: img.channels,
                        bytes,
                    },
                    img.data,
                )
            }
            None => (
                ResponseHeader::StateCurrentFrame {
                    ok: true,
                    found: false,
                    frame_time: 0.0,
                    width: 0,
                    height: 0,
                    channels: 0,
                    bytes: 0,
                },
                Vec::new(),
            ),
        },
        Request::StateCurrentFrameTime { camera } => (
            ResponseHeader::StateCurrentFrameTime {
                ok: true,
                frame_time: registry.state.current_frame_time(&camera),
            },
            Vec::new(),
        ),
        Request::StateEventSnapshot {
            event_id,
            ext,
            timestamp,
            bounding_box,
            crop,
            height,
            quality,
        } => match registry.state.event_snapshot(
            &event_id,
            &ext,
            timestamp,
            bounding_box,
            crop,
            height,
            quality,
        ) {
            Some((camera, data, frame_time)) => {
                let bytes = data.len();
                (
                    ResponseHeader::StateEventSnapshot {
                        ok: true,
                        found: true,
                        camera: Some(camera),
                        frame_time,
                        bytes,
                    },
                    data,
                )
            }
            None => (
                ResponseHeader::StateEventSnapshot {
                    ok: true,
                    found: false,
                    camera: None,
                    frame_time: 0.0,
                    bytes: 0,
                },
                Vec::new(),
            ),
        },
        Request::StateEventThumbnail { event_id, ext } => {
            match registry.state.event_thumbnail(&event_id, &ext) {
                Some((camera, data)) => {
                    let bytes = data.len();
                    (
                        ResponseHeader::StateEventBinary {
                            ok: true,
                            found: true,
                            camera: Some(camera),
                            bytes,
                        },
                        data,
                    )
                }
                None => (
                    ResponseHeader::StateEventBinary {
                        ok: true,
                        found: false,
                        camera: None,
                        bytes: 0,
                    },
                    Vec::new(),
                ),
            }
        }
        Request::StateEventCleanWebp { event_id } => {
            match registry.state.event_clean_webp(&event_id) {
                Some((camera, data)) => {
                    let bytes = data.len();
                    (
                        ResponseHeader::StateEventBinary {
                            ok: true,
                            found: true,
                            camera: Some(camera),
                            bytes,
                        },
                        data,
                    )
                }
                None => (
                    ResponseHeader::StateEventBinary {
                        ok: true,
                        found: false,
                        camera: None,
                        bytes: 0,
                    },
                    Vec::new(),
                ),
            }
        }
        Request::StateHasTrackedObject { event_id } => (
            ResponseHeader::StateHasTrackedObject {
                ok: true,
                camera: registry.state.has_tracked_object(&event_id),
            },
            Vec::new(),
        ),
        Request::StateLiveObjects { camera } => match registry.state.live_objects(&camera) {
            Some((frame_time, objects)) => (
                ResponseHeader::StateLiveObjects {
                    ok: true,
                    found: true,
                    frame_time,
                    objects,
                },
                Vec::new(),
            ),
            None => (
                ResponseHeader::StateLiveObjects {
                    ok: true,
                    found: false,
                    frame_time: 0.0,
                    objects: Vec::new(),
                },
                Vec::new(),
            ),
        },
    };

    Ok(response)
}

fn send_response(stream: &mut UnixStream, (header, payload): &Response) -> bool {
    let Ok(json) = serde_json::to_vec(header) else {
        return false;
    };
    write_frame(stream, &json, payload).is_ok()
}

fn send_error(stream: &mut UnixStream, message: String) {
    let _ = send_response(stream, &error_response(message));
}

fn serve_connection(mut stream: UnixStream, registry: Arc<EnrichmentRegistry>) {
    loop {
        let header_bytes = match read_header_bytes(&mut stream) {
            Ok(Some(bytes)) => bytes,
            Ok(None) => break,
            Err(FrameError::Protocol(msg)) => {
                send_error(&mut stream, msg);
                break;
            }
            Err(FrameError::Fatal) => break,
        };

        let request: Request = match serde_json::from_slice(&header_bytes) {
            Ok(req) => req,
            Err(e) => {
                // Stream framing may be desynchronized if the client sent a
                // payload after a malformed header, so reply and close.
                send_error(&mut stream, format!("invalid request: {e}"));
                break;
            }
        };

        match dispatch(&mut stream, &registry, request) {
            Ok(response) => {
                if !send_response(&mut stream, &response) {
                    break;
                }
            }
            Err(Close(reason)) => {
                if let Some(msg) = reason {
                    send_error(&mut stream, msg);
                }
                break;
            }
        }
    }
}

pub struct EnrichmentServer {
    path: PathBuf,
    stop: Arc<AtomicBool>,
    accept_thread: Option<JoinHandle<()>>,
}

impl EnrichmentServer {
    /// Remove any stale socket file, bind `path`, and spawn the accept loop.
    pub fn start(path: PathBuf, registry: Arc<EnrichmentRegistry>) -> Result<Self, String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "can't create enrichment socket directory {}: {e}",
                    parent.display()
                )
            })?;
        }

        if std::fs::symlink_metadata(&path).is_ok() {
            let _ = std::fs::remove_file(&path);
        }

        let listener = UnixListener::bind(&path)
            .map_err(|e| format!("can't bind enrichment socket {}: {e}", path.display()))?;

        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = stop.clone();
        let accept_thread = std::thread::Builder::new()
            .name("enrichment:accept".to_string())
            .spawn(move || {
                for incoming in listener.incoming() {
                    if stop_flag.load(Ordering::Acquire) {
                        break;
                    }

                    match incoming {
                        Ok(stream) => {
                            let conn_registry = registry.clone();
                            if let Err(e) = std::thread::Builder::new()
                                .name("enrichment:conn".to_string())
                                .spawn(move || serve_connection(stream, conn_registry))
                            {
                                error!("Failed to spawn enrichment connection thread: {e}");
                            }
                        }
                        Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                        Err(e) => {
                            if !stop_flag.load(Ordering::Acquire) {
                                error!("Enrichment socket accept error: {e}");
                            }
                            break;
                        }
                    }
                }
            })
            .map_err(|e| format!("can't start enrichment accept thread: {e}"))?;

        Ok(Self {
            path,
            stop,
            accept_thread: Some(accept_thread),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Stop accepting new connections and remove the socket file.
    pub fn shutdown(&mut self) {
        if !self.stop.swap(true, Ordering::AcqRel) {
            // Wake the blocking accept() call so the accept thread exits promptly.
            let _ = UnixStream::connect(&self.path);
        }

        if let Some(handle) = self.accept_thread.take() {
            let _ = handle.join();
        }

        let _ = std::fs::remove_file(&self.path);
    }
}

impl Drop for EnrichmentServer {
    fn drop(&mut self) {
        self.shutdown();
    }
}
