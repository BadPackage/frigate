//! Socket-level tests of the enrichment RPC server over a mock session backend
//! and a mock Whisper backend, so no ONNX Runtime library is needed.

mod native;
mod rpc;
mod whisper;

use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};

use serde_json::Value;

use super::protocol::{IoMeta, TensorSpec, read_exact_retry, read_header_bytes, write_frame};
use super::registry::EnrichmentRegistry;
use super::store::{LoadedSession, SessionBackend};
use super::tensor::{Dtype, NativeInput, NativeOutput, validate_tensor_bytes};
use crate::whisper::{
    WhisperBackend, WhisperSegmentsRequest, WhisperSegmentsResult, WhisperWavRequest,
    WhisperWavResult,
};

fn temp_socket(name: &str) -> (PathBuf, PathBuf) {
    let dir =
        std::env::temp_dir().join(format!("frigate-enrichment-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let sock = dir.join("enrichment.sock");
    (dir, sock)
}

fn rpc_call(stream: &mut UnixStream, header: &Value, payload: &[u8]) -> (Value, Vec<u8>) {
    let json_bytes = serde_json::to_vec(header).unwrap();
    write_frame(stream, &json_bytes, payload).unwrap();

    let resp_header_bytes = read_header_bytes(stream).unwrap().unwrap();
    let resp_header: Value = serde_json::from_slice(&resp_header_bytes).unwrap();

    let op = header.get("op").and_then(Value::as_str);
    let payload_len: usize = if matches!(
        op,
        Some("run" | "semantic_embed_text" | "semantic_embed_images")
    ) {
        resp_header
            .get("outputs")
            .and_then(Value::as_array)
            .map(|outputs| {
                outputs
                    .iter()
                    .map(|o| o["bytes"].as_u64().unwrap() as usize)
                    .sum()
            })
            .unwrap_or(0)
    } else if op == Some("face_process_shm") {
        resp_header
            .get("crop_bytes")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize
    } else {
        0
    };

    let mut resp_payload = vec![0u8; payload_len];
    if payload_len > 0 {
        read_exact_retry(stream, &mut resp_payload).unwrap();
    }

    (resp_header, resp_payload)
}

struct MockWhisperBackend;

impl WhisperBackend for MockWhisperBackend {
    fn transcribe_wav(&self, req: WhisperWavRequest<'_>) -> Result<WhisperWavResult, String> {
        let samples = frigate_whisper::decode_wav_pcm16(req.wav)?;
        let use_cuda =
            req.device.eq_ignore_ascii_case("GPU") || req.device.eq_ignore_ascii_case("CUDA");
        let size = crate::whisper::resolve_model_size(req.model_size, use_cuda)?;
        let language = match req.language {
            Some(code) if !code.is_empty() && !code.eq_ignore_ascii_case("auto") => {
                code.to_string()
            }
            _ => "en".to_string(),
        };
        let dir_suffix = req
            .model_dir
            .map(|p| format!(" dir={}", p.display()))
            .unwrap_or_default();
        Ok(WhisperWavResult {
            text: format!("wav {} samples{dir_suffix}", samples.len()),
            language,
            device: crate::whisper::device_label(use_cuda).to_string(),
            model_size: size.as_str().to_string(),
        })
    }

    fn transcribe_segments(
        &self,
        req: WhisperSegmentsRequest<'_>,
    ) -> Result<WhisperSegmentsResult, String> {
        let use_cuda =
            req.device.eq_ignore_ascii_case("GPU") || req.device.eq_ignore_ascii_case("CUDA");
        let size = crate::whisper::resolve_model_size(req.model_size, use_cuda)?;
        let language = match req.language {
            Some(code) if !code.is_empty() && !code.eq_ignore_ascii_case("auto") => {
                code.to_string()
            }
            _ => "en".to_string(),
        };
        let word = if req.prompt.is_empty() {
            format!(" samples={}", req.audio.len())
        } else {
            format!(" {}:{}", req.prompt, req.audio.len())
        };
        Ok(WhisperSegmentsResult {
            language,
            device: crate::whisper::device_label(use_cuda).to_string(),
            model_size: size.as_str().to_string(),
            segments: vec![frigate_whisper::Segment {
                end: 1.5,
                no_speech_prob: 0.05,
                words: vec![(0.25, 1.5, word)],
            }],
        })
    }
}

/// A registry over `backend` and the mock Whisper backend.
fn mock_registry(backend: MockBackend, shm_dir: PathBuf) -> Arc<EnrichmentRegistry> {
    Arc::new(EnrichmentRegistry::from_backend(
        backend,
        shm_dir,
        Arc::new(MockWhisperBackend),
    ))
}

struct MockSession {
    dropped: Arc<AtomicBool>,
    model_type: String,
}

impl Drop for MockSession {
    fn drop(&mut self) {
        self.dropped.store(true, Ordering::Release);
    }
}

struct MockBackend {
    load_count: Arc<AtomicUsize>,
    dropped_flags: Arc<Mutex<Vec<Arc<AtomicBool>>>>,
    slow_path: Option<(PathBuf, Arc<Barrier>, Arc<Barrier>)>,
}

impl MockBackend {
    fn new() -> Self {
        Self {
            load_count: Arc::new(AtomicUsize::new(0)),
            dropped_flags: Arc::new(Mutex::new(Vec::new())),
            slow_path: None,
        }
    }
}

impl SessionBackend<MockSession> for MockBackend {
    fn load(
        &self,
        path: &Path,
        device: &str,
        model_type: &str,
    ) -> Result<LoadedSession<MockSession>, String> {
        if let Some((ref slow, ref entered, ref release)) = self.slow_path
            && path == slow
        {
            entered.wait();
            release.wait();
        }

        if path == Path::new("/missing.onnx") {
            return Err("model file not found: /missing.onnx".to_string());
        }

        self.load_count.fetch_add(1, Ordering::Relaxed);
        let dropped = Arc::new(AtomicBool::new(false));
        self.dropped_flags.lock().unwrap().push(dropped.clone());

        let label = match device {
            "CPU" => "CPU",
            "OpenVINO" => "OpenVINO",
            "Tensorrt" => "TensorRT",
            _ => "CUDA",
        };

        let inputs = match model_type {
            "jina_v1" => vec![
                IoMeta {
                    name: "input_ids".to_string(),
                    dtype: "i64".to_string(),
                    shape: vec![None, None],
                },
                IoMeta {
                    name: "attention_mask".to_string(),
                    dtype: "i64".to_string(),
                    shape: vec![None, None],
                },
            ],
            _ => vec![IoMeta {
                name: "input".to_string(),
                dtype: "f32".to_string(),
                shape: vec![None, Some(4)],
            }],
        };

        Ok(LoadedSession {
            session: MockSession {
                dropped,
                model_type: model_type.to_string(),
            },
            device: label.to_string(),
            inputs,
            outputs: vec![IoMeta {
                name: "output".to_string(),
                dtype: "f32".to_string(),
                shape: vec![None, Some(4)],
            }],
        })
    }

    fn run(
        &self,
        _session: &mut MockSession,
        inputs: &[TensorSpec],
        payload: &[u8],
    ) -> Result<(Vec<TensorSpec>, Vec<u8>), String> {
        // Validate inputs and echo each f32 doubled to test payload round-trip.
        let mut offset = 0usize;
        let mut out_specs = Vec::new();
        let mut out_bytes = Vec::new();

        for spec in inputs {
            let raw = &payload[offset..offset + spec.bytes];
            offset += spec.bytes;
            let dtype = validate_tensor_bytes(spec, raw)?;
            match dtype {
                Dtype::F32 => {
                    for chunk in raw.as_chunks::<4>().0 {
                        let v = f32::from_le_bytes(*chunk);
                        out_bytes.extend_from_slice(&(v * 2.0).to_le_bytes());
                    }
                }
                _ => out_bytes.extend_from_slice(raw),
            }
            out_specs.push(TensorSpec {
                name: format!("out_{}", spec.name),
                dtype: spec.dtype.clone(),
                shape: spec.shape.clone(),
                bytes: spec.bytes,
            });
        }

        Ok((out_specs, out_bytes))
    }

    fn run_native(
        &self,
        session: &mut MockSession,
        inputs: Vec<NativeInput>,
    ) -> Result<Vec<NativeOutput>, String> {
        match session.model_type.as_str() {
            "jina_v1" => {
                let batch = match &inputs[0] {
                    NativeInput::F32 { shape, .. } | NativeInput::I64 { shape, .. } => shape[0],
                };
                Ok(vec![NativeOutput {
                    name: "embeddings".to_string(),
                    shape: vec![batch, 768],
                    data: vec![0.25f32; batch * 768],
                }])
            }
            "jina_v2" => {
                let batch = match &inputs[0] {
                    NativeInput::F32 { shape, .. } | NativeInput::I64 { shape, .. } => shape[0],
                };
                Ok(vec![
                    NativeOutput {
                        name: "o0".to_string(),
                        shape: vec![batch, batch],
                        data: vec![0.0; batch * batch],
                    },
                    NativeOutput {
                        name: "o1".to_string(),
                        shape: vec![batch, batch],
                        data: vec![0.0; batch * batch],
                    },
                    NativeOutput {
                        name: "text".to_string(),
                        shape: vec![batch, 1024],
                        data: vec![0.5f32; batch * 1024],
                    },
                    NativeOutput {
                        name: "vision".to_string(),
                        shape: vec![batch, 1024],
                        data: vec![0.75f32; batch * 1024],
                    },
                ])
            }
            "scrfd" => {
                let sizes: [usize; 3] = crate::face::SCRFD_STRIDES
                    .map(|s| (crate::face::SCRFD_INPUT_SIZE / s).pow(2) * 2);
                let mut outputs = Vec::with_capacity(9);
                for (i, &sz) in sizes.iter().enumerate() {
                    outputs.push(NativeOutput {
                        name: format!("s{i}"),
                        shape: vec![sz, 1],
                        data: vec![0.0f32; sz],
                    });
                }
                for (i, &sz) in sizes.iter().enumerate() {
                    outputs.push(NativeOutput {
                        name: format!("b{i}"),
                        shape: vec![sz, 4],
                        data: vec![0.0f32; sz * 4],
                    });
                }
                for (i, &sz) in sizes.iter().enumerate() {
                    outputs.push(NativeOutput {
                        name: format!("k{i}"),
                        shape: vec![sz, 10],
                        data: vec![0.0f32; sz * 10],
                    });
                }
                let cols = crate::face::SCRFD_INPUT_SIZE / 8;
                let idx = ((320 / 8) * cols + 320 / 8) * 2;
                outputs[0].data[idx] = 0.95;
                for side in 0..4 {
                    outputs[3].data[idx * 4 + side] = 160.0 / 8.0;
                }
                for j in 0..5 {
                    let ox = crate::face::FACE_TEMPLATE[j][0] * (320.0 / 112.0) - 160.0;
                    let oy = crate::face::FACE_TEMPLATE[j][1] * (320.0 / 112.0) - 160.0;
                    outputs[6].data[idx * 10 + j * 2] = ox / 8.0;
                    outputs[6].data[idx * 10 + j * 2 + 1] = oy / 8.0;
                }
                Ok(outputs)
            }
            _ => Ok(vec![NativeOutput {
                name: "emb".to_string(),
                shape: vec![1, 4],
                data: vec![1.0, 0.0, 0.0, 0.0],
            }]),
        }
    }
}
