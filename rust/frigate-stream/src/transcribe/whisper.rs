//! Live transcription with Whisper (model_size large), in place of Python's
//! FasterWhisperASR and whisper_online's OnlineASRProcessor.
//!
//! Like Python, it runs Whisper tiny on the CPU and small on a CUDA GPU,
//! here as onnx-community's ONNX exports on the image's ONNX Runtime, with
//! the Silero VAD faster-whisper ships. The models are downloaded into the
//! model cache at a pinned revision and checked against their digests. They
//! are shared by every camera; a camera keeps its audio buffer and
//! committed words.

pub mod asr;
pub mod mel;
mod online;
pub mod tokenizer;
mod vad;

use std::sync::Arc;

use ort::environment::Environment;
use ort::ep::{self, ExecutionProvider};

use self::asr::{Asr, Files, Segment};
use self::online::{OnlineProcessor, Transcribe};
use super::download::{self, Remote};
use super::{Backend, Transcriber, TranscriptionConfig, Update};
use crate::{info, warning};

struct Model {
    name: &'static str,
    repo: &'static str,
    revision: &'static str,
    encoder: &'static str,
    decoder: &'static str,
}

const TINY: Model = Model {
    name: "tiny",
    repo: "onnx-community/whisper-tiny",
    revision: "ff4177021cc41f7db950912b73ea4fdf7d01d8e7",
    encoder: "6642befb640f950d4a8cbbd17834d59e7e75f575b81ccf213e06b050623ab1dd",
    decoder: "8d20f4157407006e871d63ca0a3c54dddd7db33dfc4ee076960f1f8b2763ce3e",
};

const SMALL: Model = Model {
    name: "small",
    repo: "onnx-community/whisper-small",
    revision: "36050c46d777d46dc4b5f43f6d90574fc38f8732",
    encoder: "b37cd6625dc36f9178ec7539a1876b9680ea26a910097e092be39dc766320c7b",
    decoder: "6ed5e35feaba79ad2e89b368ddc7b4ddaa3c00b4c37a664375d3428a76fecc6a",
};

/// The tokenizer faster-whisper loaded for tiny (both models share it); the
/// onnx-community copy splits runs of spaces differently.
const TOKENIZER_URL: &str =
    "Systran/faster-whisper-tiny/resolve/d90ca5fe260221311c53c58e660288d3deb8d356/tokenizer.json";
const TOKENIZER: &str = "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab";

/// The Silero VAD v6 faster-whisper 1.2.1 ships, under GITHUB_RAW_ENDPOINT.
const VAD_PATH: &str = "SYSTRAN/faster-whisper/v1.2.1/faster_whisper/assets/silero_vad_v6.onnx";
const VAD: &str = "4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2";

/// A committed sentence ends an utterance once this much text came before.
const ENDPOINT_LENGTH: usize = 300;

pub fn backend(
    config: &TranscriptionConfig,
    env: Option<&Environment>,
) -> Result<Arc<dyn Backend>, String> {
    let env = env.ok_or("Whisper needs ONNX Runtime")?;
    let gpu = (config.device == "GPU")
        .then(|| {
            let available = ep::CUDA::is_available().unwrap_or(false);

            if !available {
                warning!(
                    "Whisper was set to run on the GPU, but CUDA isn't available; using the CPU"
                );
            }

            available.then(|| ep::CUDA::default().build().error_on_failure())
        })
        .flatten();
    let model = if gpu.is_some() { &SMALL } else { &TINY };
    let dir = config.model_dir.join("whisper-onnx");
    let endpoint = download::hf_endpoint();
    let file = |name: &str| dir.join(format!("{}-{name}", model.name));
    let hf = |path: &str| {
        format!(
            "{endpoint}/{}/resolve/{}/{path}",
            model.repo, model.revision
        )
    };
    let encoder = file("encoder.onnx");
    let decoder = file("decoder.onnx");
    let tokenizer = dir.join("tokenizer.json");
    let vad = dir.join("silero_vad_v6.onnx");

    download::ensure(&[
        Remote {
            path: encoder.clone(),
            url: hf("onnx/encoder_model.onnx"),
            sha256: Some(model.encoder),
        },
        Remote {
            path: decoder.clone(),
            url: hf("onnx/decoder_model_merged.onnx"),
            sha256: Some(model.decoder),
        },
        Remote {
            path: tokenizer.clone(),
            url: format!("{endpoint}/{TOKENIZER_URL}"),
            sha256: Some(TOKENIZER),
        },
        Remote {
            path: vad.clone(),
            url: format!("{}/{VAD_PATH}", github_raw_endpoint()),
            sha256: Some(VAD),
        },
    ])?;

    let threads = std::thread::available_parallelism().map_or(4, |n| n.get().min(4));
    let asr = Asr::load(
        env,
        &Files {
            encoder: &encoder,
            decoder: &decoder,
            tokenizer: &tokenizer,
            vad: &vad,
        },
        threads,
        gpu.as_ref(),
    )?;
    let language = match config.language.as_str() {
        "" | "auto" => None,
        code => match asr.tokenizer().language(code) {
            Some(id) => Some(id),
            None => {
                warning!("Whisper doesn't know the language '{code}'; detecting it instead");
                None
            }
        },
    };

    info!(
        "Whisper {} is ready on the {}",
        model.name,
        if gpu.is_some() { "GPU" } else { "CPU" }
    );

    Ok(Arc::new(Whisper {
        asr: Arc::new(asr),
        language,
    }))
}

/// GitHub's raw content, or the mirror Frigate's GITHUB_RAW_ENDPOINT names.
fn github_raw_endpoint() -> String {
    std::env::var("GITHUB_RAW_ENDPOINT")
        .ok()
        .filter(|endpoint| !endpoint.is_empty())
        .unwrap_or_else(|| "https://raw.githubusercontent.com".into())
        .trim_end_matches('/')
        .to_string()
}

struct Whisper {
    asr: Arc<Asr>,
    language: Option<u32>,
}

impl Backend for Whisper {
    fn transcriber(&self, _camera: &str, _min_volume: f64) -> Result<Box<dyn Transcriber>, String> {
        Ok(Box::new(WhisperTranscriber {
            asr: CameraAsr {
                asr: self.asr.clone(),
                language: self.language,
            },
            online: OnlineProcessor::default(),
            segments: Vec::new(),
        }))
    }
}

/// The shared model with the camera's language.
struct CameraAsr {
    asr: Arc<Asr>,
    language: Option<u32>,
}

impl Transcribe for CameraAsr {
    fn transcribe(&self, audio: &[f32], prompt: &str) -> Result<Vec<Segment>, String> {
        self.asr.transcribe(audio, prompt, self.language)
    }
}

struct WhisperTranscriber {
    asr: CameraAsr,
    online: OnlineProcessor,
    /// The committed texts of this utterance.
    segments: Vec<String>,
}

impl Transcriber for WhisperTranscriber {
    fn accept(&mut self, chunk: &[i16]) -> Result<Option<Update>, String> {
        let audio: Vec<f32> = chunk.iter().map(|&s| s as f32 / 32768.0).collect();
        self.online.insert_audio_chunk(&audio);
        let committed = self.online.process_iter(&self.asr)?;
        let text = committed.trim().to_string();

        // measured before this text joins, as Python did
        let length: usize = self.segments.iter().map(|s| s.chars().count()).sum();
        let endpoint = text.ends_with(['.', '!', '?']) && length > ENDPOINT_LENGTH;

        if !text.is_empty() {
            self.segments.push(text);
        }

        let text = self.segments.join(" ");

        if text.is_empty() {
            return Ok(None);
        }

        Ok(Some(Update { text, endpoint }))
    }

    fn reset(&mut self) -> Option<String> {
        let tail = self.online.finish();
        self.segments.clear();
        self.online.init();
        Some(format!("{} ", tail.trim()))
    }
}
