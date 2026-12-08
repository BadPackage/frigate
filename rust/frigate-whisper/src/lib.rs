//! Shared Whisper ONNX transcription, Silero VAD, WAV decoding, model download,
//! and streaming hypothesis policy for Frigate.

pub mod asr;
pub mod download;
pub mod mel;
pub mod online;
pub mod tokenizer;
pub mod vad;
pub mod wav;

use std::path::Path;
use std::sync::{Mutex, MutexGuard};

use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;

pub use asr::{Asr, Files, RecordingTranscript, Segment, format_recording_transcript};
pub use download::{ModelPaths, WhisperModelSize, ensure_model_files};
pub use online::{OnlineProcessor, Transcribe, Word};
pub use wav::decode_wav_pcm16;

const CPU_PROVIDER: &str = "CPUExecutionProvider";

pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Builds a session on ONNX Runtime's own CPU provider with `threads` threads.
pub fn cpu_session(
    env: &Environment,
    path: &Path,
    threads: usize,
    optimization: GraphOptimizationLevel,
) -> Result<Session, String> {
    let fail = |e: ort::Error| format!("failed to load {}: {e}", path.display());
    let cpu: Vec<_> = env
        .devices()
        .filter(|device| device.ep().is_ok_and(|ep| ep == CPU_PROVIDER))
        .collect();
    let mut builder = Session::builder(env)
        .map_err(fail)?
        .with_optimization_level(optimization)
        .map_err(|e| e.to_string())?
        .with_intra_threads(threads.max(1))
        .map_err(|e| e.to_string())?
        .with_inter_threads(1)
        .map_err(|e| e.to_string())?
        // Leave threads unspun between audio chunks so idle models do not burn cores.
        .with_intra_op_spinning(false)
        .map_err(|e| e.to_string())?;

    // Without a device, ONNX Runtime picks one by policy, which may be an
    // NPU or OpenVINO's CPU device.
    if !cpu.is_empty() {
        builder = builder.with_devices(cpu, None).map_err(|e| e.to_string())?;
    }

    builder.commit_from_file(path).map_err(fail)
}
