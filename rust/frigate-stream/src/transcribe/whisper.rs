//! Whisper (model_size large) for live transcription. A placeholder until the
//! backend lands.

use std::sync::Arc;

use ort::environment::Environment;

use super::{Backend, TranscriptionConfig};

/// Loads (and downloads if needed) what the backend needs.
pub fn backend(
    _config: &TranscriptionConfig,
    _env: Option<&Environment>,
) -> Result<Arc<dyn Backend>, String> {
    Err("the Whisper transcription backend is not available yet".into())
}
