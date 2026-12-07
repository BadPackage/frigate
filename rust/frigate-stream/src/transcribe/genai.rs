//! A GenAI provider for live transcription. A placeholder until the backend
//! lands.

use std::sync::Arc;

use ort::environment::Environment;

use super::{Backend, TranscriptionConfig};

/// Loads what the backend needs.
pub fn backend(
    _config: &TranscriptionConfig,
    _env: Option<&Environment>,
) -> Result<Arc<dyn Backend>, String> {
    Err("the GenAI transcription backend is not available yet".into())
}
