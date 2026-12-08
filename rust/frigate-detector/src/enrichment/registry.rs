//! The set of enrichment engines one RPC server dispatches to.

use std::path::PathBuf;
use std::sync::Arc;

use ort::environment::Environment;

use super::ort_backend::OrtBackend;
use super::store::{ModelRunner, ModelStore, SessionBackend, SessionStore};
use crate::config::ProviderOptions;
use crate::face::FaceEngine;
use crate::semantic::SemanticEngine;
use crate::whisper::{WhisperBackend, WhisperEngine};

fn default_shm_dir() -> PathBuf {
    std::env::var_os("FRIGATE_SHM_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/dev/shm"))
}

/// Enrichment sessions sharing the detector process's ONNX Runtime
/// [`Environment`], plus the native semantic search, face recognition and
/// Whisper engines built on them.
pub struct EnrichmentRegistry {
    pub(super) store: Arc<dyn ModelStore>,
    pub(super) semantic: SemanticEngine,
    pub(super) face: FaceEngine,
    pub(super) whisper: Arc<dyn WhisperBackend>,
}

impl EnrichmentRegistry {
    pub fn new(env: Environment, options: ProviderOptions) -> Self {
        Self::with_shm_dir(env, options, default_shm_dir())
    }

    pub fn with_shm_dir(env: Environment, options: ProviderOptions, shm_dir: PathBuf) -> Self {
        let whisper: Arc<dyn WhisperBackend> = Arc::new(WhisperEngine::new(
            Arc::new(env.clone()),
            options.cache_dir.clone(),
        ));
        Self::from_backend(OrtBackend { env, options }, shm_dir, whisper)
    }

    /// Build a registry over any session backend (a mock one in tests).
    pub(super) fn from_backend<S, B>(
        backend: B,
        shm_dir: PathBuf,
        whisper: Arc<dyn WhisperBackend>,
    ) -> Self
    where
        S: Send + 'static,
        B: SessionBackend<S>,
    {
        let store = Arc::new(SessionStore::new(backend));
        let runner: Arc<dyn ModelRunner> = store.clone();
        Self {
            store,
            semantic: SemanticEngine::new(runner.clone()),
            face: FaceEngine::new(runner, shm_dir),
            whisper,
        }
    }

    /// Unload a model and forget any semantic tokenizer state kept for it.
    pub(super) fn unload_model(&self, model_id: u64) {
        self.semantic.remove(model_id);
        self.store.unload_model(model_id);
    }
}
