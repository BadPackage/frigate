use std::path::PathBuf;
use std::sync::Arc;

use ort::environment::Environment;

use super::ort_backend::OrtBackend;
use super::store::{ModelRunner, ModelStore, SessionBackend, SessionStore};
use crate::classify::ClassifyEngine;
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

pub struct EnrichmentRegistry {
    pub(super) store: Arc<dyn ModelStore>,
    pub(super) semantic: SemanticEngine,
    pub(super) face: FaceEngine,
    pub(super) classify: ClassifyEngine,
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
            face: FaceEngine::new(runner.clone(), shm_dir.clone()),
            classify: ClassifyEngine::new(runner, shm_dir),
            whisper,
        }
    }

    pub(super) fn unload_model(&self, model_id: u64) {
        self.semantic.remove(model_id);
        self.store.unload_model(model_id);
    }
}
