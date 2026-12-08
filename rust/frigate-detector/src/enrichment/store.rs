//! Concurrent, deduplicating store of loaded enrichment model sessions.

use std::collections::HashMap;
use std::hash::BuildHasher;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use super::protocol::{IoMeta, LoadModelResult, LoadedModelInfo, TensorSpec};
use super::tensor::{NativeInput, NativeOutput};

/// Shared session loading and zero-serialization native inference interface
/// backing both [`SemanticEngine`] and [`FaceEngine`].
///
/// [`SemanticEngine`]: crate::semantic::SemanticEngine
/// [`FaceEngine`]: crate::face::FaceEngine
pub trait ModelRunner: Send + Sync + 'static {
    fn load_model(
        &self,
        path: PathBuf,
        device: String,
        model_type: String,
    ) -> Result<LoadModelResult, String>;

    fn run_native(
        &self,
        model_id: u64,
        inputs: Vec<NativeInput>,
    ) -> Result<Vec<NativeOutput>, String>;
}

/// The wire-level operations of a [`SessionStore`], object safe so the
/// registry does not carry the session and backend types.
pub(super) trait ModelStore: ModelRunner {
    fn run(
        &self,
        model_id: u64,
        inputs: &[TensorSpec],
        payload: &[u8],
    ) -> Result<(Vec<TensorSpec>, Vec<u8>), String>;

    fn unload_model(&self, model_id: u64);

    fn loaded_devices(&self) -> Vec<LoadedModelInfo>;
}

/// A freshly built session and the metadata reported for it.
pub(super) struct LoadedSession<S> {
    pub(super) session: S,
    pub(super) device: String,
    pub(super) inputs: Vec<IoMeta>,
    pub(super) outputs: Vec<IoMeta>,
}

/// Builds and runs sessions of one kind (ONNX Runtime in production, a mock
/// in tests).
pub(super) trait SessionBackend<S>: Send + Sync + 'static {
    fn load(&self, path: &Path, device: &str, model_type: &str)
    -> Result<LoadedSession<S>, String>;

    fn run(
        &self,
        session: &mut S,
        inputs: &[TensorSpec],
        payload: &[u8],
    ) -> Result<(Vec<TensorSpec>, Vec<u8>), String>;

    fn run_native(
        &self,
        session: &mut S,
        inputs: Vec<NativeInput>,
    ) -> Result<Vec<NativeOutput>, String>;
}

type ModelKey = (PathBuf, String, String);

struct ModelEntry<S> {
    key: ModelKey,
    path: PathBuf,
    model_type: String,
    device: String,
    inputs: Vec<IoMeta>,
    outputs: Vec<IoMeta>,
    session: Mutex<S>,
}

impl<S> ModelEntry<S> {
    fn load_result(&self, model_id: u64) -> LoadModelResult {
        LoadModelResult {
            model_id,
            device: self.device.clone(),
            inputs: self.inputs.clone(),
            outputs: self.outputs.clone(),
        }
    }
}

/// Bits of a model ID that identify the store (server process) issuing it.
const GENERATION_BITS: u32 = 21;

/// Bits of a model ID counting loads within one store.
const COUNTER_BITS: u32 = 32;

/// First model ID a new store hands out: `generation << 32 | 1`.
///
/// Clients cache model IDs across reconnects. If every store counted from 1, a
/// client holding model A's ID from before frigate-detector restarted could
/// get model B's output after the new process loaded B first. A random
/// per-store generation makes such a stale ID unknown to the new store, so the
/// client sees an "unknown model_id" error and reloads its model. IDs stay
/// below 2^53 so any JSON number parser reads them exactly.
fn first_model_id() -> u64 {
    let random = std::collections::hash_map::RandomState::new().hash_one(std::process::id());
    let generation = (random & ((1 << GENERATION_BITS) - 1)).max(1);
    (generation << COUNTER_BITS) | 1
}

/// Concurrent session store that deduplicates `(path, device, model_type)` and
/// builds sessions outside the registry write lock so slow loads never block
/// inference on other loaded models.
pub(super) struct SessionStore<S, B> {
    pub(super) backend: B,
    next_id: AtomicU64,
    sessions: RwLock<HashMap<u64, Arc<ModelEntry<S>>>>,
    by_key: Mutex<HashMap<ModelKey, u64>>,
    key_locks: Mutex<HashMap<ModelKey, Arc<Mutex<()>>>>,
}

impl<S, B> SessionStore<S, B>
where
    S: Send + 'static,
    B: SessionBackend<S>,
{
    pub(super) fn new(backend: B) -> Self {
        Self {
            backend,
            next_id: AtomicU64::new(first_model_id()),
            sessions: RwLock::new(HashMap::new()),
            by_key: Mutex::new(HashMap::new()),
            key_locks: Mutex::new(HashMap::new()),
        }
    }

    fn normalize_device(device: &str) -> String {
        if device.is_empty() {
            "AUTO".to_string()
        } else {
            device.to_string()
        }
    }

    fn lookup_existing(&self, key: &ModelKey) -> Option<LoadModelResult> {
        let id = {
            let by_key = self.by_key.lock().unwrap_or_else(|p| p.into_inner());
            by_key.get(key).copied()?
        };
        let sessions = self.sessions.read().unwrap_or_else(|p| p.into_inner());
        sessions.get(&id).map(|entry| entry.load_result(id))
    }

    fn entry(&self, model_id: u64) -> Result<Arc<ModelEntry<S>>, String> {
        let sessions = self.sessions.read().unwrap_or_else(|p| p.into_inner());
        sessions
            .get(&model_id)
            .cloned()
            .ok_or_else(|| format!("unknown model_id {model_id}"))
    }
}

impl<S, B> ModelRunner for SessionStore<S, B>
where
    S: Send + 'static,
    B: SessionBackend<S>,
{
    fn load_model(
        &self,
        path: PathBuf,
        device: String,
        model_type: String,
    ) -> Result<LoadModelResult, String> {
        let device = Self::normalize_device(&device);
        let key: ModelKey = (path.clone(), device.clone(), model_type.clone());

        if let Some(existing) = self.lookup_existing(&key) {
            return Ok(existing);
        }

        // Coordinate concurrent loads of the same (path, device, model_type)
        // key without blocking loads or inference on other keys.
        let key_lock = {
            let mut locks = self.key_locks.lock().unwrap_or_else(|p| p.into_inner());
            locks
                .entry(key.clone())
                .or_insert_with(|| Arc::new(Mutex::new(())))
                .clone()
        };
        let _load_guard = key_lock.lock().unwrap_or_else(|p| p.into_inner());

        if let Some(existing) = self.lookup_existing(&key) {
            return Ok(existing);
        }

        // Build the ORT session outside `by_key` and `sessions` locks.
        let loaded = self.backend.load(&path, &device, &model_type)?;
        let model_id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let entry = Arc::new(ModelEntry {
            key: key.clone(),
            path,
            model_type,
            device: loaded.device,
            inputs: loaded.inputs,
            outputs: loaded.outputs,
            session: Mutex::new(loaded.session),
        });
        let result = entry.load_result(model_id);

        // Lock ordering: by_key -> sessions.
        {
            let mut by_key = self.by_key.lock().unwrap_or_else(|p| p.into_inner());
            let mut sessions = self.sessions.write().unwrap_or_else(|p| p.into_inner());
            sessions.insert(model_id, entry);
            by_key.insert(key, model_id);
        }

        Ok(result)
    }

    fn run_native(
        &self,
        model_id: u64,
        inputs: Vec<NativeInput>,
    ) -> Result<Vec<NativeOutput>, String> {
        let entry = self.entry(model_id)?;
        let mut session = entry.session.lock().unwrap_or_else(|p| p.into_inner());
        self.backend.run_native(&mut session, inputs)
    }
}

impl<S, B> ModelStore for SessionStore<S, B>
where
    S: Send + 'static,
    B: SessionBackend<S>,
{
    fn run(
        &self,
        model_id: u64,
        inputs: &[TensorSpec],
        payload: &[u8],
    ) -> Result<(Vec<TensorSpec>, Vec<u8>), String> {
        let entry = self.entry(model_id)?;
        let mut session = entry.session.lock().unwrap_or_else(|p| p.into_inner());
        self.backend.run(&mut session, inputs, payload)
    }

    fn unload_model(&self, model_id: u64) {
        // Remove under lock, then drop the session outside the locks so VRAM
        // release never blocks other registry operations.
        let removed = {
            let mut by_key = self.by_key.lock().unwrap_or_else(|p| p.into_inner());
            let mut sessions = self.sessions.write().unwrap_or_else(|p| p.into_inner());
            let entry = sessions.remove(&model_id);
            if let Some(ref removed_entry) = entry
                && by_key.get(&removed_entry.key) == Some(&model_id)
            {
                by_key.remove(&removed_entry.key);
            }
            entry
        };

        if let Some(entry) = removed {
            let key = entry.key.clone();
            drop(entry);

            let mut locks = self.key_locks.lock().unwrap_or_else(|p| p.into_inner());
            if locks
                .get(&key)
                .is_some_and(|lock| Arc::strong_count(lock) == 1)
            {
                locks.remove(&key);
            }
        }
    }

    fn loaded_devices(&self) -> Vec<LoadedModelInfo> {
        let sessions = self.sessions.read().unwrap_or_else(|p| p.into_inner());
        let mut models: Vec<LoadedModelInfo> = sessions
            .iter()
            .map(|(&model_id, entry)| LoadedModelInfo {
                model_id,
                path: entry.path.display().to_string(),
                model_type: entry.model_type.clone(),
                device: entry.device.clone(),
            })
            .collect();
        models.sort_by_key(|m| m.model_id);
        models
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_ids_carry_a_nonzero_generation_and_fit_in_json() {
        for _ in 0..64 {
            let id = first_model_id();
            assert_eq!(id & ((1 << COUNTER_BITS) - 1), 1);
            assert_ne!(id >> COUNTER_BITS, 0);
            assert!(id < 1 << 53);
        }
    }
}
