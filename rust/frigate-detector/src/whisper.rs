//! Shared Whisper ONNX transcription engine hosted inside `frigate-detector`.
//!
//! Both live transcription (from `frigate-stream`) and post-event recording
//! transcription (from Python) route over the enrichment Unix socket to this
//! engine, sharing the process's single ONNX Runtime [`Environment`],
//! `GPU_SESSION_LOCK`, and cached [`Asr`] instances keyed by
//! `(WhisperModelSize, use_cuda, model_dir)`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use frigate_whisper::{Asr, Segment, WhisperModelSize, decode_wav_pcm16, ensure_model_files};
use ort::environment::Environment;
use ort::ep::{self, ExecutionProvider};
use serde::{Deserialize, Serialize};

use crate::engine::load_whisper_session;
use crate::{info, warning};

/// Result of transcribing a complete WAV recording clip.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WhisperWavResult {
    pub text: String,
    pub language: String,
    pub device: String,
    pub model_size: String,
}

/// Result of transcribing raw 16 kHz mono f32 audio into timed segments.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WhisperSegmentsResult {
    pub language: String,
    pub device: String,
    pub model_size: String,
    pub segments: Vec<Segment>,
}

/// Parameters for a `whisper_transcribe_wav` RPC call.
pub struct WhisperWavRequest<'a> {
    pub wav: &'a [u8],
    pub language: Option<&'a str>,
    pub device: &'a str,
    pub model_size: &'a str,
    pub model_dir: Option<&'a Path>,
}

/// Parameters for a `whisper_transcribe_segments` RPC call.
pub struct WhisperSegmentsRequest<'a> {
    pub audio: &'a [f32],
    pub prompt: &'a str,
    pub language: Option<&'a str>,
    pub device: &'a str,
    pub model_size: &'a str,
    pub model_dir: Option<&'a Path>,
}

/// Interface backing the Whisper enrichment RPC operations, allowing unit
/// tests to exercise the Unix-socket framing without ONNX models.
pub trait WhisperBackend: Send + Sync + 'static {
    fn transcribe_wav(&self, req: WhisperWavRequest<'_>) -> Result<WhisperWavResult, String>;

    fn transcribe_segments(
        &self,
        req: WhisperSegmentsRequest<'_>,
    ) -> Result<WhisperSegmentsResult, String>;
}

/// Normalized device label for Whisper sessions.
pub fn device_label(use_cuda: bool) -> &'static str {
    if use_cuda { "CUDA" } else { "CPU" }
}

/// Resolves a requested Whisper device string against CUDA availability.
///
/// Returns `(use_cuda, fell_back_from_gpu)`.
pub fn resolve_device(device: &str, cuda_available: bool) -> Result<(bool, bool), String> {
    let normalized = device.trim();
    if normalized.eq_ignore_ascii_case("CPU") {
        Ok((false, false))
    } else if normalized.eq_ignore_ascii_case("GPU") || normalized.eq_ignore_ascii_case("CUDA") {
        if cuda_available {
            Ok((true, false))
        } else {
            Ok((false, true))
        }
    } else if normalized.is_empty() || normalized.eq_ignore_ascii_case("AUTO") {
        Ok((cuda_available, false))
    } else {
        Err(format!(
            "unknown Whisper device {device:?}, expected CPU, GPU, CUDA, or AUTO"
        ))
    }
}

/// Resolves a requested Whisper model size (`"small"`, `"tiny"`, or `"auto"`).
pub fn resolve_model_size(model_size: &str, use_cuda: bool) -> Result<WhisperModelSize, String> {
    let normalized = model_size.trim();
    if normalized.eq_ignore_ascii_case("small") {
        Ok(WhisperModelSize::Small)
    } else if normalized.eq_ignore_ascii_case("tiny") {
        Ok(WhisperModelSize::Tiny)
    } else if normalized.is_empty() || normalized.eq_ignore_ascii_case("auto") {
        Ok(if use_cuda {
            WhisperModelSize::Small
        } else {
            WhisperModelSize::Tiny
        })
    } else {
        Err(format!(
            "unknown Whisper model_size {model_size:?}, expected small, tiny, or auto"
        ))
    }
}

type WhisperKey = (WhisperModelSize, bool, PathBuf);

/// Deduplicated model cache with per-key load locks so concurrent callers
/// never double-download or double-load the same Whisper model.
struct WhisperCache<M> {
    models: Mutex<HashMap<WhisperKey, Arc<M>>>,
    key_locks: Mutex<HashMap<WhisperKey, Arc<Mutex<()>>>>,
}

impl<M> WhisperCache<M> {
    fn new() -> Self {
        Self {
            models: Mutex::new(HashMap::new()),
            key_locks: Mutex::new(HashMap::new()),
        }
    }

    fn get(&self, key: &WhisperKey) -> Option<Arc<M>> {
        self.models
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(key)
            .cloned()
    }

    fn get_or_try_insert_with(
        &self,
        key: WhisperKey,
        loader: impl FnOnce() -> Result<M, String>,
    ) -> Result<Arc<M>, String> {
        if let Some(existing) = self.get(&key) {
            return Ok(existing);
        }

        let key_lock = {
            let mut locks = self.key_locks.lock().unwrap_or_else(|p| p.into_inner());
            locks
                .entry(key.clone())
                .or_insert_with(|| Arc::new(Mutex::new(())))
                .clone()
        };
        let _load_guard = key_lock.lock().unwrap_or_else(|p| p.into_inner());

        if let Some(existing) = self.get(&key) {
            return Ok(existing);
        }

        let loaded = Arc::new(loader()?);
        self.models
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(key, loaded.clone());
        Ok(loaded)
    }
}

/// Production Whisper engine backed by [`Asr`] sessions sharing the detector
/// process's ONNX Runtime [`Environment`].
pub struct WhisperEngine {
    env: Arc<Environment>,
    default_model_dir: PathBuf,
    cache: WhisperCache<Asr>,
}

impl WhisperEngine {
    pub fn new(env: Arc<Environment>, default_model_dir: PathBuf) -> Self {
        Self {
            env,
            default_model_dir,
            cache: WhisperCache::new(),
        }
    }

    fn resolve_model_dir(&self, model_dir: Option<&Path>) -> PathBuf {
        model_dir
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(&self.default_model_dir)
            .to_path_buf()
    }

    fn get_or_load(
        &self,
        device: &str,
        model_size: &str,
        model_dir: Option<&Path>,
    ) -> Result<(Arc<Asr>, bool, WhisperModelSize), String> {
        let cuda_available = ep::CUDA::is_available().unwrap_or(false);
        let (use_cuda, fell_back) = resolve_device(device, cuda_available)?;
        if fell_back {
            warning!("Whisper was set to run on the GPU, but CUDA is not available; using the CPU");
        }

        let size = resolve_model_size(model_size, use_cuda)?;
        let dir = self.resolve_model_dir(model_dir);
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get().min(4));

        if use_cuda {
            let cuda_key = (size, true, dir.clone());
            if let Some(existing) = self.cache.get(&cuda_key) {
                return Ok((existing, true, size));
            }

            let cuda_result = self.cache.get_or_try_insert_with(cuda_key, || {
                let paths = ensure_model_files(&dir, size, |url| {
                    info!("Downloading {url}");
                })?;
                let asr = Asr::load_with(&self.env, &paths.as_files(), |path| {
                    load_whisper_session(&self.env, path, true, threads)
                })?;
                info!("Whisper {} is ready on CUDA", size.as_str());
                Ok(asr)
            });

            match cuda_result {
                Ok(asr) => return Ok((asr, true, size)),
                Err(e) => {
                    warning!(
                        "Failed to load Whisper {} on CUDA, falling back to CPU: {e}",
                        size.as_str()
                    );
                }
            }
        }

        let cpu_key = (size, false, dir.clone());
        let asr = self.cache.get_or_try_insert_with(cpu_key, || {
            let paths = ensure_model_files(&dir, size, |url| {
                info!("Downloading {url}");
            })?;
            let asr = Asr::load_with(&self.env, &paths.as_files(), |path| {
                load_whisper_session(&self.env, path, false, threads)
            })?;
            info!("Whisper {} is ready on CPU", size.as_str());
            Ok(asr)
        })?;

        Ok((asr, false, size))
    }

    fn warn_if_unknown_language(asr: &Asr, language: Option<&str>) {
        if let Some(code) = language.map(str::trim)
            && !code.is_empty()
            && !code.eq_ignore_ascii_case("auto")
            && asr.resolve_language_id(Some(code)).is_none()
        {
            warning!("Whisper does not know the language '{code}'; detecting it instead");
        }
    }
}

impl WhisperBackend for WhisperEngine {
    fn transcribe_wav(&self, req: WhisperWavRequest<'_>) -> Result<WhisperWavResult, String> {
        let audio = decode_wav_pcm16(req.wav)?;
        let (asr, use_cuda, size) = self.get_or_load(req.device, req.model_size, req.model_dir)?;
        Self::warn_if_unknown_language(&asr, req.language);

        let transcript = asr.transcribe_recording(&audio, req.language)?;
        Ok(WhisperWavResult {
            text: transcript.text,
            language: transcript.language,
            device: device_label(use_cuda).to_string(),
            model_size: size.as_str().to_string(),
        })
    }

    fn transcribe_segments(
        &self,
        req: WhisperSegmentsRequest<'_>,
    ) -> Result<WhisperSegmentsResult, String> {
        let (asr, use_cuda, size) = self.get_or_load(req.device, req.model_size, req.model_dir)?;
        Self::warn_if_unknown_language(&asr, req.language);
        let lang_id = asr.resolve_language_id(req.language);

        let (segments, language) = asr.transcribe_with_language(req.audio, req.prompt, lang_id)?;
        Ok(WhisperSegmentsResult {
            language,
            device: device_label(use_cuda).to_string(),
            model_size: size.as_str().to_string(),
            segments,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    #[test]
    fn resolves_device_and_model_size_rules() {
        assert_eq!(resolve_device("CPU", true).unwrap(), (false, false));
        assert_eq!(resolve_device("CPU", false).unwrap(), (false, false));
        assert_eq!(resolve_device("GPU", true).unwrap(), (true, false));
        assert_eq!(resolve_device("CUDA", true).unwrap(), (true, false));
        assert_eq!(resolve_device("GPU", false).unwrap(), (false, true));
        assert_eq!(resolve_device("CUDA", false).unwrap(), (false, true));
        assert_eq!(resolve_device("AUTO", true).unwrap(), (true, false));
        assert_eq!(resolve_device("AUTO", false).unwrap(), (false, false));
        assert_eq!(resolve_device("", true).unwrap(), (true, false));
        assert!(resolve_device("TPU", false).is_err());

        assert_eq!(
            resolve_model_size("small", false).unwrap(),
            WhisperModelSize::Small
        );
        assert_eq!(
            resolve_model_size("tiny", true).unwrap(),
            WhisperModelSize::Tiny
        );
        assert_eq!(
            resolve_model_size("auto", true).unwrap(),
            WhisperModelSize::Small
        );
        assert_eq!(
            resolve_model_size("auto", false).unwrap(),
            WhisperModelSize::Tiny
        );
        assert_eq!(
            resolve_model_size("", true).unwrap(),
            WhisperModelSize::Small
        );
        assert!(resolve_model_size("large-v3", true).is_err());

        assert_eq!(device_label(true), "CUDA");
        assert_eq!(device_label(false), "CPU");
    }

    #[test]
    fn whisper_cache_shares_single_instance_across_live_and_recording_callers() {
        let cache = Arc::new(WhisperCache::<usize>::new());
        let loads = Arc::new(AtomicUsize::new(0));
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));

        // On CUDA, live ("auto") and recording ("small") resolve to the exact
        // same (Small, true, model_dir) cache key.
        let live_size = resolve_model_size("auto", true).unwrap();
        let rec_size = resolve_model_size("small", true).unwrap();
        assert_eq!(live_size, rec_size);

        let key = (live_size, true, PathBuf::from("/config/model_cache"));

        let c1 = cache.clone();
        let l1 = loads.clone();
        let k1 = key.clone();
        let e1 = entered.clone();
        let r1 = release.clone();
        let t1 = std::thread::spawn(move || {
            c1.get_or_try_insert_with(k1, || {
                e1.wait();
                r1.wait();
                Ok(l1.fetch_add(1, Ordering::Relaxed) + 1)
            })
            .unwrap()
        });

        // Wait until t1 holds the per-key load lock, then start a concurrent caller.
        entered.wait();
        let c2 = cache.clone();
        let l2 = loads.clone();
        let k2 = (rec_size, true, PathBuf::from("/config/model_cache/"));
        let t2 = std::thread::spawn(move || {
            c2.get_or_try_insert_with(k2, || Ok(l2.fetch_add(1, Ordering::Relaxed) + 100))
                .unwrap()
        });

        release.wait();
        let a = t1.join().unwrap();
        let b = t2.join().unwrap();

        assert!(Arc::ptr_eq(&a, &b));
        assert_eq!(*a, 1);
        assert_eq!(loads.load(Ordering::Relaxed), 1);
    }
}
