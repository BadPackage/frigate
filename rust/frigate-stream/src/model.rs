//! The audio classifier on ONNX Runtime.
//!
//! The runtime is the image's own libonnxruntime, the one frigate-detector
//! loads, and it is only loaded once a camera detects audio. Cameras with the
//! same thread count share a session.
//!
//! The model is the int8 YAMNet rebuilt from float operators (see
//! docker/main/build_audio_model.py). It only reproduces the TFLite scores
//! with graph optimizations off, on ONNX Runtime's own CPU provider: fusing
//! the requantization scale into the convolutions, or another provider's
//! kernels, would change the rounding.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use ort::environment::Environment;
use ort::logging::LogLevel;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;

use crate::classify::{CHUNK_SAMPLES, CLASSES};
use crate::hub::lock;
use crate::log::{self, Level};

const CPU_PROVIDER: &str = "CPUExecutionProvider";

pub struct Model {
    session: Session,
}

impl Model {
    /// Loads the model on the CPU with the given number of threads, with
    /// graph optimizations off so the scores keep TFLite's rounding.
    pub fn load(env: &Environment, path: &Path, threads: usize) -> Result<Self, String> {
        let session = cpu_session(env, path, threads, GraphOptimizationLevel::Disable)?;
        Ok(Self { session })
    }

    /// The class scores of a chunk's waveform.
    pub fn scores(&mut self, waveform: Vec<f32>) -> Result<Vec<f32>, String> {
        let fail = |e: ort::Error| e.to_string();

        if waveform.len() != CHUNK_SAMPLES {
            return Err(format!(
                "a chunk has {CHUNK_SAMPLES} samples, not {}",
                waveform.len()
            ));
        }

        let input = Tensor::from_array(([CHUNK_SAMPLES], waveform)).map_err(fail)?;
        let outputs = self
            .session
            .run(ort::inputs!["waveform" => input])
            .map_err(fail)?;
        let (_, scores) = outputs["scores"]
            .try_extract_tensor::<f32>()
            .map_err(fail)?;

        if scores.len() != CLASSES {
            return Err(format!("the model gave {} scores", scores.len()));
        }

        Ok(scores.to_vec())
    }
}

/// A session on ONNX Runtime's own CPU provider with `threads` threads.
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
        // a chunk a second leaves the threads idle; spinning would burn a
        // core per thread after every chunk
        .with_intra_op_spinning(false)
        .map_err(|e| e.to_string())?;

    // without a device, ONNX Runtime picks one by policy, which may be an
    // NPU or OpenVINO's CPU device
    if !cpu.is_empty() {
        builder = builder.with_devices(cpu, None).map_err(|e| e.to_string())?;
    }

    builder.commit_from_file(path).map_err(fail)
}

/// Loads ONNX Runtime from a library.
pub fn init_runtime(library: &Path) -> Result<Environment, String> {
    ort::init_from(library)
        .map_err(|e| {
            format!(
                "failed to load ONNX Runtime from {}: {e}",
                library.display()
            )
        })?
        .with_name("frigate-stream")
        .with_logger(Arc::new(
            |level, _category, _id, _location, message| match level {
                LogLevel::Warning => log::write(Level::Warning, message),
                LogLevel::Error | LogLevel::Fatal => log::write(Level::Error, message),
                _ => {}
            },
        ))
        .build()
        .map_err(|e| format!("failed to start ONNX Runtime: {e}"))
}

/// The process's ONNX Runtime, loaded the first time something needs it:
/// audio detection or live transcription, which share one environment.
pub struct Runtime {
    library: Option<PathBuf>,
    env: OnceLock<Result<Environment, String>>,
}

impl Runtime {
    pub fn new(library: Option<PathBuf>) -> Self {
        Self {
            library,
            env: OnceLock::new(),
        }
    }

    /// The environment, loading the library the first time. A failure is
    /// kept: the library won't appear while the process runs.
    pub fn environment(&self) -> Result<&Environment, String> {
        self.env
            .get_or_init(|| {
                let library = self
                    .library
                    .clone()
                    .ok_or("the image has no ONNX Runtime library")?;
                init_runtime(&library)
            })
            .as_ref()
            .map_err(Clone::clone)
    }
}

/// The classifier sessions, created as cameras need them.
pub struct Models {
    runtime: Arc<Runtime>,
    path: PathBuf,
    sessions: Mutex<HashMap<usize, Arc<Mutex<Model>>>>,
}

impl Models {
    pub fn new(runtime: Arc<Runtime>, path: PathBuf) -> Self {
        Self {
            runtime,
            path,
            sessions: Mutex::new(HashMap::new()),
        }
    }

    /// The session for a thread count, loading the runtime and the model the
    /// first time.
    pub fn get(&self, threads: usize) -> Result<Arc<Mutex<Model>>, String> {
        let env = self.runtime.environment()?;
        let mut sessions = lock(&self.sessions);

        if let Some(model) = sessions.get(&threads) {
            return Ok(model.clone());
        }

        let model = Model::load(env, &self.path, threads)?;
        let model = Arc::new(Mutex::new(model));
        sessions.insert(threads, model.clone());
        Ok(model)
    }
}
