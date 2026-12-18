use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use ort::environment::Environment;
use ort::ep::{self, ArbitrarilyConfigurableExecutionProvider, ExecutionProvider};
use ort::logging::LogLevel;
use ort::session::Session;
use ort::session::builder::{AutoDevicePolicy, GraphOptimizationLevel, SessionBuilder};
use ort::value::{DynValue, Tensor, TensorElementType, ValueType};

use crate::config::{Config, ProviderOptions};
use crate::decode::{self, Detections, ModelType, Output};
use crate::log::{self, Level};
use crate::transform::{Input, input_shape, transform};
use crate::{info, warning};

const MIGRAPHX: &str = "MIGraphXExecutionProvider";
const CPU_EP: &str = "CPUExecutionProvider";

/// Fallback search root for installations that bundle ONNX Runtime with Python.
const PYTHON_LIB: &str = "/usr/local/python/current/lib";

/// Serializes MIGraphX EP plugin library registration so concurrent model loads
/// never race double-registering the plugin.
static MIGRAPHX_LOCK: Mutex<()> = Mutex::new(());

/// Serializes GPU session creation (CUDA, TensorRT, MIGraphX) so concurrent
/// detection and enrichment model loads do not race writing TensorRT cache
/// files or running cuDNN workspace searches.
///
/// Lock ordering: always acquire `GPU_SESSION_LOCK` before `MIGRAPHX_LOCK`.
static GPU_SESSION_LOCK: Mutex<()> = Mutex::new(());

pub fn init_runtime() -> Result<Environment, String> {
    let path = runtime_library(Path::new(PYTHON_LIB));

    ort::init_from(&path)
        .map_err(|e| format!("failed to load ONNX Runtime from {}: {e}", path.display()))?
        .with_name("frigate-detector")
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

/// Standalone runs can use an installed onnxruntime package when
/// `ORT_DYLIB_PATH` does not point to an existing library.
fn runtime_library(python_lib: &Path) -> PathBuf {
    std::env::var_os("ORT_DYLIB_PATH")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.exists())
        .or_else(|| package_library(python_lib))
        .unwrap_or_else(|| {
            format!(
                "{}onnxruntime{}",
                std::env::consts::DLL_PREFIX,
                std::env::consts::DLL_SUFFIX
            )
            .into()
        })
}

fn package_library(python_lib: &Path) -> Option<PathBuf> {
    let mut libraries: Vec<PathBuf> = std::fs::read_dir(python_lib)
        .ok()?
        .flatten()
        .map(|entry| entry.path().join("site-packages/onnxruntime/capi"))
        .filter_map(|capi| std::fs::read_dir(capi).ok())
        .flatten()
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("libonnxruntime."))
        })
        .collect();

    libraries.sort();
    libraries.into_iter().next()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnrichmentProvider {
    MiGraphX,
    Cuda(i32),
    /// TensorRT on the first GPU, with CUDA for the nodes it doesn't take
    TensorRt,
    OpenVino,
    Cpu,
}

type Provider = EnrichmentProvider;

impl EnrichmentProvider {
    fn detector_label(self) -> String {
        match self {
            Self::MiGraphX => "MIGraphX".to_string(),
            Self::Cuda(id) => format!("CUDA {id}"),
            Self::TensorRt => "TensorRT".to_string(),
            Self::OpenVino => "OpenVINO CPU".to_string(),
            Self::Cpu => "CPU".to_string(),
        }
    }

    /// Normalized device label for enrichment status.
    pub fn enrichment_label(self) -> &'static str {
        match self {
            Self::MiGraphX => "MIGraphX",
            Self::Cuda(_) => "CUDA",
            Self::TensorRt => "TensorRT",
            Self::OpenVino => "OpenVINO",
            Self::Cpu => "CPU",
        }
    }

    fn is_gpu(self) -> bool {
        matches!(self, Self::MiGraphX | Self::Cuda(_) | Self::TensorRt)
    }
}

/// What to try for a detection device, best first. Every device ends with the
/// CPU, so a GPU that fails to load the model doesn't stop detection.
///
/// - `""`, `"AUTO"`, and `"GPU"` prioritize GPU 0 (MIGraphX if allowed, then
///   CUDA 0) and fall back to OpenVINO CPU and CPU.
/// - `"CUDA"` and `"CUDA:<index>"` target CUDA directly and fall back to
///   OpenVINO CPU and CPU without invoking MIGraphX.
/// - `"MIGRAPHX"` and `"ROCM"` (optionally `:0`) target MIGraphX directly and
///   fall back to OpenVINO CPU and CPU without invoking CUDA.
/// - `"CPU"` and `"OPENVINO"` stay on the CPU (OpenVINO CPU, then CPU) without
///   allocating GPU memory.
/// - `"TENSORRT"` tries TensorRT, then CUDA 0, then CPU fallbacks.
fn plan(device: &str, model_type: ModelType) -> Result<Vec<Provider>, String> {
    // MIGraphX compiles these slowly or not at all
    let migraphx = !matches!(model_type, ModelType::Rfdetr | ModelType::Dfine);
    let gpu = |id: i32| {
        let mut providers = if id == 0 && migraphx {
            vec![Provider::MiGraphX]
        } else {
            vec![]
        };
        providers.extend([Provider::Cuda(id), Provider::OpenVino, Provider::Cpu]);
        providers
    };

    let normalized = device.trim();
    let upper = normalized.to_ascii_uppercase();
    if let Some(idx_str) = upper.strip_prefix("CUDA:") {
        let index: i32 = idx_str
            .parse()
            .map_err(|_| format!("invalid CUDA GPU index in device {device:?}"))?;
        if index < 0 {
            return Err(format!("invalid negative GPU index {device:?}"));
        }
        return Ok(vec![
            Provider::Cuda(index),
            Provider::OpenVino,
            Provider::Cpu,
        ]);
    }
    if upper == "MIGRAPHX" || upper == "ROCM" {
        let mut providers = if migraphx {
            vec![Provider::MiGraphX]
        } else {
            vec![]
        };
        providers.extend([Provider::OpenVino, Provider::Cpu]);
        return Ok(providers);
    }
    if let Some(idx_str) = upper
        .strip_prefix("MIGRAPHX:")
        .or_else(|| upper.strip_prefix("ROCM:"))
    {
        let index: i32 = idx_str
            .parse()
            .map_err(|_| format!("invalid AMD GPU index in device {device:?}"))?;
        if index < 0 {
            return Err(format!("invalid negative GPU index {device:?}"));
        }
        let mut providers = if index == 0 && migraphx {
            vec![Provider::MiGraphX]
        } else {
            vec![]
        };
        providers.extend([Provider::OpenVino, Provider::Cpu]);
        return Ok(providers);
    }

    match upper.as_str() {
        "" | "AUTO" | "GPU" => Ok(gpu(0)),
        "CUDA" => Ok(vec![Provider::Cuda(0), Provider::OpenVino, Provider::Cpu]),
        "CPU" | "OPENVINO" => Ok(vec![Provider::OpenVino, Provider::Cpu]),
        "TENSORRT" => Ok(vec![
            Provider::TensorRt,
            Provider::Cuda(0),
            Provider::OpenVino,
            Provider::Cpu,
        ]),
        _ => {
            let index: i32 = normalized.parse().map_err(|_| {
                format!(
                    "unknown device {device:?}, expected AUTO, GPU, CUDA, CUDA:<index>, MIGraphX, CPU, OpenVINO, Tensorrt or a GPU index"
                )
            })?;
            if index < 0 {
                return Err(format!("invalid negative GPU index {device:?}"));
            }
            Ok(gpu(index))
        }
    }
}

/// Execution provider fallback plan for an enrichment model.
///
/// Unlike object detection:
/// - `"CPU"` binds `CPUExecutionProvider` directly (not OpenVINO).
/// - `""`, `"AUTO"`, and `"GPU"` try GPU 0 (MIGraphX if allowed, then CUDA 0)
///   and fall back to CPU.
/// - `"CUDA"` and `"CUDA:<index>"` try CUDA directly and fall back to CPU.
/// - `"MIGRAPHX"` and `"ROCM"` (optionally `:0`) try MIGraphX directly and
///   fall back to CPU.
/// - `"paddleocr"` and `"jina_v2"` are excluded from MIGraphX.
pub fn enrichment_plan(device: &str, model_type: &str) -> Result<Vec<EnrichmentProvider>, String> {
    let migraphx_allowed = !matches!(model_type, "paddleocr" | "jina_v2");
    let gpu = |id: i32| {
        let mut providers = if id == 0 && migraphx_allowed {
            vec![EnrichmentProvider::MiGraphX]
        } else {
            vec![]
        };
        providers.extend([EnrichmentProvider::Cuda(id), EnrichmentProvider::Cpu]);
        providers
    };

    let normalized = device.trim();
    let upper = normalized.to_ascii_uppercase();
    if let Some(idx_str) = upper.strip_prefix("CUDA:") {
        let index: i32 = idx_str
            .parse()
            .map_err(|_| format!("invalid CUDA GPU index in device {device:?}"))?;
        if index < 0 {
            return Err(format!("invalid negative GPU index {device:?}"));
        }
        return Ok(vec![
            EnrichmentProvider::Cuda(index),
            EnrichmentProvider::Cpu,
        ]);
    }
    if upper == "MIGRAPHX" || upper == "ROCM" {
        let mut providers = if migraphx_allowed {
            vec![EnrichmentProvider::MiGraphX]
        } else {
            vec![]
        };
        providers.push(EnrichmentProvider::Cpu);
        return Ok(providers);
    }
    if let Some(idx_str) = upper
        .strip_prefix("MIGRAPHX:")
        .or_else(|| upper.strip_prefix("ROCM:"))
    {
        let index: i32 = idx_str
            .parse()
            .map_err(|_| format!("invalid AMD GPU index in device {device:?}"))?;
        if index < 0 {
            return Err(format!("invalid negative GPU index {device:?}"));
        }
        let mut providers = if index == 0 && migraphx_allowed {
            vec![EnrichmentProvider::MiGraphX]
        } else {
            vec![]
        };
        providers.push(EnrichmentProvider::Cpu);
        return Ok(providers);
    }

    match upper.as_str() {
        "" | "AUTO" | "GPU" => Ok(gpu(0)),
        "CUDA" => Ok(vec![EnrichmentProvider::Cuda(0), EnrichmentProvider::Cpu]),
        "CPU" => Ok(vec![EnrichmentProvider::Cpu]),
        "OPENVINO" => Ok(vec![EnrichmentProvider::OpenVino, EnrichmentProvider::Cpu]),
        "TENSORRT" => Ok(vec![
            EnrichmentProvider::TensorRt,
            EnrichmentProvider::Cuda(0),
            EnrichmentProvider::Cpu,
        ]),
        _ => {
            let index: i32 = normalized.parse().map_err(|_| {
                format!(
                    "unknown device {device:?}, expected AUTO, GPU, CUDA, CUDA:<index>, MIGraphX, CPU, OpenVINO, Tensorrt or a GPU index"
                )
            })?;
            if index < 0 {
                return Err(format!("invalid negative GPU index {device:?}"));
            }
            Ok(gpu(index))
        }
    }
}

pub fn enrichment_opt_level(model_type: &str) -> GraphOptimizationLevel {
    match model_type {
        // Aggressive optimizations create or expect nodes that do not exist in Jina v1.
        "jina_v1" => GraphOptimizationLevel::Level1,
        // Below EXTENDED the CUDA EP returns identical vectors; ALL fails on CPU
        // with a SimplifiedLayerNormFusion error.
        "jina_v2" => GraphOptimizationLevel::Level2,
        _ => GraphOptimizationLevel::All,
    }
}

fn create_dir(path: &Path) -> Result<String, String> {
    std::fs::create_dir_all(path).map_err(|e| format!("can't create {}: {e}", path.display()))?;
    Ok(path.display().to_string())
}

fn available(provider: Provider, options: &ProviderOptions) -> bool {
    match provider {
        Provider::MiGraphX => options.migraphx_library.is_some(),
        Provider::Cuda(_) => ep::CUDA::is_available().unwrap_or(false),
        Provider::TensorRt => ep::TensorRT::is_available().unwrap_or(false),
        Provider::OpenVino => ep::OpenVINO::is_available().unwrap_or(false),
        Provider::Cpu => true,
    }
}

fn cuda(id: i32) -> ep::ExecutionProviderDispatch {
    ep::CUDA::default()
        .with_device_id(id)
        .with_arbitrary_config("arena_extend_strategy", "kSameAsRequested")
        .with_arbitrary_config("use_ep_level_unified_stream", "1")
        .build()
        .error_on_failure()
}

fn ensure_migraphx_registered(env: &Environment, library: &Path) -> Result<(), String> {
    let _guard = MIGRAPHX_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    if !env.devices().any(|d| d.ep().is_ok_and(|ep| ep == MIGRAPHX)) {
        env.register_ep_library(MIGRAPHX, library)
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn configure(
    mut builder: SessionBuilder,
    provider: Provider,
    env: &Environment,
    options: &ProviderOptions,
    enrichment: bool,
) -> Result<SessionBuilder, String> {
    let fail = |e: ort::Error| e.to_string();

    match provider {
        Provider::MiGraphX => {
            let library = options
                .migraphx_library
                .as_ref()
                .expect("checked by available");

            ensure_migraphx_registered(env, library)?;

            // only the first AMD GPU is used, as the provider takes no index
            let devices: Vec<_> = env
                .devices()
                .filter(|d| d.ep().is_ok_and(|ep| ep == MIGRAPHX))
                .take(1)
                .collect();

            if devices.is_empty() {
                return Err("the MIGraphX provider found no GPU".to_string());
            }

            let ep_options = [(
                format!("{MIGRAPHX}.cache_dir"),
                create_dir(&options.cache_dir.join("migraphx/ort"))?,
            )];
            builder = builder
                .with_devices(devices, Some(&ep_options))
                .map_err(|e| e.to_string())?;
        }
        Provider::Cuda(id) => cuda(id).register(&mut builder).map_err(fail)?,
        Provider::TensorRt => {
            let timing = create_dir(&options.cache_dir.join("tensorrt/ort"))?;
            let engines = create_dir(&options.cache_dir.join("tensorrt/ort/trt-engines"))?;
            ep::TensorRT::default()
                .with_device_id(0)
                .with_fp16(options.tensorrt_fp16)
                .with_timing_cache(true)
                .with_timing_cache_path(timing)
                .with_engine_cache(true)
                .with_engine_cache_path(engines)
                .build()
                .error_on_failure()
                .register(&mut builder)
                .map_err(fail)?;
            cuda(0).register(&mut builder).map_err(fail)?;
        }
        Provider::OpenVino => {
            ep::OpenVINO::default()
                .with_device_type("CPU")
                .with_cache_dir(create_dir(&options.cache_dir.join("openvino/ort"))?)
                .build()
                .error_on_failure()
                .register(&mut builder)
                .map_err(fail)?;
        }
        Provider::Cpu if enrichment => {
            let cpu_devices: Vec<_> = env
                .devices()
                .filter(|d| d.ep().is_ok_and(|ep| ep == CPU_EP))
                .collect();

            if !cpu_devices.is_empty() {
                builder = builder
                    .with_devices(cpu_devices, None)
                    .map_err(|e| e.to_string())?;
            } else {
                builder = builder
                    .with_auto_device(AutoDevicePolicy::PreferCPU)
                    .map_err(|e| e.to_string())?;
            }

            // Disable the CPU memory arena and thread spinning so periodic
            // enrichments do not retain large arenas or burn cores while idle.
            ep::CPU::default()
                .with_arena_allocator(false)
                .register(&mut builder)
                .map_err(fail)?;
            builder = builder
                .with_memory_pattern(true)
                .map_err(|e| e.to_string())?;
            builder = builder
                .with_intra_op_spinning(false)
                .map_err(|e| e.to_string())?;
        }
        // a session with no providers appended lets ONNX Runtime pick
        // hardware by policy, and ort defaults that to the most efficient
        // device (an NPU, or CoreML on macOS) rather than the CPU
        Provider::Cpu => {
            builder = builder
                .with_auto_device(AutoDevicePolicy::PreferCPU)
                .map_err(|e| e.to_string())?;
        }
    }

    Ok(builder)
}

pub struct LoadedEnrichment {
    pub session: Session,
    pub device: &'static str,
}

pub fn load_enrichment_session(
    env: &Environment,
    path: &Path,
    device: &str,
    model_type: &str,
    options: &ProviderOptions,
) -> Result<LoadedEnrichment, String> {
    if !path.is_file() {
        return Err(format!("model file not found: {}", path.display()));
    }

    let plan = enrichment_plan(device, model_type)?;
    let opt_level = enrichment_opt_level(model_type);
    let mut last_error = String::new();

    for &provider in &plan {
        if !available(provider, options) {
            continue;
        }

        let session = {
            let _gpu_guard = if provider.is_gpu() {
                Some(GPU_SESSION_LOCK.lock().unwrap_or_else(|p| p.into_inner()))
            } else {
                None
            };

            Session::builder(env)
                .map_err(|e| e.to_string())
                .and_then(|builder| {
                    builder
                        .with_optimization_level(opt_level)
                        .map_err(|e| e.to_string())
                })
                .and_then(|builder| configure(builder, provider, env, options, true))
                .and_then(|mut builder| builder.commit_from_file(path).map_err(|e| e.to_string()))
        };

        match session {
            Ok(session) => {
                return Ok(LoadedEnrichment {
                    session,
                    device: provider.enrichment_label(),
                });
            }
            Err(e) => {
                warning!(
                    "Failed to load enrichment {} on {}: {e}",
                    path.display(),
                    provider.enrichment_label()
                );
                last_error = e;
            }
        }
    }

    Err(format!("failed to load {}: {last_error}", path.display()))
}

/// Loads a Whisper ONNX encoder or decoder session on either CUDA (serialized
/// behind `GPU_SESSION_LOCK`, with `kSameAsRequested` arena strategy and
/// unified stream, without CUDA graphs) or CPU (`with_arena_allocator(false)`,
/// no intra-op spinning, bounded threads).
pub fn load_whisper_session(
    env: &Environment,
    path: &Path,
    use_cuda: bool,
    threads: usize,
) -> Result<Session, String> {
    if !path.is_file() {
        return Err(format!("model file not found: {}", path.display()));
    }

    let fail = |e: ort::Error| format!("failed to load {}: {e}", path.display());

    if use_cuda {
        let _gpu_guard = GPU_SESSION_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let mut builder = Session::builder(env)
            .map_err(fail)?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| e.to_string())?;
        cuda(0).register(&mut builder).map_err(|e| e.to_string())?;
        return builder.commit_from_file(path).map_err(fail);
    }

    let cpu_devices: Vec<_> = env
        .devices()
        .filter(|d| d.ep().is_ok_and(|ep| ep == CPU_EP))
        .collect();
    let mut builder = Session::builder(env)
        .map_err(fail)?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| e.to_string())?
        .with_intra_threads(threads.clamp(1, 4))
        .map_err(|e| e.to_string())?
        .with_inter_threads(1)
        .map_err(|e| e.to_string())?
        .with_intra_op_spinning(false)
        .map_err(|e| e.to_string())?
        .with_memory_pattern(true)
        .map_err(|e| e.to_string())?;

    if !cpu_devices.is_empty() {
        builder = builder
            .with_devices(cpu_devices, None)
            .map_err(|e| e.to_string())?;
    } else {
        builder = builder
            .with_auto_device(AutoDevicePolicy::PreferCPU)
            .map_err(|e| e.to_string())?;
    }

    ep::CPU::default()
        .with_arena_allocator(false)
        .register(&mut builder)
        .map_err(|e| e.to_string())?;

    builder.commit_from_file(path).map_err(fail)
}

pub struct Engine {
    session: Session,
    input_name: String,
    config: Config,
    pub provider: String,
}

impl Engine {
    pub fn load(env: &Environment, config: &Config) -> Result<Self, String> {
        let mut last_error = String::new();
        let options = config.provider_options();
        let plan = plan(&config.device, config.model_type)?;

        for &provider in &plan {
            if !available(provider, &options) {
                continue;
            }

            let session = {
                let _gpu_guard = if provider.is_gpu() {
                    Some(GPU_SESSION_LOCK.lock().unwrap_or_else(|p| p.into_inner()))
                } else {
                    None
                };

                Session::builder(env)
                    .map_err(|e| e.to_string())
                    .and_then(|builder| configure(builder, provider, env, &options, false))
                    .and_then(|mut builder| {
                        builder
                            .commit_from_file(&config.path)
                            .map_err(|e| e.to_string())
                    })
            };

            match session {
                Ok(session) => {
                    let input_name = session
                        .inputs()
                        .first()
                        .map(|input| input.name().to_string())
                        .ok_or("the model has no inputs")?;

                    // the CPU options stand in for each other quietly, but hardware
                    // that was asked for and isn't there is worth knowing about
                    let on_cpu = matches!(provider, Provider::OpenVino | Provider::Cpu);
                    let upper_device = config.device.trim().to_ascii_uppercase();
                    let wanted_gpu =
                        !matches!(upper_device.as_str(), "" | "AUTO" | "CPU" | "OPENVINO");

                    if wanted_gpu && on_cpu
                        || upper_device == "OPENVINO" && provider == Provider::Cpu
                    {
                        warning!(
                            "Device {} is not available, running on {} instead",
                            config.device,
                            provider.detector_label()
                        );
                    }

                    return Ok(Self {
                        session,
                        input_name,
                        config: config.clone(),
                        provider: provider.detector_label(),
                    });
                }
                Err(e) => {
                    warning!(
                        "Failed to load {} on {}: {e}",
                        config.path.display(),
                        provider.detector_label()
                    );
                    last_error = e;
                }
            }
        }

        Err(format!(
            "failed to load {}: {last_error}",
            config.path.display()
        ))
    }

    pub fn infer(&mut self, frame: &[u8]) -> Result<Vec<Output>, String> {
        let c = &self.config;
        let shape = input_shape(c.input_tensor, c.width, c.height);
        let fail = |e: ort::Error| e.to_string();

        let tensor: DynValue =
            match transform(frame, c.input_tensor, c.input_dtype, c.width, c.height) {
                Input::U8(data) => Tensor::from_array((shape, data)).map_err(fail)?.into_dyn(),
                Input::F32(data) => Tensor::from_array((shape, data)).map_err(fail)?.into_dyn(),
            };

        let outputs = if c.model_type == ModelType::Dfine {
            let sizes = Tensor::from_array(([1usize, 2], vec![c.height as i64, c.width as i64]))
                .map_err(fail)?;
            self.session
                .run(ort::inputs!["images" => tensor, "orig_target_sizes" => sizes])
                .map_err(fail)?
        } else {
            self.session
                .run(ort::inputs![self.input_name.as_str() => tensor])
                .map_err(fail)?
        };

        outputs.values().map(|value| to_output(&value)).collect()
    }

    pub fn detect(&mut self, frame: &[u8]) -> Result<Detections, String> {
        let outputs = self.infer(frame)?;
        decode::decode(
            self.config.model_type,
            &outputs,
            self.config.width,
            self.config.height,
        )
    }

    /// Run once on a blank frame, so one time costs (CUDA kernel compilation,
    /// TensorRT engine builds, MIGraphX compilation) are paid before the
    /// stuck detection watchdog is watching.
    pub fn warm_up(&mut self) -> Result<(), String> {
        info!("Warming up the detector, which can take a while the first time");
        let frame = vec![0u8; self.config.width * self.config.height * 3];
        self.detect(&frame).map(|_| ())
    }
}

fn to_output(value: &DynValue) -> Result<Output, String> {
    let ValueType::Tensor { ty, .. } = value.dtype() else {
        return Err(format!("unsupported model output {:?}", value.dtype()));
    };

    fn read<T: ort::value::PrimitiveTensorElementType + Copy>(
        value: &DynValue,
        convert: impl Fn(T) -> f32,
    ) -> Result<Output, String> {
        let (shape, data) = value.try_extract_tensor::<T>().map_err(|e| e.to_string())?;
        Ok(Output {
            shape: shape.iter().map(|&d| d.max(0) as usize).collect(),
            data: data.iter().copied().map(convert).collect(),
        })
    }

    match ty {
        TensorElementType::Float32 => read::<f32>(value, |v| v),
        TensorElementType::Float64 => read::<f64>(value, |v| v as f32),
        TensorElementType::Int64 => read::<i64>(value, |v| v as f32),
        TensorElementType::Int32 => read::<i32>(value, |v| v as f32),
        TensorElementType::Uint8 => read::<u8>(value, |v| v as f32),
        TensorElementType::Int8 => read::<i8>(value, |v| v as f32),
        other => Err(format!("unsupported model output type {other:?}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_package_library_is_found_in_site_packages() {
        let root = std::env::temp_dir().join(format!("frigate-ort-{}", std::process::id()));
        let capi = root.join("python3.14/site-packages/onnxruntime/capi");
        std::fs::create_dir_all(&capi).unwrap();
        for name in [
            "libonnxruntime.so.1.32.0",
            "libonnxruntime_providers_cuda.so",
            "onnxruntime_pybind11_state.so",
        ] {
            std::fs::write(capi.join(name), b"").unwrap();
        }

        assert_eq!(
            package_library(&root),
            Some(capi.join("libonnxruntime.so.1.32.0"))
        );
        assert_eq!(package_library(&root.join("missing")), None);

        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn devices_preserve_explicit_selections_and_fall_back_to_cpu() {
        assert_eq!(
            plan("", ModelType::Yolox).unwrap(),
            vec![
                Provider::MiGraphX,
                Provider::Cuda(0),
                Provider::OpenVino,
                Provider::Cpu
            ]
        );
        assert_eq!(
            plan("AUTO", ModelType::Yolox).unwrap(),
            vec![
                Provider::MiGraphX,
                Provider::Cuda(0),
                Provider::OpenVino,
                Provider::Cpu
            ]
        );
        assert_eq!(
            plan("GPU", ModelType::Yolox).unwrap(),
            vec![
                Provider::MiGraphX,
                Provider::Cuda(0),
                Provider::OpenVino,
                Provider::Cpu
            ]
        );
        assert_eq!(
            plan("CUDA", ModelType::Yolox).unwrap(),
            vec![Provider::Cuda(0), Provider::OpenVino, Provider::Cpu]
        );
        assert_eq!(
            plan("CUDA:0", ModelType::Yolox).unwrap(),
            vec![Provider::Cuda(0), Provider::OpenVino, Provider::Cpu]
        );
        assert_eq!(
            plan("CUDA:1", ModelType::Yolox).unwrap(),
            vec![Provider::Cuda(1), Provider::OpenVino, Provider::Cpu]
        );
        assert_eq!(
            plan("MIGraphX", ModelType::Yolox).unwrap(),
            vec![Provider::MiGraphX, Provider::OpenVino, Provider::Cpu]
        );
        assert_eq!(
            plan("ROCm", ModelType::Yolox).unwrap(),
            vec![Provider::MiGraphX, Provider::OpenVino, Provider::Cpu]
        );
        assert_eq!(
            plan("MIGraphX", ModelType::Dfine).unwrap(),
            vec![Provider::OpenVino, Provider::Cpu]
        );
        assert!(plan("CUDA:-1", ModelType::Yolox).is_err());
        assert!(plan("MIGraphX:-1", ModelType::Yolox).is_err());
        assert_eq!(
            plan("1", ModelType::Dfine).unwrap(),
            vec![Provider::Cuda(1), Provider::OpenVino, Provider::Cpu]
        );
        assert_eq!(
            plan("1", ModelType::Yolox).unwrap(),
            vec![Provider::Cuda(1), Provider::OpenVino, Provider::Cpu]
        );
        assert_eq!(
            plan("CPU", ModelType::Ssd).unwrap(),
            vec![Provider::OpenVino, Provider::Cpu]
        );
        assert_eq!(
            plan("cpu", ModelType::Yolox).unwrap(),
            vec![Provider::OpenVino, Provider::Cpu]
        );
        assert_eq!(
            plan("OpenVINO", ModelType::Yolox).unwrap(),
            vec![Provider::OpenVino, Provider::Cpu]
        );
        assert_eq!(
            plan("Tensorrt", ModelType::Yolox).unwrap()[..2],
            [Provider::TensorRt, Provider::Cuda(0)]
        );
        assert!(plan("-1", ModelType::Yolox).is_err());
        assert!(plan("UNKNOWN", ModelType::Yolox).is_err());
    }

    #[test]
    fn enrichment_plans_match_device_and_migraphx_rules() {
        assert_eq!(
            enrichment_plan("", "scrfd").unwrap(),
            vec![
                EnrichmentProvider::MiGraphX,
                EnrichmentProvider::Cuda(0),
                EnrichmentProvider::Cpu
            ]
        );
        assert_eq!(
            enrichment_plan("AUTO", "jina_v1").unwrap(),
            vec![
                EnrichmentProvider::MiGraphX,
                EnrichmentProvider::Cuda(0),
                EnrichmentProvider::Cpu
            ]
        );
        assert_eq!(
            enrichment_plan("GPU", "arcface").unwrap(),
            vec![
                EnrichmentProvider::MiGraphX,
                EnrichmentProvider::Cuda(0),
                EnrichmentProvider::Cpu
            ]
        );
        assert_eq!(
            enrichment_plan("GPU", "paddleocr").unwrap(),
            vec![EnrichmentProvider::Cuda(0), EnrichmentProvider::Cpu]
        );
        assert_eq!(
            enrichment_plan("AUTO", "jina_v2").unwrap(),
            vec![EnrichmentProvider::Cuda(0), EnrichmentProvider::Cpu]
        );
        assert_eq!(
            enrichment_plan("CPU", "jina_v1").unwrap(),
            vec![EnrichmentProvider::Cpu]
        );
        assert_eq!(
            enrichment_plan("OpenVINO", "arcface").unwrap(),
            vec![EnrichmentProvider::OpenVino, EnrichmentProvider::Cpu]
        );
        assert_eq!(
            enrichment_plan("Tensorrt", "yolov9_license_plate").unwrap(),
            vec![
                EnrichmentProvider::TensorRt,
                EnrichmentProvider::Cuda(0),
                EnrichmentProvider::Cpu
            ]
        );
        assert_eq!(
            enrichment_plan("0", "arcface").unwrap(),
            vec![
                EnrichmentProvider::MiGraphX,
                EnrichmentProvider::Cuda(0),
                EnrichmentProvider::Cpu
            ]
        );
        assert_eq!(
            enrichment_plan("0", "paddleocr").unwrap(),
            vec![EnrichmentProvider::Cuda(0), EnrichmentProvider::Cpu]
        );
        assert_eq!(
            enrichment_plan("1", "arcface").unwrap(),
            vec![EnrichmentProvider::Cuda(1), EnrichmentProvider::Cpu]
        );
        assert_eq!(
            enrichment_plan("CUDA:0", "arcface").unwrap(),
            vec![EnrichmentProvider::Cuda(0), EnrichmentProvider::Cpu]
        );
        assert_eq!(
            enrichment_plan("CUDA:1", "arcface").unwrap(),
            vec![EnrichmentProvider::Cuda(1), EnrichmentProvider::Cpu]
        );
        assert_eq!(
            enrichment_plan("MIGraphX", "arcface").unwrap(),
            vec![EnrichmentProvider::MiGraphX, EnrichmentProvider::Cpu]
        );
        assert_eq!(
            enrichment_plan("MIGraphX", "paddleocr").unwrap(),
            vec![EnrichmentProvider::Cpu]
        );
        assert!(enrichment_plan("-1", "arcface").is_err());
        assert!(enrichment_plan("UNKNOWN", "arcface").is_err());
    }

    #[test]
    fn enrichment_opt_levels_and_labels_match_python_contract() {
        assert_eq!(
            enrichment_opt_level("jina_v1"),
            GraphOptimizationLevel::Level1
        );
        assert_eq!(
            enrichment_opt_level("jina_v2"),
            GraphOptimizationLevel::Level2
        );
        assert_eq!(
            enrichment_opt_level("paddleocr"),
            GraphOptimizationLevel::All
        );
        assert_eq!(enrichment_opt_level(""), GraphOptimizationLevel::All);

        assert_eq!(EnrichmentProvider::Cuda(0).enrichment_label(), "CUDA");
        assert_eq!(EnrichmentProvider::TensorRt.enrichment_label(), "TensorRT");
        assert_eq!(EnrichmentProvider::MiGraphX.enrichment_label(), "MIGraphX");
        assert_eq!(EnrichmentProvider::OpenVino.enrichment_label(), "OpenVINO");
        assert_eq!(EnrichmentProvider::Cpu.enrichment_label(), "CPU");
    }
}
