//! Generic ONNX enrichment RPC server over a Unix domain socket.
//!
//! Shares the process's single ONNX Runtime [`Environment`] and per-GPU CUDA
//! primary context with object detection, so Python enrichment workers can
//! load and execute ONNX models without spawning a second CUDA context or
//! loading `onnxruntime` in Python.
//!
//! Wire framing (identical for requests and responses):
//! `[header_len: u32 LE][header_json: header_len UTF-8 bytes][payload_bytes...]`
//!
//! For `run` requests and responses, `payload_bytes` holds the concatenated
//! little-endian raw tensor buffers in the order listed by `inputs` / `outputs`,
//! with each tensor's exact byte length declared in its `bytes` field. All
//! other operations carry zero payload bytes.

use std::collections::HashMap;
use std::io::{ErrorKind, Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::JoinHandle;

use ort::environment::Environment;
use ort::session::{Session, SessionInputs};
use ort::value::{DynValue, Outlet, Tensor, TensorElementType, ValueType};
use serde::{Deserialize, Serialize};

use crate::config::ProviderOptions;
use crate::engine::load_enrichment_session;
use crate::error;
use crate::face::{
    FaceConfigureParams, FaceConfigureResult, FaceDetectCropResult, FaceEngine, FaceMatchResult,
    FaceProcessShmParams, FaceProcessShmResult,
};
use crate::semantic::{SemanticEngine, SemanticKind, SemanticLoadResult};
use crate::whisper::{
    WhisperBackend, WhisperEngine, WhisperSegmentsRequest, WhisperSegmentsResult,
    WhisperWavRequest, WhisperWavResult,
};

/// Maximum JSON header size accepted on the enrichment RPC socket (16 MiB).
pub const MAX_HEADER_BYTES: usize = 16 * 1024 * 1024;

/// Maximum concatenated tensor payload size accepted or returned (256 MiB).
pub const MAX_PAYLOAD_BYTES: usize = 256 * 1024 * 1024;

/// Supported primitive tensor element types on the enrichment wire protocol.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F64,
    I64,
    I32,
    I16,
    I8,
    U8,
    U16,
    U32,
    U64,
    Bool,
}

impl Dtype {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "f32" => Ok(Self::F32),
            "f64" => Ok(Self::F64),
            "i64" => Ok(Self::I64),
            "i32" => Ok(Self::I32),
            "i16" => Ok(Self::I16),
            "i8" => Ok(Self::I8),
            "u8" => Ok(Self::U8),
            "u16" => Ok(Self::U16),
            "u32" => Ok(Self::U32),
            "u64" => Ok(Self::U64),
            "bool" => Ok(Self::Bool),
            other => Err(format!("unsupported tensor dtype {other:?}")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::I64 => "i64",
            Self::I32 => "i32",
            Self::I16 => "i16",
            Self::I8 => "i8",
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::U32 => "u32",
            Self::U64 => "u64",
            Self::Bool => "bool",
        }
    }

    pub fn byte_size(self) -> usize {
        match self {
            Self::I8 | Self::U8 | Self::Bool => 1,
            Self::I16 | Self::U16 => 2,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F64 | Self::I64 | Self::U64 => 8,
        }
    }

    pub fn from_ort(ty: TensorElementType) -> Result<Self, String> {
        match ty {
            TensorElementType::Float32 => Ok(Self::F32),
            TensorElementType::Float64 => Ok(Self::F64),
            TensorElementType::Int64 => Ok(Self::I64),
            TensorElementType::Int32 => Ok(Self::I32),
            TensorElementType::Int16 => Ok(Self::I16),
            TensorElementType::Int8 => Ok(Self::I8),
            TensorElementType::Uint8 => Ok(Self::U8),
            TensorElementType::Uint16 => Ok(Self::U16),
            TensorElementType::Uint32 => Ok(Self::U32),
            TensorElementType::Uint64 => Ok(Self::U64),
            TensorElementType::Bool => Ok(Self::Bool),
            other => Err(format!("unsupported ONNX tensor element type {other:?}")),
        }
    }
}

/// Static input or output metadata reported by `load_model`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct IoMeta {
    pub name: String,
    pub dtype: String,
    /// Concrete non-negative dimensions, or `None` (`null`) for dynamic axes.
    pub shape: Vec<Option<i64>>,
}

/// Concrete runtime tensor descriptor used in `run` requests and responses.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct TensorSpec {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub bytes: usize,
}

/// Metadata returned when a model is loaded.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct LoadModelResult {
    pub model_id: u64,
    pub device: String,
    pub inputs: Vec<IoMeta>,
    pub outputs: Vec<IoMeta>,
}

/// Summary of one currently loaded enrichment model.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct LoadedModelInfo {
    pub model_id: u64,
    pub path: String,
    pub model_type: String,
    pub device: String,
}

/// Owned typed input tensor passed directly from native Rust pipelines to ONNX Runtime.
#[derive(Debug)]
pub enum NativeInput {
    F32 {
        name: String,
        shape: Vec<usize>,
        data: Vec<f32>,
    },
    I64 {
        name: String,
        shape: Vec<usize>,
        data: Vec<i64>,
    },
}

/// Float32 output tensor returned by native Rust pipeline inference.
#[derive(Clone, Debug)]
pub struct NativeOutput {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// Shared session loading and zero-serialization native inference interface
/// backing both [`SemanticEngine`] and [`FaceEngine`].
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

fn default_face_threshold() -> f32 {
    0.5
}

#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum Request {
    Ping,
    LoadModel {
        path: PathBuf,
        #[serde(default)]
        device: Option<String>,
        #[serde(default)]
        model_type: Option<String>,
    },
    Run {
        model_id: u64,
        inputs: Vec<TensorSpec>,
    },
    UnloadModel {
        model_id: u64,
    },
    LoadedDevices,
    SemanticLoad {
        kind: SemanticKind,
        model_path: PathBuf,
        #[serde(default)]
        device: Option<String>,
        #[serde(default)]
        tokenizer_path: Option<PathBuf>,
        #[serde(default)]
        preprocessor_config_path: Option<PathBuf>,
    },
    SemanticEmbedText {
        model_id: u64,
        texts: Vec<String>,
    },
    SemanticEmbedImages {
        model_id: u64,
        lengths: Vec<usize>,
    },
    FaceConfigure(FaceConfigureParams),
    FaceProcessShm(FaceProcessShmParams),
    FaceRecognize {
        image_bytes: usize,
        #[serde(default = "default_face_threshold")]
        threshold: f32,
    },
    FaceDetectCrop {
        image_bytes: usize,
        #[serde(default = "default_face_threshold")]
        threshold: f32,
    },
    FaceReprocess {
        image_path: PathBuf,
        #[serde(default = "default_face_threshold")]
        threshold: f32,
    },
    FaceClearGallery,
    WhisperTranscribeWav {
        #[serde(default)]
        language: Option<String>,
        #[serde(default)]
        device: Option<String>,
        #[serde(default)]
        model_size: Option<String>,
        #[serde(default)]
        model_dir: Option<PathBuf>,
        wav_bytes: usize,
    },
    WhisperTranscribeSegments {
        #[serde(default)]
        prompt: Option<String>,
        #[serde(default)]
        language: Option<String>,
        #[serde(default)]
        device: Option<String>,
        #[serde(default)]
        model_size: Option<String>,
        #[serde(default)]
        model_dir: Option<PathBuf>,
        audio_bytes: usize,
    },
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
enum ResponseHeader {
    Ok {
        ok: bool,
    },
    Error {
        ok: bool,
        error: String,
    },
    LoadModel {
        ok: bool,
        model_id: u64,
        device: String,
        inputs: Vec<IoMeta>,
        outputs: Vec<IoMeta>,
    },
    Run {
        ok: bool,
        outputs: Vec<TensorSpec>,
    },
    LoadedDevices {
        ok: bool,
        models: Vec<LoadedModelInfo>,
    },
    SemanticLoad {
        ok: bool,
        model_id: u64,
        device: String,
    },
    FaceConfigure {
        ok: bool,
        #[serde(flatten)]
        result: FaceConfigureResult,
    },
    FaceProcessShm {
        ok: bool,
        #[serde(flatten)]
        result: FaceProcessShmResult,
    },
    FaceMatch {
        ok: bool,
        #[serde(flatten)]
        result: FaceMatchResult,
    },
    FaceDetectCrop {
        ok: bool,
        #[serde(flatten)]
        result: FaceDetectCropResult,
    },
    WhisperTranscribeWav {
        ok: bool,
        #[serde(flatten)]
        result: WhisperWavResult,
    },
    WhisperTranscribeSegments {
        ok: bool,
        #[serde(flatten)]
        result: WhisperSegmentsResult,
    },
}

#[derive(Debug)]
enum FrameError {
    /// Framing violation where the connection can still be told the error
    /// before closing it.
    Protocol(String),
    /// Transport I/O failure or premature EOF.
    Fatal,
}

/// Write a single framed RPC message: `[u32 LE header_len][header_json][payload]`.
pub fn write_frame<W: Write>(
    writer: &mut W,
    header_json: &[u8],
    payload: &[u8],
) -> Result<(), String> {
    if header_json.len() > MAX_HEADER_BYTES {
        return Err(format!(
            "response header size {} exceeds maximum of {MAX_HEADER_BYTES} bytes",
            header_json.len()
        ));
    }

    if payload.len() > MAX_PAYLOAD_BYTES {
        return Err(format!(
            "response payload size {} exceeds maximum of {MAX_PAYLOAD_BYTES} bytes",
            payload.len()
        ));
    }

    let header_len = u32::try_from(header_json.len())
        .map_err(|_| "response header size exceeds u32".to_string())?;
    writer
        .write_all(&header_len.to_le_bytes())
        .map_err(|e| format!("failed to write frame header length: {e}"))?;
    writer
        .write_all(header_json)
        .map_err(|e| format!("failed to write frame header: {e}"))?;

    if !payload.is_empty() {
        writer
            .write_all(payload)
            .map_err(|e| format!("failed to write frame payload: {e}"))?;
    }

    writer
        .flush()
        .map_err(|e| format!("failed to flush frame: {e}"))
}

fn read_exact_retry<R: Read>(reader: &mut R, mut buf: &mut [u8]) -> std::io::Result<()> {
    while !buf.is_empty() {
        match reader.read(buf) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    ErrorKind::UnexpectedEof,
                    "unexpected EOF",
                ));
            }
            Ok(n) => buf = &mut buf[n..],
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Read the next frame's JSON header bytes. Returns `Ok(None)` on a clean EOF
/// between messages.
fn read_header_bytes<R: Read>(reader: &mut R) -> Result<Option<Vec<u8>>, FrameError> {
    let mut len_buf = [0u8; 4];
    let mut read = 0;

    while read < 4 {
        match reader.read(&mut len_buf[read..]) {
            Ok(0) if read == 0 => return Ok(None),
            Ok(0) => return Err(FrameError::Fatal),
            Ok(n) => read += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => return Err(FrameError::Fatal),
        }
    }

    let header_len = u32::from_le_bytes(len_buf) as usize;
    if header_len == 0 {
        return Err(FrameError::Protocol("empty frame header".to_string()));
    }

    if header_len > MAX_HEADER_BYTES {
        return Err(FrameError::Protocol(format!(
            "frame header size {header_len} exceeds maximum of {MAX_HEADER_BYTES} bytes"
        )));
    }

    let mut header = vec![0u8; header_len];
    read_exact_retry(reader, &mut header).map_err(|_| FrameError::Fatal)?;
    Ok(Some(header))
}

fn total_tensor_bytes(specs: &[TensorSpec]) -> Result<usize, String> {
    let mut total = 0usize;
    for spec in specs {
        total = total
            .checked_add(spec.bytes)
            .ok_or_else(|| "total tensor payload size overflowed".to_string())?;
        if total > MAX_PAYLOAD_BYTES {
            return Err(format!(
                "tensor payload size {total} exceeds maximum of {MAX_PAYLOAD_BYTES} bytes"
            ));
        }
    }
    Ok(total)
}

fn expected_tensor_bytes(dtype: Dtype, shape: &[usize]) -> Result<usize, String> {
    let mut elements = 1usize;
    for &dim in shape {
        i64::try_from(dim).map_err(|_| format!("tensor dimension {dim} exceeds i64::MAX"))?;
        elements = elements
            .checked_mul(dim)
            .ok_or_else(|| format!("tensor shape {shape:?} overflows element count"))?;
    }

    elements
        .checked_mul(dtype.byte_size())
        .ok_or_else(|| format!("tensor shape {shape:?} overflows byte size"))
}

/// Validate a tensor descriptor against a raw little-endian slice.
fn validate_tensor_bytes(spec: &TensorSpec, raw: &[u8]) -> Result<Dtype, String> {
    let dtype = Dtype::parse(&spec.dtype)?;
    let expected = expected_tensor_bytes(dtype, &spec.shape)?;

    if spec.bytes != expected {
        return Err(format!(
            "input {:?} declared {} bytes, expected {} for shape {:?} and dtype {}",
            spec.name,
            spec.bytes,
            expected,
            spec.shape,
            dtype.as_str()
        ));
    }

    if raw.len() != expected {
        return Err(format!(
            "input {:?} payload has {} bytes, expected {expected}",
            spec.name,
            raw.len()
        ));
    }

    Ok(dtype)
}

fn bytes_to_ort_tensor(spec: &TensorSpec, raw: &[u8]) -> Result<DynValue, String> {
    let dtype = validate_tensor_bytes(spec, raw)?;
    let shape = spec.shape.clone();
    let fail = |e: ort::Error| e.to_string();

    match dtype {
        Dtype::F32 => {
            let data: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            Tensor::from_array((shape, data))
                .map_err(fail)
                .map(Tensor::into_dyn)
        }
        Dtype::F64 => {
            let data: Vec<f64> = raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| f64::from_le_bytes(*b))
                .collect();
            Tensor::from_array((shape, data))
                .map_err(fail)
                .map(Tensor::into_dyn)
        }
        Dtype::I64 => {
            let data: Vec<i64> = raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| i64::from_le_bytes(*b))
                .collect();
            Tensor::from_array((shape, data))
                .map_err(fail)
                .map(Tensor::into_dyn)
        }
        Dtype::I32 => {
            let data: Vec<i32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| i32::from_le_bytes(*b))
                .collect();
            Tensor::from_array((shape, data))
                .map_err(fail)
                .map(Tensor::into_dyn)
        }
        Dtype::I16 => {
            let data: Vec<i16> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| i16::from_le_bytes(*b))
                .collect();
            Tensor::from_array((shape, data))
                .map_err(fail)
                .map(Tensor::into_dyn)
        }
        Dtype::I8 => {
            let data: Vec<i8> = raw.iter().map(|&b| b as i8).collect();
            Tensor::from_array((shape, data))
                .map_err(fail)
                .map(Tensor::into_dyn)
        }
        Dtype::U8 => Tensor::from_array((shape, raw.to_vec()))
            .map_err(fail)
            .map(Tensor::into_dyn),
        Dtype::U16 => {
            let data: Vec<u16> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_le_bytes(*b))
                .collect();
            Tensor::from_array((shape, data))
                .map_err(fail)
                .map(Tensor::into_dyn)
        }
        Dtype::U32 => {
            let data: Vec<u32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect();
            Tensor::from_array((shape, data))
                .map_err(fail)
                .map(Tensor::into_dyn)
        }
        Dtype::U64 => {
            let data: Vec<u64> = raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| u64::from_le_bytes(*b))
                .collect();
            Tensor::from_array((shape, data))
                .map_err(fail)
                .map(Tensor::into_dyn)
        }
        Dtype::Bool => {
            let data: Vec<bool> = raw.iter().map(|&b| b != 0).collect();
            Tensor::from_array((shape, data))
                .map_err(fail)
                .map(Tensor::into_dyn)
        }
    }
}

fn reserve_output_bytes(out: &mut Vec<u8>, additional: usize) -> Result<(), String> {
    let total = out
        .len()
        .checked_add(additional)
        .ok_or_else(|| "output payload size overflowed".to_string())?;
    if total > MAX_PAYLOAD_BYTES {
        return Err(format!(
            "output payload size {total} exceeds maximum of {MAX_PAYLOAD_BYTES} bytes"
        ));
    }
    out.reserve(additional);
    Ok(())
}

fn extract_shape_usize(name: &str, shape: &[i64]) -> Result<Vec<usize>, String> {
    shape
        .iter()
        .map(|&d| {
            usize::try_from(d).map_err(|_| format!("negative output dimension {d} in {name:?}"))
        })
        .collect()
}

fn ort_value_to_bytes(
    name: &str,
    value: &DynValue,
    out_payload: &mut Vec<u8>,
) -> Result<TensorSpec, String> {
    let ValueType::Tensor { ty, .. } = value.dtype() else {
        return Err(format!(
            "unsupported output value type for {name:?}: {:?}",
            value.dtype()
        ));
    };

    let dtype = Dtype::from_ort(*ty)?;
    let fail = |e: ort::Error| e.to_string();

    macro_rules! extract_le {
        ($rust_ty:ty, $width:expr) => {{
            let (shape, data) = value.try_extract_tensor::<$rust_ty>().map_err(fail)?;
            let shape = extract_shape_usize(name, shape)?;
            let bytes = data
                .len()
                .checked_mul($width)
                .ok_or_else(|| format!("output {name:?} byte length overflowed"))?;
            reserve_output_bytes(out_payload, bytes)?;
            for &v in data {
                out_payload.extend_from_slice(&v.to_le_bytes());
            }
            (shape, bytes)
        }};
    }

    let (shape, bytes) = match dtype {
        Dtype::F32 => extract_le!(f32, 4),
        Dtype::F64 => extract_le!(f64, 8),
        Dtype::I64 => extract_le!(i64, 8),
        Dtype::I32 => extract_le!(i32, 4),
        Dtype::I16 => extract_le!(i16, 2),
        Dtype::I8 => {
            let (shape, data) = value.try_extract_tensor::<i8>().map_err(fail)?;
            let shape = extract_shape_usize(name, shape)?;
            let bytes = data.len();
            reserve_output_bytes(out_payload, bytes)?;
            out_payload.extend(data.iter().map(|&v| v as u8));
            (shape, bytes)
        }
        Dtype::U8 => {
            let (shape, data) = value.try_extract_tensor::<u8>().map_err(fail)?;
            let shape = extract_shape_usize(name, shape)?;
            let bytes = data.len();
            reserve_output_bytes(out_payload, bytes)?;
            out_payload.extend_from_slice(data);
            (shape, bytes)
        }
        Dtype::U16 => extract_le!(u16, 2),
        Dtype::U32 => extract_le!(u32, 4),
        Dtype::U64 => extract_le!(u64, 8),
        Dtype::Bool => {
            let (shape, data) = value.try_extract_tensor::<bool>().map_err(fail)?;
            let shape = extract_shape_usize(name, shape)?;
            let bytes = data.len();
            reserve_output_bytes(out_payload, bytes)?;
            out_payload.extend(data.iter().map(|&v| u8::from(v)));
            (shape, bytes)
        }
    };

    Ok(TensorSpec {
        name: name.to_string(),
        dtype: dtype.as_str().to_string(),
        shape,
        bytes,
    })
}

fn outlet_meta(outlet: &Outlet) -> IoMeta {
    match outlet.dtype() {
        ValueType::Tensor { ty, shape, .. } => IoMeta {
            name: outlet.name().to_string(),
            dtype: ty.to_string(),
            shape: shape.iter().map(|&d| (d >= 0).then_some(d)).collect(),
        },
        other => IoMeta {
            name: outlet.name().to_string(),
            dtype: other.to_string(),
            shape: Vec::new(),
        },
    }
}

/// Handler interface backing [`EnrichmentServer`], enabling unit tests over a
/// real Unix socket without requiring `libonnxruntime` to be loaded.
pub trait EnrichmentHandler: Send + Sync + 'static {
    fn load_model(
        &self,
        path: PathBuf,
        device: String,
        model_type: String,
    ) -> Result<LoadModelResult, String>;

    fn run(
        &self,
        model_id: u64,
        inputs: Vec<TensorSpec>,
        payload: &[u8],
    ) -> Result<(Vec<TensorSpec>, Vec<u8>), String>;

    fn unload_model(&self, model_id: u64) -> Result<(), String>;

    fn loaded_devices(&self) -> Vec<LoadedModelInfo>;

    fn semantic_load(
        &self,
        kind: SemanticKind,
        model_path: PathBuf,
        device: String,
        tokenizer_path: Option<PathBuf>,
        preprocessor_config_path: Option<PathBuf>,
    ) -> Result<SemanticLoadResult, String>;

    fn semantic_embed_text(
        &self,
        model_id: u64,
        texts: Vec<String>,
    ) -> Result<(Vec<TensorSpec>, Vec<u8>), String>;

    fn semantic_embed_images(
        &self,
        model_id: u64,
        lengths: &[usize],
        payload: &[u8],
    ) -> Result<(Vec<TensorSpec>, Vec<u8>), String>;

    fn face_configure(&self, params: FaceConfigureParams) -> Result<FaceConfigureResult, String>;

    fn face_process_shm(
        &self,
        params: FaceProcessShmParams,
        raw_rgb: &[u8],
    ) -> Result<(FaceProcessShmResult, Vec<u8>), String>;

    fn face_recognize(&self, image_bytes: &[u8], threshold: f32)
    -> Result<FaceMatchResult, String>;

    fn face_detect_crop(
        &self,
        image_bytes: &[u8],
        threshold: f32,
    ) -> Result<FaceDetectCropResult, String>;

    fn face_reprocess(&self, image_path: &Path, threshold: f32) -> Result<FaceMatchResult, String>;

    fn face_clear_gallery(&self) -> Result<(), String>;

    fn whisper_transcribe_wav(
        &self,
        req: WhisperWavRequest<'_>,
    ) -> Result<WhisperWavResult, String>;

    fn whisper_transcribe_segments(
        &self,
        req: WhisperSegmentsRequest<'_>,
    ) -> Result<WhisperSegmentsResult, String>;
}

type ModelKey = (PathBuf, String, String);

struct LoadedSession<S> {
    session: S,
    device: String,
    inputs: Vec<IoMeta>,
    outputs: Vec<IoMeta>,
}

trait SessionBackend<S>: Send + Sync + 'static {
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

/// Concurrent session store that deduplicates `(path, device, model_type)` and
/// builds sessions outside the registry write lock so slow loads never block
/// inference on other loaded models.
struct SessionStore<S, B> {
    backend: B,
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
    fn new(backend: B) -> Self {
        Self {
            backend,
            next_id: AtomicU64::new(1),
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

    fn run(
        &self,
        model_id: u64,
        inputs: &[TensorSpec],
        payload: &[u8],
    ) -> Result<(Vec<TensorSpec>, Vec<u8>), String> {
        let entry = {
            let sessions = self.sessions.read().unwrap_or_else(|p| p.into_inner());
            sessions.get(&model_id).cloned()
        }
        .ok_or_else(|| format!("unknown model_id {model_id}"))?;

        let mut session = entry.session.lock().unwrap_or_else(|p| p.into_inner());
        self.backend.run(&mut session, inputs, payload)
    }

    fn run_native(
        &self,
        model_id: u64,
        inputs: Vec<NativeInput>,
    ) -> Result<Vec<NativeOutput>, String> {
        let entry = {
            let sessions = self.sessions.read().unwrap_or_else(|p| p.into_inner());
            sessions.get(&model_id).cloned()
        }
        .ok_or_else(|| format!("unknown model_id {model_id}"))?;

        let mut session = entry.session.lock().unwrap_or_else(|p| p.into_inner());
        self.backend.run_native(&mut session, inputs)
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
        SessionStore::load_model(self, path, device, model_type)
    }

    fn run_native(
        &self,
        model_id: u64,
        inputs: Vec<NativeInput>,
    ) -> Result<Vec<NativeOutput>, String> {
        SessionStore::run_native(self, model_id, inputs)
    }
}

fn ort_value_to_native_f32(name: &str, value: &DynValue) -> Result<NativeOutput, String> {
    let ValueType::Tensor { ty, .. } = value.dtype() else {
        return Err(format!(
            "unsupported output value type for {name:?}: {:?}",
            value.dtype()
        ));
    };

    fn extract<T: ort::value::PrimitiveTensorElementType + Copy>(
        name: &str,
        value: &DynValue,
        convert: impl Fn(T) -> f32,
    ) -> Result<NativeOutput, String> {
        let (shape, data) = value.try_extract_tensor::<T>().map_err(|e| e.to_string())?;
        let shape = extract_shape_usize(name, shape)?;
        Ok(NativeOutput {
            name: name.to_string(),
            shape,
            data: data.iter().copied().map(convert).collect(),
        })
    }

    match ty {
        TensorElementType::Float32 => extract::<f32>(name, value, |v| v),
        TensorElementType::Float64 => extract::<f64>(name, value, |v| v as f32),
        TensorElementType::Int64 => extract::<i64>(name, value, |v| v as f32),
        TensorElementType::Int32 => extract::<i32>(name, value, |v| v as f32),
        TensorElementType::Uint8 => extract::<u8>(name, value, |v| v as f32),
        TensorElementType::Int8 => extract::<i8>(name, value, |v| v as f32),
        other => Err(format!(
            "unsupported native output tensor element type {other:?} for {name:?}"
        )),
    }
}

struct OrtBackend {
    env: Environment,
    options: ProviderOptions,
}

impl SessionBackend<Session> for OrtBackend {
    fn load(
        &self,
        path: &Path,
        device: &str,
        model_type: &str,
    ) -> Result<LoadedSession<Session>, String> {
        let loaded = load_enrichment_session(&self.env, path, device, model_type, &self.options)?;
        let inputs = loaded.session.inputs().iter().map(outlet_meta).collect();
        let outputs = loaded.session.outputs().iter().map(outlet_meta).collect();

        Ok(LoadedSession {
            session: loaded.session,
            device: loaded.device.to_string(),
            inputs,
            outputs,
        })
    }

    fn run(
        &self,
        session: &mut Session,
        inputs: &[TensorSpec],
        payload: &[u8],
    ) -> Result<(Vec<TensorSpec>, Vec<u8>), String> {
        let mut offset = 0usize;
        let mut ort_inputs: Vec<(String, DynValue)> = Vec::with_capacity(inputs.len());

        for spec in inputs {
            let end = offset
                .checked_add(spec.bytes)
                .ok_or_else(|| "input payload offset overflowed".to_string())?;
            let raw = payload.get(offset..end).ok_or_else(|| {
                format!(
                    "input {:?} requires bytes {offset}..{end}, payload has {} bytes",
                    spec.name,
                    payload.len()
                )
            })?;
            offset = end;

            let tensor = bytes_to_ort_tensor(spec, raw)?;
            ort_inputs.push((spec.name.clone(), tensor));
        }

        let outputs = session
            .run(SessionInputs::from(ort_inputs))
            .map_err(|e| format!("inference failed: {e}"))?;

        let mut out_specs = Vec::with_capacity(outputs.len());
        let mut out_payload = Vec::new();
        for (name, value) in outputs.iter() {
            let spec = ort_value_to_bytes(name, &value, &mut out_payload)?;
            out_specs.push(spec);
        }

        Ok((out_specs, out_payload))
    }

    fn run_native(
        &self,
        session: &mut Session,
        inputs: Vec<NativeInput>,
    ) -> Result<Vec<NativeOutput>, String> {
        let fail = |e: ort::Error| e.to_string();
        let mut ort_inputs: Vec<(String, DynValue)> = Vec::with_capacity(inputs.len());

        for input in inputs {
            match input {
                NativeInput::F32 { name, shape, data } => {
                    let tensor = Tensor::from_array((shape, data)).map_err(fail)?.into_dyn();
                    ort_inputs.push((name, tensor));
                }
                NativeInput::I64 { name, shape, data } => {
                    let tensor = Tensor::from_array((shape, data)).map_err(fail)?.into_dyn();
                    ort_inputs.push((name, tensor));
                }
            }
        }

        let outputs = session
            .run(SessionInputs::from(ort_inputs))
            .map_err(|e| format!("inference failed: {e}"))?;

        let mut results = Vec::with_capacity(outputs.len());
        for (name, value) in outputs.iter() {
            results.push(ort_value_to_native_f32(name, &value)?);
        }
        Ok(results)
    }
}

struct EnrichmentService<S, B> {
    store: Arc<SessionStore<S, B>>,
    semantic: SemanticEngine,
    face: FaceEngine,
    whisper: Arc<dyn WhisperBackend>,
}

impl<S, B> EnrichmentService<S, B>
where
    S: Send + 'static,
    B: SessionBackend<S>,
{
    fn with_whisper(backend: B, shm_dir: PathBuf, whisper: Arc<dyn WhisperBackend>) -> Self {
        let store = Arc::new(SessionStore::new(backend));
        let runner: Arc<dyn ModelRunner> = store.clone();
        let semantic = SemanticEngine::new(runner.clone());
        let face = FaceEngine::new(runner, shm_dir);
        Self {
            store,
            semantic,
            face,
            whisper,
        }
    }
}

impl<S, B> EnrichmentHandler for EnrichmentService<S, B>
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
        self.store.load_model(path, device, model_type)
    }

    fn run(
        &self,
        model_id: u64,
        inputs: Vec<TensorSpec>,
        payload: &[u8],
    ) -> Result<(Vec<TensorSpec>, Vec<u8>), String> {
        self.store.run(model_id, &inputs, payload)
    }

    fn unload_model(&self, model_id: u64) -> Result<(), String> {
        self.semantic.remove(model_id);
        self.store.unload_model(model_id);
        Ok(())
    }

    fn loaded_devices(&self) -> Vec<LoadedModelInfo> {
        self.store.loaded_devices()
    }

    fn semantic_load(
        &self,
        kind: SemanticKind,
        model_path: PathBuf,
        device: String,
        tokenizer_path: Option<PathBuf>,
        preprocessor_config_path: Option<PathBuf>,
    ) -> Result<SemanticLoadResult, String> {
        self.semantic.load(
            kind,
            model_path,
            device,
            tokenizer_path,
            preprocessor_config_path,
        )
    }

    fn semantic_embed_text(
        &self,
        model_id: u64,
        texts: Vec<String>,
    ) -> Result<(Vec<TensorSpec>, Vec<u8>), String> {
        self.semantic.embed_text(model_id, texts)
    }

    fn semantic_embed_images(
        &self,
        model_id: u64,
        lengths: &[usize],
        payload: &[u8],
    ) -> Result<(Vec<TensorSpec>, Vec<u8>), String> {
        self.semantic.embed_images(model_id, lengths, payload)
    }

    fn face_configure(&self, params: FaceConfigureParams) -> Result<FaceConfigureResult, String> {
        self.face.configure(params)
    }

    fn face_process_shm(
        &self,
        params: FaceProcessShmParams,
        raw_rgb: &[u8],
    ) -> Result<(FaceProcessShmResult, Vec<u8>), String> {
        self.face.process_shm(params, raw_rgb)
    }

    fn face_recognize(
        &self,
        image_bytes: &[u8],
        threshold: f32,
    ) -> Result<FaceMatchResult, String> {
        self.face.recognize(image_bytes, threshold)
    }

    fn face_detect_crop(
        &self,
        image_bytes: &[u8],
        threshold: f32,
    ) -> Result<FaceDetectCropResult, String> {
        self.face.detect_crop(image_bytes, threshold)
    }

    fn face_reprocess(&self, image_path: &Path, threshold: f32) -> Result<FaceMatchResult, String> {
        self.face.reprocess(image_path, threshold)
    }

    fn face_clear_gallery(&self) -> Result<(), String> {
        self.face.clear_gallery();
        Ok(())
    }

    fn whisper_transcribe_wav(
        &self,
        req: WhisperWavRequest<'_>,
    ) -> Result<WhisperWavResult, String> {
        self.whisper.transcribe_wav(req)
    }

    fn whisper_transcribe_segments(
        &self,
        req: WhisperSegmentsRequest<'_>,
    ) -> Result<WhisperSegmentsResult, String> {
        self.whisper.transcribe_segments(req)
    }
}

fn default_shm_dir() -> PathBuf {
    std::env::var_os("FRIGATE_SHM_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/dev/shm"))
}

/// Production registry of ONNX Runtime enrichment sessions sharing the
/// detector process's [`Environment`].
pub struct EnrichmentRegistry {
    service: EnrichmentService<Session, OrtBackend>,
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
        Self {
            service: EnrichmentService::with_whisper(OrtBackend { env, options }, shm_dir, whisper),
        }
    }
}

impl EnrichmentHandler for EnrichmentRegistry {
    fn load_model(
        &self,
        path: PathBuf,
        device: String,
        model_type: String,
    ) -> Result<LoadModelResult, String> {
        self.service.load_model(path, device, model_type)
    }

    fn run(
        &self,
        model_id: u64,
        inputs: Vec<TensorSpec>,
        payload: &[u8],
    ) -> Result<(Vec<TensorSpec>, Vec<u8>), String> {
        self.service.run(model_id, inputs, payload)
    }

    fn unload_model(&self, model_id: u64) -> Result<(), String> {
        self.service.unload_model(model_id)
    }

    fn loaded_devices(&self) -> Vec<LoadedModelInfo> {
        self.service.loaded_devices()
    }

    fn semantic_load(
        &self,
        kind: SemanticKind,
        model_path: PathBuf,
        device: String,
        tokenizer_path: Option<PathBuf>,
        preprocessor_config_path: Option<PathBuf>,
    ) -> Result<SemanticLoadResult, String> {
        self.service.semantic_load(
            kind,
            model_path,
            device,
            tokenizer_path,
            preprocessor_config_path,
        )
    }

    fn semantic_embed_text(
        &self,
        model_id: u64,
        texts: Vec<String>,
    ) -> Result<(Vec<TensorSpec>, Vec<u8>), String> {
        self.service.semantic_embed_text(model_id, texts)
    }

    fn semantic_embed_images(
        &self,
        model_id: u64,
        lengths: &[usize],
        payload: &[u8],
    ) -> Result<(Vec<TensorSpec>, Vec<u8>), String> {
        self.service
            .semantic_embed_images(model_id, lengths, payload)
    }

    fn face_configure(&self, params: FaceConfigureParams) -> Result<FaceConfigureResult, String> {
        self.service.face_configure(params)
    }

    fn face_process_shm(
        &self,
        params: FaceProcessShmParams,
        raw_rgb: &[u8],
    ) -> Result<(FaceProcessShmResult, Vec<u8>), String> {
        self.service.face_process_shm(params, raw_rgb)
    }

    fn face_recognize(
        &self,
        image_bytes: &[u8],
        threshold: f32,
    ) -> Result<FaceMatchResult, String> {
        self.service.face_recognize(image_bytes, threshold)
    }

    fn face_detect_crop(
        &self,
        image_bytes: &[u8],
        threshold: f32,
    ) -> Result<FaceDetectCropResult, String> {
        self.service.face_detect_crop(image_bytes, threshold)
    }

    fn face_reprocess(&self, image_path: &Path, threshold: f32) -> Result<FaceMatchResult, String> {
        self.service.face_reprocess(image_path, threshold)
    }

    fn face_clear_gallery(&self) -> Result<(), String> {
        self.service.face_clear_gallery()
    }

    fn whisper_transcribe_wav(
        &self,
        req: WhisperWavRequest<'_>,
    ) -> Result<WhisperWavResult, String> {
        self.service.whisper_transcribe_wav(req)
    }

    fn whisper_transcribe_segments(
        &self,
        req: WhisperSegmentsRequest<'_>,
    ) -> Result<WhisperSegmentsResult, String> {
        self.service.whisper_transcribe_segments(req)
    }
}

fn send_header(stream: &mut UnixStream, header: &ResponseHeader, payload: &[u8]) -> bool {
    let Ok(json) = serde_json::to_vec(header) else {
        return false;
    };
    write_frame(stream, &json, payload).is_ok()
}

fn send_error(stream: &mut UnixStream, message: String) -> bool {
    send_header(
        stream,
        &ResponseHeader::Error {
            ok: false,
            error: message,
        },
        &[],
    )
}

fn serve_connection(mut stream: UnixStream, handler: Arc<dyn EnrichmentHandler>) {
    loop {
        let header_bytes = match read_header_bytes(&mut stream) {
            Ok(Some(bytes)) => bytes,
            Ok(None) => break,
            Err(FrameError::Protocol(msg)) => {
                let _ = send_error(&mut stream, msg);
                break;
            }
            Err(FrameError::Fatal) => break,
        };

        let request: Request = match serde_json::from_slice(&header_bytes) {
            Ok(req) => req,
            Err(e) => {
                // Stream framing may be desynchronized if the client sent a
                // payload after a malformed header, so reply and close.
                let _ = send_error(&mut stream, format!("invalid request: {e}"));
                break;
            }
        };

        let (response, response_payload) = match request {
            Request::Ping => (ResponseHeader::Ok { ok: true }, Vec::new()),
            Request::LoadModel {
                path,
                device,
                model_type,
            } => match handler.load_model(
                path,
                device.unwrap_or_default(),
                model_type.unwrap_or_default(),
            ) {
                Ok(loaded) => (
                    ResponseHeader::LoadModel {
                        ok: true,
                        model_id: loaded.model_id,
                        device: loaded.device,
                        inputs: loaded.inputs,
                        outputs: loaded.outputs,
                    },
                    Vec::new(),
                ),
                Err(e) => (
                    ResponseHeader::Error {
                        ok: false,
                        error: e,
                    },
                    Vec::new(),
                ),
            },
            Request::Run { model_id, inputs } => {
                let payload_len = match total_tensor_bytes(&inputs) {
                    Ok(len) => len,
                    Err(e) => {
                        let _ = send_error(&mut stream, e);
                        break;
                    }
                };

                let mut payload = vec![0u8; payload_len];
                if payload_len > 0 && read_exact_retry(&mut stream, &mut payload).is_err() {
                    break;
                }

                match handler.run(model_id, inputs, &payload) {
                    Ok((outputs, out_payload)) => {
                        (ResponseHeader::Run { ok: true, outputs }, out_payload)
                    }
                    Err(e) => (
                        ResponseHeader::Error {
                            ok: false,
                            error: e,
                        },
                        Vec::new(),
                    ),
                }
            }
            Request::UnloadModel { model_id } => match handler.unload_model(model_id) {
                Ok(()) => (ResponseHeader::Ok { ok: true }, Vec::new()),
                Err(e) => (
                    ResponseHeader::Error {
                        ok: false,
                        error: e,
                    },
                    Vec::new(),
                ),
            },
            Request::LoadedDevices => (
                ResponseHeader::LoadedDevices {
                    ok: true,
                    models: handler.loaded_devices(),
                },
                Vec::new(),
            ),
            Request::SemanticLoad {
                kind,
                model_path,
                device,
                tokenizer_path,
                preprocessor_config_path,
            } => match handler.semantic_load(
                kind,
                model_path,
                device.unwrap_or_default(),
                tokenizer_path,
                preprocessor_config_path,
            ) {
                Ok(loaded) => (
                    ResponseHeader::SemanticLoad {
                        ok: true,
                        model_id: loaded.model_id,
                        device: loaded.device,
                    },
                    Vec::new(),
                ),
                Err(e) => (
                    ResponseHeader::Error {
                        ok: false,
                        error: e,
                    },
                    Vec::new(),
                ),
            },
            Request::SemanticEmbedText { model_id, texts } => {
                match handler.semantic_embed_text(model_id, texts) {
                    Ok((outputs, out_payload)) => {
                        (ResponseHeader::Run { ok: true, outputs }, out_payload)
                    }
                    Err(e) => (
                        ResponseHeader::Error {
                            ok: false,
                            error: e,
                        },
                        Vec::new(),
                    ),
                }
            }
            Request::SemanticEmbedImages { model_id, lengths } => {
                let payload_len = match lengths
                    .iter()
                    .try_fold(0usize, |acc, &len| acc.checked_add(len))
                {
                    Some(total) if total <= MAX_PAYLOAD_BYTES => total,
                    Some(total) => {
                        let _ = send_error(
                            &mut stream,
                            format!(
                                "image payload size {total} exceeds maximum of {MAX_PAYLOAD_BYTES} bytes"
                            ),
                        );
                        break;
                    }
                    None => {
                        let _ =
                            send_error(&mut stream, "image payload size overflowed".to_string());
                        break;
                    }
                };

                let mut payload = vec![0u8; payload_len];
                if payload_len > 0 && read_exact_retry(&mut stream, &mut payload).is_err() {
                    break;
                }

                match handler.semantic_embed_images(model_id, &lengths, &payload) {
                    Ok((outputs, out_payload)) => {
                        (ResponseHeader::Run { ok: true, outputs }, out_payload)
                    }
                    Err(e) => (
                        ResponseHeader::Error {
                            ok: false,
                            error: e,
                        },
                        Vec::new(),
                    ),
                }
            }
            Request::FaceConfigure(params) => match handler.face_configure(params) {
                Ok(result) => (
                    ResponseHeader::FaceConfigure { ok: true, result },
                    Vec::new(),
                ),
                Err(e) => (
                    ResponseHeader::Error {
                        ok: false,
                        error: e,
                    },
                    Vec::new(),
                ),
            },
            Request::FaceProcessShm(params) => {
                if params.raw_rgb_bytes > MAX_PAYLOAD_BYTES {
                    let _ = send_error(
                        &mut stream,
                        format!(
                            "raw RGB payload size {} exceeds maximum of {MAX_PAYLOAD_BYTES} bytes",
                            params.raw_rgb_bytes
                        ),
                    );
                    break;
                }

                let mut payload = vec![0u8; params.raw_rgb_bytes];
                if params.raw_rgb_bytes > 0 && read_exact_retry(&mut stream, &mut payload).is_err()
                {
                    break;
                }

                match handler.face_process_shm(params, &payload) {
                    Ok((result, crop_payload)) => (
                        ResponseHeader::FaceProcessShm { ok: true, result },
                        crop_payload,
                    ),
                    Err(e) => (
                        ResponseHeader::Error {
                            ok: false,
                            error: e,
                        },
                        Vec::new(),
                    ),
                }
            }
            Request::FaceRecognize {
                image_bytes,
                threshold,
            } => {
                if image_bytes > MAX_PAYLOAD_BYTES {
                    let _ = send_error(
                        &mut stream,
                        format!(
                            "image payload size {image_bytes} exceeds maximum of {MAX_PAYLOAD_BYTES} bytes"
                        ),
                    );
                    break;
                }
                let mut payload = vec![0u8; image_bytes];
                if image_bytes > 0 && read_exact_retry(&mut stream, &mut payload).is_err() {
                    break;
                }
                match handler.face_recognize(&payload, threshold) {
                    Ok(result) => (ResponseHeader::FaceMatch { ok: true, result }, Vec::new()),
                    Err(e) => (
                        ResponseHeader::Error {
                            ok: false,
                            error: e,
                        },
                        Vec::new(),
                    ),
                }
            }
            Request::FaceDetectCrop {
                image_bytes,
                threshold,
            } => {
                if image_bytes > MAX_PAYLOAD_BYTES {
                    let _ = send_error(
                        &mut stream,
                        format!(
                            "image payload size {image_bytes} exceeds maximum of {MAX_PAYLOAD_BYTES} bytes"
                        ),
                    );
                    break;
                }
                let mut payload = vec![0u8; image_bytes];
                if image_bytes > 0 && read_exact_retry(&mut stream, &mut payload).is_err() {
                    break;
                }
                match handler.face_detect_crop(&payload, threshold) {
                    Ok(result) => (
                        ResponseHeader::FaceDetectCrop { ok: true, result },
                        Vec::new(),
                    ),
                    Err(e) => (
                        ResponseHeader::Error {
                            ok: false,
                            error: e,
                        },
                        Vec::new(),
                    ),
                }
            }
            Request::FaceReprocess {
                image_path,
                threshold,
            } => match handler.face_reprocess(&image_path, threshold) {
                Ok(result) => (ResponseHeader::FaceMatch { ok: true, result }, Vec::new()),
                Err(e) => (
                    ResponseHeader::Error {
                        ok: false,
                        error: e,
                    },
                    Vec::new(),
                ),
            },
            Request::FaceClearGallery => match handler.face_clear_gallery() {
                Ok(()) => (ResponseHeader::Ok { ok: true }, Vec::new()),
                Err(e) => (
                    ResponseHeader::Error {
                        ok: false,
                        error: e,
                    },
                    Vec::new(),
                ),
            },
            Request::WhisperTranscribeWav {
                language,
                device,
                model_size,
                model_dir,
                wav_bytes,
            } => {
                if wav_bytes > MAX_PAYLOAD_BYTES {
                    let _ = send_error(
                        &mut stream,
                        format!(
                            "WAV payload size {wav_bytes} exceeds maximum of {MAX_PAYLOAD_BYTES} bytes"
                        ),
                    );
                    break;
                }

                let mut payload = vec![0u8; wav_bytes];
                if wav_bytes > 0 && read_exact_retry(&mut stream, &mut payload).is_err() {
                    break;
                }

                if payload.len() != wav_bytes {
                    let _ = send_error(
                        &mut stream,
                        format!(
                            "WAV payload size mismatch: got {} bytes, expected {wav_bytes}",
                            payload.len()
                        ),
                    );
                    break;
                }

                let device = device
                    .filter(|d| !d.is_empty())
                    .unwrap_or_else(|| "CPU".to_string());
                let model_size = model_size
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "small".to_string());

                match handler.whisper_transcribe_wav(WhisperWavRequest {
                    wav: &payload,
                    language: language.as_deref(),
                    device: &device,
                    model_size: &model_size,
                    model_dir: model_dir.as_deref(),
                }) {
                    Ok(result) => (
                        ResponseHeader::WhisperTranscribeWav { ok: true, result },
                        Vec::new(),
                    ),
                    Err(e) => (
                        ResponseHeader::Error {
                            ok: false,
                            error: e,
                        },
                        Vec::new(),
                    ),
                }
            }
            Request::WhisperTranscribeSegments {
                prompt,
                language,
                device,
                model_size,
                model_dir,
                audio_bytes,
            } => {
                if audio_bytes > MAX_PAYLOAD_BYTES {
                    let _ = send_error(
                        &mut stream,
                        format!(
                            "audio payload size {audio_bytes} exceeds maximum of {MAX_PAYLOAD_BYTES} bytes"
                        ),
                    );
                    break;
                }

                let mut payload = vec![0u8; audio_bytes];
                if audio_bytes > 0 && read_exact_retry(&mut stream, &mut payload).is_err() {
                    break;
                }

                if payload.len() != audio_bytes || !audio_bytes.is_multiple_of(4) {
                    (
                        ResponseHeader::Error {
                            ok: false,
                            error: format!(
                                "invalid audio payload size {audio_bytes}: must be a multiple of 4 bytes"
                            ),
                        },
                        Vec::new(),
                    )
                } else {
                    let audio: Vec<f32> = payload
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|b| f32::from_le_bytes(*b))
                        .collect();
                    let prompt = prompt.unwrap_or_default();
                    let device = device
                        .filter(|d| !d.is_empty())
                        .unwrap_or_else(|| "CPU".to_string());
                    let model_size = model_size
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| "auto".to_string());

                    match handler.whisper_transcribe_segments(WhisperSegmentsRequest {
                        audio: &audio,
                        prompt: &prompt,
                        language: language.as_deref(),
                        device: &device,
                        model_size: &model_size,
                        model_dir: model_dir.as_deref(),
                    }) {
                        Ok(result) => (
                            ResponseHeader::WhisperTranscribeSegments { ok: true, result },
                            Vec::new(),
                        ),
                        Err(e) => (
                            ResponseHeader::Error {
                                ok: false,
                                error: e,
                            },
                            Vec::new(),
                        ),
                    }
                }
            }
        };

        if !send_header(&mut stream, &response, &response_payload) {
            break;
        }
    }
}

/// Background Unix-domain-socket server accepting enrichment RPC connections.
pub struct EnrichmentServer {
    path: PathBuf,
    stop: Arc<AtomicBool>,
    accept_thread: Option<JoinHandle<()>>,
}

impl EnrichmentServer {
    /// Remove any stale socket file, bind `path`, and spawn the accept loop.
    pub fn start(path: PathBuf, handler: Arc<dyn EnrichmentHandler>) -> Result<Self, String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "can't create enrichment socket directory {}: {e}",
                    parent.display()
                )
            })?;
        }

        if std::fs::symlink_metadata(&path).is_ok() {
            let _ = std::fs::remove_file(&path);
        }

        let listener = UnixListener::bind(&path)
            .map_err(|e| format!("can't bind enrichment socket {}: {e}", path.display()))?;

        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = stop.clone();
        let accept_thread = std::thread::Builder::new()
            .name("enrichment:accept".to_string())
            .spawn(move || {
                for incoming in listener.incoming() {
                    if stop_flag.load(Ordering::Acquire) {
                        break;
                    }

                    match incoming {
                        Ok(stream) => {
                            let conn_handler = handler.clone();
                            if let Err(e) = std::thread::Builder::new()
                                .name("enrichment:conn".to_string())
                                .spawn(move || serve_connection(stream, conn_handler))
                            {
                                error!("Failed to spawn enrichment connection thread: {e}");
                            }
                        }
                        Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                        Err(e) => {
                            if !stop_flag.load(Ordering::Acquire) {
                                error!("Enrichment socket accept error: {e}");
                            }
                            break;
                        }
                    }
                }
            })
            .map_err(|e| format!("can't start enrichment accept thread: {e}"))?;

        Ok(Self {
            path,
            stop,
            accept_thread: Some(accept_thread),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Stop accepting new connections and remove the socket file.
    pub fn shutdown(&mut self) {
        if !self.stop.swap(true, Ordering::AcqRel) {
            // Wake the blocking accept() call so the accept thread exits promptly.
            let _ = UnixStream::connect(&self.path);
        }

        if let Some(handle) = self.accept_thread.take() {
            let _ = handle.join();
        }

        let _ = std::fs::remove_file(&self.path);
    }
}

impl Drop for EnrichmentServer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;
    use std::sync::Barrier;
    use std::sync::atomic::AtomicUsize;

    use serde_json::{Value, json};

    use super::*;

    fn temp_socket(name: &str) -> (PathBuf, PathBuf) {
        let dir =
            std::env::temp_dir().join(format!("frigate-enrichment-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("enrichment.sock");
        (dir, sock)
    }

    fn rpc_call(stream: &mut UnixStream, header: &Value, payload: &[u8]) -> (Value, Vec<u8>) {
        let json_bytes = serde_json::to_vec(header).unwrap();
        write_frame(stream, &json_bytes, payload).unwrap();

        let resp_header_bytes = read_header_bytes(stream).unwrap().unwrap();
        let resp_header: Value = serde_json::from_slice(&resp_header_bytes).unwrap();

        let op = header.get("op").and_then(Value::as_str);
        let payload_len: usize = if matches!(
            op,
            Some("run" | "semantic_embed_text" | "semantic_embed_images")
        ) {
            resp_header
                .get("outputs")
                .and_then(Value::as_array)
                .map(|outputs| {
                    outputs
                        .iter()
                        .map(|o| o["bytes"].as_u64().unwrap() as usize)
                        .sum()
                })
                .unwrap_or(0)
        } else if op == Some("face_process_shm") {
            resp_header
                .get("crop_bytes")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize
        } else {
            0
        };

        let mut resp_payload = vec![0u8; payload_len];
        if payload_len > 0 {
            read_exact_retry(stream, &mut resp_payload).unwrap();
        }

        (resp_header, resp_payload)
    }

    struct MockWhisperBackend;

    impl WhisperBackend for MockWhisperBackend {
        fn transcribe_wav(&self, req: WhisperWavRequest<'_>) -> Result<WhisperWavResult, String> {
            let samples = frigate_whisper::decode_wav_pcm16(req.wav)?;
            let use_cuda =
                req.device.eq_ignore_ascii_case("GPU") || req.device.eq_ignore_ascii_case("CUDA");
            let size = crate::whisper::resolve_model_size(req.model_size, use_cuda)?;
            let language = match req.language {
                Some(code) if !code.is_empty() && !code.eq_ignore_ascii_case("auto") => {
                    code.to_string()
                }
                _ => "en".to_string(),
            };
            let dir_suffix = req
                .model_dir
                .map(|p| format!(" dir={}", p.display()))
                .unwrap_or_default();
            Ok(WhisperWavResult {
                text: format!("wav {} samples{dir_suffix}", samples.len()),
                language,
                device: crate::whisper::device_label(use_cuda).to_string(),
                model_size: size.as_str().to_string(),
            })
        }

        fn transcribe_segments(
            &self,
            req: WhisperSegmentsRequest<'_>,
        ) -> Result<WhisperSegmentsResult, String> {
            let use_cuda =
                req.device.eq_ignore_ascii_case("GPU") || req.device.eq_ignore_ascii_case("CUDA");
            let size = crate::whisper::resolve_model_size(req.model_size, use_cuda)?;
            let language = match req.language {
                Some(code) if !code.is_empty() && !code.eq_ignore_ascii_case("auto") => {
                    code.to_string()
                }
                _ => "en".to_string(),
            };
            let word = if req.prompt.is_empty() {
                format!(" samples={}", req.audio.len())
            } else {
                format!(" {}:{}", req.prompt, req.audio.len())
            };
            Ok(WhisperSegmentsResult {
                language,
                device: crate::whisper::device_label(use_cuda).to_string(),
                model_size: size.as_str().to_string(),
                segments: vec![frigate_whisper::Segment {
                    end: 1.5,
                    no_speech_prob: 0.05,
                    words: vec![(0.25, 1.5, word)],
                }],
            })
        }
    }

    impl<S, B> EnrichmentService<S, B>
    where
        S: Send + 'static,
        B: SessionBackend<S>,
    {
        fn new(backend: B, shm_dir: PathBuf) -> Self {
            Self::with_whisper(backend, shm_dir, Arc::new(MockWhisperBackend))
        }
    }

    struct MockSession {
        dropped: Arc<AtomicBool>,
        model_type: String,
    }

    impl Drop for MockSession {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::Release);
        }
    }

    struct MockBackend {
        load_count: Arc<AtomicUsize>,
        dropped_flags: Mutex<Vec<Arc<AtomicBool>>>,
        slow_path: Option<(PathBuf, Arc<Barrier>, Arc<Barrier>)>,
    }

    impl MockBackend {
        fn new() -> Self {
            Self {
                load_count: Arc::new(AtomicUsize::new(0)),
                dropped_flags: Mutex::new(Vec::new()),
                slow_path: None,
            }
        }
    }

    impl SessionBackend<MockSession> for MockBackend {
        fn load(
            &self,
            path: &Path,
            device: &str,
            model_type: &str,
        ) -> Result<LoadedSession<MockSession>, String> {
            if let Some((ref slow, ref entered, ref release)) = self.slow_path
                && path == slow
            {
                entered.wait();
                release.wait();
            }

            if path == Path::new("/missing.onnx") {
                return Err("model file not found: /missing.onnx".to_string());
            }

            self.load_count.fetch_add(1, Ordering::Relaxed);
            let dropped = Arc::new(AtomicBool::new(false));
            self.dropped_flags.lock().unwrap().push(dropped.clone());

            let label = match device {
                "CPU" => "CPU",
                "OpenVINO" => "OpenVINO",
                "Tensorrt" => "TensorRT",
                _ => "CUDA",
            };

            let inputs = match model_type {
                "jina_v1" => vec![
                    IoMeta {
                        name: "input_ids".to_string(),
                        dtype: "i64".to_string(),
                        shape: vec![None, None],
                    },
                    IoMeta {
                        name: "attention_mask".to_string(),
                        dtype: "i64".to_string(),
                        shape: vec![None, None],
                    },
                ],
                _ => vec![IoMeta {
                    name: "input".to_string(),
                    dtype: "f32".to_string(),
                    shape: vec![None, Some(4)],
                }],
            };

            Ok(LoadedSession {
                session: MockSession {
                    dropped,
                    model_type: model_type.to_string(),
                },
                device: label.to_string(),
                inputs,
                outputs: vec![IoMeta {
                    name: "output".to_string(),
                    dtype: "f32".to_string(),
                    shape: vec![None, Some(4)],
                }],
            })
        }

        fn run(
            &self,
            _session: &mut MockSession,
            inputs: &[TensorSpec],
            payload: &[u8],
        ) -> Result<(Vec<TensorSpec>, Vec<u8>), String> {
            // Validate inputs and echo each f32 doubled to test payload round-trip.
            let mut offset = 0usize;
            let mut out_specs = Vec::new();
            let mut out_bytes = Vec::new();

            for spec in inputs {
                let raw = &payload[offset..offset + spec.bytes];
                offset += spec.bytes;
                let dtype = validate_tensor_bytes(spec, raw)?;
                match dtype {
                    Dtype::F32 => {
                        for chunk in raw.as_chunks::<4>().0 {
                            let v = f32::from_le_bytes(*chunk);
                            out_bytes.extend_from_slice(&(v * 2.0).to_le_bytes());
                        }
                    }
                    _ => out_bytes.extend_from_slice(raw),
                }
                out_specs.push(TensorSpec {
                    name: format!("out_{}", spec.name),
                    dtype: spec.dtype.clone(),
                    shape: spec.shape.clone(),
                    bytes: spec.bytes,
                });
            }

            Ok((out_specs, out_bytes))
        }

        fn run_native(
            &self,
            session: &mut MockSession,
            inputs: Vec<NativeInput>,
        ) -> Result<Vec<NativeOutput>, String> {
            match session.model_type.as_str() {
                "jina_v1" => {
                    let batch = match &inputs[0] {
                        NativeInput::F32 { shape, .. } | NativeInput::I64 { shape, .. } => shape[0],
                    };
                    Ok(vec![NativeOutput {
                        name: "embeddings".to_string(),
                        shape: vec![batch, 768],
                        data: vec![0.25f32; batch * 768],
                    }])
                }
                "jina_v2" => {
                    let batch = match &inputs[0] {
                        NativeInput::F32 { shape, .. } | NativeInput::I64 { shape, .. } => shape[0],
                    };
                    Ok(vec![
                        NativeOutput {
                            name: "o0".to_string(),
                            shape: vec![batch, batch],
                            data: vec![0.0; batch * batch],
                        },
                        NativeOutput {
                            name: "o1".to_string(),
                            shape: vec![batch, batch],
                            data: vec![0.0; batch * batch],
                        },
                        NativeOutput {
                            name: "text".to_string(),
                            shape: vec![batch, 1024],
                            data: vec![0.5f32; batch * 1024],
                        },
                        NativeOutput {
                            name: "vision".to_string(),
                            shape: vec![batch, 1024],
                            data: vec![0.75f32; batch * 1024],
                        },
                    ])
                }
                "scrfd" => {
                    let sizes: [usize; 3] = crate::face::SCRFD_STRIDES
                        .map(|s| (crate::face::SCRFD_INPUT_SIZE / s).pow(2) * 2);
                    let mut outputs = Vec::with_capacity(9);
                    for (i, &sz) in sizes.iter().enumerate() {
                        outputs.push(NativeOutput {
                            name: format!("s{i}"),
                            shape: vec![sz, 1],
                            data: vec![0.0f32; sz],
                        });
                    }
                    for (i, &sz) in sizes.iter().enumerate() {
                        outputs.push(NativeOutput {
                            name: format!("b{i}"),
                            shape: vec![sz, 4],
                            data: vec![0.0f32; sz * 4],
                        });
                    }
                    for (i, &sz) in sizes.iter().enumerate() {
                        outputs.push(NativeOutput {
                            name: format!("k{i}"),
                            shape: vec![sz, 10],
                            data: vec![0.0f32; sz * 10],
                        });
                    }
                    let cols = crate::face::SCRFD_INPUT_SIZE / 8;
                    let idx = ((320 / 8) * cols + 320 / 8) * 2;
                    outputs[0].data[idx] = 0.95;
                    for side in 0..4 {
                        outputs[3].data[idx * 4 + side] = 160.0 / 8.0;
                    }
                    for j in 0..5 {
                        let ox = crate::face::FACE_TEMPLATE[j][0] * (320.0 / 112.0) - 160.0;
                        let oy = crate::face::FACE_TEMPLATE[j][1] * (320.0 / 112.0) - 160.0;
                        outputs[6].data[idx * 10 + j * 2] = ox / 8.0;
                        outputs[6].data[idx * 10 + j * 2 + 1] = oy / 8.0;
                    }
                    Ok(outputs)
                }
                _ => Ok(vec![NativeOutput {
                    name: "emb".to_string(),
                    shape: vec![1, 4],
                    data: vec![1.0, 0.0, 0.0, 0.0],
                }]),
            }
        }
    }

    #[test]
    fn binary_frame_round_trip_and_limits() {
        let mut wire = Vec::new();
        let header = br#"{"op":"ping"}"#;
        let payload = [1u8, 2, 3, 4, 5];
        write_frame(&mut wire, header, &payload).unwrap();

        let mut cursor = Cursor::new(wire);
        let decoded_header = read_header_bytes(&mut cursor).unwrap().unwrap();
        assert_eq!(decoded_header, header);
        let mut decoded_payload = vec![0u8; payload.len()];
        read_exact_retry(&mut cursor, &mut decoded_payload).unwrap();
        assert_eq!(decoded_payload, payload);
        // Clean EOF after the frame returns Ok(None).
        assert!(read_header_bytes(&mut cursor).unwrap().is_none());

        // Oversized header is rejected without allocating.
        let oversized = ((MAX_HEADER_BYTES as u32) + 1).to_le_bytes();
        let mut cursor = Cursor::new(oversized.as_slice());
        assert!(matches!(
            read_header_bytes(&mut cursor),
            Err(FrameError::Protocol(_))
        ));

        // Zero-length header is rejected.
        let empty = 0u32.to_le_bytes();
        let mut cursor = Cursor::new(empty.as_slice());
        assert!(matches!(
            read_header_bytes(&mut cursor),
            Err(FrameError::Protocol(_))
        ));
    }

    #[test]
    fn dtype_validation_covers_all_supported_types_and_errors() {
        let cases = [
            ("f32", 4usize),
            ("f64", 8),
            ("i64", 8),
            ("i32", 4),
            ("i16", 2),
            ("i8", 1),
            ("u8", 1),
            ("u16", 2),
            ("u32", 4),
            ("u64", 8),
            ("bool", 1),
        ];

        for (name, width) in cases {
            let dtype = Dtype::parse(name).unwrap();
            assert_eq!(dtype.as_str(), name);
            assert_eq!(dtype.byte_size(), width);
            let spec = TensorSpec {
                name: "x".to_string(),
                dtype: name.to_string(),
                shape: vec![2, 3],
                bytes: 6 * width,
            };
            assert!(validate_tensor_bytes(&spec, &vec![0u8; 6 * width]).is_ok());
        }

        // Scalar tensor (empty shape -> 1 element).
        let scalar = TensorSpec {
            name: "s".to_string(),
            dtype: "i64".to_string(),
            shape: vec![],
            bytes: 8,
        };
        assert!(validate_tensor_bytes(&scalar, &[0u8; 8]).is_ok());

        // Mismatched byte length is rejected.
        let bad_len = TensorSpec {
            name: "bad".to_string(),
            dtype: "f32".to_string(),
            shape: vec![2, 2],
            bytes: 12,
        };
        assert!(validate_tensor_bytes(&bad_len, &[0u8; 12]).is_err());

        // Unknown dtype is rejected.
        assert!(Dtype::parse("complex128").is_err());

        // Oversized total payload is rejected.
        let huge = [TensorSpec {
            name: "big".to_string(),
            dtype: "u8".to_string(),
            shape: vec![MAX_PAYLOAD_BYTES + 1],
            bytes: MAX_PAYLOAD_BYTES + 1,
        }];
        assert!(total_tensor_bytes(&huge).is_err());
    }

    #[test]
    fn unix_socket_rpc_lifecycle_dedup_and_error_handling() {
        let (dir, sock) = temp_socket("lifecycle");
        let handler = Arc::new(EnrichmentService::new(MockBackend::new(), dir.clone()));
        let load_count = handler.store.backend.load_count.clone();

        let mut server = EnrichmentServer::start(sock.clone(), handler.clone()).unwrap();
        let mut client = UnixStream::connect(&sock).unwrap();

        // ping
        let (resp, payload) = rpc_call(&mut client, &json!({"op": "ping"}), &[]);
        assert_eq!(resp, json!({"ok": true}));
        assert!(payload.is_empty());

        // loaded_devices starts empty
        let (resp, _) = rpc_call(&mut client, &json!({"op": "loaded_devices"}), &[]);
        assert_eq!(resp, json!({"ok": true, "models": []}));

        // load_model error returns ok: false without killing the server
        let (resp, _) = rpc_call(
            &mut client,
            &json!({
                "op": "load_model",
                "path": "/missing.onnx",
                "device": "CPU",
                "model_type": "jina_v1"
            }),
            &[],
        );
        assert_eq!(resp["ok"], false);
        assert!(resp["error"].as_str().unwrap().contains("/missing.onnx"));

        // load_model succeeds and reports inputs/outputs with null for dynamic dims
        let (resp, _) = rpc_call(
            &mut client,
            &json!({
                "op": "load_model",
                "path": "/models/arcface.onnx",
                "device": "",
                "model_type": "arcface"
            }),
            &[],
        );
        assert_eq!(resp["ok"], true);
        let model_id = resp["model_id"].as_u64().unwrap();
        assert_eq!(resp["device"], "CUDA");
        assert_eq!(
            resp["inputs"],
            json!([{"name": "input", "dtype": "f32", "shape": [null, 4]}])
        );
        assert_eq!(load_count.load(Ordering::Relaxed), 1);

        // Deduplication: loading with device="AUTO" reuses the same model_id
        let (resp2, _) = rpc_call(
            &mut client,
            &json!({
                "op": "load_model",
                "path": "/models/arcface.onnx",
                "device": "AUTO",
                "model_type": "arcface"
            }),
            &[],
        );
        assert_eq!(resp2["ok"], true);
        assert_eq!(resp2["model_id"].as_u64().unwrap(), model_id);
        assert_eq!(load_count.load(Ordering::Relaxed), 1);

        // run round-trips binary little-endian tensor payload
        let input_vals = [1.5f32, -2.0, 3.25, 0.0];
        let mut input_bytes = Vec::new();
        for v in input_vals {
            input_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let (resp, out_payload) = rpc_call(
            &mut client,
            &json!({
                "op": "run",
                "model_id": model_id,
                "inputs": [{
                    "name": "input",
                    "dtype": "f32",
                    "shape": [1, 4],
                    "bytes": input_bytes.len()
                }]
            }),
            &input_bytes,
        );
        assert_eq!(resp["ok"], true);
        assert_eq!(resp["outputs"][0]["name"], "out_input");
        assert_eq!(resp["outputs"][0]["dtype"], "f32");
        assert_eq!(resp["outputs"][0]["shape"], json!([1, 4]));
        assert_eq!(resp["outputs"][0]["bytes"], 16);
        let out_vals: Vec<f32> = out_payload
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        assert_eq!(out_vals, vec![3.0, -4.0, 6.5, 0.0]);

        // loaded_devices lists the active model
        let (resp, _) = rpc_call(&mut client, &json!({"op": "loaded_devices"}), &[]);
        assert_eq!(
            resp,
            json!({
                "ok": true,
                "models": [{
                    "model_id": model_id,
                    "path": "/models/arcface.onnx",
                    "model_type": "arcface",
                    "device": "CUDA"
                }]
            })
        );

        // unload_model removes the model and drops the session
        let dropped_flag = handler.store.backend.dropped_flags.lock().unwrap()[0].clone();
        assert!(!dropped_flag.load(Ordering::Acquire));
        let (resp, _) = rpc_call(
            &mut client,
            &json!({"op": "unload_model", "model_id": model_id}),
            &[],
        );
        assert_eq!(resp, json!({"ok": true}));
        assert!(dropped_flag.load(Ordering::Acquire));

        let (resp, _) = rpc_call(&mut client, &json!({"op": "loaded_devices"}), &[]);
        assert_eq!(resp, json!({"ok": true, "models": []}));

        // run with unknown model_id returns error and keeps connection alive
        let (resp, _) = rpc_call(
            &mut client,
            &json!({
                "op": "run",
                "model_id": model_id,
                "inputs": [{
                    "name": "input",
                    "dtype": "f32",
                    "shape": [1, 4],
                    "bytes": input_bytes.len()
                }]
            }),
            &input_bytes,
        );
        assert_eq!(resp["ok"], false);
        assert!(resp["error"].as_str().unwrap().contains("unknown model_id"));

        // Connection is still synchronized and answers ping cleanly
        let (resp, _) = rpc_call(&mut client, &json!({"op": "ping"}), &[]);
        assert_eq!(resp, json!({"ok": true}));

        // Malformed JSON and oversized headers return error frames without crashing server
        {
            let mut bad_client = UnixStream::connect(&sock).unwrap();
            write_frame(&mut bad_client, b"not valid json", &[]).unwrap();
            let err_bytes = read_header_bytes(&mut bad_client).unwrap().unwrap();
            let err_val: Value = serde_json::from_slice(&err_bytes).unwrap();
            assert_eq!(err_val["ok"], false);
            assert!(
                err_val["error"]
                    .as_str()
                    .unwrap()
                    .contains("invalid request")
            );
        }
        {
            let mut huge_client = UnixStream::connect(&sock).unwrap();
            let oversized = ((MAX_HEADER_BYTES as u32) + 1).to_le_bytes();
            huge_client.write_all(&oversized).unwrap();
            let err_bytes = read_header_bytes(&mut huge_client).unwrap().unwrap();
            let err_val: Value = serde_json::from_slice(&err_bytes).unwrap();
            assert_eq!(err_val["ok"], false);
            assert!(
                err_val["error"]
                    .as_str()
                    .unwrap()
                    .contains("exceeds maximum")
            );
        }

        // Original healthy client still works
        let (resp, _) = rpc_call(&mut client, &json!({"op": "ping"}), &[]);
        assert_eq!(resp, json!({"ok": true}));

        drop(client);
        server.shutdown();
        assert!(!sock.exists());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn slow_model_load_does_not_block_inference_on_other_models() {
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let mut backend = MockBackend::new();
        backend.slow_path = Some((
            PathBuf::from("/models/slow.onnx"),
            entered.clone(),
            release.clone(),
        ));

        let store = Arc::new(SessionStore::new(backend));
        let fast = store
            .load_model(
                PathBuf::from("/models/fast.onnx"),
                "CPU".to_string(),
                "scrfd".to_string(),
            )
            .unwrap();

        let store_bg = store.clone();
        let load_thread = std::thread::spawn(move || {
            store_bg
                .load_model(
                    PathBuf::from("/models/slow.onnx"),
                    "CPU".to_string(),
                    "jina_v2".to_string(),
                )
                .unwrap()
        });

        // Wait until the slow model is actively inside backend.load().
        entered.wait();

        // Running the already-loaded fast model must complete immediately
        // without blocking on the slow load.
        let bytes = 4.0f32.to_le_bytes();
        let (outs, out_bytes) = store
            .run(
                fast.model_id,
                &[TensorSpec {
                    name: "x".to_string(),
                    dtype: "f32".to_string(),
                    shape: vec![1],
                    bytes: 4,
                }],
                &bytes,
            )
            .unwrap();
        assert_eq!(outs.len(), 1);
        assert_eq!(f32::from_le_bytes(out_bytes.try_into().unwrap()), 8.0f32);

        release.wait();
        let slow = load_thread.join().unwrap();
        assert_ne!(slow.model_id, fast.model_id);
        assert_eq!(store.loaded_devices().len(), 2);
    }

    #[test]
    fn semantic_and_face_rpc_round_trip() {
        use std::time::{Duration, Instant};

        use image::{ImageFormat, Rgb, RgbImage};

        let (dir, sock) = temp_socket("native-ops");
        let shm_dir = dir.join("shm");
        let face_dir = dir.join("faces");
        std::fs::create_dir_all(&shm_dir).unwrap();
        std::fs::create_dir_all(face_dir.join("alice")).unwrap();

        let tok_path = dir.join("tokenizer.json");
        std::fs::write(
            &tok_path,
            serde_json::to_string(&json!({
                "version": "1.0",
                "truncation": null,
                "padding": {
                    "strategy": {"Fixed": 8},
                    "direction": "Right",
                    "pad_to_multiple_of": null,
                    "pad_id": 0,
                    "pad_type_id": 0,
                    "pad_token": "[PAD]"
                },
                "added_tokens": [],
                "normalizer": null,
                "pre_tokenizer": {"type": "Whitespace"},
                "post_processor": null,
                "decoder": null,
                "model": {
                    "type": "WordLevel",
                    "vocab": {"[UNK]": 1, "hello": 2, "world": 3, "[PAD]": 0},
                    "unk_token": "[UNK]"
                }
            }))
            .unwrap(),
        )
        .unwrap();

        let cfg_path = dir.join("preprocessor_config.json");
        std::fs::write(
            &cfg_path,
            serde_json::to_string(&json!({
                "interpolation": "bicubic",
                "mean": [0.48145466, 0.4578275, 0.40821073],
                "resize_mode": "shortest",
                "size": 224,
                "std": [0.26862954, 0.26130258, 0.27577711]
            }))
            .unwrap(),
        )
        .unwrap();

        // Create a textured PNG for both semantic vision and face library/recognition.
        let mut img = RgbImage::new(160, 160);
        for y in 0..160u32 {
            for x in 0..160u32 {
                let c = if ((x / 4) + (y / 4)) % 2 == 0 {
                    220u8
                } else {
                    40u8
                };
                img.put_pixel(x, y, Rgb([c, c, c]));
            }
        }
        let alice_img_path = face_dir.join("alice/face1.png");
        img.save(&alice_img_path).unwrap();
        let mut png_bytes = Cursor::new(Vec::new());
        img.write_to(&mut png_bytes, ImageFormat::Png).unwrap();
        let png_bytes = png_bytes.into_inner();

        let handler = Arc::new(EnrichmentService::new(MockBackend::new(), shm_dir.clone()));
        let mut server = EnrichmentServer::start(sock.clone(), handler).unwrap();
        let mut client = UnixStream::connect(&sock).unwrap();

        // semantic_load (Jina v2) + deduplication + text + images
        let (resp, _) = rpc_call(
            &mut client,
            &json!({
                "op": "semantic_load",
                "kind": "jina_v2",
                "model_path": "/models/jina_v2.onnx",
                "device": "CPU",
                "tokenizer_path": tok_path.display().to_string(),
                "preprocessor_config_path": null
            }),
            &[],
        );
        assert_eq!(resp["ok"], true);
        let v2_id = resp["model_id"].as_u64().unwrap();

        let (resp, payload) = rpc_call(
            &mut client,
            &json!({
                "op": "semantic_embed_text",
                "model_id": v2_id,
                "texts": ["hello", "hello world"]
            }),
            &[],
        );
        assert_eq!(resp["ok"], true);
        assert_eq!(resp["outputs"][0]["shape"], json!([2, 768]));
        assert_eq!(payload.len(), 2 * 768 * 4);

        let (resp, payload) = rpc_call(
            &mut client,
            &json!({
                "op": "semantic_embed_images",
                "model_id": v2_id,
                "lengths": [png_bytes.len()]
            }),
            &png_bytes,
        );
        assert_eq!(resp["ok"], true);
        assert_eq!(resp["outputs"][0]["shape"], json!([1, 768]));
        assert_eq!(payload.len(), 768 * 4);

        // semantic_load (Jina v1 vision)
        let (resp, _) = rpc_call(
            &mut client,
            &json!({
                "op": "semantic_load",
                "kind": "jina_v1_vision",
                "model_path": "/models/jina_v1_vis.onnx",
                "device": "CPU",
                "tokenizer_path": null,
                "preprocessor_config_path": cfg_path.display().to_string()
            }),
            &[],
        );
        assert_eq!(resp["ok"], true);
        let v1_vis_id = resp["model_id"].as_u64().unwrap();
        let (resp, payload) = rpc_call(
            &mut client,
            &json!({
                "op": "semantic_embed_images",
                "model_id": v1_vis_id,
                "lengths": [png_bytes.len()]
            }),
            &png_bytes,
        );
        assert_eq!(resp["ok"], true);
        assert_eq!(resp["outputs"][0]["shape"], json!([1, 768]));
        assert_eq!(payload.len(), 768 * 4);

        // face_configure + wait for gallery + face_recognize + face_detect_crop + face_reprocess + face_process_shm
        let (resp, _) = rpc_call(
            &mut client,
            &json!({
                "op": "face_configure",
                "detector_path": "/models/scrfd.onnx",
                "detector_device": "CPU",
                "embedder_path": "/models/arcface.onnx",
                "embedder_device": "CPU",
                "embedder_model_type": "arcface",
                "face_dir": face_dir.display().to_string(),
                "unknown_score": 0.8,
                "blur_confidence_filter": true
            }),
            &[],
        );
        assert_eq!(resp["ok"], true);
        assert_eq!(resp["detector_device"], "CPU");
        assert_eq!(resp["embedder_device"], "CPU");

        let deadline = Instant::now() + Duration::from_secs(5);
        let rec = loop {
            let (r, _) = rpc_call(
                &mut client,
                &json!({"op": "face_recognize", "image_bytes": png_bytes.len(), "threshold": 0.5}),
                &png_bytes,
            );
            if r["status"] != "building" || Instant::now() >= deadline {
                break r;
            }
            std::thread::sleep(Duration::from_millis(10));
        };
        assert_eq!(rec["ok"], true);
        assert_eq!(rec["found"], true);
        assert_eq!(rec["face_name"], "alice");

        let (det_crop, _) = rpc_call(
            &mut client,
            &json!({"op": "face_detect_crop", "image_bytes": png_bytes.len(), "threshold": 0.5}),
            &png_bytes,
        );
        assert_eq!(det_crop["ok"], true);
        assert_eq!(det_crop["found"], true);
        assert!(det_crop["bbox"].is_array());

        let (reproc, _) = rpc_call(
            &mut client,
            &json!({
                "op": "face_reprocess",
                "image_path": alice_img_path.display().to_string(),
                "threshold": 0.5
            }),
            &[],
        );
        assert_eq!(reproc["ok"], true);
        assert_eq!(reproc["found"], true);
        assert_eq!(reproc["face_name"], "alice");

        // Write an I420 frame into shm_dir and run face_process_shm with return_crop=true.
        let (fw, fh) = (200usize, 200usize);
        let mut i420 = vec![128u8; fw * fh * 3 / 2];
        for y in 0..fh {
            for x in 0..fw {
                i420[y * fw + x] = if ((x / 4) + (y / 4)) % 2 == 0 {
                    200
                } else {
                    50
                };
            }
        }
        let ft = 1700000500.25f64;
        std::fs::write(shm_dir.join("cam_frame0"), &i420).unwrap();
        std::fs::write(shm_dir.join("cam_frame_times"), ft.to_ne_bytes()).unwrap();

        let (shm_resp, crop_payload) = rpc_call(
            &mut client,
            &json!({
                "op": "face_process_shm",
                "shm_name": "cam_frame0",
                "camera": "cam",
                "frame_time": ft,
                "width": fw,
                "height": fh,
                "bbox": [10, 10, 190, 190],
                "mode": "manual",
                "detection_threshold": 0.7,
                "min_area": 100,
                "return_crop": true
            }),
            &[],
        );
        assert_eq!(shm_resp["ok"], true);
        assert_eq!(shm_resp["status"], "ok");
        assert_eq!(shm_resp["face_name"], "alice");
        assert_eq!(
            crop_payload.len(),
            shm_resp["crop_bytes"].as_u64().unwrap() as usize
        );
        assert!(!crop_payload.is_empty());

        let (clear_resp, _) = rpc_call(&mut client, &json!({"op": "face_clear_gallery"}), &[]);
        assert_eq!(clear_resp, json!({"ok": true}));

        drop(client);
        server.shutdown();
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn whisper_rpc_round_trip_and_validation() {
        let (dir, sock) = temp_socket("whisper-ops");
        let handler = Arc::new(EnrichmentService::with_whisper(
            MockBackend::new(),
            dir.clone(),
            Arc::new(MockWhisperBackend),
        ));
        let mut server = EnrichmentServer::start(sock.clone(), handler).unwrap();
        let mut client = UnixStream::connect(&sock).unwrap();

        // Build a valid 16 kHz mono PCM16 WAV with 4 samples.
        let samples = [0i16, 16384, -16384, 8192];
        let mut wav = Vec::new();
        let data_len = (samples.len() * 2) as u32;
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_len).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&16000u32.to_le_bytes());
        wav.extend_from_slice(&32000u32.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_len.to_le_bytes());
        for s in samples {
            wav.extend_from_slice(&s.to_le_bytes());
        }

        // whisper_transcribe_wav with defaults (device="CPU", model_size="small").
        let (resp, payload) = rpc_call(
            &mut client,
            &json!({
                "op": "whisper_transcribe_wav",
                "wav_bytes": wav.len()
            }),
            &wav,
        );
        assert!(payload.is_empty());
        assert_eq!(resp["ok"], true);
        assert_eq!(resp["text"], "wav 4 samples");
        assert_eq!(resp["language"], "en");
        assert_eq!(resp["device"], "CPU");
        assert_eq!(resp["model_size"], "small");

        // whisper_transcribe_wav with explicit language, GPU, model_size, model_dir.
        let (resp, _) = rpc_call(
            &mut client,
            &json!({
                "op": "whisper_transcribe_wav",
                "language": "fr",
                "device": "GPU",
                "model_size": "tiny",
                "model_dir": "/custom/cache",
                "wav_bytes": wav.len()
            }),
            &wav,
        );
        assert_eq!(resp["ok"], true);
        assert_eq!(resp["text"], "wav 4 samples dir=/custom/cache");
        assert_eq!(resp["language"], "fr");
        assert_eq!(resp["device"], "CUDA");
        assert_eq!(resp["model_size"], "tiny");

        // Invalid WAV returns error without breaking the connection.
        let bad_wav = b"not a wav file";
        let (resp, _) = rpc_call(
            &mut client,
            &json!({
                "op": "whisper_transcribe_wav",
                "wav_bytes": bad_wav.len()
            }),
            bad_wav,
        );
        assert_eq!(resp["ok"], false);
        assert!(resp["error"].as_str().unwrap().contains("invalid WAV"));

        // whisper_transcribe_segments with defaults (device="CPU", model_size="auto" -> "tiny").
        let audio_samples = [0.25f32, -0.5, 0.75];
        let mut audio_bytes = Vec::with_capacity(audio_samples.len() * 4);
        for s in audio_samples {
            audio_bytes.extend_from_slice(&s.to_le_bytes());
        }
        let (resp, payload) = rpc_call(
            &mut client,
            &json!({
                "op": "whisper_transcribe_segments",
                "audio_bytes": audio_bytes.len()
            }),
            &audio_bytes,
        );
        assert!(payload.is_empty());
        assert_eq!(resp["ok"], true);
        assert_eq!(resp["language"], "en");
        assert_eq!(resp["device"], "CPU");
        assert_eq!(resp["model_size"], "tiny");
        assert_eq!(
            resp["segments"],
            json!([{
                "end": 1.5,
                "no_speech_prob": 0.05,
                "words": [[0.25, 1.5, " samples=3"]]
            }])
        );

        // whisper_transcribe_segments with prompt, GPU, auto -> small, explicit language.
        let (resp, _) = rpc_call(
            &mut client,
            &json!({
                "op": "whisper_transcribe_segments",
                "prompt": "prev",
                "language": "de",
                "device": "GPU",
                "model_size": "auto",
                "audio_bytes": audio_bytes.len()
            }),
            &audio_bytes,
        );
        assert_eq!(resp["ok"], true);
        assert_eq!(resp["language"], "de");
        assert_eq!(resp["device"], "CUDA");
        assert_eq!(resp["model_size"], "small");
        assert_eq!(resp["segments"][0]["words"][0][2], " prev:3");

        // Bad audio_bytes length (not a multiple of 4) returns error and keeps socket in sync.
        let odd_audio = [1u8, 2, 3, 4, 5];
        let (resp, _) = rpc_call(
            &mut client,
            &json!({
                "op": "whisper_transcribe_segments",
                "audio_bytes": odd_audio.len()
            }),
            &odd_audio,
        );
        assert_eq!(resp["ok"], false);
        assert!(resp["error"].as_str().unwrap().contains("multiple of 4"));

        // Connection stays synchronized for subsequent calls.
        let (resp, _) = rpc_call(&mut client, &json!({"op": "ping"}), &[]);
        assert_eq!(resp, json!({"ok": true}));

        drop(client);
        server.shutdown();
        std::fs::remove_dir_all(dir).unwrap();
    }
}
