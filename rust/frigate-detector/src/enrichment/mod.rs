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
//!
//! Layout:
//! - [`protocol`]: wire types, requests, responses and framing
//! - [`tensor`]: tensor dtypes and raw byte <-> ONNX Runtime conversion
//! - [`store`]: deduplicating, concurrently loaded session store
//! - [`ort_backend`]: the ONNX Runtime session backend behind the store
//! - [`registry`]: the store plus the native semantic, face and Whisper engines
//! - [`server`]: the Unix socket accept loop and per-connection dispatch
//!
//! [`Environment`]: ort::environment::Environment

mod ort_backend;
mod protocol;
mod registry;
mod server;
mod store;
mod tensor;

#[cfg(test)]
mod tests;

pub use protocol::{
    IoMeta, LoadModelResult, LoadedModelInfo, MAX_HEADER_BYTES, MAX_PAYLOAD_BYTES, TensorSpec,
    write_frame,
};
pub use registry::EnrichmentRegistry;
pub use server::EnrichmentServer;
pub use store::ModelRunner;
pub use tensor::{Dtype, NativeInput, NativeOutput};
