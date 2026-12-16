//! Enrichment RPC and object detection share one ONNX Runtime [`Environment`]
//! and one CUDA primary context per GPU.
//!
//! Wire framing (identical for requests and responses):
//! `[header_len: u32 LE][header_json: header_len UTF-8 bytes][payload_bytes...]`
//!
//! For `run` requests and responses, `payload_bytes` holds the concatenated
//! little-endian raw tensor buffers in the order listed by `inputs` / `outputs`,
//! with each tensor's exact byte length declared in its `bytes` field. All
//! other operations carry zero payload bytes.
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
