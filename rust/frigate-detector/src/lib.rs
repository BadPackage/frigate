//! Frigate's object detector: runs an ONNX model with ONNX Runtime for the
//! camera processes, on whatever execution provider the image's ONNX Runtime
//! build offers.

pub mod log;

pub mod config;
pub mod decode;
pub mod engine;
pub mod server;
pub mod shm;
pub mod track;
pub mod transform;
