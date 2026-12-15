//! Frigate's object detector: tracks the cameras Frigate gives it, running an
//! ONNX model with ONNX Runtime on whatever execution provider the image's
//! ONNX Runtime build offers.

pub mod log;

pub mod classify;
pub mod config;
pub mod decode;
pub mod embeddings;
pub mod engine;
pub mod enrichment;
pub mod face;
pub mod host;
pub mod lpr;
pub mod maintainer;
pub mod semantic;
pub mod shm;
pub mod state;
pub mod track;
pub mod transform;
pub mod whisper;
