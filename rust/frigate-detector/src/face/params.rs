//! Request and result types of the face RPC operations.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// Configuration parameters for `face_configure`.
#[derive(Clone, Debug, Deserialize)]
pub struct FaceConfigureParams {
    pub detector_path: PathBuf,
    #[serde(default)]
    pub detector_device: String,
    pub embedder_path: PathBuf,
    #[serde(default)]
    pub embedder_device: String,
    #[serde(default = "default_embedder_model_type")]
    pub embedder_model_type: String,
    pub face_dir: PathBuf,
    #[serde(default = "default_unknown_score")]
    pub unknown_score: f64,
    #[serde(default = "default_blur_filter")]
    pub blur_confidence_filter: bool,
}

fn default_embedder_model_type() -> String {
    "arcface".to_string()
}

fn default_unknown_score() -> f64 {
    0.8
}

fn default_blur_filter() -> bool {
    true
}

/// Result returned by `face_configure`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct FaceConfigureResult {
    pub detector_model_id: u64,
    pub detector_device: String,
    pub embedder_model_id: u64,
    pub embedder_device: String,
}

/// Processing mode for `face_process_shm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FaceProcessMode {
    Manual,
    Attribute,
}

/// Parameters for `face_process_shm`.
#[derive(Clone, Debug, Deserialize)]
pub struct FaceProcessShmParams {
    #[serde(default)]
    pub shm_name: Option<String>,
    #[serde(default)]
    pub camera: Option<String>,
    #[serde(default)]
    pub frame_time: Option<f64>,
    #[serde(default)]
    pub width: usize,
    #[serde(default)]
    pub height: usize,
    pub bbox: [i32; 4],
    #[serde(default = "default_process_mode")]
    pub mode: FaceProcessMode,
    #[serde(default = "default_detection_threshold")]
    pub detection_threshold: f32,
    #[serde(default)]
    pub min_area: i64,
    #[serde(default)]
    pub return_crop: bool,
    #[serde(default)]
    pub raw_rgb_bytes: usize,
    #[serde(default)]
    pub crop_width: usize,
    #[serde(default)]
    pub crop_height: usize,
}

fn default_process_mode() -> FaceProcessMode {
    FaceProcessMode::Manual
}

fn default_detection_threshold() -> f32 {
    0.7
}

/// Result returned by `face_process_shm`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct FaceProcessShmResult {
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub face_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub face_box: Option<[i32; 4]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub face_area: Option<i64>,
    #[serde(default)]
    pub crop_width: usize,
    #[serde(default)]
    pub crop_height: usize,
    #[serde(default)]
    pub crop_bytes: usize,
}

impl FaceProcessShmResult {
    pub(super) fn status_only(status: &str) -> Self {
        Self {
            status: status.to_string(),
            reason: None,
            face_name: None,
            score: None,
            face_box: None,
            face_area: None,
            crop_width: 0,
            crop_height: 0,
            crop_bytes: 0,
        }
    }
}

/// Result returned by `face_recognize` and `face_reprocess`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct FaceMatchResult {
    pub found: bool,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub face_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
}

/// Result returned by `face_detect_crop`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct FaceDetectCropResult {
    pub found: bool,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bbox: Option<[i32; 4]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub landmarks: Option<[[f32; 2]; 5]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<f32>,
}
