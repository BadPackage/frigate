//! Configuration types for the Rust embeddings maintainer, deserialized from
//! `ServerConfig.embeddings` and updated dynamically via stdin JSON commands.

use std::collections::HashMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::embeddings::{SemanticSearchConfig, TriggerConfig};

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct EmbeddingsMaintainerConfig {
    pub db_path: PathBuf,
    #[serde(default = "default_config_dir")]
    pub config_dir: PathBuf,
    #[serde(default = "default_model_cache_dir")]
    pub model_cache_dir: PathBuf,
    #[serde(default = "default_clips_dir")]
    pub clips_dir: PathBuf,
    #[serde(default = "default_cache_dir")]
    pub cache_dir: PathBuf,
    #[serde(default = "default_shm_dir")]
    pub shm_dir: PathBuf,
    #[serde(default = "default_stats_path")]
    pub stats_path: PathBuf,
    #[serde(default = "default_backbone_path")]
    pub classification_backbone_path: PathBuf,
    #[serde(default = "default_ffmpeg_path")]
    pub ffmpeg_path: String,
    #[serde(default)]
    pub sqlite_vec_path: Option<String>,
    #[serde(default)]
    pub proxy_pub_endpoint: Option<String>,
    #[serde(default)]
    pub proxy_sub_endpoint: Option<String>,
    #[serde(default)]
    pub comms_endpoint: Option<String>,
    #[serde(default)]
    pub embeddings_endpoint: Option<String>,
    #[serde(default)]
    pub semantic_search: SemanticSearchConfig,
    #[serde(default)]
    pub face_recognition: FaceConfig,
    #[serde(default)]
    pub lpr: LprConfig,
    #[serde(default)]
    pub bird_classification: BirdConfig,
    #[serde(default)]
    pub custom_classification: HashMap<String, CustomModelConfig>,
    #[serde(default)]
    pub audio_transcription: AudioTranscriptionGlobalConfig,
    #[serde(default)]
    pub cameras: HashMap<String, CameraMaintainerConfig>,
}

fn default_config_dir() -> PathBuf {
    PathBuf::from("/config")
}
fn default_model_cache_dir() -> PathBuf {
    PathBuf::from("/config/model_cache")
}
fn default_clips_dir() -> PathBuf {
    PathBuf::from("/media/frigate/clips")
}
fn default_cache_dir() -> PathBuf {
    PathBuf::from("/tmp/cache")
}
fn default_shm_dir() -> PathBuf {
    PathBuf::from("/dev/shm")
}
fn default_stats_path() -> PathBuf {
    PathBuf::from("/dev/shm/frigate_detector_embeddings.json")
}
fn default_backbone_path() -> PathBuf {
    PathBuf::from("/classification_backbone.onnx")
}
fn default_ffmpeg_path() -> String {
    let ver = std::env::var("DEFAULT_FFMPEG_VERSION")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "9.1".to_string());
    let bundled = format!("/usr/lib/ffmpeg/{ver}/bin/ffmpeg");
    if std::path::Path::new(&bundled).exists() {
        bundled
    } else {
        "ffmpeg".to_string()
    }
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct FaceConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_small")]
    pub model_size: String,
    #[serde(default)]
    pub device: Option<String>,
    #[serde(default = "default_0_7")]
    pub detection_threshold: f32,
    #[serde(default = "default_0_9")]
    pub recognition_threshold: f64,
    #[serde(default = "default_0_8")]
    pub unknown_score: f64,
    #[serde(default = "default_500")]
    pub min_area: i64,
    #[serde(default = "default_true")]
    pub blur_confidence_filter: bool,
    #[serde(default = "default_100")]
    pub save_attempts: usize,
    #[serde(default = "default_min_faces")]
    pub min_faces: usize,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct LprConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_small")]
    pub model_size: String,
    #[serde(default = "default_auto")]
    pub device: String,
    #[serde(default = "default_0_7")]
    pub detection_threshold: f32,
    #[serde(default = "default_0_9")]
    pub recognition_threshold: f64,
    #[serde(default = "default_1000")]
    pub min_area: i64,
    #[serde(default = "default_4")]
    pub min_plate_length: usize,
    #[serde(default)]
    pub format: Option<String>,
    #[serde(default)]
    pub match_distance: usize,
    #[serde(default)]
    pub known_plates: HashMap<String, Vec<String>>,
    #[serde(default)]
    pub replace_rules: Vec<(String, String)>,
    #[serde(default)]
    pub enhancement: u32,
    #[serde(default = "default_20")]
    pub expire_time: f64,
    #[serde(default)]
    pub debug_save_plates: bool,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct BirdConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_0_9")]
    pub threshold: f64,
    #[serde(default)]
    pub model_path: Option<PathBuf>,
    #[serde(default)]
    pub labelmap_path: Option<PathBuf>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CustomModelConfig {
    pub name: String,
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_0_8")]
    pub threshold: f64,
    #[serde(default)]
    pub save_attempts: Option<usize>,
    #[serde(default)]
    pub state_config: Option<CustomStateConfig>,
    #[serde(default)]
    pub object_config: Option<CustomObjectConfig>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CustomStateConfig {
    #[serde(default)]
    pub cameras: HashMap<String, CustomCameraCrop>,
    #[serde(default)]
    pub motion: bool,
    #[serde(default)]
    pub interval: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CustomCameraCrop {
    pub crop: [f64; 4],
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CustomObjectConfig {
    #[serde(default)]
    pub objects: Vec<String>,
    #[serde(default = "default_sub_label")]
    pub classification_type: String,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct AudioTranscriptionGlobalConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_small")]
    pub model_size: String,
    #[serde(default = "default_auto")]
    pub device: String,
    #[serde(default = "default_en")]
    pub language: String,
    #[serde(default)]
    pub use_genai: bool,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct CameraMaintainerConfig {
    pub name: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_generic")]
    pub camera_type: String,
    #[serde(default)]
    pub detect_width: usize,
    #[serde(default)]
    pub detect_height: usize,
    #[serde(default)]
    pub objects_track: Vec<String>,
    #[serde(default)]
    pub face_enabled: bool,
    #[serde(default = "default_500")]
    pub face_min_area: i64,
    #[serde(default)]
    pub lpr_enabled: bool,
    #[serde(default = "default_1000")]
    pub lpr_min_area: i64,
    #[serde(default)]
    pub lpr_enhancement: u32,
    #[serde(default = "default_20")]
    pub lpr_expire_time: f64,
    #[serde(default)]
    pub audio_transcription_enabled: bool,
    #[serde(default)]
    pub triggers: HashMap<String, TriggerConfig>,
}

/// Live configuration updates pushed from Python over `frigate-detector`'s stdin.
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "update", rename_all = "snake_case")]
pub enum MaintainerUpdate {
    Camera {
        camera: CameraMaintainerConfig,
    },
    RemoveCamera {
        name: String,
    },
    FaceRecognition {
        config: FaceConfig,
    },
    Lpr {
        config: LprConfig,
    },
    BirdClassification {
        config: BirdConfig,
    },
    CustomClassification {
        name: String,
        config: Option<CustomModelConfig>,
    },
    Triggers {
        camera: String,
        triggers: HashMap<String, TriggerConfig>,
    },
}

fn default_small() -> String {
    "small".to_string()
}
fn default_auto() -> String {
    "AUTO".to_string()
}
fn default_en() -> String {
    "en".to_string()
}
fn default_generic() -> String {
    "generic".to_string()
}
fn default_sub_label() -> String {
    "sub_label".to_string()
}
fn default_true() -> bool {
    true
}
fn default_0_7() -> f32 {
    0.7
}
fn default_0_8() -> f64 {
    0.8
}
fn default_0_9() -> f64 {
    0.9
}
fn default_500() -> i64 {
    500
}
fn default_1000() -> i64 {
    1000
}
fn default_100() -> usize {
    100
}
fn default_min_faces() -> usize {
    1
}
fn default_4() -> usize {
    4
}
fn default_20() -> f64 {
    20.0
}
