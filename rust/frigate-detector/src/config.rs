//! What the Python supervisor tells the detector, as the first line of JSON
//! on stdin. The camera commands follow it (see `host`).

use std::path::PathBuf;

use serde::Deserialize;

use crate::decode::ModelType;

/// Layout the model wants its input in. Frames always arrive as NHWC.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum InputTensor {
    #[default]
    Nhwc,
    Nchw,
    Hwnc,
    Hwcn,
}

/// Element type of the model input. Frames always arrive as uint8.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum InputDType {
    /// uint8, as it arrives
    #[default]
    Int,
    /// float32 scaled to 0..1
    Float,
    /// float32 in 0..255
    FloatDenorm,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// Name of this detector in Frigate, for logs.
    #[serde(default = "default_name")]
    pub name: String,
    /// The ONNX model.
    pub path: PathBuf,
    pub model_type: ModelType,
    pub width: usize,
    pub height: usize,
    #[serde(default)]
    pub input_tensor: InputTensor,
    #[serde(default)]
    pub input_dtype: InputDType,
    /// AUTO, CPU, OpenVINO, Tensorrt or a GPU index.
    #[serde(default = "default_device")]
    pub device: String,
    /// ZeroMQ endpoint of Frigate's tracked object processor, which the
    /// cameras' trackers push their results to.
    #[serde(default)]
    pub output_endpoint: String,
    /// File the detector publishes its cameras' stats in, as JSON.
    #[serde(default)]
    pub camera_stats_path: Option<PathBuf>,
    /// Directory holding the shared memory segments, /dev/shm on Linux.
    #[serde(default = "default_shm_dir")]
    pub shm_dir: PathBuf,
    /// File the detector publishes its stats in, created by the supervisor.
    #[serde(default)]
    pub stats_path: Option<PathBuf>,
    /// Where execution providers cache compiled models (TensorRT engines etc).
    #[serde(default = "default_cache_dir")]
    pub cache_dir: PathBuf,
    /// Build TensorRT engines in fp16.
    #[serde(default)]
    pub tensorrt_fp16: bool,
    /// AMD's MIGraphX plugin execution provider library, when it is installed
    /// and an AMD GPU is present.
    #[serde(default)]
    pub migraphx_library: Option<PathBuf>,
}

fn default_name() -> String {
    "detector".to_string()
}

fn default_device() -> String {
    "AUTO".to_string()
}

fn default_shm_dir() -> PathBuf {
    PathBuf::from("/dev/shm")
}

fn default_cache_dir() -> PathBuf {
    PathBuf::from("/config/model_cache")
}

impl Config {
    pub fn from_json(json: &str) -> Result<Self, String> {
        let config: Self =
            serde_json::from_str(json).map_err(|e| format!("invalid detector config: {e}"))?;

        if config.width == 0 || config.height == 0 {
            return Err("the model width and height must be set".to_string());
        }

        Ok(config)
    }
}
