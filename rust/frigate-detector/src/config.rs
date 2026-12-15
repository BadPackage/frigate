//! What the Python supervisor tells the detector, as the first line of JSON
//! on stdin. The camera commands follow it (see `host`).

use std::collections::HashSet;
use std::path::PathBuf;

use serde::Deserialize;

use crate::decode::ModelType;
use crate::maintainer::config::EmbeddingsMaintainerConfig;
use crate::state::coordinator::{
    DEFAULT_COMMS_ENDPOINT, DEFAULT_PROXY_PUB, DEFAULT_PROXY_SUB, StateIpcEndpoints,
};

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StateIpcConfig {
    #[serde(default = "default_proxy_pub")]
    pub proxy_pub: String,
    #[serde(default = "default_proxy_sub")]
    pub proxy_sub: String,
    #[serde(default = "default_comms")]
    pub comms: String,
}

impl StateIpcConfig {
    pub fn to_endpoints(&self) -> StateIpcEndpoints {
        StateIpcEndpoints {
            proxy_pub: self.proxy_pub.clone(),
            proxy_sub: self.proxy_sub.clone(),
            comms: self.comms.clone(),
        }
    }
}

fn default_proxy_pub() -> String {
    DEFAULT_PROXY_PUB.to_string()
}

fn default_proxy_sub() -> String {
    DEFAULT_PROXY_SUB.to_string()
}

fn default_comms() -> String {
    DEFAULT_COMMS_ENDPOINT.to_string()
}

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

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProviderOptions {
    pub cache_dir: PathBuf,
    pub tensorrt_fp16: bool,
    pub migraphx_library: Option<PathBuf>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RunnerConfig {
    #[serde(default = "default_name")]
    pub name: String,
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
    #[serde(default)]
    pub stats_path: Option<PathBuf>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    #[serde(default = "default_name")]
    pub name: String,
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
    #[serde(default = "default_output_endpoint")]
    pub output_endpoint: String,
    #[serde(default)]
    pub camera_stats_path: Option<PathBuf>,
    #[serde(default = "default_shm_dir")]
    pub shm_dir: PathBuf,
    #[serde(default)]
    pub stats_path: Option<PathBuf>,
    #[serde(default = "default_cache_dir")]
    pub cache_dir: PathBuf,
    #[serde(default)]
    pub tensorrt_fp16: bool,
    #[serde(default)]
    pub migraphx_library: Option<PathBuf>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServerConfig {
    /// May be empty when only the enrichment RPC socket is used.
    pub runners: Vec<RunnerConfig>,
    #[serde(default = "default_output_endpoint")]
    pub output_endpoint: String,
    #[serde(default = "default_shm_dir")]
    pub shm_dir: PathBuf,
    #[serde(default = "default_cache_dir")]
    pub cache_dir: PathBuf,
    #[serde(default)]
    pub camera_stats_path: Option<PathBuf>,
    #[serde(default)]
    pub enrichment_socket: Option<PathBuf>,
    #[serde(default)]
    pub embeddings: Option<EmbeddingsMaintainerConfig>,
    #[serde(default)]
    pub state_ipc: Option<StateIpcConfig>,
    #[serde(default)]
    pub tensorrt_fp16: bool,
    #[serde(default)]
    pub migraphx_library: Option<PathBuf>,
}

fn default_name() -> String {
    "detector".to_string()
}

fn default_device() -> String {
    "AUTO".to_string()
}

fn default_output_endpoint() -> String {
    "ipc:///tmp/cache/tracked_objects".to_string()
}

fn default_shm_dir() -> PathBuf {
    PathBuf::from("/dev/shm")
}

fn default_cache_dir() -> PathBuf {
    PathBuf::from("/config/model_cache")
}

fn validate_runner(runner: &RunnerConfig) -> Result<(), String> {
    if runner.name.is_empty() {
        return Err("runner name must not be empty".to_string());
    }

    if runner.width == 0 || runner.height == 0 {
        return Err("the model width and height must be set".to_string());
    }

    Ok(())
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

    pub fn provider_options(&self) -> ProviderOptions {
        ProviderOptions {
            cache_dir: self.cache_dir.clone(),
            tensorrt_fp16: self.tensorrt_fp16,
            migraphx_library: self.migraphx_library.clone(),
        }
    }

    pub fn into_server_config(self) -> ServerConfig {
        ServerConfig {
            runners: vec![RunnerConfig {
                name: self.name,
                path: self.path,
                model_type: self.model_type,
                width: self.width,
                height: self.height,
                input_tensor: self.input_tensor,
                input_dtype: self.input_dtype,
                device: self.device,
                stats_path: self.stats_path,
            }],
            output_endpoint: self.output_endpoint,
            shm_dir: self.shm_dir,
            cache_dir: self.cache_dir,
            camera_stats_path: self.camera_stats_path,
            enrichment_socket: None,
            embeddings: None,
            state_ipc: None,
            tensorrt_fp16: self.tensorrt_fp16,
            migraphx_library: self.migraphx_library,
        }
    }
}

impl ServerConfig {
    /// Parse either the multi-runner `ServerConfig` JSON (containing a
    /// `"runners"` key) or a legacy single-runner `Config` JSON lifted into a
    /// 1-runner `ServerConfig`.
    pub fn from_json(json: &str) -> Result<Self, String> {
        let value: serde_json::Value =
            serde_json::from_str(json).map_err(|e| format!("invalid detector config: {e}"))?;

        if value
            .as_object()
            .is_some_and(|obj| obj.contains_key("runners"))
        {
            let config: Self = serde_json::from_value(value)
                .map_err(|e| format!("invalid detector config: {e}"))?;

            let mut seen = HashSet::with_capacity(config.runners.len());
            for runner in &config.runners {
                validate_runner(runner)?;
                if !seen.insert(runner.name.as_str()) {
                    return Err(format!("duplicate detector runner name {:?}", runner.name));
                }
            }

            Ok(config)
        } else {
            let legacy: Config = serde_json::from_value(value)
                .map_err(|e| format!("invalid detector config: {e}"))?;

            if legacy.width == 0 || legacy.height == 0 {
                return Err("the model width and height must be set".to_string());
            }

            Ok(legacy.into_server_config())
        }
    }

    pub fn provider_options(&self) -> ProviderOptions {
        ProviderOptions {
            cache_dir: self.cache_dir.clone(),
            tensorrt_fp16: self.tensorrt_fp16,
            migraphx_library: self.migraphx_library.clone(),
        }
    }

    pub fn runner_as_config(&self, runner: &RunnerConfig) -> Config {
        Config {
            name: runner.name.clone(),
            path: runner.path.clone(),
            model_type: runner.model_type,
            width: runner.width,
            height: runner.height,
            input_tensor: runner.input_tensor,
            input_dtype: runner.input_dtype,
            device: runner.device.clone(),
            output_endpoint: self.output_endpoint.clone(),
            camera_stats_path: self.camera_stats_path.clone(),
            shm_dir: self.shm_dir.clone(),
            stats_path: runner.stats_path.clone(),
            cache_dir: self.cache_dir.clone(),
            tensorrt_fp16: self.tensorrt_fp16,
            migraphx_library: self.migraphx_library.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_single_runner_config_lifts_into_server_config() {
        let json = r#"{
            "name": "gpu0",
            "path": "/models/yolox.onnx",
            "model_type": "yolox",
            "width": 416,
            "height": 416,
            "input_tensor": "nchw",
            "input_dtype": "float_denorm",
            "device": "0",
            "stats_path": "/tmp/stats",
            "tensorrt_fp16": true
        }"#;

        let server = ServerConfig::from_json(json).unwrap();
        assert_eq!(server.runners.len(), 1);
        assert_eq!(server.runners[0].name, "gpu0");
        assert_eq!(server.runners[0].path, PathBuf::from("/models/yolox.onnx"));
        assert_eq!(server.runners[0].model_type, ModelType::Yolox);
        assert_eq!(server.runners[0].width, 416);
        assert_eq!(server.runners[0].height, 416);
        assert_eq!(server.runners[0].input_tensor, InputTensor::Nchw);
        assert_eq!(server.runners[0].input_dtype, InputDType::FloatDenorm);
        assert_eq!(server.runners[0].device, "0");
        assert_eq!(
            server.runners[0].stats_path,
            Some(PathBuf::from("/tmp/stats"))
        );
        assert_eq!(server.output_endpoint, "ipc:///tmp/cache/tracked_objects");
        assert_eq!(server.shm_dir, PathBuf::from("/dev/shm"));
        assert_eq!(server.cache_dir, PathBuf::from("/config/model_cache"));
        assert_eq!(server.enrichment_socket, None);
        assert!(server.tensorrt_fp16);
    }

    #[test]
    fn multi_runner_server_config_parses_with_enrichment_socket() {
        let json = r#"{
            "runners": [
                {
                    "name": "gpu0",
                    "path": "/models/yolox.onnx",
                    "model_type": "yolox",
                    "width": 416,
                    "height": 416,
                    "device": "0",
                    "stats_path": "/tmp/gpu0.stats"
                },
                {
                    "name": "cpu0",
                    "path": "/models/ssd.onnx",
                    "model_type": "ssd",
                    "width": 320,
                    "height": 320,
                    "device": "CPU"
                }
            ],
            "enrichment_socket": "/tmp/cache/enrichment.sock",
            "camera_stats_path": "/tmp/cache/camera_stats.json",
            "tensorrt_fp16": true
        }"#;

        let server = ServerConfig::from_json(json).unwrap();
        assert_eq!(server.runners.len(), 2);
        assert_eq!(server.runners[0].name, "gpu0");
        assert_eq!(server.runners[1].name, "cpu0");
        assert_eq!(
            server.enrichment_socket,
            Some(PathBuf::from("/tmp/cache/enrichment.sock"))
        );
        assert_eq!(
            server.camera_stats_path,
            Some(PathBuf::from("/tmp/cache/camera_stats.json"))
        );
        assert_eq!(server.output_endpoint, "ipc:///tmp/cache/tracked_objects");
        assert!(server.tensorrt_fp16);
    }

    #[test]
    fn enrichment_only_server_config_allows_empty_runners() {
        let json = r#"{
            "runners": [],
            "enrichment_socket": "/tmp/cache/enrichment.sock"
        }"#;

        let server = ServerConfig::from_json(json).unwrap();
        assert!(server.runners.is_empty());
        assert_eq!(
            server.enrichment_socket,
            Some(PathBuf::from("/tmp/cache/enrichment.sock"))
        );
    }

    #[test]
    fn unknown_fields_and_duplicate_runner_names_are_rejected() {
        let unknown_multi = r#"{
            "runners": [],
            "unexpected": 1
        }"#;
        assert!(ServerConfig::from_json(unknown_multi).is_err());

        let unknown_legacy = r#"{
            "path": "/models/ssd.onnx",
            "model_type": "ssd",
            "width": 320,
            "height": 320,
            "unexpected": 1
        }"#;
        assert!(ServerConfig::from_json(unknown_legacy).is_err());

        let duplicate_names = r#"{
            "runners": [
                {"name": "dup", "path": "/a.onnx", "model_type": "ssd", "width": 320, "height": 320},
                {"name": "dup", "path": "/b.onnx", "model_type": "ssd", "width": 320, "height": 320}
            ]
        }"#;
        assert!(ServerConfig::from_json(duplicate_names).is_err());

        let zero_size = r#"{
            "runners": [
                {"name": "bad", "path": "/a.onnx", "model_type": "ssd", "width": 0, "height": 320}
            ]
        }"#;
        assert!(ServerConfig::from_json(zero_size).is_err());
    }
}
