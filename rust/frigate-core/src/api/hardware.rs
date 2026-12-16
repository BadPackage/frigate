//! Hardware probe and hwaccel recommendation endpoints
//! (`frigate/api/hardware.py`, 2 routes). Pure filesystem reads on `/dev`,
//! `/proc/driver/nvidia`, and `/sys/class/drm`.

use std::path::Path;

use axum::extract::{Query, State};
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::auth::require_role;
use super::state::ApiState;

pub fn router() -> Router<ApiState> {
    Router::new()
        .route("/hardware/probe", get(hardware_probe))
        .route("/hardware/hwaccel", get(hardware_hwaccel))
}

#[derive(Deserialize, Default)]
struct ProbeQuery {
    #[serde(default)]
    #[allow(dead_code)]
    refresh: bool,
}

fn detect_nvidia_gpus() -> Vec<(String, String)> {
    let mut gpus = Vec::new();
    if let Ok(entries) = std::fs::read_dir("/proc/driver/nvidia/gpus") {
        let mut dirs: Vec<_> = entries.flatten().collect();
        dirs.sort_by_key(|d| d.file_name());
        for (idx, entry) in dirs.into_iter().enumerate() {
            let info_path = entry.path().join("information");
            let label = std::fs::read_to_string(&info_path)
                .ok()
                .and_then(|txt| {
                    txt.lines()
                        .find(|l| l.starts_with("Model:"))
                        .map(|l| l.trim_start_matches("Model:").trim().to_string())
                })
                .unwrap_or_else(|| format!("NVIDIA GPU {idx}"));
            gpus.push((idx.to_string(), label));
        }
    }
    gpus
}

fn detect_drm_render_nodes() -> Vec<(String, String, String)> {
    // Returns (device_path, vendor_hex, label)
    let mut nodes = Vec::new();
    if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
        let mut names: Vec<String> = entries
            .flatten()
            .filter_map(|e| e.file_name().to_str().map(String::from))
            .filter(|n| n.starts_with("renderD"))
            .collect();
        names.sort();
        for name in names {
            let dev_path = format!("/dev/dri/{name}");
            if !Path::new(&dev_path).exists() {
                continue;
            }
            let vendor = std::fs::read_to_string(format!("/sys/class/drm/{name}/device/vendor"))
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase();
            let label = match vendor.as_str() {
                "0x8086" => format!("Intel GPU ({name})"),
                "0x1002" => format!("AMD GPU ({name})"),
                "0x10de" => format!("NVIDIA GPU ({name})"),
                _ => format!("DRM Render Node ({name})"),
            };
            nodes.push((dev_path, vendor, label));
        }
    }
    nodes
}

fn probe_hardware_list() -> Vec<Value> {
    let mut list = Vec::new();

    let nv = detect_nvidia_gpus();
    if !nv.is_empty() {
        let units: Vec<Value> = nv
            .iter()
            .map(|(dev, label)| json!({ "device": dev, "label": label }))
            .collect();
        list.push(json!({
            "key": "nvidia",
            "detector": "onnx",
            "name": "NVIDIA GPU (ONNX)",
            "units": units,
            "count": units.len(),
            "unlimited": true,
        }));
    }

    let drm = detect_drm_render_nodes();
    let amd: Vec<&(String, String, String)> =
        drm.iter().filter(|(_, v, _)| v == "0x1002").collect();
    if !amd.is_empty() {
        let units: Vec<Value> = amd
            .iter()
            .map(|(dev, _, label)| json!({ "device": dev, "label": label }))
            .collect();
        list.push(json!({
            "key": "rocm",
            "detector": "onnx",
            "name": "AMD GPU (ROCm / ONNX)",
            "units": units,
            "count": units.len(),
            "unlimited": true,
        }));
    }

    let intel: Vec<&(String, String, String)> =
        drm.iter().filter(|(_, v, _)| v == "0x8086").collect();
    if !intel.is_empty() {
        let units: Vec<Value> = intel
            .iter()
            .map(|(dev, _, label)| json!({ "device": dev, "label": label }))
            .collect();
        list.push(json!({
            "key": "openvino",
            "detector": "onnx",
            "name": "Intel GPU (OpenVINO / ONNX)",
            "units": units,
            "count": units.len(),
            "unlimited": true,
        }));
    }

    list.push(json!({
        "key": "cpu",
        "detector": "onnx",
        "name": "CPU (ONNX)",
        "units": [{ "device": "CPU", "label": "CPU" }],
        "count": 1,
        "unlimited": true,
    }));

    list
}

async fn hardware_probe(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Query(_q): Query<ProbeQuery>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    Json(probe_hardware_list()).into_response()
}

#[derive(Deserialize, Default)]
struct HwaccelQuery {
    #[allow(dead_code)]
    detector: Option<String>,
    codecs: Option<String>,
}

async fn hardware_hwaccel(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Query(q): Query<HwaccelQuery>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }

    let codecs: Vec<String> = q
        .codecs
        .as_deref()
        .map(|s| {
            s.split(',')
                .map(|c| {
                    let lc = c.trim().to_ascii_lowercase();
                    if lc == "hevc" { "h265".to_string() } else { lc }
                })
                .filter(|c| !c.is_empty())
                .collect()
        })
        .unwrap_or_else(|| vec!["h264".to_string(), "h265".to_string()]);

    let nv = detect_nvidia_gpus();
    let drm = detect_drm_render_nodes();

    let mut available = Vec::new();
    let mut recommended = "none".to_string();

    if !nv.is_empty() {
        let mut presets = Map::new();
        for c in &codecs {
            let p = match c.as_str() {
                "h264" => "preset-nvidia-h264",
                "h265" => "preset-nvidia-h265",
                "mjpeg" => "preset-nvidia-mjpeg",
                _ => "preset-nvidia",
            };
            presets.insert(c.clone(), json!(p));
        }
        available.push(json!({ "key": "nvidia", "presets": Value::Object(presets) }));
        recommended = "nvidia".to_string();
    }

    if drm.iter().any(|(_, v, _)| v == "0x8086") {
        let mut presets = Map::new();
        for c in &codecs {
            let p = match c.as_str() {
                "h265" => "preset-intel-qsv-h265",
                _ => "preset-intel-qsv-h264",
            };
            presets.insert(c.clone(), json!(p));
        }
        available.push(json!({ "key": "intel-qsv", "presets": Value::Object(presets) }));
        if recommended == "none" {
            recommended = "intel-qsv".to_string();
        }
    }

    if !drm.is_empty() {
        let mut presets = Map::new();
        for c in &codecs {
            presets.insert(c.clone(), json!("preset-vaapi"));
        }
        available.push(json!({ "key": "vaapi", "presets": Value::Object(presets) }));
        if recommended == "none" {
            recommended = "vaapi".to_string();
        }
    }

    Json(json!({
        "recommended": recommended,
        "available": available,
    }))
    .into_response()
}
