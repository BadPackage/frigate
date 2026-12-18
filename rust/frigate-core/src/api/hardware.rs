//! Hardware discovery reads device and driver metadata without running external probes.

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
    if gpus.is_empty() {
        for idx in 0..16 {
            if Path::new(&format!("/dev/nvidia{idx}")).exists() {
                gpus.push((idx.to_string(), format!("NVIDIA GPU {idx}")));
            }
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

fn build_hardware_list(nv: &[(String, String)], drm: &[(String, String, String)]) -> Vec<Value> {
    let mut list = Vec::new();

    if !nv.is_empty() {
        let units: Vec<Value> = nv
            .iter()
            .map(|(dev, label)| json!({ "device": format!("onnx:CUDA:{dev}"), "label": label }))
            .collect();
        list.push(json!({
            "key": "onnx:nvidia",
            "detector": "onnx",
            "name": "NVIDIA GPU (ONNX)",
            "units": units,
            "count": units.len(),
            "unlimited": true,
        }));
    }

    // MIGraphX only binds the first AMD GPU; advertise a provider-specific
    // identifier so AMD and NVIDIA selections stay distinct on mixed systems.
    if let Some((_, _, label)) = drm.iter().find(|(_, v, _)| v == "0x1002") {
        let units = vec![json!({ "device": "onnx:MIGraphX", "label": label })];
        list.push(json!({
            "key": "onnx:amd",
            "detector": "onnx",
            "name": "AMD GPU (ROCm / ONNX)",
            "units": units,
            "count": units.len(),
            "unlimited": true,
        }));
    }

    list.push(json!({
        "key": "cpu",
        "detector": "onnx",
        "name": "CPU (ONNX)",
        "units": [{ "device": "onnx:CPU", "label": "CPU" }],
        "count": 1,
        "unlimited": true,
    }));

    list
}

fn probe_hardware_list() -> Vec<Value> {
    let nv = detect_nvidia_gpus();
    let drm = detect_drm_render_nodes();
    build_hardware_list(&nv, &drm)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn amd_probe_only_advertises_first_supported_gpu_index() {
        let drm = vec![
            (
                "/dev/dri/renderD128".to_string(),
                "0x1002".to_string(),
                "AMD GPU (renderD128)".to_string(),
            ),
            (
                "/dev/dri/renderD129".to_string(),
                "0x1002".to_string(),
                "AMD GPU (renderD129)".to_string(),
            ),
        ];

        let list = build_hardware_list(&[], &drm);
        let amd = list
            .iter()
            .find(|entry| entry["key"] == "onnx:amd")
            .expect("amd entry present");
        assert_eq!(amd["count"], json!(1));
        assert_eq!(
            amd["units"],
            json!([{ "device": "onnx:MIGraphX", "label": "AMD GPU (renderD128)" }])
        );
    }

    #[test]
    fn nvidia_probe_advertises_all_gpu_indices() {
        let nv = vec![
            ("0".to_string(), "RTX 4090".to_string()),
            ("1".to_string(), "RTX 4080".to_string()),
        ];

        let list = build_hardware_list(&nv, &[]);
        let nvidia = list
            .iter()
            .find(|entry| entry["key"] == "onnx:nvidia")
            .expect("nvidia entry present");
        assert_eq!(nvidia["count"], json!(2));
        assert_eq!(
            nvidia["units"],
            json!([
                { "device": "onnx:CUDA:0", "label": "RTX 4090" },
                { "device": "onnx:CUDA:1", "label": "RTX 4080" },
            ])
        );
    }

    #[test]
    fn mixed_nvidia_and_amd_probe_uses_distinct_device_ids() {
        let nv = vec![("0".to_string(), "RTX 5070".to_string())];
        let drm = vec![(
            "/dev/dri/renderD128".to_string(),
            "0x1002".to_string(),
            "AMD GPU (renderD128)".to_string(),
        )];

        let list = build_hardware_list(&nv, &drm);
        let nvidia_dev =
            list.iter().find(|e| e["key"] == "onnx:nvidia").unwrap()["units"][0]["device"]
                .as_str()
                .unwrap();
        let amd_dev = list.iter().find(|e| e["key"] == "onnx:amd").unwrap()["units"][0]["device"]
            .as_str()
            .unwrap();
        assert_ne!(nvidia_dev, amd_dev);
        assert_eq!(nvidia_dev, "onnx:CUDA:0");
        assert_eq!(amd_dev, "onnx:MIGraphX");
    }
}
