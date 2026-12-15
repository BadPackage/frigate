//! Model file downloading, legacy tokenizer migration, and model-state reporting.

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::Value;

pub const TOKENIZER_FILE: &str = "tokenizer.json";
pub const UPDATE_MODEL_STATE: &str = "update_model_state";

/// Status reporter callback: `(model_key, state)` where `state` is one of
/// `"not_downloaded"`, `"downloading"`, `"downloaded"`, `"error"`.
pub type ModelStateCallback<'a> = &'a dyn Fn(&str, &str);

pub fn hf_endpoint() -> String {
    std::env::var("HF_ENDPOINT")
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| "https://huggingface.co".to_string())
}

pub fn github_endpoint() -> String {
    std::env::var("GITHUB_ENDPOINT")
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| "https://github.com".to_string())
}

/// Reuse the `tokenizer.json` earlier versions saved in `<download_path>/tokenizer/`,
/// then remove the legacy directory. Matches Python's `migrate_legacy_tokenizer`.
pub fn migrate_legacy_tokenizer(download_path: &Path) {
    let legacy_dir = download_path.join("tokenizer");
    if !legacy_dir.is_dir() {
        return;
    }

    let target = download_path.join(TOKENIZER_FILE);
    let legacy_file = legacy_dir.join(TOKENIZER_FILE);

    if !target.exists() && legacy_file.exists() {
        let valid = std::fs::read_to_string(&legacy_file)
            .ok()
            .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
            .and_then(|v| v.as_object()?.get("model")?.as_object().map(|_| ()))
            .is_some();

        if valid {
            if let Err(err) = std::fs::rename(&legacy_file, &target) {
                crate::warning!(
                    "Failed to move legacy tokenizer {} to {}: {err}",
                    legacy_file.display(),
                    target.display()
                );
            }
        } else {
            crate::warning!(
                "Ignoring unreadable saved tokenizer in {}",
                legacy_dir.display()
            );
        }
    }

    let _ = std::fs::remove_dir_all(&legacy_dir);
}

/// Download a file atomically to `dest` via a sibling `.tmp` file.
pub fn download_file(url: &str, dest: &Path) -> Result<(), String> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }

    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(600)))
        .build()
        .new_agent();

    let response = agent
        .get(url)
        .call()
        .map_err(|e| format!("HTTP GET {url} failed: {e}"))?;

    let tmp_path = PathBuf::from(format!("{}.tmp", dest.display()));
    let mut reader = response.into_body().into_reader();
    let mut file = std::fs::File::create(&tmp_path)
        .map_err(|e| format!("failed to create {}: {e}", tmp_path.display()))?;

    if let Err(err) = std::io::copy(&mut reader, &mut file) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!("failed downloading {url}: {err}"));
    }
    if let Err(err) = file.flush() {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!("failed flushing {}: {err}", tmp_path.display()));
    }
    drop(file);

    std::fs::rename(&tmp_path, dest).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_path);
        format!(
            "failed renaming {} to {}: {e}",
            tmp_path.display(),
            dest.display()
        )
    })
}

/// Ensure every `(file_name, url)` pair exists under `download_path`, downloading
/// any missing files and reporting `UPDATE_MODEL_STATE` transitions.
pub fn ensure_model_files(
    model_name: &str,
    download_path: &Path,
    files: &HashMap<String, String>,
    on_state: Option<ModelStateCallback<'_>>,
) -> Result<(), String> {
    std::fs::create_dir_all(download_path)
        .map_err(|e| format!("failed to create {}: {e}", download_path.display()))?;

    let mut names: Vec<&String> = files.keys().collect();
    names.sort();

    let all_present = names.iter().all(|n| download_path.join(n).exists());
    if all_present {
        if let Some(cb) = on_state {
            for name in &names {
                cb(&format!("{model_name}-{name}"), "downloaded");
            }
        }
        return Ok(());
    }

    for name in names {
        let dest = download_path.join(name);
        let key = format!("{model_name}-{name}");
        if dest.exists() {
            if let Some(cb) = on_state {
                cb(&key, "downloaded");
            }
            continue;
        }
        if let Some(cb) = on_state {
            cb(&key, "downloading");
        }
        let url = &files[name];
        crate::info!("Downloading {model_name}/{name} from {url}");
        match download_file(url, &dest) {
            Ok(()) => {
                if let Some(cb) = on_state {
                    cb(&key, "downloaded");
                }
            }
            Err(err) => {
                if let Some(cb) = on_state {
                    cb(&key, "error");
                }
                return Err(err);
            }
        }
    }

    Ok(())
}

/// Download URLs for Jina v1 text model.
pub fn jina_v1_text_urls() -> HashMap<String, String> {
    let hf = hf_endpoint();
    HashMap::from([
        (
            "text_model_fp16.onnx".to_string(),
            format!("{hf}/jinaai/jina-clip-v1/resolve/main/onnx/text_model_fp16.onnx"),
        ),
        (
            TOKENIZER_FILE.to_string(),
            format!("{hf}/jinaai/jina-clip-v1/resolve/main/{TOKENIZER_FILE}"),
        ),
    ])
}

/// Download URLs for Jina v1 vision model.
pub fn jina_v1_vision_urls(model_size: &str) -> (String, HashMap<String, String>) {
    let hf = hf_endpoint();
    let model_file = if model_size == "large" {
        "vision_model_fp16.onnx"
    } else {
        "vision_model_quantized.onnx"
    };
    let urls = HashMap::from([
        (
            model_file.to_string(),
            format!("{hf}/jinaai/jina-clip-v1/resolve/main/onnx/{model_file}"),
        ),
        (
            "preprocessor_config.json".to_string(),
            format!("{hf}/jinaai/jina-clip-v1/resolve/main/preprocessor_config.json"),
        ),
    ]);
    (model_file.to_string(), urls)
}

/// Download URLs for Jina v2 unified model.
pub fn jina_v2_urls(model_size: &str) -> (String, HashMap<String, String>) {
    let hf = hf_endpoint();
    let model_file = if model_size == "large" {
        "model_fp16.onnx"
    } else {
        "model_quantized.onnx"
    };
    let urls = HashMap::from([
        (
            model_file.to_string(),
            format!("{hf}/jinaai/jina-clip-v2/resolve/main/onnx/{model_file}"),
        ),
        (
            "preprocessor_config.json".to_string(),
            format!("{hf}/jinaai/jina-clip-v2/resolve/main/preprocessor_config.json"),
        ),
        (
            TOKENIZER_FILE.to_string(),
            format!("{hf}/jinaai/jina-clip-v2/resolve/main/{TOKENIZER_FILE}"),
        ),
    ]);
    (model_file.to_string(), urls)
}

/// Download URLs for SCRFD face detector.
pub fn scrfd_urls() -> HashMap<String, String> {
    let hf = hf_endpoint();
    HashMap::from([(
        "scrfd_2.5g_bnkps.onnx".to_string(),
        format!(
            "{hf}/immich-app/buffalo_s/resolve/0ff1751885575e62e084dff70549ce24a11fa5dc/detection/model.onnx"
        ),
    )])
}

/// Download URLs for ArcFace / MobileFaceNet face recognition.
pub fn face_embedding_urls(model_size: &str) -> (String, String, String, HashMap<String, String>) {
    let hf = hf_endpoint();
    let gh = github_endpoint();
    if model_size == "large" {
        let file = "arcface.onnx".to_string();
        let urls = HashMap::from([(
            file.clone(),
            format!("{gh}/NickM-27/facenet-onnx/releases/download/v1.0/arcface.onnx"),
        )]);
        (file, "arcface".to_string(), "GPU".to_string(), urls)
    } else {
        let file = "mobilefacenet.onnx".to_string();
        let urls = HashMap::from([(
            file.clone(),
            format!(
                "{hf}/immich-app/buffalo_s/resolve/0ff1751885575e62e084dff70549ce24a11fa5dc/recognition/model.onnx"
            ),
        )]);
        (file, "mobilefacenet".to_string(), "CPU".to_string(), urls)
    }
}

/// Download URLs for LPR models (YOLOv9-256 + PaddleOCR det + PaddleOCR rec/keys).
pub fn lpr_detector_urls() -> (String, HashMap<String, String>) {
    let gh = github_endpoint();
    let file = "yolov9-256-license-plates.onnx".to_string();
    let urls = HashMap::from([(
        file.clone(),
        format!("{gh}/hawkeye217/yolov9-license-plates/raw/refs/heads/master/models/{file}"),
    )]);
    (file, urls)
}

pub fn paddleocr_det_urls(model_size: &str) -> (String, HashMap<String, String>) {
    let gh = github_endpoint();
    let (ver, file) = if model_size == "large" {
        ("v3", "detection_v3-large.onnx")
    } else {
        ("v5", "detection_v5-small.onnx")
    };
    let urls = HashMap::from([(
        file.to_string(),
        format!("{gh}/hawkeye217/paddleocr-onnx/raw/refs/heads/master/models/{ver}/{file}"),
    )]);
    (file.to_string(), urls)
}

pub fn paddleocr_rec_urls() -> (String, HashMap<String, String>) {
    let gh = github_endpoint();
    let file = "recognition_v4.onnx".to_string();
    let urls = HashMap::from([
        (
            file.clone(),
            format!("{gh}/hawkeye217/paddleocr-onnx/raw/refs/heads/master/models/v4/{file}"),
        ),
        (
            "ppocr_keys_v1.txt".to_string(),
            format!(
                "{gh}/hawkeye217/paddleocr-onnx/raw/refs/heads/master/models/v4/ppocr_keys_v1.txt"
            ),
        ),
    ]);
    (file, urls)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn migrate_legacy_tokenizer_moves_valid_file() {
        let dir = std::env::temp_dir().join(format!("frigate_tok_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let legacy = dir.join("tokenizer");
        std::fs::create_dir_all(&legacy).unwrap();
        std::fs::write(legacy.join(TOKENIZER_FILE), r#"{"model": {"type": "BPE"}}"#).unwrap();

        migrate_legacy_tokenizer(&dir);

        assert!(dir.join(TOKENIZER_FILE).exists());
        assert!(!legacy.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn migrate_legacy_tokenizer_drops_corrupt_file() {
        let dir = std::env::temp_dir().join(format!("frigate_tok_bad_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let legacy = dir.join("tokenizer");
        std::fs::create_dir_all(&legacy).unwrap();
        std::fs::write(legacy.join(TOKENIZER_FILE), "{corrupt").unwrap();

        migrate_legacy_tokenizer(&dir);

        assert!(!dir.join(TOKENIZER_FILE).exists());
        assert!(!legacy.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
