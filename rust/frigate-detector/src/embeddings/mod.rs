//! Embeddings database, model downloading, z-score normalization, and semantic search.

pub mod db;
pub mod downloader;
pub mod store;
pub mod zscore;

use std::collections::HashMap;

pub use db::{EmbeddingsDb, EventRow, RecordingRow, TriggerRow};
pub use store::{EmbeddingsHost, EmbeddingsService, SemanticSearchConfig, TriggerConfig};
pub use zscore::{SearchStatsFile, ZScoreNormalization, ZScoreStats, cosine_distance};

/// Map each enrichment model type to its logical enrichment group,
/// matching `ENRICHMENT_FOR_MODEL_TYPE` in Python.
pub fn enrichment_for_model_type(model_type: &str) -> Option<&'static str> {
    match model_type {
        "arcface" | "mobilefacenet" | "scrfd" => Some("face_recognition"),
        "jina_v1" | "jina_v2" => Some("semantic_search"),
        "paddleocr" | "yolov9_license_plate" => Some("lpr"),
        _ => None,
    }
}

/// Fold per-model `(model_type, device)` entries into one device per enrichment.
/// A non-CPU accelerator wins over CPU so a model pinned to CPU does not hide a
/// sibling model loaded on GPU/OpenVINO.
pub fn fold_runtime_devices<'a>(
    loaded: impl IntoIterator<Item = (&'a str, &'a str)>,
) -> HashMap<String, String> {
    let mut folded: HashMap<String, String> = HashMap::new();
    for (model_type, device) in loaded {
        let Some(enrichment) = enrichment_for_model_type(model_type) else {
            continue;
        };
        let replace = match folded.get(enrichment) {
            None => true,
            Some(current) => current.contains("CPU") && !device.contains("CPU"),
        };
        if replace {
            folded.insert(enrichment.to_string(), device.to_string());
        }
    }
    folded
}

pub fn serialize_f32_le(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn deserialize_f32_le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fold_runtime_devices_prefers_accelerator() {
        let folded = fold_runtime_devices([
            ("jina_v1", "CPU"),
            ("jina_v1", "CUDA:0"),
            ("scrfd", "CPU"),
            ("arcface", "CPU"),
            ("unknown", "CUDA:0"),
        ]);
        assert_eq!(
            folded.get("semantic_search").map(String::as_str),
            Some("CUDA:0")
        );
        assert_eq!(
            folded.get("face_recognition").map(String::as_str),
            Some("CPU")
        );
        assert_eq!(folded.len(), 2);
    }

    #[test]
    fn f32_le_roundtrip() {
        let input = [0.25f32, -1.5, 42.0, 0.0];
        let bytes = serialize_f32_le(&input);
        let output = deserialize_f32_le(&bytes);
        assert_eq!(output, input);
    }
}
