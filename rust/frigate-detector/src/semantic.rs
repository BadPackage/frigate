//! Native Rust semantic search preprocessing, tokenization, and execution
//! for Jina CLIP v1 and v2 ONNX models.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use image::imageops::FilterType;
use image::{DynamicImage, RgbImage};
use serde::{Deserialize, Serialize};
use tokenizers::{PaddingParams, PaddingStrategy, Tokenizer};

use crate::enrichment::{ModelRunner, NativeInput, NativeOutput, TensorSpec};

/// Target embedding dimensionality stored in Frigate's sqlite-vec tables.
pub const SEMANTIC_EMBEDDING_DIM: usize = 768;

/// Fixed vision resolution expected by Jina CLIP v2.
pub const JINA_V2_IMAGE_SIZE: u32 = 512;

/// Dummy sequence length sent alongside Jina CLIP v2 vision batches.
pub const JINA_V2_DUMMY_SEQ_LEN: usize = 16;

/// Semantic search ONNX model variant hosted by [`SemanticEngine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SemanticKind {
    JinaV1Text,
    JinaV1Vision,
    JinaV2,
}

impl SemanticKind {
    /// Model type passed to ONNX Runtime session builder for optimization and
    /// execution provider selection.
    pub fn model_type(self) -> &'static str {
        match self {
            Self::JinaV1Text | Self::JinaV1Vision => "jina_v1",
            Self::JinaV2 => "jina_v2",
        }
    }
}

/// Metadata returned by `semantic_load`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SemanticLoadResult {
    pub model_id: u64,
    pub device: String,
}

fn default_resize_mode() -> String {
    "shortest".to_string()
}

/// Parsed Jina CLIP v1 `preprocessor_config.json`.
#[derive(Clone, Debug, Deserialize)]
pub struct PreprocessorConfig {
    #[serde(default = "default_resize_mode")]
    pub resize_mode: String,
    pub size: u32,
    pub interpolation: String,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl PreprocessorConfig {
    /// Load and validate a `preprocessor_config.json` from disk.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read preprocessor config {}: {e}", path.display()))?;
        let config: Self = serde_json::from_str(&raw).map_err(|e| {
            format!(
                "failed to parse preprocessor config {}: {e}",
                path.display()
            )
        })?;
        config.validate()?;
        Ok(config)
    }

    /// Validate config fields and resolve the resize filter.
    pub fn validate(&self) -> Result<FilterType, String> {
        if self.resize_mode != "shortest" {
            return Err(format!("unsupported resize_mode {:?}", self.resize_mode));
        }
        if self.size == 0 {
            return Err("preprocessor size must be positive".to_string());
        }
        if self.std.iter().any(|&s| s == 0.0 || !s.is_finite()) {
            return Err("preprocessor std values must be finite and non-zero".to_string());
        }
        parse_filter(&self.interpolation)
    }
}

fn parse_filter(name: &str) -> Result<FilterType, String> {
    match name.to_ascii_lowercase().as_str() {
        "nearest" => Ok(FilterType::Nearest),
        "bilinear" | "triangle" => Ok(FilterType::Triangle),
        "bicubic" | "catmullrom" => Ok(FilterType::CatmullRom),
        "lanczos" | "lanczos3" => Ok(FilterType::Lanczos3),
        other => Err(format!("unsupported interpolation filter {other:?}")),
    }
}

/// Load a HuggingFace `tokenizer.json` without the baked-in truncation and
/// fixed-length padding it was exported with.
///
/// When `pad_to_longest` is true (Jina v1), dynamic batch padding is
/// re-enabled using the file's original pad token parameters. When false
/// (Jina v2), both truncation and padding stay disabled.
pub fn load_tokenizer(path: &Path, pad_to_longest: bool) -> Result<Tokenizer, String> {
    let mut tokenizer = Tokenizer::from_file(path)
        .map_err(|e| format!("failed to load tokenizer {}: {e}", path.display()))?;
    let orig_padding = tokenizer.get_padding().cloned();

    tokenizer
        .with_truncation(None)
        .map_err(|e| format!("failed to disable tokenizer truncation: {e}"))?;
    tokenizer.with_padding(None);

    if pad_to_longest {
        let params = match orig_padding {
            Some(p) => PaddingParams {
                strategy: PaddingStrategy::BatchLongest,
                direction: p.direction,
                pad_to_multiple_of: None,
                pad_id: p.pad_id,
                pad_type_id: p.pad_type_id,
                pad_token: p.pad_token,
            },
            None => PaddingParams::default(),
        };
        tokenizer.with_padding(Some(params));
    }

    Ok(tokenizer)
}

/// Composite an image with an alpha channel onto opaque white `(255, 255, 255)`.
fn composite_alpha_on_white(img: &DynamicImage) -> RgbImage {
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    let mut rgb = RgbImage::new(w, h);

    for (dst, src) in rgb
        .as_mut()
        .as_chunks_mut::<3>()
        .0
        .iter_mut()
        .zip(rgba.as_raw().as_chunks::<4>().0.iter())
    {
        let a = src[3] as u32;
        let inv_a = 255 - a;
        dst[0] = ((src[0] as u32 * a + 255 * inv_a + 127) / 255) as u8;
        dst[1] = ((src[1] as u32 * a + 255 * inv_a + 127) / 255) as u8;
        dst[2] = ((src[2] as u32 * a + 255 * inv_a + 127) / 255) as u8;
    }

    rgb
}

/// Preprocess a single encoded image (JPEG/PNG/WebP) for Jina CLIP v1 vision.
///
/// Matches the Python PIL pipeline:
/// - Composites alpha channels onto opaque white.
/// - Resizes shortest edge to `config.size` with integer truncation on the long edge.
/// - Center crops to `(size, size)`.
/// - Scales in f64 (`px / 255.0`), casts to f32, normalizes `(v - mean) / std`
///   into NCHW `[3, size, size]`.
pub fn preprocess_jina_v1_image(
    bytes: &[u8],
    config: &PreprocessorConfig,
) -> Result<Vec<f32>, String> {
    let filter = config.validate()?;
    let dyn_img = image::load_from_memory(bytes)
        .map_err(|e| format!("failed to decode image for jina_v1: {e}"))?;

    let rgb = if dyn_img.color().has_alpha() {
        composite_alpha_on_white(&dyn_img)
    } else {
        dyn_img.to_rgb8()
    };

    let (w, h) = rgb.dimensions();
    if w == 0 || h == 0 {
        return Err("image has zero width or height".to_string());
    }

    let size = config.size;
    let (new_w, new_h) = if w <= h {
        (
            size,
            ((size as u64 * h as u64) / w as u64).max(size as u64) as u32,
        )
    } else {
        (
            ((size as u64 * w as u64) / h as u64).max(size as u64) as u32,
            size,
        )
    };

    let resized = if (w, h) == (new_w, new_h) {
        rgb
    } else {
        image::imageops::resize(&rgb, new_w, new_h, filter)
    };

    let top = (resized.height() - size) / 2;
    let left = (resized.width() - size) / 2;
    let size_usize = size as usize;
    let plane_len = size_usize * size_usize;
    let mut out = vec![0.0f32; 3 * plane_len];

    let rw = resized.width() as usize;
    let raw = resized.as_raw();
    let mean = config.mean;
    let inv_std = [
        1.0 / config.std[0],
        1.0 / config.std[1],
        1.0 / config.std[2],
    ];

    for y in 0..size_usize {
        let src_row = (top as usize + y) * rw;
        let dst_row = y * size_usize;
        for x in 0..size_usize {
            let src_idx = (src_row + left as usize + x) * 3;
            let dst_idx = dst_row + x;
            for c in 0..3 {
                let scaled = (raw[src_idx + c] as f64 * (1.0f64 / 255.0f64)) as f32;
                out[c * plane_len + dst_idx] = (scaled - mean[c]) * inv_std[c];
            }
        }
    }

    Ok(out)
}

/// Preprocess a single encoded image (JPEG/PNG/WebP) for Jina CLIP v2 vision.
///
/// Matches the Python PIL pipeline:
/// - Converts directly to RGB (no white alpha compositing).
/// - Stretch resizes directly to `512x512` using Lanczos3.
/// - Scales `px as f32 / 255.0` into NCHW `[3, 512, 512]`.
pub fn preprocess_jina_v2_image(bytes: &[u8]) -> Result<Vec<f32>, String> {
    let dyn_img = image::load_from_memory(bytes)
        .map_err(|e| format!("failed to decode image for jina_v2: {e}"))?;
    let rgb = dyn_img.to_rgb8();

    let (w, h) = rgb.dimensions();
    if w == 0 || h == 0 {
        return Err("image has zero width or height".to_string());
    }

    let resized = if (w, h) == (JINA_V2_IMAGE_SIZE, JINA_V2_IMAGE_SIZE) {
        rgb
    } else {
        image::imageops::resize(
            &rgb,
            JINA_V2_IMAGE_SIZE,
            JINA_V2_IMAGE_SIZE,
            FilterType::Lanczos3,
        )
    };

    let size_usize = JINA_V2_IMAGE_SIZE as usize;
    let plane_len = size_usize * size_usize;
    let mut out = vec![0.0f32; 3 * plane_len];
    let raw = resized.as_raw();

    for i in 0..plane_len {
        let src = i * 3;
        out[i] = raw[src] as f32 / 255.0;
        out[plane_len + i] = raw[src + 1] as f32 / 255.0;
        out[2 * plane_len + i] = raw[src + 2] as f32 / 255.0;
    }

    Ok(out)
}

/// Truncate a `[batch, dim]` embedding tensor to at most `truncate_dim` columns
/// without re-normalizing (Jina v2 Matryoshka representation).
pub fn truncate_embeddings(
    data: &[f32],
    shape: &[usize],
    truncate_dim: usize,
) -> Result<(Vec<usize>, Vec<f32>), String> {
    if shape.is_empty() {
        return Err("embedding output must have at least 1 dimension".to_string());
    }
    let last_dim = *shape.last().unwrap();
    let expected_elems: usize = shape.iter().product();
    if data.len() != expected_elems {
        return Err(format!(
            "embedding output length {} does not match shape {shape:?}",
            data.len()
        ));
    }

    if last_dim <= truncate_dim {
        return Ok((shape.to_vec(), data.to_vec()));
    }

    let rows = expected_elems.checked_div(last_dim).unwrap_or(0);
    let mut out = Vec::with_capacity(rows * truncate_dim);
    for r in 0..rows {
        let start = r * last_dim;
        out.extend_from_slice(&data[start..start + truncate_dim]);
    }

    let mut out_shape = shape.to_vec();
    *out_shape.last_mut().unwrap() = truncate_dim;
    Ok((out_shape, out))
}

fn embeddings_response(shape: Vec<usize>, values: &[f32]) -> (Vec<TensorSpec>, Vec<u8>) {
    let bytes = values.len() * 4;
    let mut payload = Vec::with_capacity(bytes);
    for &v in values {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    let spec = TensorSpec {
        name: "embeddings".to_string(),
        dtype: "f32".to_string(),
        shape,
        bytes,
    };
    (vec![spec], payload)
}

fn extract_output<'a>(
    outputs: &'a [NativeOutput],
    index: usize,
    label: &str,
) -> Result<&'a NativeOutput, String> {
    outputs.get(index).ok_or_else(|| {
        format!(
            "{label} expected at least {} ONNX outputs, got {}",
            index + 1,
            outputs.len()
        )
    })
}

enum SemanticState {
    JinaV1Text {
        tokenizer: Tokenizer,
        input_names: HashSet<String>,
    },
    JinaV1Vision {
        preprocessor: PreprocessorConfig,
    },
    JinaV2 {
        tokenizer: Tokenizer,
    },
}

struct SemanticEntry {
    kind: SemanticKind,
    state: SemanticState,
}

/// Manages loaded semantic search models (tokenizers, image preprocessors,
/// and inference execution) on top of the shared ONNX [`ModelRunner`].
pub struct SemanticEngine {
    runner: Arc<dyn ModelRunner>,
    entries: RwLock<HashMap<u64, Arc<SemanticEntry>>>,
}

impl SemanticEngine {
    pub fn new(runner: Arc<dyn ModelRunner>) -> Self {
        Self {
            runner,
            entries: RwLock::new(HashMap::new()),
        }
    }

    /// Load or reuse a semantic model session and its tokenizer/preprocessor.
    pub fn load(
        &self,
        kind: SemanticKind,
        model_path: PathBuf,
        device: String,
        tokenizer_path: Option<PathBuf>,
        preprocessor_config_path: Option<PathBuf>,
    ) -> Result<SemanticLoadResult, String> {
        let loaded = self
            .runner
            .load_model(model_path, device, kind.model_type().to_string())?;

        // Fast path: reuse already-initialized tokenizer/preprocessor for this model_id.
        {
            let entries = self.entries.read().unwrap_or_else(|p| p.into_inner());
            if let Some(entry) = entries.get(&loaded.model_id)
                && entry.kind == kind
            {
                return Ok(SemanticLoadResult {
                    model_id: loaded.model_id,
                    device: loaded.device,
                });
            }
        }

        // Build tokenizer / preprocessor config outside the write lock.
        let state = match kind {
            SemanticKind::JinaV1Text => {
                let tok_path = tokenizer_path
                    .ok_or_else(|| "jina_v1_text requires tokenizer_path".to_string())?;
                let tokenizer = load_tokenizer(&tok_path, true)?;
                let input_names = loaded.inputs.iter().map(|i| i.name.clone()).collect();
                SemanticState::JinaV1Text {
                    tokenizer,
                    input_names,
                }
            }
            SemanticKind::JinaV1Vision => {
                let cfg_path = preprocessor_config_path.ok_or_else(|| {
                    "jina_v1_vision requires preprocessor_config_path".to_string()
                })?;
                let preprocessor = PreprocessorConfig::from_file(&cfg_path)?;
                SemanticState::JinaV1Vision { preprocessor }
            }
            SemanticKind::JinaV2 => {
                let tok_path =
                    tokenizer_path.ok_or_else(|| "jina_v2 requires tokenizer_path".to_string())?;
                let tokenizer = load_tokenizer(&tok_path, false)?;
                SemanticState::JinaV2 { tokenizer }
            }
        };

        let entry = Arc::new(SemanticEntry { kind, state });
        {
            let mut entries = self.entries.write().unwrap_or_else(|p| p.into_inner());
            entries.insert(loaded.model_id, entry);
        }

        Ok(SemanticLoadResult {
            model_id: loaded.model_id,
            device: loaded.device,
        })
    }

    /// Remove metadata associated with an unloaded model ID.
    pub fn remove(&self, model_id: u64) {
        let mut entries = self.entries.write().unwrap_or_else(|p| p.into_inner());
        entries.remove(&model_id);
    }

    fn get_entry(&self, model_id: u64) -> Result<Arc<SemanticEntry>, String> {
        let entries = self.entries.read().unwrap_or_else(|p| p.into_inner());
        entries
            .get(&model_id)
            .cloned()
            .ok_or_else(|| format!("unknown semantic model_id {model_id}"))
    }

    /// Tokenize and embed a batch of text strings.
    pub fn embed_text(
        &self,
        model_id: u64,
        texts: Vec<String>,
    ) -> Result<(Vec<TensorSpec>, Vec<u8>), String> {
        let entry = self.get_entry(model_id)?;

        if texts.is_empty() {
            return Ok(embeddings_response(vec![0, SEMANTIC_EMBEDDING_DIM], &[]));
        }

        match &entry.state {
            SemanticState::JinaV1Text {
                tokenizer,
                input_names,
            } => {
                let encodings = tokenizer
                    .encode_batch(texts, true)
                    .map_err(|e| format!("jina_v1 tokenization failed: {e}"))?;
                let batch = encodings.len();
                let seq_len = encodings.first().map_or(0, |e| e.len());

                let mut inputs = Vec::with_capacity(3);
                if input_names.contains("input_ids") {
                    let mut data = Vec::with_capacity(batch * seq_len);
                    for enc in &encodings {
                        data.extend(enc.get_ids().iter().map(|&id| id as i64));
                    }
                    inputs.push(NativeInput::I64 {
                        name: "input_ids".to_string(),
                        shape: vec![batch, seq_len],
                        data,
                    });
                }
                if input_names.contains("token_type_ids") {
                    let mut data = Vec::with_capacity(batch * seq_len);
                    for enc in &encodings {
                        data.extend(enc.get_type_ids().iter().map(|&id| id as i64));
                    }
                    inputs.push(NativeInput::I64 {
                        name: "token_type_ids".to_string(),
                        shape: vec![batch, seq_len],
                        data,
                    });
                }
                if input_names.contains("attention_mask") {
                    let mut data = Vec::with_capacity(batch * seq_len);
                    for enc in &encodings {
                        data.extend(enc.get_attention_mask().iter().map(|&m| m as i64));
                    }
                    inputs.push(NativeInput::I64 {
                        name: "attention_mask".to_string(),
                        shape: vec![batch, seq_len],
                        data,
                    });
                }

                let outputs = self.runner.run_native(model_id, inputs)?;
                let out = extract_output(&outputs, 0, "jina_v1_text")?;
                Ok(embeddings_response(out.shape.clone(), &out.data))
            }
            SemanticState::JinaV2 { tokenizer } => {
                let batch = texts.len();
                let dummy_len = 3 * (JINA_V2_IMAGE_SIZE as usize) * (JINA_V2_IMAGE_SIZE as usize);
                let mut all_embs: Vec<f32> = Vec::with_capacity(batch * SEMANTIC_EMBEDDING_DIM);
                let mut out_dim: Option<usize> = None;

                // Jina v2 disables padding, so texts are encoded and run 1-by-1.
                for text in texts {
                    let enc = tokenizer
                        .encode(text, true)
                        .map_err(|e| format!("jina_v2 tokenization failed: {e}"))?;
                    let ids: Vec<i64> = enc.get_ids().iter().map(|&id| id as i64).collect();
                    let seq_len = ids.len();

                    let inputs = vec![
                        NativeInput::I64 {
                            name: "input_ids".to_string(),
                            shape: vec![1, seq_len],
                            data: ids,
                        },
                        NativeInput::F32 {
                            name: "pixel_values".to_string(),
                            shape: vec![
                                1,
                                3,
                                JINA_V2_IMAGE_SIZE as usize,
                                JINA_V2_IMAGE_SIZE as usize,
                            ],
                            data: vec![0.0f32; dummy_len],
                        },
                    ];

                    let outputs = self.runner.run_native(model_id, inputs)?;
                    let out = extract_output(&outputs, 2, "jina_v2_text")?;
                    let (trunc_shape, trunc_data) =
                        truncate_embeddings(&out.data, &out.shape, SEMANTIC_EMBEDDING_DIM)?;
                    let dim = *trunc_shape.last().unwrap_or(&0);
                    if let Some(prev) = out_dim
                        && prev != dim
                    {
                        return Err(format!(
                            "inconsistent jina_v2 text embedding dim: {prev} vs {dim}"
                        ));
                    }
                    out_dim = Some(dim);
                    all_embs.extend_from_slice(&trunc_data);
                }

                let dim = out_dim.unwrap_or(SEMANTIC_EMBEDDING_DIM);
                Ok(embeddings_response(vec![batch, dim], &all_embs))
            }
            SemanticState::JinaV1Vision { .. } => Err(format!(
                "model_id {model_id} is a vision model and cannot embed text"
            )),
        }
    }

    /// Decode, preprocess, and embed a batch of encoded images (JPEG/PNG/WebP).
    pub fn embed_images(
        &self,
        model_id: u64,
        lengths: &[usize],
        payload: &[u8],
    ) -> Result<(Vec<TensorSpec>, Vec<u8>), String> {
        let entry = self.get_entry(model_id)?;

        let total_len = lengths
            .iter()
            .try_fold(0usize, |acc, &len| acc.checked_add(len))
            .ok_or_else(|| "image payload lengths overflowed".to_string())?;
        if total_len != payload.len() {
            return Err(format!(
                "image payload has {} bytes, expected {total_len} from lengths",
                payload.len()
            ));
        }

        if lengths.is_empty() {
            return Ok(embeddings_response(vec![0, SEMANTIC_EMBEDDING_DIM], &[]));
        }

        let batch = lengths.len();
        let mut slices = Vec::with_capacity(batch);
        let mut offset = 0usize;
        for &len in lengths {
            slices.push(&payload[offset..offset + len]);
            offset += len;
        }

        match &entry.state {
            SemanticState::JinaV1Vision { preprocessor } => {
                let size = preprocessor.size as usize;
                let mut pixels = Vec::with_capacity(batch * 3 * size * size);
                for raw in slices {
                    let tensor = preprocess_jina_v1_image(raw, preprocessor)?;
                    pixels.extend_from_slice(&tensor);
                }

                let inputs = vec![NativeInput::F32 {
                    name: "pixel_values".to_string(),
                    shape: vec![batch, 3, size, size],
                    data: pixels,
                }];

                let outputs = self.runner.run_native(model_id, inputs)?;
                let out = extract_output(&outputs, 0, "jina_v1_vision")?;
                Ok(embeddings_response(out.shape.clone(), &out.data))
            }
            SemanticState::JinaV2 { .. } => {
                let size = JINA_V2_IMAGE_SIZE as usize;
                let mut pixels = Vec::with_capacity(batch * 3 * size * size);
                for raw in slices {
                    let tensor = preprocess_jina_v2_image(raw)?;
                    pixels.extend_from_slice(&tensor);
                }

                let inputs = vec![
                    NativeInput::I64 {
                        name: "input_ids".to_string(),
                        shape: vec![batch, JINA_V2_DUMMY_SEQ_LEN],
                        data: vec![0i64; batch * JINA_V2_DUMMY_SEQ_LEN],
                    },
                    NativeInput::F32 {
                        name: "pixel_values".to_string(),
                        shape: vec![batch, 3, size, size],
                        data: pixels,
                    },
                ];

                let outputs = self.runner.run_native(model_id, inputs)?;
                let out = extract_output(&outputs, 3, "jina_v2_vision")?;
                let (trunc_shape, trunc_data) =
                    truncate_embeddings(&out.data, &out.shape, SEMANTIC_EMBEDDING_DIM)?;
                Ok(embeddings_response(trunc_shape, &trunc_data))
            }
            SemanticState::JinaV1Text { .. } => Err(format!(
                "model_id {model_id} is a text model and cannot embed images"
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};

    use image::{ImageFormat, Rgb, Rgba, RgbaImage};

    use super::*;
    use crate::enrichment::{IoMeta, LoadModelResult};

    const TEST_PAD_ID: u32 = 7;

    fn jina_v1_config() -> PreprocessorConfig {
        PreprocessorConfig {
            resize_mode: "shortest".to_string(),
            size: 224,
            interpolation: "bicubic".to_string(),
            mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
            std: [0.268_629_54, 0.261_302_6, 0.275_777_1],
        }
    }

    fn temp_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("frigate-semantic-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn save_test_tokenizer(path: &Path) {
        let doc = serde_json::json!({
            "version": "1.0",
            "truncation": {
                "direction": "Right",
                "max_length": 3,
                "strategy": "LongestFirst",
                "stride": 0
            },
            "padding": {
                "strategy": {"Fixed": 10},
                "direction": "Right",
                "pad_to_multiple_of": null,
                "pad_id": TEST_PAD_ID,
                "pad_type_id": 2,
                "pad_token": "[PAD]"
            },
            "added_tokens": [
                {"id": 0, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 1, "content": "[CLS]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 2, "content": "[SEP]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": TEST_PAD_ID, "content": "[PAD]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"SpecialToken": {"id": "[SEP]", "type_id": 0}}
                ],
                "pair": [
                    {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"SpecialToken": {"id": "[SEP]", "type_id": 0}},
                    {"Sequence": {"id": "B", "type_id": 1}},
                    {"SpecialToken": {"id": "[SEP]", "type_id": 1}}
                ],
                "special_tokens": {
                    "[CLS]": {"id": "[CLS]", "ids": [1], "tokens": ["[CLS]"]},
                    "[SEP]": {"id": "[SEP]", "ids": [2], "tokens": ["[SEP]"]}
                }
            },
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "[UNK]": 0,
                    "[CLS]": 1,
                    "[SEP]": 2,
                    "a": 3,
                    "b": 4,
                    "c": 5,
                    "[PAD]": TEST_PAD_ID
                },
                "unk_token": "[UNK]"
            }
        });
        std::fs::write(path, serde_json::to_string(&doc).unwrap()).unwrap();
    }

    fn encode_rgb_png(img: &RgbImage) -> Vec<u8> {
        let mut buf = Cursor::new(Vec::new());
        img.write_to(&mut buf, ImageFormat::Png).unwrap();
        buf.into_inner()
    }

    fn encode_rgba_png(img: &RgbaImage) -> Vec<u8> {
        let mut buf = Cursor::new(Vec::new());
        img.write_to(&mut buf, ImageFormat::Png).unwrap();
        buf.into_inner()
    }

    fn expected_v1_pixel(rgb: [u8; 3]) -> [f32; 3] {
        let cfg = jina_v1_config();
        let mut out = [0.0f32; 3];
        for c in 0..3 {
            let scaled = (rgb[c] as f64 / 255.0) as f32;
            out[c] = (scaled - cfg.mean[c]) / cfg.std[c];
        }
        out
    }

    #[test]
    fn load_tokenizer_strips_truncation_and_padding() {
        let dir = temp_dir("tok-strip");
        let path = dir.join("tokenizer.json");
        save_test_tokenizer(&path);

        let tok = load_tokenizer(&path, false).unwrap();
        assert_eq!(
            tok.encode("a b c a b", true).unwrap().get_ids(),
            &[1, 3, 4, 5, 3, 4, 2]
        );
        assert_eq!(tok.encode("", true).unwrap().get_ids(), &[1, 2]);

        let tok_padded = load_tokenizer(&path, true).unwrap();
        let batch = tok_padded.encode_batch(vec!["a", "a b c"], true).unwrap();
        assert_eq!(batch[0].get_ids(), &[1, 3, 2, TEST_PAD_ID, TEST_PAD_ID]);
        assert_eq!(batch[0].get_attention_mask(), &[1, 1, 1, 0, 0]);
        assert_eq!(batch[0].get_type_ids(), &[0, 0, 0, 2, 2]);
        assert_eq!(batch[1].get_ids(), &[1, 3, 4, 5, 2]);

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn jina_v1_preprocess_shapes_normalization_center_crop_and_alpha() {
        let cfg = jina_v1_config();

        // Various aspect ratios produce exact [3, 224, 224].
        for (w, h) in [(640, 480), (480, 640), (224, 224), (100, 50), (3, 900)] {
            let img = RgbImage::from_pixel(w, h, Rgb([10, 20, 30]));
            let bytes = encode_rgb_png(&img);
            let tensor = preprocess_jina_v1_image(&bytes, &cfg).unwrap();
            assert_eq!(tensor.len(), 3 * 224 * 224, "size ({w}, {h})");
        }

        // Exact mean/std normalization on solid red.
        let red = RgbImage::from_pixel(300, 200, Rgb([255, 0, 0]));
        let tensor = preprocess_jina_v1_image(&encode_rgb_png(&red), &cfg).unwrap();
        let exp = expected_v1_pixel([255, 0, 0]);
        let plane = 224 * 224;
        for c in 0..3 {
            let val = tensor[c * plane + 100 * 224 + 100];
            assert!(
                (val - exp[c]).abs() < 1e-5,
                "channel {c}: {val} vs {}",
                exp[c]
            );
        }

        // Center crop on 448x224 split black/white keeps middle 224 columns.
        let mut split = RgbImage::from_pixel(448, 224, Rgb([0, 0, 0]));
        for y in 0..224 {
            for x in 224..448 {
                split.put_pixel(x, y, Rgb([255, 255, 255]));
            }
        }
        let tensor = preprocess_jina_v1_image(&encode_rgb_png(&split), &cfg).unwrap();
        let exp_black = expected_v1_pixel([0, 0, 0]);
        let exp_white = expected_v1_pixel([255, 255, 255]);
        for c in 0..3 {
            assert!((tensor[c * plane] - exp_black[c]).abs() < 1e-5);
            assert!((tensor[c * plane + 223] - exp_white[c]).abs() < 1e-5);
        }

        // Fully transparent RGBA pixels become opaque white.
        let transparent = RgbaImage::from_pixel(224, 224, Rgba([0, 0, 0, 0]));
        let tensor = preprocess_jina_v1_image(&encode_rgba_png(&transparent), &cfg).unwrap();
        for c in 0..3 {
            let val = tensor[c * plane + 50 * 224 + 50];
            assert!((val - exp_white[c]).abs() < 1e-5);
        }

        // Unsupported resize_mode is rejected.
        let mut bad_cfg = cfg.clone();
        bad_cfg.resize_mode = "longest".to_string();
        assert!(preprocess_jina_v1_image(&encode_rgb_png(&red), &bad_cfg).is_err());
    }

    #[test]
    fn jina_v2_preprocess_stretches_to_512_and_keeps_raw_rgb() {
        // Transparent black RGBA should stay 0.0 (no white compositing for Jina v2).
        let transparent = RgbaImage::from_pixel(100, 50, Rgba([0, 0, 0, 0]));
        let tensor = preprocess_jina_v2_image(&encode_rgba_png(&transparent)).unwrap();
        assert_eq!(tensor.len(), 3 * 512 * 512);
        assert!(tensor.iter().all(|&v| v == 0.0));

        // Solid color scales to px / 255.0 in NCHW.
        let solid = RgbImage::from_pixel(64, 128, Rgb([51, 102, 204]));
        let tensor = preprocess_jina_v2_image(&encode_rgb_png(&solid)).unwrap();
        let plane = 512 * 512;
        assert!((tensor[100] - 51.0 / 255.0).abs() < 1e-5);
        assert!((tensor[plane + 100] - 102.0 / 255.0).abs() < 1e-5);
        assert!((tensor[2 * plane + 100] - 204.0 / 255.0).abs() < 1e-5);
    }

    #[test]
    fn matryoshka_truncation_slices_without_renormalizing() {
        let mut row0: Vec<f32> = (0..1024).map(|i| i as f32 * 0.001).collect();
        let row1: Vec<f32> = (0..1024).map(|i| -(i as f32) * 0.001).collect();
        row0.extend_from_slice(&row1);

        let (shape, sliced) = truncate_embeddings(&row0, &[2, 1024], 768).unwrap();
        assert_eq!(shape, vec![2, 768]);
        assert_eq!(sliced.len(), 2 * 768);
        assert_eq!(sliced[0], 0.0);
        assert_eq!(sliced[767], 767.0 * 0.001);
        assert_eq!(sliced[768], 0.0);
        assert_eq!(sliced[768 + 767], -767.0 * 0.001);

        // Already <= 768 is returned unchanged.
        let (shape_small, unchanged) = truncate_embeddings(&[1.0, 2.0, 3.0], &[1, 3], 768).unwrap();
        assert_eq!(shape_small, vec![1, 3]);
        assert_eq!(unchanged, vec![1.0, 2.0, 3.0]);
    }

    type CallRecord = (u64, Vec<String>, Vec<Vec<usize>>);

    struct StubSemanticRunner {
        next_id: AtomicU64,
        calls: Mutex<Vec<CallRecord>>,
        v1_text_inputs: Vec<String>,
        model_kinds: Mutex<HashMap<u64, String>>,
    }

    impl StubSemanticRunner {
        fn new(v1_text_inputs: Vec<&str>) -> Self {
            Self {
                next_id: AtomicU64::new(1),
                calls: Mutex::new(Vec::new()),
                v1_text_inputs: v1_text_inputs.into_iter().map(String::from).collect(),
                model_kinds: Mutex::new(HashMap::new()),
            }
        }
    }

    impl ModelRunner for StubSemanticRunner {
        fn load_model(
            &self,
            path: PathBuf,
            device: String,
            model_type: String,
        ) -> Result<LoadModelResult, String> {
            let model_id = self.next_id.fetch_add(1, Ordering::Relaxed);
            self.model_kinds
                .lock()
                .unwrap()
                .insert(model_id, format!("{model_type}:{}", path.display()));
            let inputs = self
                .v1_text_inputs
                .iter()
                .map(|name| IoMeta {
                    name: name.clone(),
                    dtype: "i64".to_string(),
                    shape: vec![None, None],
                })
                .collect();
            Ok(LoadModelResult {
                model_id,
                device: if device.is_empty() {
                    "CPU".to_string()
                } else {
                    device
                },
                inputs,
                outputs: vec![],
            })
        }

        fn run_native(
            &self,
            model_id: u64,
            inputs: Vec<NativeInput>,
        ) -> Result<Vec<NativeOutput>, String> {
            let names: Vec<String> = inputs
                .iter()
                .map(|i| match i {
                    NativeInput::F32 { name, .. } | NativeInput::I64 { name, .. } => name.clone(),
                })
                .collect();
            let shapes: Vec<Vec<usize>> = inputs
                .iter()
                .map(|i| match i {
                    NativeInput::F32 { shape, .. } | NativeInput::I64 { shape, .. } => {
                        shape.clone()
                    }
                })
                .collect();
            let batch = shapes[0][0];
            self.calls.lock().unwrap().push((model_id, names, shapes));

            let tag = self.model_kinds.lock().unwrap()[&model_id].clone();
            if tag.starts_with("jina_v2:") {
                let mut text_emb = Vec::with_capacity(batch * 1024);
                let mut img_emb = Vec::with_capacity(batch * 1024);
                for b in 0..batch {
                    for d in 0..1024 {
                        text_emb.push((b as f32 + 1.0) + d as f32 * 0.001);
                        img_emb.push((b as f32 + 10.0) + d as f32 * 0.001);
                    }
                }
                Ok(vec![
                    NativeOutput {
                        name: "logits_per_image".to_string(),
                        shape: vec![batch, batch],
                        data: vec![0.0; batch * batch],
                    },
                    NativeOutput {
                        name: "logits_per_text".to_string(),
                        shape: vec![batch, batch],
                        data: vec![0.0; batch * batch],
                    },
                    NativeOutput {
                        name: "text_embeds".to_string(),
                        shape: vec![batch, 1024],
                        data: text_emb,
                    },
                    NativeOutput {
                        name: "image_embeds".to_string(),
                        shape: vec![batch, 1024],
                        data: img_emb,
                    },
                ])
            } else {
                Ok(vec![NativeOutput {
                    name: "embeddings".to_string(),
                    shape: vec![batch, 768],
                    data: vec![0.5f32; batch * 768],
                }])
            }
        }
    }

    #[test]
    fn semantic_engine_runs_v1_and_v2_text_and_vision() {
        let dir = temp_dir("engine");
        let tok_path = dir.join("tokenizer.json");
        let cfg_path = dir.join("preprocessor_config.json");
        save_test_tokenizer(&tok_path);
        std::fs::write(
            &cfg_path,
            serde_json::to_string(&serde_json::json!({
                "interpolation": "bicubic",
                "mean": [0.48145466, 0.4578275, 0.40821073],
                "resize_mode": "shortest",
                "size": 224,
                "std": [0.26862954, 0.26130258, 0.27577711]
            }))
            .unwrap(),
        )
        .unwrap();

        // Only input_ids and attention_mask are in the model (no token_type_ids).
        let runner = Arc::new(StubSemanticRunner::new(vec!["input_ids", "attention_mask"]));
        let engine = SemanticEngine::new(runner.clone());

        let v1_text = engine
            .load(
                SemanticKind::JinaV1Text,
                PathBuf::from("/models/text.onnx"),
                "CPU".to_string(),
                Some(tok_path.clone()),
                None,
            )
            .unwrap();
        let (specs, payload) = engine
            .embed_text(v1_text.model_id, vec!["a".to_string(), "a b c".to_string()])
            .unwrap();
        assert_eq!(specs[0].shape, vec![2, 768]);
        assert_eq!(payload.len(), 2 * 768 * 4);
        {
            let calls = runner.calls.lock().unwrap();
            assert_eq!(calls[0].1, vec!["input_ids", "attention_mask"]);
            assert_eq!(calls[0].2, vec![vec![2, 5], vec![2, 5]]);
        }
        // Vision op rejected on text model.
        assert!(engine.embed_images(v1_text.model_id, &[1], &[0]).is_err());

        // Jina v1 vision.
        let v1_vis = engine
            .load(
                SemanticKind::JinaV1Vision,
                PathBuf::from("/models/vision.onnx"),
                "GPU".to_string(),
                None,
                Some(cfg_path),
            )
            .unwrap();
        let png = encode_rgb_png(&RgbImage::from_pixel(64, 48, Rgb([10, 20, 30])));
        let (specs, payload) = engine
            .embed_images(v1_vis.model_id, &[png.len()], &png)
            .unwrap();
        assert_eq!(specs[0].shape, vec![1, 768]);
        assert_eq!(payload.len(), 768 * 4);
        // Text op rejected on vision model.
        assert!(
            engine
                .embed_text(v1_vis.model_id, vec!["a".to_string()])
                .is_err()
        );

        // Jina v2 text runs 1-by-1 with unpadded lengths and slices outputs[2] to 768.
        let v2 = engine
            .load(
                SemanticKind::JinaV2,
                PathBuf::from("/models/v2.onnx"),
                "GPU".to_string(),
                Some(tok_path),
                None,
            )
            .unwrap();
        let (specs, payload) = engine
            .embed_text(v2.model_id, vec!["a".to_string(), "a b c".to_string()])
            .unwrap();
        assert_eq!(specs[0].shape, vec![2, 768]);
        assert_eq!(payload.len(), 2 * 768 * 4);
        let first_val = f32::from_le_bytes(payload[0..4].try_into().unwrap());
        let last_val = f32::from_le_bytes(payload[767 * 4..768 * 4].try_into().unwrap());
        assert!((first_val - 1.0).abs() < 1e-6);
        assert!((last_val - 1.767).abs() < 1e-5);

        // Jina v2 vision sends (B, 16) dummy input_ids and slices outputs[3] to 768.
        let mut two_pngs = png.clone();
        two_pngs.extend_from_slice(&png);
        let (specs, payload) = engine
            .embed_images(v2.model_id, &[png.len(), png.len()], &two_pngs)
            .unwrap();
        assert_eq!(specs[0].shape, vec![2, 768]);
        let row0_first = f32::from_le_bytes(payload[0..4].try_into().unwrap());
        let row1_first = f32::from_le_bytes(payload[768 * 4..768 * 4 + 4].try_into().unwrap());
        assert!((row0_first - 10.0).abs() < 1e-6);
        assert!((row1_first - 11.0).abs() < 1e-6);

        {
            let calls = runner.calls.lock().unwrap();
            let last = calls.last().unwrap();
            assert_eq!(last.1, vec!["input_ids", "pixel_values"]);
            assert_eq!(last.2, vec![vec![2, 16], vec![2, 3, 512, 512]]);
        }

        std::fs::remove_dir_all(dir).unwrap();
    }
}
