//! High-level embeddings service: model lifecycle, vector DB upserts,
//! semantic search, background reindexing, and trigger synchronization.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::semantic::{SEMANTIC_EMBEDDING_DIM, SemanticEngine, SemanticKind};

use super::db::{EmbeddingsDb, EventRow, TriggerRow};
use super::downloader::{
    TOKENIZER_FILE, ensure_model_files, jina_v1_text_urls, jina_v1_vision_urls, jina_v2_urls,
    migrate_legacy_tokenizer,
};
use super::{deserialize_f32_le, serialize_f32_le};

pub const UPDATE_EMBEDDINGS_REINDEX_PROGRESS: &str = "handle_embeddings_reindex_progress";

/// Callback interface for reporting progress/model state and optional GenAI embeddings.
pub trait EmbeddingsHost: Send + Sync {
    fn send_ipc(&self, topic: &str, payload: Value);
    fn record_loaded_device(&self, model_path: &str, model_type: &str, device: &str);
    fn genai_embed(
        &self,
        embedding_type: &str,
        inputs: Vec<String>,
    ) -> Result<Vec<Vec<f32>>, String>;
    fn record_image_inference(&self, duration_secs: f64, count: usize);
    fn record_text_inference(&self, duration_secs: f64, count: usize);
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SemanticSearchConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub reindex: bool,
    #[serde(default = "default_model")]
    pub model: String,
    #[serde(default = "default_model_size")]
    pub model_size: String,
    #[serde(default)]
    pub device: Option<String>,
}

fn default_model() -> String {
    "jinav1".to_string()
}

fn default_model_size() -> String {
    "small".to_string()
}

impl Default for SemanticSearchConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            reindex: false,
            model: default_model(),
            model_size: default_model_size(),
            device: None,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct TriggerConfig {
    #[serde(rename = "type")]
    pub trigger_type: String,
    pub data: String,
    pub threshold: f64,
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub actions: Vec<String>,
    #[serde(default)]
    pub friendly_name: Option<String>,
}

#[derive(Clone, Debug)]
enum LoadedModels {
    JinaV1 { text_id: u64, vision_id: u64 },
    JinaV2 { model_id: u64 },
    GenAi,
}

pub struct EmbeddingsService {
    config: SemanticSearchConfig,
    model_cache_dir: PathBuf,
    config_dir: PathBuf,
    thumb_dir: PathBuf,
    trigger_dir: PathBuf,
    db: Arc<EmbeddingsDb>,
    semantic: Arc<SemanticEngine>,
    host: Arc<dyn EmbeddingsHost>,
    models: Mutex<Option<LoadedModels>>,
    reindex_running: AtomicBool,
}

impl EmbeddingsService {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: SemanticSearchConfig,
        model_cache_dir: PathBuf,
        config_dir: PathBuf,
        thumb_dir: PathBuf,
        trigger_dir: PathBuf,
        db: Arc<EmbeddingsDb>,
        semantic: Arc<SemanticEngine>,
        host: Arc<dyn EmbeddingsHost>,
    ) -> Result<Self, String> {
        if db.vec_loaded() {
            db.create_embeddings_tables()?;
        }

        let service = Self {
            config,
            model_cache_dir,
            config_dir,
            thumb_dir,
            trigger_dir,
            db,
            semantic,
            host,
            models: Mutex::new(None),
            reindex_running: AtomicBool::new(false),
        };

        service.announce_initial_model_states();
        service.ensure_loaded()?;
        Ok(service)
    }

    pub fn db(&self) -> &Arc<EmbeddingsDb> {
        &self.db
    }

    pub fn config(&self) -> &SemanticSearchConfig {
        &self.config
    }

    fn announce_initial_model_states(&self) {
        let mut models = match self.config.model.as_str() {
            "jinav2" => vec![
                "jinaai/jina-clip-v2-tokenizer.json".to_string(),
                if self.config.model_size == "large" {
                    "jinaai/jina-clip-v2-model_fp16.onnx".to_string()
                } else {
                    "jinaai/jina-clip-v2-model_quantized.onnx".to_string()
                },
                "jinaai/jina-clip-v2-preprocessor_config.json".to_string(),
            ],
            "jinav1" => vec![
                "jinaai/jina-clip-v1-text_model_fp16.onnx".to_string(),
                "jinaai/jina-clip-v1-tokenizer.json".to_string(),
                if self.config.model_size == "large" {
                    "jinaai/jina-clip-v1-vision_model_fp16.onnx".to_string()
                } else {
                    "jinaai/jina-clip-v1-vision_model_quantized.onnx".to_string()
                },
                "jinaai/jina-clip-v1-preprocessor_config.json".to_string(),
            ],
            _ => Vec::new(),
        };
        models.extend([
            "facenet-facenet.onnx".to_string(),
            "paddleocr-onnx-detection.onnx".to_string(),
            "paddleocr-onnx-recognition.onnx".to_string(),
        ]);

        for model in models {
            self.host.send_ipc(
                super::downloader::UPDATE_MODEL_STATE,
                json!({"model": model, "state": "not_downloaded"}),
            );
        }
    }

    fn vision_device(&self) -> String {
        if let Some(dev) = &self.config.device
            && !dev.is_empty()
        {
            return dev.clone();
        }
        if self.config.model_size == "large" {
            "GPU".to_string()
        } else {
            "CPU".to_string()
        }
    }

    fn ensure_loaded(&self) -> Result<LoadedModels, String> {
        let mut guard = self.models.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(loaded) = guard.as_ref() {
            return Ok(loaded.clone());
        }

        let on_state = |model: &str, state: &str| {
            self.host.send_ipc(
                super::downloader::UPDATE_MODEL_STATE,
                json!({"model": model, "state": state}),
            );
        };

        let loaded = match self.config.model.as_str() {
            "jinav2" => {
                let model_name = "jinaai/jina-clip-v2";
                let dir = self.model_cache_dir.join(model_name);
                migrate_legacy_tokenizer(&dir);
                let (model_file, urls) = jina_v2_urls(&self.config.model_size);
                ensure_model_files(model_name, &dir, &urls, Some(&on_state))?;

                let model_path = dir.join(&model_file);
                let tok_path = dir.join(TOKENIZER_FILE);
                let res = self.semantic.load(
                    SemanticKind::JinaV2,
                    model_path.clone(),
                    self.vision_device(),
                    Some(tok_path),
                    None,
                )?;
                self.host.record_loaded_device(
                    &model_path.to_string_lossy(),
                    "jina_v2",
                    &res.device,
                );
                LoadedModels::JinaV2 {
                    model_id: res.model_id,
                }
            }
            "jinav1" => {
                let model_name = "jinaai/jina-clip-v1";
                let dir = self.model_cache_dir.join(model_name);
                migrate_legacy_tokenizer(&dir);

                let text_urls = jina_v1_text_urls();
                ensure_model_files(model_name, &dir, &text_urls, Some(&on_state))?;
                let (vision_file, vision_urls) = jina_v1_vision_urls(&self.config.model_size);
                ensure_model_files(model_name, &dir, &vision_urls, Some(&on_state))?;

                let text_model_path = dir.join("text_model_fp16.onnx");
                let tok_path = dir.join(TOKENIZER_FILE);
                let text_res = self.semantic.load(
                    SemanticKind::JinaV1Text,
                    text_model_path.clone(),
                    "CPU".to_string(),
                    Some(tok_path),
                    None,
                )?;
                self.host.record_loaded_device(
                    &text_model_path.to_string_lossy(),
                    "jina_v1",
                    &text_res.device,
                );

                let vision_model_path = dir.join(&vision_file);
                let preproc_path = dir.join("preprocessor_config.json");
                let vision_res = self.semantic.load(
                    SemanticKind::JinaV1Vision,
                    vision_model_path.clone(),
                    self.vision_device(),
                    None,
                    Some(preproc_path),
                )?;
                self.host.record_loaded_device(
                    &vision_model_path.to_string_lossy(),
                    "jina_v1",
                    &vision_res.device,
                );

                LoadedModels::JinaV1 {
                    text_id: text_res.model_id,
                    vision_id: vision_res.model_id,
                }
            }
            _ => LoadedModels::GenAi,
        };

        *guard = Some(loaded.clone());
        Ok(loaded)
    }

    pub fn embed_texts(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>, String> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let loaded = self.ensure_loaded()?;
        match loaded {
            LoadedModels::JinaV1 { text_id, .. } => {
                let (_, bytes) = self.semantic.embed_text(text_id, texts)?;
                split_embeddings(&bytes)
            }
            LoadedModels::JinaV2 { model_id } => {
                let (_, bytes) = self.semantic.embed_text(model_id, texts)?;
                split_embeddings(&bytes)
            }
            LoadedModels::GenAi => {
                let raw = self.host.genai_embed("text", texts)?;
                Ok(raw.into_iter().map(normalize_dim).collect())
            }
        }
    }

    pub fn embed_images(&self, images: &[&[u8]]) -> Result<Vec<Vec<f32>>, String> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let loaded = self.ensure_loaded()?;
        match loaded {
            LoadedModels::JinaV1 { vision_id, .. } => {
                let (lengths, payload) = pack_image_buffers(images);
                let (_, bytes) = self.semantic.embed_images(vision_id, &lengths, &payload)?;
                split_embeddings(&bytes)
            }
            LoadedModels::JinaV2 { model_id } => {
                let (lengths, payload) = pack_image_buffers(images);
                let (_, bytes) = self.semantic.embed_images(model_id, &lengths, &payload)?;
                split_embeddings(&bytes)
            }
            LoadedModels::GenAi => {
                let b64: Vec<String> = images.iter().map(|b| BASE64.encode(b)).collect();
                let raw = self.host.genai_embed("vision", b64)?;
                Ok(raw.into_iter().map(normalize_dim).collect())
            }
        }
    }

    pub fn embed_thumbnail(
        &self,
        event_id: Option<&str>,
        thumbnail: &[u8],
        upsert: bool,
    ) -> Result<Vec<f32>, String> {
        let start = Instant::now();
        let mut results = self.embed_images(&[thumbnail])?;
        let embedding = results
            .pop()
            .ok_or_else(|| "empty image embedding response".to_string())?;

        if upsert && let Some(id) = event_id {
            self.db.upsert_embeddings(
                "vec_thumbnails",
                "thumbnail_embedding",
                &[(id.to_string(), serialize_f32_le(&embedding))],
            )?;
        }

        self.host
            .record_image_inference(start.elapsed().as_secs_f64(), 1);
        Ok(embedding)
    }

    pub fn batch_embed_thumbnail(
        &self,
        event_thumbs: &[(String, Vec<u8>)],
        upsert: bool,
    ) -> Result<Vec<Vec<f32>>, String> {
        let start = Instant::now();
        let mut valid_ids = Vec::with_capacity(event_thumbs.len());
        let mut valid_bytes: Vec<&[u8]> = Vec::with_capacity(event_thumbs.len());

        for (eid, thumb) in event_thumbs {
            if image::load_from_memory(thumb).is_ok() {
                valid_ids.push(eid.clone());
                valid_bytes.push(thumb.as_slice());
            } else {
                crate::warning!(
                    "Embeddings reindexing: Skipping corrupt thumbnail for event {eid}"
                );
            }
        }

        if valid_bytes.is_empty() {
            return Ok(Vec::new());
        }

        let embeddings = self.embed_images(&valid_bytes)?;
        if upsert {
            let items: Vec<(String, Vec<u8>)> = valid_ids
                .into_iter()
                .zip(embeddings.iter())
                .map(|(id, emb)| (id, serialize_f32_le(emb)))
                .collect();
            self.db
                .upsert_embeddings("vec_thumbnails", "thumbnail_embedding", &items)?;
        }

        let n = embeddings.len();
        self.host
            .record_image_inference(start.elapsed().as_secs_f64() / n.max(1) as f64, n);
        Ok(embeddings)
    }

    pub fn embed_description(
        &self,
        event_id: Option<&str>,
        description: &str,
        upsert: bool,
    ) -> Result<Vec<f32>, String> {
        let start = Instant::now();
        let mut results = self.embed_texts(vec![description.to_string()])?;
        let embedding = results
            .pop()
            .ok_or_else(|| "empty text embedding response".to_string())?;

        if upsert && let Some(id) = event_id {
            self.db.upsert_embeddings(
                "vec_descriptions",
                "description_embedding",
                &[(id.to_string(), serialize_f32_le(&embedding))],
            )?;
        }

        self.host
            .record_text_inference(start.elapsed().as_secs_f64(), 1);
        Ok(embedding)
    }

    pub fn batch_embed_description(
        &self,
        event_descs: &[(String, String)],
        upsert: bool,
    ) -> Result<Vec<Vec<f32>>, String> {
        if event_descs.is_empty() {
            return Ok(Vec::new());
        }
        let start = Instant::now();
        let mut embeddings = Vec::with_capacity(event_descs.len());
        // Embed one by one to match Python (avoids token limit on long batches).
        for (_, desc) in event_descs {
            let mut one = self.embed_texts(vec![desc.clone()])?;
            if let Some(emb) = one.pop() {
                embeddings.push(emb);
            }
        }

        if upsert {
            let items: Vec<(String, Vec<u8>)> = event_descs
                .iter()
                .zip(embeddings.iter())
                .map(|((id, _), emb)| (id.clone(), serialize_f32_le(emb)))
                .collect();
            self.db
                .upsert_embeddings("vec_descriptions", "description_embedding", &items)?;
        }

        self.host
            .record_text_inference(start.elapsed().as_secs_f64(), embeddings.len());
        Ok(embeddings)
    }

    pub fn search_thumbnail_by_text(
        &self,
        query: &str,
        event_ids: Option<&[String]>,
    ) -> Result<Vec<(String, f64)>, String> {
        let emb = self.embed_description(None, query, false)?;
        self.db.knn_search(
            "vec_thumbnails",
            "thumbnail_embedding",
            &serialize_f32_le(&emb),
            event_ids,
            100,
        )
    }

    pub fn search_thumbnail_by_event(
        &self,
        event_id: &str,
        fallback_thumbnail_b64: Option<&str>,
        event_ids: Option<&[String]>,
    ) -> Result<Vec<(String, f64)>, String> {
        let query_blob =
            match self
                .db
                .get_embedding("vec_thumbnails", "thumbnail_embedding", event_id)?
            {
                Some(blob) => blob,
                None => {
                    let Some(b64) = fallback_thumbnail_b64 else {
                        return Ok(Vec::new());
                    };
                    let bytes = BASE64
                        .decode(b64)
                        .map_err(|e| format!("invalid base64 thumbnail for {event_id}: {e}"))?;
                    let emb = self.embed_thumbnail(Some(event_id), &bytes, true)?;
                    serialize_f32_le(&emb)
                }
            };

        self.db.knn_search(
            "vec_thumbnails",
            "thumbnail_embedding",
            &query_blob,
            event_ids,
            100,
        )
    }

    pub fn search_description(
        &self,
        query: &str,
        event_ids: Option<&[String]>,
    ) -> Result<Vec<(String, f64)>, String> {
        let emb = self.embed_description(None, query, false)?;
        self.db.knn_search(
            "vec_descriptions",
            "description_embedding",
            &serialize_f32_le(&emb),
            event_ids,
            100,
        )
    }

    pub fn start_reindex(self: &Arc<Self>) -> bool {
        if self
            .reindex_running
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            crate::warning!("Reindex embeddings is already running");
            return false;
        }
        let svc = Arc::clone(self);
        std::thread::Builder::new()
            .name("embeddings_reindex".to_string())
            .spawn(move || {
                svc.reindex();
                svc.reindex_running.store(false, Ordering::Release);
            })
            .expect("spawn reindex thread");
        true
    }

    pub fn reindex(&self) {
        if let Err(err) = self.reindex_inner() {
            crate::error!("Unable to reindex tracked object embeddings: {err}");
            self.host.send_ipc(
                UPDATE_EMBEDDINGS_REINDEX_PROGRESS,
                json!({"status": "failed"}),
            );
        }
    }

    fn reindex_inner(&self) -> Result<(), String> {
        crate::info!("Indexing tracked object embeddings...");
        // Verify the embedding model/backend is ready before dropping the existing index.
        self.ensure_loaded()?;

        self.db.drop_embeddings_tables()?;
        self.db.create_embeddings_tables()?;

        let stats_path = self.config_dir.join(".search_stats.json");
        if stats_path.exists() {
            let _ = std::fs::remove_file(&stats_path);
        }

        let start = Instant::now();
        let total_events = self.db.count_events()? as usize;
        let batch_size = match self.config.model.as_str() {
            "jinav1" => 32usize,
            "jinav2" => 4usize,
            _ => 1usize,
        };

        let initial_processed = if total_events > 0 && total_events < batch_size {
            total_events - 1
        } else {
            0
        };
        let initial_remaining = if total_events < batch_size { 0 } else { -1 };

        self.host.send_ipc(
            UPDATE_EMBEDDINGS_REINDEX_PROGRESS,
            json!({
                "thumbnails": 0,
                "descriptions": 0,
                "processed_objects": initial_processed,
                "total_objects": total_events,
                "time_remaining": initial_remaining,
                "status": "indexing",
            }),
        );

        let mut processed = 0usize;
        let mut thumbnails = 0usize;
        let mut descriptions = 0usize;
        let mut offset = 0usize;

        loop {
            let events = self.db.list_events_page(batch_size, offset)?;
            if events.is_empty() {
                break;
            }
            offset += events.len();

            let mut batch_thumbs = Vec::new();
            let mut batch_descs = Vec::new();

            for ev in &events {
                processed += 1;
                if let Some(desc) = ev
                    .data
                    .get("description")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    batch_descs.push((ev.id.clone(), desc.to_string()));
                }
                if let Some(bytes) = self.get_event_thumbnail_bytes(ev) {
                    batch_thumbs.push((ev.id.clone(), bytes));
                }
            }

            if !batch_thumbs.is_empty() {
                let embedded = self.batch_embed_thumbnail(&batch_thumbs, true)?;
                thumbnails += embedded.len();
            }
            if !batch_descs.is_empty() {
                let embedded = self.batch_embed_description(&batch_descs, true)?;
                descriptions += embedded.len();
            }

            let elapsed = start.elapsed().as_secs_f64();
            let avg = elapsed / processed.max(1) as f64;
            let remaining = total_events.saturating_sub(processed) as f64 * avg;

            self.host.send_ipc(
                UPDATE_EMBEDDINGS_REINDEX_PROGRESS,
                json!({
                    "thumbnails": thumbnails,
                    "descriptions": descriptions,
                    "processed_objects": processed,
                    "total_objects": total_events,
                    "time_remaining": remaining as i64,
                    "status": "indexing",
                }),
            );
        }

        let elapsed = (start.elapsed().as_secs_f64() * 10.0).round() / 10.0;
        crate::info!(
            "Embedded {thumbnails} thumbnails and {descriptions} descriptions in {elapsed} seconds"
        );
        self.host.send_ipc(
            UPDATE_EMBEDDINGS_REINDEX_PROGRESS,
            json!({
                "thumbnails": thumbnails,
                "descriptions": descriptions,
                "processed_objects": processed,
                "total_objects": total_events,
                "time_remaining": 0,
                "status": "completed",
            }),
        );
        Ok(())
    }

    /// Read an event's thumbnail bytes from disk (`THUMB_DIR/{camera}/{id}.webp`)
    /// or fall back to base64-decoded `event.thumbnail` column.
    pub fn get_event_thumbnail_bytes(&self, event: &EventRow) -> Option<Vec<u8>> {
        let disk_path = self
            .thumb_dir
            .join(&event.camera)
            .join(format!("{}.webp", event.id));
        if let Ok(bytes) = std::fs::read(&disk_path) {
            return Some(bytes);
        }
        event
            .thumbnail
            .as_deref()
            .filter(|s| !s.is_empty())
            .and_then(|b64| BASE64.decode(b64).ok())
    }

    pub fn sync_triggers(&self, camera_triggers: &HashMap<String, HashMap<String, TriggerConfig>>) {
        for (camera_name, triggers_cfg) in camera_triggers {
            let existing_list = match self.db.select_triggers_for_camera(camera_name) {
                Ok(rows) => rows,
                Err(err) => {
                    crate::warning!("Failed querying triggers for {camera_name}: {err}");
                    continue;
                }
            };
            let existing: HashMap<String, TriggerRow> = existing_list
                .into_iter()
                .map(|r| (r.name.clone(), r))
                .collect();
            let configured_names: HashSet<String> = triggers_cfg.keys().cloned().collect();

            for (trigger_name, cfg) in triggers_cfg {
                if let Some(mut row) = existing.get(trigger_name).cloned() {
                    let mut needs_update = false;
                    let mut thumb_missing = false;

                    if cfg.trigger_type == "thumbnail" {
                        let thumb_path = self
                            .trigger_dir
                            .join(camera_name)
                            .join(format!("{}.webp", cfg.data));
                        let Ok(Some(ev)) = self.db.get_event(&cfg.data) else {
                            continue;
                        };
                        if ev.data.get("type").and_then(Value::as_str) != Some("object") {
                            continue;
                        }
                        if row.data != cfg.data || !thumb_path.exists() {
                            let Some(bytes) = self.get_event_thumbnail_bytes(&ev) else {
                                continue;
                            };
                            self.write_trigger_thumbnail(camera_name, &cfg.data, &bytes);
                            thumb_missing = true;
                        }
                    }

                    if row.trigger_type != cfg.trigger_type
                        || row.data != cfg.data
                        || (row.threshold - cfg.threshold).abs() > f64::EPSILON
                    {
                        row.trigger_type = cfg.trigger_type.clone();
                        row.data = cfg.data.clone();
                        row.threshold = cfg.threshold;
                        needs_update = true;
                    }

                    let has_emb = row.embedding.as_ref().is_some_and(|b| !b.is_empty());
                    if !has_emb || needs_update || thumb_missing {
                        row.embedding =
                            Some(self.calculate_trigger_embedding(cfg, trigger_name, camera_name));
                        needs_update = true;
                    }

                    if needs_update && let Err(err) = self.db.update_trigger(&row) {
                        crate::warning!("Failed updating trigger {trigger_name}: {err}");
                    }
                } else {
                    if cfg.trigger_type == "thumbnail" {
                        let Ok(Some(ev)) = self.db.get_event(&cfg.data) else {
                            continue;
                        };
                        if ev.data.get("type").and_then(Value::as_str) != Some("object") {
                            continue;
                        }
                        let Some(bytes) = self.get_event_thumbnail_bytes(&ev) else {
                            continue;
                        };
                        self.write_trigger_thumbnail(camera_name, &cfg.data, &bytes);
                    }

                    let emb = self.calculate_trigger_embedding(cfg, trigger_name, camera_name);
                    let row = TriggerRow {
                        camera: camera_name.clone(),
                        name: trigger_name.clone(),
                        trigger_type: cfg.trigger_type.clone(),
                        data: cfg.data.clone(),
                        threshold: cfg.threshold,
                        model: self.config.model.clone(),
                        embedding: Some(emb),
                        triggering_event_id: String::new(),
                        last_triggered: None,
                    };
                    if let Err(err) = self.db.insert_trigger(&row) {
                        crate::warning!("Failed inserting trigger {trigger_name}: {err}");
                    }
                }
            }

            let to_remove: Vec<String> = existing
                .keys()
                .filter(|k| !configured_names.contains(*k))
                .cloned()
                .collect();
            if !to_remove.is_empty() {
                if let Err(err) = self.db.delete_triggers(camera_name, &to_remove) {
                    crate::warning!("Failed deleting triggers for {camera_name}: {err}");
                }
                for name in &to_remove {
                    if let Some(old) = existing.get(name)
                        && old.trigger_type == "thumbnail"
                    {
                        self.remove_trigger_thumbnail(camera_name, &old.data);
                    }
                }
            }
        }
    }

    fn write_trigger_thumbnail(&self, camera: &str, event_id: &str, bytes: &[u8]) {
        let dir = self.trigger_dir.join(camera);
        if let Err(err) = std::fs::create_dir_all(&dir) {
            crate::error!("Failed creating trigger dir {}: {err}", dir.display());
            return;
        }
        let path = dir.join(format!("{event_id}.webp"));
        if let Err(err) = std::fs::write(&path, bytes) {
            crate::error!("Failed writing trigger thumbnail {}: {err}", path.display());
        }
    }

    fn remove_trigger_thumbnail(&self, camera: &str, event_id: &str) {
        let path = self
            .trigger_dir
            .join(camera)
            .join(format!("{event_id}.webp"));
        let _ = std::fs::remove_file(path);
    }

    fn calculate_trigger_embedding(
        &self,
        cfg: &TriggerConfig,
        trigger_name: &str,
        camera_name: &str,
    ) -> Vec<u8> {
        match cfg.trigger_type.as_str() {
            "description" => self
                .embed_description(None, &cfg.data, false)
                .map(|v| serialize_f32_le(&v))
                .unwrap_or_default(),
            "thumbnail" => {
                if let Ok(Some(blob)) =
                    self.db
                        .get_embedding("vec_thumbnails", "thumbnail_embedding", &cfg.data)
                {
                    return blob;
                }
                let path = self
                    .trigger_dir
                    .join(camera_name)
                    .join(format!("{}.webp", cfg.data));
                let Ok(bytes) = std::fs::read(&path) else {
                    crate::error!(
                        "Failed to read thumbnail for trigger {trigger_name} at {}",
                        path.display()
                    );
                    return Vec::new();
                };
                self.embed_thumbnail(Some(&cfg.data), &bytes, false)
                    .map(|v| serialize_f32_le(&v))
                    .unwrap_or_default()
            }
            other => {
                crate::warning!("Unknown trigger type: {other}");
                Vec::new()
            }
        }
    }
}

fn pack_image_buffers(images: &[&[u8]]) -> (Vec<usize>, Vec<u8>) {
    let total: usize = images.iter().map(|b| b.len()).sum();
    let mut lengths = Vec::with_capacity(images.len());
    let mut payload = Vec::with_capacity(total);
    for img in images {
        lengths.push(img.len());
        payload.extend_from_slice(img);
    }
    (lengths, payload)
}

fn split_embeddings(raw: &[u8]) -> Result<Vec<Vec<f32>>, String> {
    let floats = deserialize_f32_le(raw);
    if !floats.len().is_multiple_of(SEMANTIC_EMBEDDING_DIM) {
        return Err(format!(
            "embedding byte length {} is not a multiple of {} floats",
            raw.len(),
            SEMANTIC_EMBEDDING_DIM
        ));
    }
    Ok(floats
        .as_chunks::<SEMANTIC_EMBEDDING_DIM>()
        .0
        .iter()
        .map(|chunk| chunk.to_vec())
        .collect())
}

fn normalize_dim(mut v: Vec<f32>) -> Vec<f32> {
    v.resize(SEMANTIC_EMBEDDING_DIM, 0.0);
    v
}

pub fn now_unix_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

pub fn safe_join(base: &Path, child: &str) -> Option<PathBuf> {
    if child.is_empty()
        || child.contains('/')
        || child.contains('\\')
        || child == "."
        || child == ".."
    {
        return None;
    }
    Some(base.join(child))
}
