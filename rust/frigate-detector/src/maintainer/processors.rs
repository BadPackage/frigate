//! In-process real-time and post processors orchestrated by the Rust embeddings maintainer.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use image::{ImageFormat, RgbImage};
use serde_json::{Value, json};

use crate::classify::{ClassifyEngine, ClassifyKind, ClassifyLoadParams, ClassifyPredictParams};
use crate::embeddings::downloader::{ensure_model_files, face_embedding_urls, scrfd_urls};
use crate::embeddings::store::now_unix_secs;
use crate::embeddings::{
    EmbeddingsDb, EmbeddingsService, SearchStatsFile, ZScoreNormalization, cosine_distance,
    deserialize_f32_le,
};
use crate::face::{FaceConfigureParams, FaceEngine, FaceProcessMode, FaceProcessShmParams};
use crate::lpr::LprEngine;
use crate::lpr::matcher::{
    PlateObservation, apply_replace_rules, cluster_representative, jaro_winkler_similarity,
    match_known_plate, passes_plate_filters,
};
use crate::shm::Frames;
use crate::whisper::{WhisperBackend, WhisperWavRequest};

use super::config::{
    AudioTranscriptionGlobalConfig, BirdConfig, CameraMaintainerConfig, CustomModelConfig,
    FaceConfig, LprConfig,
};
use super::ipc::MaintainerIpc;
use super::metrics::MaintainerMetrics;

const NO_BIRD_ID: usize = 964;
const MAX_FACE_ATTEMPTS: usize = 12;
const MAX_FACE_ATTEMPTS_POST_REC: usize = 6;
const MAX_OBJECT_CLASSIFICATIONS: usize = 16;

// ---------------------------------------------------------------------------
// Face Recognition Processor
// ---------------------------------------------------------------------------

struct PersonFaceState {
    attempts: usize,
    recognized: bool,
    scores: Vec<(String, f64, f64)>, // (name, score, area)
}

pub struct FaceProcessor {
    config: FaceConfig,
    model_cache_dir: PathBuf,
    face_dir: PathBuf,
    engine: Arc<FaceEngine>,
    metrics: Arc<MaintainerMetrics>,
    configured: bool,
    history: HashMap<String, PersonFaceState>,
}

impl FaceProcessor {
    pub fn new(
        config: FaceConfig,
        model_cache_dir: PathBuf,
        clips_dir: PathBuf,
        engine: Arc<FaceEngine>,
        metrics: Arc<MaintainerMetrics>,
    ) -> Self {
        let face_dir = clips_dir.join("faces");
        let mut proc = Self {
            config,
            model_cache_dir,
            face_dir,
            engine,
            metrics,
            configured: false,
            history: HashMap::new(),
        };
        if proc.config.enabled {
            proc.configure();
        }
        proc
    }

    pub fn update_config(&mut self, config: FaceConfig) {
        self.config = config;
        if self.config.enabled {
            self.configure();
        }
    }

    fn configure(&mut self) {
        let facedet_dir = self.model_cache_dir.join("facedet");
        let scrfd = scrfd_urls();
        if let Err(err) = ensure_model_files("facedet", &facedet_dir, &scrfd, None) {
            crate::error!("Failed downloading SCRFD face detector: {err}");
            return;
        }
        let (emb_file, emb_type, default_dev, emb_urls) =
            face_embedding_urls(&self.config.model_size);
        if let Err(err) = ensure_model_files("facedet", &facedet_dir, &emb_urls, None) {
            crate::error!("Failed downloading face embedding model: {err}");
            return;
        }

        let embedder_device = if self.config.model_size == "large" {
            self.config
                .device
                .clone()
                .filter(|d| !d.is_empty())
                .unwrap_or(default_dev)
        } else {
            default_dev
        };

        let det_path = facedet_dir.join("scrfd_2.5g_bnkps.onnx");
        let emb_path = facedet_dir.join(&emb_file);
        let params = FaceConfigureParams {
            detector_path: det_path.clone(),
            detector_device: "CPU".to_string(),
            embedder_path: emb_path.clone(),
            embedder_device,
            embedder_model_type: emb_type.clone(),
            face_dir: self.face_dir.clone(),
            unknown_score: self.config.unknown_score,
            blur_confidence_filter: self.config.blur_confidence_filter,
        };

        match self.engine.configure(params) {
            Ok(res) => {
                self.metrics.record_loaded_device(
                    &det_path.to_string_lossy(),
                    "scrfd",
                    &res.detector_device,
                );
                self.metrics.record_loaded_device(
                    &emb_path.to_string_lossy(),
                    &emb_type,
                    &res.embedder_device,
                );
                self.configured = true;
            }
            Err(err) => {
                crate::error!("Failed configuring FaceEngine: {err}");
            }
        }
    }

    pub fn process_frame(
        &mut self,
        obj_data: &Value,
        frame_name: &str,
        frame_time: Option<f64>,
        cam_cfg: &CameraMaintainerConfig,
        ipc: &MaintainerIpc,
    ) {
        if !self.config.enabled || !self.configured || !cam_cfg.face_enabled {
            return;
        }
        if obj_data.get("label").and_then(Value::as_str) != Some("person") {
            return;
        }
        let Some(object_id) = obj_data.get("id").and_then(Value::as_str) else {
            return;
        };

        let state = self
            .history
            .entry(object_id.to_string())
            .or_insert_with(|| PersonFaceState {
                attempts: 0,
                recognized: false,
                scores: Vec::new(),
            });

        let cap = if state.recognized {
            MAX_FACE_ATTEMPTS_POST_REC
        } else {
            MAX_FACE_ATTEMPTS
        };
        if state.attempts >= cap {
            return;
        }

        // Prefer a detected `face` attribute box if present and >= min_area; else person box.
        let mut chosen_box = parse_box(obj_data.get("box"));
        let mut mode = FaceProcessMode::Manual;
        let min_area = cam_cfg.face_min_area.max(self.config.min_area);

        if let Some(attrs) = obj_data.get("current_attributes").and_then(Value::as_array) {
            for attr in attrs {
                if attr.get("label").and_then(Value::as_str) == Some("face")
                    && let Some(b) = parse_box(attr.get("box"))
                {
                    let area = ((b[2] - b[0]).max(0) as i64) * ((b[3] - b[1]).max(0) as i64);
                    if area >= min_area {
                        chosen_box = Some(b);
                        mode = FaceProcessMode::Attribute;
                        break;
                    }
                }
            }
        }

        let Some(bbox) = chosen_box else {
            return;
        };

        let start = Instant::now();
        let params = FaceProcessShmParams {
            shm_name: Some(frame_name.to_string()),
            camera: Some(cam_cfg.name.clone()),
            frame_time,
            width: cam_cfg.detect_width,
            height: cam_cfg.detect_height,
            bbox,
            mode,
            detection_threshold: self.config.detection_threshold,
            min_area,
            return_crop: self.config.save_attempts > 0,
            raw_rgb_bytes: 0,
            crop_width: 0,
            crop_height: 0,
        };

        let Ok((res, crop_bytes)) = self.engine.process_shm(params, &[]) else {
            return;
        };
        if res.status != "ok" {
            return;
        }
        self.metrics.record_face(start.elapsed().as_secs_f64());

        let face_name = res.face_name.unwrap_or_else(|| "unknown".to_string());
        let score = res.score.unwrap_or(0.0);
        let area = res.face_area.unwrap_or(1).max(1) as f64;

        state.attempts += 1;
        state.scores.push((face_name.clone(), score, area));

        if self.config.save_attempts > 0
            && !crop_bytes.is_empty()
            && res.crop_width > 0
            && res.crop_height > 0
        {
            save_training_webp(
                &self.face_dir.join("train"),
                &format!("{}-{}-{:.2}.webp", cam_cfg.name, object_id, score),
                &crop_bytes,
                res.crop_width as u32,
                res.crop_height as u32,
                self.config.save_attempts,
            );
        }

        // Compute area-weighted score per candidate name.
        let mut by_name: HashMap<&str, (f64, f64, usize)> = HashMap::new();
        for (n, s, a) in &state.scores {
            let e = by_name.entry(n.as_str()).or_insert((0.0, 0.0, 0));
            e.0 += s * a;
            e.1 += a;
            e.2 += 1;
        }
        let best = by_name
            .into_iter()
            .filter(|(n, _)| *n != "unknown")
            .map(|(n, (num, den, cnt))| (n.to_string(), num / den.max(1.0), cnt))
            .max_by(|a, b| a.1.total_cmp(&b.1));

        if let Some((best_name, weighted_score, cnt)) = best
            && cnt >= self.config.min_faces.max(1)
            && weighted_score >= self.config.recognition_threshold
        {
            state.recognized = true;
            ipc.publish_event_metadata("sub_label", json!([object_id, best_name, weighted_score]));
            let _ = ipc.send_comms(
                "tracked_object_update",
                Value::String(
                    json!({
                        "type": "face",
                        "id": object_id,
                        "camera": cam_cfg.name,
                        "timestamp": now_unix_secs(),
                        "name": best_name,
                        "score": weighted_score,
                    })
                    .to_string(),
                ),
            );
        }
    }

    pub fn expire_object(&mut self, object_id: &str) {
        self.history.remove(object_id);
    }

    pub fn handle_request(&mut self, topic: &str, data: &Value) -> Option<Value> {
        match topic {
            "clear_face_classifier" => {
                self.engine.clear_gallery();
                Some(json!({"success": true}))
            }
            "recognize_face" => {
                let b64 = data.get("image").and_then(Value::as_str)?;
                let bytes = BASE64.decode(b64).ok()?;
                match self
                    .engine
                    .recognize(&bytes, self.config.detection_threshold)
                {
                    Ok(m) => Some(json!({"face": m.face_name, "score": m.score})),
                    Err(err) => Some(json!({"success": false, "message": err})),
                }
            }
            "register_face" => {
                let name = data.get("face_name").and_then(Value::as_str)?;
                let b64 = data.get("image").and_then(Value::as_str)?;
                let bytes = BASE64.decode(b64).ok()?;
                let cropped = data
                    .get("cropped")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);

                let target_dir = self.face_dir.join(name);
                if let Err(err) = std::fs::create_dir_all(&target_dir) {
                    return Some(json!({"success": false, "message": err.to_string()}));
                }
                let filename = format!("{}.webp", now_unix_secs());
                let dest = target_dir.join(filename);

                if cropped {
                    if let Ok(img) = image::load_from_memory(&bytes) {
                        let _ = img.save_with_format(&dest, ImageFormat::WebP);
                    } else {
                        let _ = std::fs::write(&dest, &bytes);
                    }
                } else {
                    match self
                        .engine
                        .detect_crop(&bytes, self.config.detection_threshold)
                    {
                        Ok(res) if res.found => {
                            if let (Ok(img), Some(b)) = (image::load_from_memory(&bytes), res.bbox)
                            {
                                let x1 = b[0].clamp(0, img.width() as i32) as u32;
                                let y1 = b[1].clamp(0, img.height() as i32) as u32;
                                let cw = (b[2] - b[0]).max(1) as u32;
                                let ch = (b[3] - b[1]).max(1) as u32;
                                let cropped_img = img.crop_imm(
                                    x1,
                                    y1,
                                    cw.min(img.width().saturating_sub(x1)),
                                    ch.min(img.height().saturating_sub(y1)),
                                );
                                let _ = cropped_img.save_with_format(&dest, ImageFormat::WebP);
                            }
                        }
                        Ok(_) => {
                            return Some(json!({"success": false, "message": "No face detected"}));
                        }
                        Err(err) => {
                            return Some(json!({"success": false, "message": err}));
                        }
                    }
                }
                self.engine.clear_gallery();
                Some(json!({"success": true}))
            }
            "reprocess_face" => {
                let image_file = data.get("image_file").and_then(Value::as_str)?;
                let path = PathBuf::from(image_file);
                match self
                    .engine
                    .reprocess(&path, self.config.detection_threshold)
                {
                    Ok(m) => Some(json!({"face": m.face_name, "score": m.score})),
                    Err(err) => Some(json!({"success": false, "message": err})),
                }
            }
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Bird Classification Processor
// ---------------------------------------------------------------------------

pub struct BirdProcessor {
    config: BirdConfig,
    engine: Arc<ClassifyEngine>,
    labels: Vec<String>,
    detected_birds: HashMap<String, f64>,
    loaded: bool,
}

impl BirdProcessor {
    pub fn new(config: BirdConfig, engine: Arc<ClassifyEngine>) -> Self {
        let mut proc = Self {
            config,
            engine,
            labels: Vec::new(),
            detected_birds: HashMap::new(),
            loaded: false,
        };
        if proc.config.enabled {
            proc.load();
        }
        proc
    }

    pub fn update_config(&mut self, config: BirdConfig) {
        self.config = config;
        if self.config.enabled && !self.loaded {
            self.load();
        }
    }

    fn load(&mut self) {
        let model_path = self
            .config
            .model_path
            .clone()
            .unwrap_or_else(|| PathBuf::from("/bird_model/bird.onnx"));
        let label_path = self
            .config
            .labelmap_path
            .clone()
            .unwrap_or_else(|| PathBuf::from("/bird_model/birdmap.txt"));

        if let Ok(content) = std::fs::read_to_string(&label_path) {
            self.labels = content.lines().map(ToString::to_string).collect();
        }
        if !model_path.exists() {
            return;
        }
        let params = ClassifyLoadParams {
            name: "bird".to_string(),
            kind: ClassifyKind::Model,
            path: model_path,
            backbone_path: None,
            device: Some("CPU".to_string()),
        };
        match self.engine.load(params) {
            Ok(_) => self.loaded = true,
            Err(err) => crate::error!("Failed loading bird classifier: {err}"),
        }
    }

    pub fn process_frame(
        &mut self,
        obj_data: &Value,
        frame_name: &str,
        frame_time: Option<f64>,
        cam_cfg: &CameraMaintainerConfig,
        ipc: &MaintainerIpc,
    ) {
        if !self.config.enabled || !self.loaded {
            return;
        }
        if obj_data.get("label").and_then(Value::as_str) != Some("bird") {
            return;
        }
        let Some(object_id) = obj_data.get("id").and_then(Value::as_str) else {
            return;
        };
        let Some(bbox) = parse_box(obj_data.get("box")) else {
            return;
        };

        let region = square_region(
            bbox,
            cam_cfg.detect_width as i32,
            cam_cfg.detect_height as i32,
            1.1,
        );
        let params = ClassifyPredictParams {
            name: "bird".to_string(),
            shm_name: Some(frame_name.to_string()),
            camera: Some(cam_cfg.name.clone()),
            frame_time,
            width: cam_cfg.detect_width,
            height: cam_cfg.detect_height,
            bbox: region,
            raw_rgb_bytes: 0,
            crop_width: 0,
            crop_height: 0,
        };

        let Ok(res) = self.engine.predict(params, &[]) else {
            return;
        };
        if res.status != "ok" || res.probs.is_empty() {
            return;
        }

        let (best_idx, best_score) = res
            .probs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, &s)| (i, s as f64))
            .unwrap_or((NO_BIRD_ID, 0.0));

        if best_idx == NO_BIRD_ID || best_score < self.config.threshold {
            return;
        }
        let prev = self.detected_birds.get(object_id).copied().unwrap_or(0.0);
        if best_score <= prev {
            return;
        }
        if let Some(label) = self.labels.get(best_idx) {
            self.detected_birds
                .insert(object_id.to_string(), best_score);
            ipc.publish_event_metadata("sub_label", json!([object_id, label, best_score]));
        }
    }

    pub fn expire_object(&mut self, object_id: &str) {
        self.detected_birds.remove(object_id);
    }
}

// ---------------------------------------------------------------------------
// Custom Classification Manager (State + Object)
// ---------------------------------------------------------------------------

struct CustomModelState {
    config: CustomModelConfig,
    labels: Vec<String>,
    loaded: bool,
    // State classification tracking per camera: (verified_state, pending_state, pending_count, last_run)
    cam_state: HashMap<String, (Option<String>, Option<String>, usize, Instant)>,
    // Object classification history per object_id: Vec<(label, score)>
    obj_history: HashMap<String, Vec<(String, f64)>>,
}

pub struct CustomClassificationManager {
    model_cache_dir: PathBuf,
    clips_dir: PathBuf,
    backbone_path: PathBuf,
    engine: Arc<ClassifyEngine>,
    metrics: Arc<MaintainerMetrics>,
    models: HashMap<String, CustomModelState>,
}

impl CustomClassificationManager {
    pub fn new(
        configs: HashMap<String, CustomModelConfig>,
        model_cache_dir: PathBuf,
        clips_dir: PathBuf,
        backbone_path: PathBuf,
        engine: Arc<ClassifyEngine>,
        metrics: Arc<MaintainerMetrics>,
    ) -> Self {
        let mut mgr = Self {
            model_cache_dir,
            clips_dir,
            backbone_path,
            engine,
            metrics,
            models: HashMap::new(),
        };
        for (name, cfg) in configs {
            if cfg.enabled {
                mgr.upsert_model(name, Some(cfg));
            }
        }
        mgr
    }

    pub fn upsert_model(&mut self, name: String, cfg: Option<CustomModelConfig>) {
        let Some(cfg) = cfg else {
            self.remove_model(&name);
            return;
        };
        if !cfg.enabled {
            self.remove_model(&name);
            return;
        }
        if let Some(existing) = self.models.get_mut(&name) {
            existing.config = cfg;
            return;
        }
        let mut state = CustomModelState {
            config: cfg,
            labels: Vec::new(),
            loaded: false,
            cam_state: HashMap::new(),
            obj_history: HashMap::new(),
        };
        self.load_model_into(&name, &mut state);
        self.models.insert(name, state);
    }

    pub fn remove_model(&mut self, name: &str) {
        if self.models.remove(name).is_some() {
            self.engine.unload(&format!("custom:{name}"));
            self.metrics.remove_classification(name);
        }
    }

    pub fn reload_model(&mut self, name: &str) -> bool {
        let Some(mut state) = self.models.remove(name) else {
            return false;
        };
        self.engine.unload(&format!("custom:{name}"));
        self.load_model_into(name, &mut state);
        let ok = state.loaded;
        self.models.insert(name.to_string(), state);
        ok
    }

    fn load_model_into(&self, name: &str, state: &mut CustomModelState) {
        let model_dir = self.model_cache_dir.join(name);
        let label_path = model_dir.join("labelmap.txt");
        if let Ok(content) = std::fs::read_to_string(&label_path) {
            state.labels = content.lines().map(ToString::to_string).collect();
        }
        let params = ClassifyLoadParams {
            name: format!("custom:{name}"),
            kind: ClassifyKind::Custom,
            path: model_dir,
            backbone_path: Some(self.backbone_path.clone()),
            device: None,
        };
        match self.engine.load(params) {
            Ok(_) => state.loaded = true,
            Err(err) => {
                crate::warning!("Custom classification model {name} not loaded yet: {err}");
                state.loaded = false;
            }
        }
    }

    pub fn has_enabled_models(&self) -> bool {
        !self.models.is_empty()
    }

    pub fn process_object_frame(
        &mut self,
        obj_data: &Value,
        frame_name: &str,
        frame_time: Option<f64>,
        cam_cfg: &CameraMaintainerConfig,
        ipc: &MaintainerIpc,
    ) {
        if obj_data
            .get("false_positive")
            .and_then(Value::as_bool)
            .unwrap_or(false)
            || obj_data.get("end_time").is_some_and(|v| !v.is_null())
        {
            return;
        }
        let Some(object_id) = obj_data.get("id").and_then(Value::as_str) else {
            return;
        };
        let Some(obj_label) = obj_data.get("label").and_then(Value::as_str) else {
            return;
        };
        let Some(bbox) = parse_box(obj_data.get("box")) else {
            return;
        };

        for (name, state) in &mut self.models {
            if !state.loaded {
                continue;
            }
            let Some(obj_cfg) = &state.config.object_config else {
                continue;
            };
            if !obj_cfg.objects.iter().any(|o| o == obj_label) {
                continue;
            }
            let hist = state.obj_history.entry(object_id.to_string()).or_default();
            if hist.len() >= MAX_OBJECT_CLASSIFICATIONS {
                continue;
            }

            let start = Instant::now();
            let params = ClassifyPredictParams {
                name: format!("custom:{name}"),
                shm_name: Some(frame_name.to_string()),
                camera: Some(cam_cfg.name.clone()),
                frame_time,
                width: cam_cfg.detect_width,
                height: cam_cfg.detect_height,
                bbox,
                raw_rgb_bytes: 0,
                crop_width: 0,
                crop_height: 0,
            };
            let Ok(res) = self.engine.predict(params, &[]) else {
                continue;
            };
            if res.status != "ok" || res.probs.is_empty() {
                continue;
            }
            self.metrics
                .record_classification(name, start.elapsed().as_secs_f64());

            let (best_idx, best_score) = res
                .probs
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, &s)| (i, s as f64))
                .unwrap_or((0, 0.0));
            let Some(label) = state.labels.get(best_idx) else {
                continue;
            };
            if best_score < state.config.threshold {
                continue;
            }

            hist.push((label.clone(), best_score));

            // 60% consensus over >= 3 non-"none" samples
            let non_none: Vec<&(String, f64)> = hist.iter().filter(|(l, _)| l != "none").collect();
            if non_none.len() < 3 {
                continue;
            }
            let mut counts: HashMap<&str, (usize, f64)> = HashMap::new();
            for (l, s) in &non_none {
                let e = counts.entry(l.as_str()).or_insert((0, 0.0));
                e.0 += 1;
                e.1 += *s;
            }
            if let Some((winner, (cnt, score_sum))) =
                counts.into_iter().max_by_key(|(_, (c, _))| *c)
                && (cnt as f64 / non_none.len() as f64) >= 0.6
            {
                let avg_score = score_sum / cnt as f64;
                let ts = now_unix_secs();
                if obj_cfg.classification_type == "attribute" {
                    ipc.publish_event_metadata(
                        "attribute",
                        json!([object_id, name, winner, avg_score]),
                    );
                    let _ = ipc.send_comms(
                        "tracked_object_update",
                        Value::String(
                            json!({
                                "type": "classification",
                                "id": object_id,
                                "camera": cam_cfg.name,
                                "timestamp": ts,
                                "model": name,
                                "attribute": winner,
                                "score": avg_score,
                            })
                            .to_string(),
                        ),
                    );
                } else {
                    ipc.publish_event_metadata("sub_label", json!([object_id, winner, avg_score]));
                    let _ = ipc.send_comms(
                        "tracked_object_update",
                        Value::String(
                            json!({
                                "type": "classification",
                                "id": object_id,
                                "camera": cam_cfg.name,
                                "timestamp": ts,
                                "model": name,
                                "sub_label": winner,
                                "score": avg_score,
                            })
                            .to_string(),
                        ),
                    );
                }
            }
        }
    }

    pub fn process_state_frame(
        &mut self,
        camera: &str,
        frame_name: &str,
        frame_time: Option<f64>,
        motion_boxes: &[[i32; 4]],
        cam_cfg: &CameraMaintainerConfig,
        ipc: &MaintainerIpc,
    ) {
        let now = Instant::now();
        for (name, state) in &mut self.models {
            if !state.loaded {
                continue;
            }
            let Some(st_cfg) = &state.config.state_config else {
                continue;
            };
            let Some(cam_crop) = st_cfg.cameras.get(camera) else {
                continue;
            };

            let w = cam_cfg.detect_width as f64;
            let h = cam_cfg.detect_height as f64;
            let crop_box = [
                (cam_crop.crop[0] * w) as i32,
                (cam_crop.crop[1] * h) as i32,
                (cam_crop.crop[2] * w) as i32,
                (cam_crop.crop[3] * h) as i32,
            ];

            let entry = state.cam_state.entry(camera.to_string()).or_insert((
                None,
                None,
                0,
                now - std::time::Duration::from_secs(3600),
            ));

            let elapsed = now.duration_since(entry.3).as_secs_f64();
            let pending_shortcut = entry.1.is_some() && elapsed >= 0.5;
            let interval_due = st_cfg.interval.is_some_and(|i| i > 0.0 && elapsed >= i);
            let motion_hit =
                st_cfg.motion && motion_boxes.iter().any(|mb| boxes_overlap(crop_box, *mb));

            if !(pending_shortcut || interval_due || motion_hit) {
                continue;
            }
            entry.3 = now;

            let start = Instant::now();
            let params = ClassifyPredictParams {
                name: format!("custom:{name}"),
                shm_name: Some(frame_name.to_string()),
                camera: Some(camera.to_string()),
                frame_time,
                width: cam_cfg.detect_width,
                height: cam_cfg.detect_height,
                bbox: crop_box,
                raw_rgb_bytes: 0,
                crop_width: 0,
                crop_height: 0,
            };
            let Ok(res) = self.engine.predict(params, &[]) else {
                continue;
            };
            if res.status != "ok" || res.probs.is_empty() {
                continue;
            }
            self.metrics
                .record_classification(name, start.elapsed().as_secs_f64());

            let (best_idx, best_score) = res
                .probs
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, &s)| (i, s as f64))
                .unwrap_or((0, 0.0));
            if best_score < state.config.threshold {
                continue;
            }
            let Some(label) = state.labels.get(best_idx).cloned() else {
                continue;
            };

            if entry.0.as_deref() == Some(label.as_str()) {
                entry.1 = None;
                entry.2 = 0;
                continue;
            }

            if entry.1.as_deref() == Some(label.as_str()) {
                entry.2 += 1;
            } else {
                entry.1 = Some(label.clone());
                entry.2 = 1;
            }

            if entry.2 >= 3 {
                let prev = entry.0.replace(label.clone());
                entry.1 = None;
                entry.2 = 0;
                let _ = ipc.send_comms(
                    &format!("{camera}/classification/{name}"),
                    Value::String(label.clone()),
                );
                if let Some(prev_state) = prev {
                    ipc.publish_detection(
                        "classification_state",
                        json!([
                            camera,
                            {
                                "model": name,
                                "from": prev_state,
                                "to": label,
                                "timestamp": now_unix_secs(),
                            }
                        ]),
                    );
                }
            }
        }
    }

    pub fn expire_object(&mut self, object_id: &str) {
        for state in self.models.values_mut() {
            state.obj_history.remove(object_id);
        }
    }

    #[allow(dead_code)]
    pub fn clips_dir(&self) -> &Path {
        &self.clips_dir
    }
}

// ---------------------------------------------------------------------------
// LPR Processor
// ---------------------------------------------------------------------------

struct PlateTrackState {
    camera: String,
    rep_plate: String,
    observations: Vec<PlateObservation>,
    last_seen: f64,
    dedicated: bool,
}

pub struct LprProcessor {
    config: LprConfig,
    engine: Arc<LprEngine>,
    metrics: Arc<MaintainerMetrics>,
    shm_frames: Frames,
    tracks: HashMap<String, PlateTrackState>,
}

impl LprProcessor {
    pub fn new(
        config: LprConfig,
        engine: Arc<LprEngine>,
        metrics: Arc<MaintainerMetrics>,
        shm_dir: PathBuf,
    ) -> Self {
        if config.enabled
            && let Ok(devices) = engine.ensure_loaded()
        {
            for (path, mtype, dev) in devices {
                metrics.record_loaded_device(&path, &mtype, &dev);
            }
        }
        Self {
            config,
            engine,
            metrics,
            shm_frames: Frames::new(&shm_dir),
            tracks: HashMap::new(),
        }
    }

    pub fn update_config(&mut self, config: LprConfig) {
        self.config = config;
        if self.config.enabled
            && let Ok(devices) = self.engine.ensure_loaded()
        {
            for (path, mtype, dev) in devices {
                self.metrics.record_loaded_device(&path, &mtype, &dev);
            }
        }
    }

    pub fn process_object_frame(
        &mut self,
        obj_data: &Value,
        frame_name: &str,
        cam_cfg: &CameraMaintainerConfig,
        ipc: &MaintainerIpc,
    ) {
        if !self.config.enabled || !cam_cfg.lpr_enabled {
            return;
        }
        let Some(object_id) = obj_data.get("id").and_then(Value::as_str) else {
            return;
        };
        let label = obj_data
            .get("label")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if !matches!(label, "car" | "motorcycle" | "bus" | "license_plate") {
            return;
        }
        let Some(obj_box) = parse_box(obj_data.get("box")) else {
            return;
        };

        let yuv_len = cam_cfg.detect_width * cam_cfg.detect_height * 3 / 2;
        let Ok(yuv) = self.shm_frames.get(frame_name, yuv_len) else {
            return;
        };
        let yuv_copy = yuv.to_vec();

        // Check for native license_plate attribute first.
        let mut plate_box = if label == "license_plate" {
            Some(obj_box)
        } else {
            obj_data
                .get("current_attributes")
                .and_then(Value::as_array)
                .and_then(|attrs| {
                    attrs.iter().find_map(|a| {
                        (a.get("label").and_then(Value::as_str) == Some("license_plate"))
                            .then(|| parse_box(a.get("box")))
                            .flatten()
                    })
                })
        };

        if plate_box.is_none() {
            let Some(veh_crop) = yuv_i420_crop_rgb(
                &yuv_copy,
                cam_cfg.detect_width,
                cam_cfg.detect_height,
                obj_box,
            ) else {
                return;
            };
            let t0 = Instant::now();
            if let Ok(Some(rel)) = self
                .engine
                .detect_plate_box(&veh_crop, self.config.detection_threshold)
            {
                self.metrics.record_yolov9_lpr(t0.elapsed().as_secs_f64());
                plate_box = Some([
                    obj_box[0] + rel[0],
                    obj_box[1] + rel[1],
                    obj_box[0] + rel[2],
                    obj_box[1] + rel[3],
                ]);
            }
        }

        let Some(pbox) = plate_box else {
            return;
        };
        let area = ((pbox[2] - pbox[0]).max(0) as i64) * ((pbox[3] - pbox[1]).max(0) as i64);
        if area < cam_cfg.lpr_min_area.max(self.config.min_area) {
            return;
        }

        let Some(plate_crop) =
            yuv_i420_crop_rgb(&yuv_copy, cam_cfg.detect_width, cam_cfg.detect_height, pbox)
        else {
            return;
        };
        self.recognize_and_publish(
            Some(object_id),
            &plate_crop,
            None,
            pbox,
            area as f64,
            cam_cfg,
            false,
            ipc,
        );
    }

    pub fn process_dedicated_frame(
        &mut self,
        frame_name: &str,
        cam_cfg: &CameraMaintainerConfig,
        ipc: &MaintainerIpc,
    ) {
        if !self.config.enabled || !cam_cfg.lpr_enabled {
            return;
        }
        let yuv_len = cam_cfg.detect_width * cam_cfg.detect_height * 3 / 2;
        let Ok(yuv) = self.shm_frames.get(frame_name, yuv_len) else {
            return;
        };
        let yuv_copy = yuv.to_vec();
        let full_box = [
            0,
            0,
            cam_cfg.detect_width as i32,
            cam_cfg.detect_height as i32,
        ];
        let Some(full_rgb) = yuv_i420_crop_rgb(
            &yuv_copy,
            cam_cfg.detect_width,
            cam_cfg.detect_height,
            full_box,
        ) else {
            return;
        };
        let t0 = Instant::now();
        let Ok(Some(pbox)) = self
            .engine
            .detect_plate_box(&full_rgb, self.config.detection_threshold)
        else {
            return;
        };
        self.metrics.record_yolov9_lpr(t0.elapsed().as_secs_f64());

        let area = ((pbox[2] - pbox[0]).max(0) as i64) * ((pbox[3] - pbox[1]).max(0) as i64);
        if area < cam_cfg.lpr_min_area.max(self.config.min_area) {
            return;
        }
        let Some(plate_crop) =
            yuv_i420_crop_rgb(&yuv_copy, cam_cfg.detect_width, cam_cfg.detect_height, pbox)
        else {
            return;
        };

        self.recognize_and_publish(
            None,
            &plate_crop,
            Some(&full_rgb),
            pbox,
            area as f64,
            cam_cfg,
            true,
            ipc,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn recognize_and_publish(
        &mut self,
        object_id: Option<&str>,
        plate_crop: &RgbImage,
        full_frame_rgb: Option<&RgbImage>,
        plate_box: [i32; 4],
        area: f64,
        cam_cfg: &CameraMaintainerConfig,
        dedicated: bool,
        ipc: &MaintainerIpc,
    ) {
        let enh = if cam_cfg.lpr_enhancement > 0 {
            cam_cfg.lpr_enhancement
        } else {
            self.config.enhancement
        };
        let t0 = Instant::now();
        let Ok(Some((raw_plate, char_scores))) = self.engine.recognize_plate_crop(plate_crop, enh)
        else {
            return;
        };
        self.metrics.record_alpr(t0.elapsed().as_secs_f64());

        let plate = apply_replace_rules(&raw_plate, &self.config.replace_rules);
        let score = if char_scores.is_empty() {
            0.0
        } else {
            char_scores.iter().sum::<f64>() / char_scores.len() as f64
        };
        if score < self.config.recognition_threshold {
            return;
        }

        let now = now_unix_secs();

        // For dedicated LPR cameras, match against an active plate event by
        // Jaro-Winkler similarity (>= 0.8) or create a new event first via
        // `event_metadata/lpr_event_create`.
        let resolved_id = if dedicated {
            let matched = self
                .tracks
                .iter()
                .find(|(_, t)| {
                    t.dedicated
                        && t.camera == cam_cfg.name
                        && (now - t.last_seen) <= cam_cfg.lpr_expire_time
                        && jaro_winkler_similarity(&t.rep_plate, &plate, 0.1) >= 0.8
                })
                .map(|(id, _)| id.clone());

            if let Some(existing_id) = matched {
                existing_id
            } else {
                if !passes_plate_filters(
                    &plate,
                    self.config.min_plate_length,
                    self.config.format.as_deref(),
                ) {
                    return;
                }
                let new_id = generate_plate_event_id(now);
                ipc.publish_event_metadata(
                    "lpr_event_create",
                    json!([
                        now,
                        cam_cfg.name,
                        "license_plate",
                        new_id,
                        true,
                        score,
                        Value::Null,
                        plate,
                    ]),
                );
                new_id
            }
        } else {
            match object_id {
                Some(id) => id.to_string(),
                None => return,
            }
        };

        let track = self
            .tracks
            .entry(resolved_id.clone())
            .or_insert_with(|| PlateTrackState {
                camera: cam_cfg.name.clone(),
                rep_plate: plate.clone(),
                observations: Vec::new(),
                last_seen: now,
                dedicated,
            });
        track.last_seen = now;
        track.observations.push(PlateObservation {
            plate,
            score,
            char_scores,
            area,
        });

        let Some((best_plate, best_score, _, _)) =
            cluster_representative(&track.observations, 0.85)
        else {
            return;
        };

        if !passes_plate_filters(
            &best_plate,
            self.config.min_plate_length,
            self.config.format.as_deref(),
        ) {
            return;
        }
        track.rep_plate = best_plate.clone();

        let known = match_known_plate(
            &best_plate,
            &self.config.known_plates,
            self.config.match_distance,
        );

        if let Some(known_label) = &known {
            ipc.publish_event_metadata("sub_label", json!([resolved_id, known_label, best_score]));
        }
        let _ = ipc.send_comms(
            "tracked_object_update",
            Value::String(
                json!({
                    "type": "lpr",
                    "id": resolved_id,
                    "camera": cam_cfg.name,
                    "timestamp": now,
                    "name": known,
                    "plate": best_plate,
                    "score": best_score,
                    "plate_box": plate_box,
                })
                .to_string(),
            ),
        );
        ipc.publish_event_metadata(
            "attribute",
            json!([
                resolved_id,
                "recognized_license_plate",
                best_plate,
                best_score
            ]),
        );

        if dedicated
            && !cam_cfg.objects_track.iter().any(|l| l == "license_plate")
            && let Some(rgb) = full_frame_rgb
        {
            let mut jpeg_buf = std::io::Cursor::new(Vec::new());
            if rgb.write_to(&mut jpeg_buf, ImageFormat::Jpeg).is_ok() {
                let b64 = BASE64.encode(jpeg_buf.into_inner());
                ipc.publish_event_metadata(
                    "save_lpr_snapshot",
                    json!([b64, resolved_id, cam_cfg.name]),
                );
            }
        }
    }

    pub fn expire_dedicated(
        &mut self,
        cameras: &HashMap<String, CameraMaintainerConfig>,
        ipc: &MaintainerIpc,
    ) {
        let now = now_unix_secs();
        let mut to_remove = Vec::new();
        for (id, track) in &self.tracks {
            if !track.dedicated {
                continue;
            }
            let Some(cam) = cameras.get(&track.camera) else {
                to_remove.push(id.clone());
                continue;
            };
            if now - track.last_seen > cam.lpr_expire_time {
                to_remove.push(id.clone());
            }
        }
        for id in to_remove {
            ipc.publish_event_metadata("manual_event_end", json!([id, now]));
            self.tracks.remove(&id);
        }
    }

    pub fn expire_object(&mut self, object_id: &str) {
        self.tracks.remove(object_id);
    }
}

// ---------------------------------------------------------------------------
// Semantic Trigger Processor
// ---------------------------------------------------------------------------

pub struct SemanticTriggerProcessor {
    db: Arc<EmbeddingsDb>,
    thumb_stats: ZScoreNormalization,
    desc_stats: ZScoreNormalization,
}

impl SemanticTriggerProcessor {
    pub fn new(db: Arc<EmbeddingsDb>, config_dir: &Path) -> Self {
        let mut thumb_stats = ZScoreNormalization::new(0.2, 0.5);
        let mut desc_stats = ZScoreNormalization::new(0.2, 0.5);
        if let Some(saved) = SearchStatsFile::load(config_dir) {
            thumb_stats.load_stats(&saved.thumb_stats);
            desc_stats.load_stats(&saved.desc_stats);
        }
        Self {
            db,
            thumb_stats,
            desc_stats,
        }
    }

    pub fn process_event(
        &mut self,
        event_id: &str,
        camera: &str,
        embed_type: &str,
        cam_cfg: &CameraMaintainerConfig,
        ipc: &MaintainerIpc,
    ) {
        let Ok(triggers) = self.db.select_triggers_for_camera(camera) else {
            return;
        };
        if triggers.is_empty() {
            return;
        }

        let (table, col) = if embed_type == "image" {
            ("vec_thumbnails", "thumbnail_embedding")
        } else {
            ("vec_descriptions", "description_embedding")
        };
        let Ok(Some(event_blob)) = self.db.get_embedding(table, col, event_id) else {
            return;
        };
        let event_vec = deserialize_f32_le(&event_blob);

        for trig in triggers {
            let Some(cfg) = cam_cfg.triggers.get(&trig.name) else {
                continue;
            };
            if !cfg.enabled {
                continue;
            }
            let expected = if embed_type == "image" {
                "thumbnail"
            } else {
                "description"
            };
            if trig.trigger_type != expected {
                continue;
            }
            let Some(trig_blob) = &trig.embedding else {
                continue;
            };
            if trig_blob.is_empty() {
                continue;
            }
            let trig_vec = deserialize_f32_le(trig_blob);
            let raw_dist = cosine_distance(&event_vec, &trig_vec);
            let norm_dist = if embed_type == "image" {
                self.thumb_stats.normalize(&[raw_dist], false)[0]
            } else {
                self.desc_stats.normalize(&[raw_dist], false)[0]
            };
            let score = 1.0 - norm_dist;

            if score >= trig.threshold {
                let now = now_unix_secs();
                let _ = self
                    .db
                    .update_trigger_fired(camera, &trig.name, event_id, now);
                let _ = ipc.send_comms(
                    "triggers",
                    json!({
                        "type": trig.trigger_type,
                        "name": trig.name,
                        "event_id": event_id,
                        "score": score,
                        "camera": camera,
                    }),
                );

                let label = cfg
                    .friendly_name
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .unwrap_or(&trig.name);
                for action in &cfg.actions {
                    match action.as_str() {
                        "sub_label" => {
                            ipc.publish_event_metadata(
                                "sub_label",
                                json!([event_id, label, score]),
                            );
                        }
                        "attribute" => {
                            ipc.publish_event_metadata(
                                "attribute",
                                json!([event_id, label, label, score]),
                            );
                        }
                        _ => {}
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Audio Transcription Post-Processor
// ---------------------------------------------------------------------------

pub struct AudioTranscriptionProcessor {
    config: AudioTranscriptionGlobalConfig,
    cache_dir: PathBuf,
    ffmpeg_path: String,
    db: Arc<EmbeddingsDb>,
    whisper: Arc<dyn WhisperBackend>,
    embeddings: Option<Arc<EmbeddingsService>>,
    ipc: Arc<MaintainerIpc>,
    running: Arc<AtomicBool>,
}

impl AudioTranscriptionProcessor {
    pub fn new(
        config: AudioTranscriptionGlobalConfig,
        cache_dir: PathBuf,
        ffmpeg_path: String,
        db: Arc<EmbeddingsDb>,
        whisper: Arc<dyn WhisperBackend>,
        embeddings: Option<Arc<EmbeddingsService>>,
        ipc: Arc<MaintainerIpc>,
    ) -> Self {
        Self {
            config,
            cache_dir,
            ffmpeg_path,
            db,
            whisper,
            embeddings,
            ipc,
            running: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn handle_request(&self, data: &Value) -> Value {
        if self
            .running
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Value::String("in_progress".to_string());
        }
        let Some(event) = data.get("event").cloned() else {
            self.running.store(false, Ordering::Release);
            return Value::String("failed".to_string());
        };

        let cfg = self.config.clone();
        let cache_dir = self.cache_dir.clone();
        let ffmpeg_path = self.ffmpeg_path.clone();
        let db = Arc::clone(&self.db);
        let whisper = Arc::clone(&self.whisper);
        let embeddings = self.embeddings.clone();
        let ipc = Arc::clone(&self.ipc);
        let running = Arc::clone(&self.running);

        std::thread::Builder::new()
            .name("audio_transcription".to_string())
            .spawn(move || {
                let _ = ipc.send_comms(
                    "update_audio_transcription_state",
                    Value::String("processing".to_string()),
                );
                transcribe_event_audio(
                    &cfg,
                    &cache_dir,
                    &ffmpeg_path,
                    &db,
                    &whisper,
                    embeddings.as_deref(),
                    &ipc,
                    &event,
                );
                let _ = ipc.send_comms(
                    "update_audio_transcription_state",
                    Value::String("idle".to_string()),
                );
                running.store(false, Ordering::Release);
            })
            .ok();

        Value::String("started".to_string())
    }
}

#[allow(clippy::too_many_arguments)]
fn transcribe_event_audio(
    cfg: &AudioTranscriptionGlobalConfig,
    cache_dir: &Path,
    ffmpeg_path: &str,
    db: &EmbeddingsDb,
    whisper: &Arc<dyn WhisperBackend>,
    embeddings: Option<&EmbeddingsService>,
    ipc: &MaintainerIpc,
    event: &Value,
) {
    let Some(event_id) = event.get("id").and_then(Value::as_str) else {
        return;
    };
    let Some(camera) = event.get("camera").and_then(Value::as_str) else {
        return;
    };
    let Some(start_time) = event.get("start_time").and_then(Value::as_f64) else {
        return;
    };
    let end_time = event
        .get("end_time")
        .and_then(Value::as_f64)
        .unwrap_or(start_time + 30.0);

    let Ok(recs) = db.query_recordings_for_audio(camera, start_time, end_time) else {
        return;
    };
    if recs.is_empty() {
        return;
    }

    let playlist_path = cache_dir.join(format!("audio_playlist_{event_id}.txt"));
    let mut playlist = String::new();
    for rec in &recs {
        playlist.push_str(&format!("file '{}'\n", rec.path));
    }
    if std::fs::write(&playlist_path, &playlist).is_err() {
        return;
    }

    let first_start = recs[0].start_time;
    let ss = (start_time - first_start).max(0.0);
    let dur = (end_time - start_time).clamp(1.0, 120.0);

    let output = Command::new(ffmpeg_path)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            &playlist_path.to_string_lossy(),
            "-ss",
            &format!("{ss:.3}"),
            "-t",
            &format!("{dur:.3}"),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "wav",
            "pipe:1",
        ])
        .output();
    let _ = std::fs::remove_file(&playlist_path);

    let Ok(out) = output else {
        return;
    };
    if !out.status.success() || out.stdout.len() < 44 {
        return;
    }
    let mut wav = out.stdout;
    patch_wav_sizes(&mut wav);

    let transcript = if cfg.use_genai {
        ipc.send_comms(
            "genai_transcribe",
            json!({"audio_b64": BASE64.encode(&wav), "language": cfg.language}),
        )
        .ok()
        .and_then(|v| v.as_str().map(ToString::to_string))
    } else {
        let req = WhisperWavRequest {
            wav: &wav,
            model_size: &cfg.model_size,
            device: &cfg.device,
            language: Some(cfg.language.as_str()).filter(|l| !l.is_empty()),
            model_dir: None,
        };
        whisper.transcribe_wav(req).ok().map(|r| r.text)
    };

    if let Some(text) = transcript
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let _ = ipc.send_comms(
            "update_event_description",
            json!({"id": event_id, "description": text}),
        );
        if let Some(emb) = embeddings {
            let _ = emb.embed_description(Some(event_id), text, true);
        }
    }
}

fn patch_wav_sizes(wav: &mut [u8]) {
    if wav.len() < 44 {
        return;
    }
    let riff_size = (wav.len() - 8) as u32;
    wav[4..8].copy_from_slice(&riff_size.to_le_bytes());
    if let Some(pos) = wav.windows(4).position(|w| w == b"data")
        && pos + 8 <= wav.len()
    {
        let data_size = (wav.len() - pos - 8) as u32;
        wav[pos + 4..pos + 8].copy_from_slice(&data_size.to_le_bytes());
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn generate_plate_event_id(now: f64) -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};

    const ALPHABET: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789";
    let mut h = RandomState::new().build_hasher();
    h.write_u64(now.to_bits());
    let mut val = h.finish();
    let mut suffix = String::with_capacity(6);
    for _ in 0..6 {
        suffix.push(ALPHABET[(val % ALPHABET.len() as u64) as usize] as char);
        val /= ALPHABET.len() as u64;
    }
    format!("{now}-{suffix}")
}

fn parse_box(val: Option<&Value>) -> Option<[i32; 4]> {
    let arr = val?.as_array()?;
    if arr.len() < 4 {
        return None;
    }
    Some([
        arr[0].as_f64()? as i32,
        arr[1].as_f64()? as i32,
        arr[2].as_f64()? as i32,
        arr[3].as_f64()? as i32,
    ])
}

fn boxes_overlap(a: [i32; 4], b: [i32; 4]) -> bool {
    a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1]
}

fn square_region(bbox: [i32; 4], frame_w: i32, frame_h: i32, scale: f64) -> [i32; 4] {
    let bw = (bbox[2] - bbox[0]).max(1) as f64;
    let bh = (bbox[3] - bbox[1]).max(1) as f64;
    let side = (bw.max(bh) * scale).round() as i32;
    let cx = (bbox[0] + bbox[2]) / 2;
    let cy = (bbox[1] + bbox[3]) / 2;
    let half = side / 2;
    let x1 = (cx - half).clamp(0, frame_w.saturating_sub(1));
    let y1 = (cy - half).clamp(0, frame_h.saturating_sub(1));
    let x2 = (cx + half).clamp(x1 + 1, frame_w);
    let y2 = (cy + half).clamp(y1 + 1, frame_h);
    [x1, y1, x2, y2]
}

fn save_training_webp(dir: &Path, filename: &str, rgb: &[u8], w: u32, h: u32, max_files: usize) {
    if std::fs::create_dir_all(dir).is_err() {
        return;
    }
    if let Some(img) = RgbImage::from_raw(w, h, rgb.to_vec()) {
        let _ = img.save_with_format(dir.join(filename), ImageFormat::WebP);
    }
    if let Ok(entries) = std::fs::read_dir(dir) {
        let mut files: Vec<(SystemTime, PathBuf)> = entries
            .flatten()
            .filter_map(|e| {
                let meta = e.metadata().ok()?;
                meta.is_file()
                    .then(|| (meta.modified().unwrap_or(UNIX_EPOCH), e.path()))
            })
            .collect();
        if files.len() > max_files {
            files.sort_by_key(|(t, _)| *t);
            let remove_count = files.len() - max_files;
            for (_, path) in files.into_iter().take(remove_count) {
                let _ = std::fs::remove_file(path);
            }
        }
    }
}

/// Crop an `[x1, y1, x2, y2]` box out of a planar YUV420p (I420) frame directly to RGB.
fn yuv_i420_crop_rgb(yuv: &[u8], width: usize, height: usize, bbox: [i32; 4]) -> Option<RgbImage> {
    let x1 = bbox[0].clamp(0, width as i32) as usize;
    let y1 = bbox[1].clamp(0, height as i32) as usize;
    let x2 = bbox[2].clamp(0, width as i32) as usize;
    let y2 = bbox[3].clamp(0, height as i32) as usize;
    if x2 <= x1 || y2 <= y1 || yuv.len() < width * height * 3 / 2 {
        return None;
    }

    let cw = x2 - x1;
    let ch = y2 - y1;
    let y_plane = width * height;
    let uv_w = width / 2;
    let uv_plane = uv_w * (height / 2);
    let mut rgb = vec![0u8; cw * ch * 3];

    for dy in 0..ch {
        let sy = y1 + dy;
        let uv_y = sy / 2;
        for dx in 0..cw {
            let sx = x1 + dx;
            let y_val = yuv[sy * width + sx] as f32;
            let uv_idx = uv_y * uv_w + (sx / 2);
            let u_val = yuv[y_plane + uv_idx] as f32 - 128.0;
            let v_val = yuv[y_plane + uv_plane + uv_idx] as f32 - 128.0;

            let r = (y_val + 1.402 * v_val).clamp(0.0, 255.0) as u8;
            let g = (y_val - 0.344136 * u_val - 0.714136 * v_val).clamp(0.0, 255.0) as u8;
            let b = (y_val + 1.772 * u_val).clamp(0.0, 255.0) as u8;
            let out_idx = (dy * cw + dx) * 3;
            rgb[out_idx] = r;
            rgb[out_idx + 1] = g;
            rgb[out_idx + 2] = b;
        }
    }

    RgbImage::from_raw(cw as u32, ch as u32, rgb)
}
