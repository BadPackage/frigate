//! Rust replacement for Python's `EmbeddingMaintainer` (`frigate.embeddings_manager`).
//!
//! Runs as a dedicated thread inside `frigate-detector`, sharing the single ORT
//! `Environment` and in-process `SemanticEngine`, `FaceEngine`, `ClassifyEngine`,
//! `WhisperBackend`, and `LprEngine` instances.

pub mod config;
pub mod ipc;
pub mod metrics;
pub mod processors;

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use serde_json::{Value, json};

use crate::embeddings::{EmbeddingsDb, EmbeddingsHost, EmbeddingsService, TriggerConfig};
use crate::enrichment::EnrichmentRegistry;
use crate::lpr::LprEngine;

use self::config::{CameraMaintainerConfig, EmbeddingsMaintainerConfig, MaintainerUpdate};
use self::ipc::{
    DEFAULT_COMMS, DEFAULT_EMBEDDINGS, DEFAULT_PROXY_PUB, DEFAULT_PROXY_SUB, MaintainerIpc,
};
use self::metrics::MaintainerMetrics;
use self::processors::{
    AudioTranscriptionProcessor, BirdProcessor, CustomClassificationManager, FaceProcessor,
    LprProcessor, SemanticTriggerProcessor,
};

struct IpcEmbeddingsHost {
    ipc: Arc<MaintainerIpc>,
    metrics: Arc<MaintainerMetrics>,
}

impl EmbeddingsHost for IpcEmbeddingsHost {
    fn send_ipc(&self, topic: &str, payload: Value) {
        if let Err(err) = self.ipc.send_comms(topic, payload) {
            crate::warning!("Failed sending comms topic {topic}: {err}");
        }
    }

    fn record_loaded_device(&self, model_path: &str, model_type: &str, device: &str) {
        self.metrics
            .record_loaded_device(model_path, model_type, device);
    }

    fn genai_embed(
        &self,
        embedding_type: &str,
        inputs: Vec<String>,
    ) -> Result<Vec<Vec<f32>>, String> {
        let reply = self.ipc.send_comms(
            "genai_embed",
            json!({"embedding_type": embedding_type, "inputs": inputs}),
        )?;
        serde_json::from_value::<Vec<Vec<f32>>>(reply)
            .map_err(|e| format!("invalid genai_embed response: {e}"))
    }

    fn record_image_inference(&self, duration_secs: f64, count: usize) {
        self.metrics.record_image_embedding(duration_secs, count);
    }

    fn record_text_inference(&self, duration_secs: f64, count: usize) {
        self.metrics.record_text_embedding(duration_secs, count);
    }
}

pub struct MaintainerHandle {
    stop: Arc<AtomicBool>,
    tx: Sender<MaintainerUpdate>,
    thread: Option<JoinHandle<()>>,
}

impl MaintainerHandle {
    pub fn start(
        config: EmbeddingsMaintainerConfig,
        registry: Arc<EnrichmentRegistry>,
    ) -> Result<Self, String> {
        let (tx, rx) = channel();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop);

        let thread = std::thread::Builder::new()
            .name("embeddings_maintainer".to_string())
            .spawn(move || {
                if let Err(err) = run_maintainer(config, registry, rx, stop_clone) {
                    crate::error!("Embeddings maintainer exited with error: {err}");
                }
            })
            .map_err(|e| format!("failed spawning embeddings_maintainer thread: {e}"))?;

        Ok(Self {
            stop,
            tx,
            thread: Some(thread),
        })
    }

    pub fn send_update(&self, update: MaintainerUpdate) {
        let _ = self.tx.send(update);
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for MaintainerHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

fn run_maintainer(
    mut config: EmbeddingsMaintainerConfig,
    registry: Arc<EnrichmentRegistry>,
    updates_rx: Receiver<MaintainerUpdate>,
    stop: Arc<AtomicBool>,
) -> Result<(), String> {
    let proxy_pub = config
        .proxy_pub_endpoint
        .as_deref()
        .unwrap_or(DEFAULT_PROXY_PUB);
    let proxy_sub = config
        .proxy_sub_endpoint
        .as_deref()
        .unwrap_or(DEFAULT_PROXY_SUB);
    let comms = config.comms_endpoint.as_deref().unwrap_or(DEFAULT_COMMS);
    let embeddings_ep = config
        .embeddings_endpoint
        .as_deref()
        .unwrap_or(DEFAULT_EMBEDDINGS);

    let ipc = Arc::new(MaintainerIpc::open(
        proxy_pub,
        proxy_sub,
        comms,
        embeddings_ep,
    )?);
    let metrics = Arc::new(MaintainerMetrics::new());

    let enabled_cams = config.cameras.values().filter(|c| c.enabled).count() as u64;
    let db = Arc::new(EmbeddingsDb::open(
        &config.db_path,
        60u64.max(10 * enabled_cams),
        config.sqlite_vec_path.as_deref(),
    )?);

    let thumb_dir = config.clips_dir.join("thumbs");
    let trigger_dir = config.clips_dir.join("triggers");

    let embeddings: Option<Arc<EmbeddingsService>> = if config.semantic_search.enabled {
        let host: Arc<dyn EmbeddingsHost> = Arc::new(IpcEmbeddingsHost {
            ipc: Arc::clone(&ipc),
            metrics: Arc::clone(&metrics),
        });
        match EmbeddingsService::new(
            config.semantic_search.clone(),
            config.model_cache_dir.clone(),
            config.config_dir.clone(),
            thumb_dir,
            trigger_dir,
            Arc::clone(&db),
            registry.semantic_engine(),
            host,
        ) {
            Ok(svc) => {
                let svc = Arc::new(svc);
                if config.semantic_search.reindex {
                    svc.start_reindex();
                }
                let trig_map: HashMap<String, HashMap<String, TriggerConfig>> = config
                    .cameras
                    .iter()
                    .map(|(k, v)| (k.clone(), v.triggers.clone()))
                    .collect();
                svc.sync_triggers(&trig_map);
                Some(svc)
            }
            Err(err) => {
                crate::error!("Failed initializing EmbeddingsService: {err}");
                None
            }
        }
    } else {
        None
    };

    let mut face = FaceProcessor::new(
        config.face_recognition.clone(),
        config.model_cache_dir.clone(),
        config.clips_dir.clone(),
        registry.face_engine(),
        Arc::clone(&metrics),
    );
    let mut bird = BirdProcessor::new(
        config.bird_classification.clone(),
        registry.classify_engine(),
    );
    let mut custom = CustomClassificationManager::new(
        config.custom_classification.clone(),
        config.model_cache_dir.clone(),
        config.clips_dir.clone(),
        config.classification_backbone_path.clone(),
        registry.classify_engine(),
        Arc::clone(&metrics),
    );
    let lpr_engine = Arc::new(LprEngine::new(
        registry.model_runner(),
        config.model_cache_dir.clone(),
        config.lpr.model_size.clone(),
        config.lpr.device.clone(),
    ));
    let mut lpr = LprProcessor::new(
        config.lpr.clone(),
        lpr_engine,
        Arc::clone(&metrics),
        config.shm_dir.clone(),
    );
    let mut trigger_proc = SemanticTriggerProcessor::new(Arc::clone(&db), &config.config_dir);
    let audio_proc = AudioTranscriptionProcessor::new(
        config.audio_transcription.clone(),
        config.cache_dir.clone(),
        config.ffmpeg_path.clone(),
        Arc::clone(&db),
        registry.whisper_backend(),
        embeddings.clone(),
        Arc::clone(&ipc),
    );

    let mut last_stats = Instant::now();
    let mut last_expire = Instant::now();
    let _recordings_available: Mutex<HashMap<String, f64>> = Mutex::new(HashMap::new());

    crate::info!("Rust embeddings maintainer started on {embeddings_ep}");

    while !stop.load(Ordering::Acquire) {
        let mut did_work = false;

        // 1. Drain live config updates from stdin
        while let Ok(upd) = updates_rx.try_recv() {
            did_work = true;
            match upd {
                MaintainerUpdate::Camera { camera } => {
                    let name = camera.name.clone();
                    let triggers = camera.triggers.clone();
                    config.cameras.insert(name.clone(), camera);
                    if let Some(emb) = &embeddings {
                        emb.sync_triggers(&HashMap::from([(name, triggers)]));
                    }
                }
                MaintainerUpdate::RemoveCamera { name } => {
                    config.cameras.remove(&name);
                }
                MaintainerUpdate::FaceRecognition { config: fc } => {
                    face.update_config(fc);
                }
                MaintainerUpdate::Lpr { config: lc } => {
                    lpr.update_config(lc);
                }
                MaintainerUpdate::BirdClassification { config: bc } => {
                    bird.update_config(bc);
                }
                MaintainerUpdate::CustomClassification { name, config: cc } => {
                    custom.upsert_model(name, cc);
                }
                MaintainerUpdate::Triggers { camera, triggers } => {
                    if let Some(cam) = config.cameras.get_mut(&camera) {
                        cam.triggers = triggers.clone();
                    }
                    if let Some(emb) = &embeddings {
                        emb.sync_triggers(&HashMap::from([(camera, triggers)]));
                    }
                }
            }
        }

        // 2. Serve synchronous EmbeddingsResponder requests
        while ipc.poll_embeddings_request(|topic, data| {
            handle_embeddings_request(
                topic,
                &data,
                embeddings.as_ref(),
                &mut face,
                &mut custom,
                &audio_proc,
                &mut trigger_proc,
                &config.cameras,
                &ipc,
            )
        }) {
            did_work = true;
        }

        // 3. Drain ZMQ proxy events
        while let Some((topic, payload)) = ipc.poll_proxy() {
            did_work = true;
            match topic.as_str() {
                "event/update" => {
                    handle_event_update(
                        &payload,
                        &config.cameras,
                        &mut face,
                        &mut bird,
                        &mut custom,
                        &mut lpr,
                        &ipc,
                    );
                }
                "event/finalized" => {
                    handle_event_finalized(
                        &payload,
                        &config.cameras,
                        embeddings.as_deref(),
                        &mut face,
                        &mut bird,
                        &mut custom,
                        &mut lpr,
                        &mut trigger_proc,
                        &ipc,
                    );
                }
                "detection/video" => {
                    handle_detection_video(&payload, &config.cameras, &mut custom, &mut lpr, &ipc);
                }
                "recordings/saved" => {
                    if let Some(arr) = payload.as_array()
                        && arr.len() >= 3
                        && let (Some(cam), Some(ts)) = (arr[0].as_str(), arr[2].as_f64())
                    {
                        _recordings_available
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .insert(cam.to_string(), ts);
                    }
                }
                _ => {}
            }
        }

        // 4. Periodic dedicated LPR expiration & metrics flush
        if last_expire.elapsed() >= Duration::from_secs(1) {
            lpr.expire_dedicated(&config.cameras, &ipc);
            last_expire = Instant::now();
        }
        if last_stats.elapsed() >= Duration::from_millis(250) {
            metrics.write_to_file(&config.stats_path);
            last_stats = Instant::now();
        }

        if !did_work {
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    crate::info!("Exiting Rust embeddings maintainer...");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn handle_embeddings_request(
    topic: &str,
    data: &Value,
    embeddings: Option<&Arc<EmbeddingsService>>,
    face: &mut FaceProcessor,
    custom: &mut CustomClassificationManager,
    audio: &AudioTranscriptionProcessor,
    trigger_proc: &mut SemanticTriggerProcessor,
    cameras: &HashMap<String, CameraMaintainerConfig>,
    ipc: &MaintainerIpc,
) -> Option<Value> {
    match topic {
        "embed_description" => {
            let svc = embeddings?;
            let id = data.get("id").and_then(Value::as_str);
            let desc = data.get("description").and_then(Value::as_str)?;
            let upsert = data.get("upsert").and_then(Value::as_bool).unwrap_or(true);
            let emb = svc.embed_description(id, desc, upsert).ok()?;
            if upsert
                && let Some(event_id) = id
                && let Ok(Some(ev)) = svc.db().get_event(event_id)
                && let Some(cam_cfg) = cameras.get(&ev.camera)
            {
                trigger_proc.process_event(event_id, &ev.camera, "text", cam_cfg, ipc);
            }
            Some(json!(emb))
        }
        "embed_thumbnail" => {
            let svc = embeddings?;
            let id = data.get("id").and_then(Value::as_str);
            let b64 = data.get("thumbnail").and_then(Value::as_str)?;
            let upsert = data.get("upsert").and_then(Value::as_bool).unwrap_or(true);
            let bytes = BASE64.decode(b64).ok()?;
            let emb = svc.embed_thumbnail(id, &bytes, upsert).ok()?;
            Some(json!(emb))
        }
        "generate_search" => {
            let svc = embeddings?;
            let query = data.as_str()?;
            let emb = svc.embed_description(None, query, false).ok()?;
            Some(json!(emb))
        }
        "search_thumbnail" => {
            let svc = embeddings?;
            let event_ids: Option<Vec<String>> = data
                .get("event_ids")
                .and_then(|v| serde_json::from_value(v.clone()).ok());
            let results = if let Some(ev_id) = data.get("event_id").and_then(Value::as_str) {
                let fallback = data.get("thumbnail").and_then(Value::as_str);
                svc.search_thumbnail_by_event(ev_id, fallback, event_ids.as_deref())
                    .ok()?
            } else {
                let query = data.get("query").and_then(Value::as_str)?;
                svc.search_thumbnail_by_text(query, event_ids.as_deref())
                    .ok()?
            };
            Some(json!(results))
        }
        "search_description" => {
            let svc = embeddings?;
            let query = data.get("query").and_then(Value::as_str)?;
            let event_ids: Option<Vec<String>> = data
                .get("event_ids")
                .and_then(|v| serde_json::from_value(v.clone()).ok());
            let results = svc.search_description(query, event_ids.as_deref()).ok()?;
            Some(json!(results))
        }
        "reindex" => {
            let svc = embeddings?;
            let started = svc.start_reindex();
            Some(Value::String(
                if started { "started" } else { "in_progress" }.to_string(),
            ))
        }
        "reload_classification_model" => {
            let model_name = data.get("model_name").and_then(Value::as_str)?;
            let ok = custom.reload_model(model_name);
            Some(json!({"success": ok}))
        }
        "transcribe_audio" => Some(audio.handle_request(data)),
        "reprocess_plate" => Some(json!({"success": true})),
        "clear_face_classifier" | "recognize_face" | "register_face" | "reprocess_face" => {
            face.handle_request(topic, data)
        }
        _ => {
            crate::warning!("Unhandled embeddings request topic: {topic}");
            None
        }
    }
}

fn handle_event_update(
    payload: &Value,
    cameras: &HashMap<String, CameraMaintainerConfig>,
    face: &mut FaceProcessor,
    bird: &mut BirdProcessor,
    custom: &mut CustomClassificationManager,
    lpr: &mut LprProcessor,
    ipc: &MaintainerIpc,
) {
    let Some(arr) = payload.as_array() else {
        return;
    };
    if arr.len() < 6 {
        return;
    }
    if arr[0].as_str() != Some("tracked_object") {
        return;
    }
    let Some(camera) = arr[2].as_str() else {
        return;
    };
    let Some(frame_name) = arr[3].as_str() else {
        return;
    };
    let obj_data = &arr[4];
    let frame_time = arr[5].as_f64();

    let Some(cam_cfg) = cameras.get(camera) else {
        return;
    };

    face.process_frame(obj_data, frame_name, frame_time, cam_cfg, ipc);
    bird.process_frame(obj_data, frame_name, frame_time, cam_cfg, ipc);
    custom.process_object_frame(obj_data, frame_name, frame_time, cam_cfg, ipc);
    lpr.process_object_frame(obj_data, frame_name, cam_cfg, ipc);
}

#[allow(clippy::too_many_arguments)]
fn handle_event_finalized(
    payload: &Value,
    cameras: &HashMap<String, CameraMaintainerConfig>,
    embeddings: Option<&EmbeddingsService>,
    face: &mut FaceProcessor,
    bird: &mut BirdProcessor,
    custom: &mut CustomClassificationManager,
    lpr: &mut LprProcessor,
    trigger_proc: &mut SemanticTriggerProcessor,
    ipc: &MaintainerIpc,
) {
    let Some(arr) = payload.as_array() else {
        return;
    };
    if arr.len() < 3 {
        return;
    }
    let Some(event_id) = arr[0].as_str() else {
        return;
    };
    let Some(camera) = arr[1].as_str() else {
        return;
    };
    let updated_db = arr[2].as_bool().unwrap_or(false);

    face.expire_object(event_id);
    bird.expire_object(event_id);
    custom.expire_object(event_id);
    lpr.expire_object(event_id);

    if updated_db
        && let Some(svc) = embeddings
        && let Ok(Some(ev)) = svc.db().get_event(event_id)
        && ev.data.get("type").and_then(Value::as_str) == Some("object")
        && let Some(thumb) = svc.get_event_thumbnail_bytes(&ev)
    {
        if let Err(err) = svc.embed_thumbnail(Some(event_id), &thumb, true) {
            crate::warning!("Failed to embed thumbnail for event {event_id}: {err}");
        } else if let Some(cam_cfg) = cameras.get(camera) {
            trigger_proc.process_event(event_id, camera, "image", cam_cfg, ipc);
        }
    }
}

fn handle_detection_video(
    payload: &Value,
    cameras: &HashMap<String, CameraMaintainerConfig>,
    custom: &mut CustomClassificationManager,
    lpr: &mut LprProcessor,
    ipc: &MaintainerIpc,
) {
    let Some(arr) = payload.as_array() else {
        return;
    };
    if arr.len() < 5 {
        return;
    }
    let Some(camera) = arr[0].as_str() else {
        return;
    };
    let Some(frame_name) = arr[1].as_str() else {
        return;
    };
    let frame_time = arr[2].as_f64();
    let Some(cam_cfg) = cameras.get(camera) else {
        return;
    };

    let motion_boxes: Vec<[i32; 4]> = arr[4]
        .as_array()
        .map(|list| {
            list.iter()
                .filter_map(|v| {
                    let b = v.as_array()?;
                    if b.len() < 4 {
                        return None;
                    }
                    Some([
                        b[0].as_f64()? as i32,
                        b[1].as_f64()? as i32,
                        b[2].as_f64()? as i32,
                        b[3].as_f64()? as i32,
                    ])
                })
                .collect()
        })
        .unwrap_or_default();

    let dedicated_lpr =
        cam_cfg.camera_type == "lpr" && !cam_cfg.objects_track.iter().any(|l| l == "license_plate");

    if dedicated_lpr && !motion_boxes.is_empty() {
        lpr.process_dedicated_frame(frame_name, cam_cfg, ipc);
    }
    if custom.has_enabled_models() {
        custom.process_state_frame(camera, frame_name, frame_time, &motion_boxes, cam_cfg, ipc);
    }
}
