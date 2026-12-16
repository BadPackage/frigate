//! `ReviewSegmentMaintainer`: maintains `reviewsegment` rows, review thumbnails,
//! `"reviews"` / `"{camera}/review_status"` broadcasts, and `review/{camera}` ZMQ
//! updates from `detection/{video,audio,api,lpr,classification_state}`.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use image::imageops::FilterType;
use image::{ImageBuffer, Rgb};
use memmap2::Mmap;
use rusqlite::params;
use serde_json::{Value, json};

use crate::config::{CameraCoreConfig, CoreConfig};
use crate::db::{CoreDb, generate_frigate_id, now_unix_f64};
use crate::dispatcher::CoreDispatcher;
use crate::guard::StopSignal;

const THUMB_HEIGHT: u32 = 180;
const CLASSIFICATION_STATE_PRE_ROLL: f64 = 5.0;
const INDEFINITE_SENTINEL: f64 = 9_007_199_254_740_991.0; // > any Unix timestamp, safe in f64

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    Alert,
    Detection,
}

impl Severity {
    pub fn as_str(self) -> &'static str {
        match self {
            Severity::Alert => "alert",
            Severity::Detection => "detection",
        }
    }

    pub fn upper_str(self) -> &'static str {
        match self {
            Severity::Alert => "ALERT",
            Severity::Detection => "DETECTION",
        }
    }
}

/// Exact port of `frigate/review/severity.py:get_review_severity`.
pub fn get_review_severity(
    frame_time: f64,
    cam: &CameraCoreConfig,
    obj: &Value,
) -> Option<Severity> {
    let motionless_count = obj
        .get("motionless_count")
        .and_then(Value::as_u64)
        .unwrap_or(0) as u32;
    let pending_loitering = obj
        .get("pending_loitering")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if motionless_count >= cam.detect.stationary_threshold && !pending_loitering {
        return None;
    }

    let position_changes = obj
        .get("position_changes")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    if position_changes == 0 {
        return None;
    }

    let obj_ft = obj.get("frame_time").and_then(Value::as_f64);
    let false_positive = obj
        .get("false_positive")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if obj_ft != Some(frame_time) || false_positive {
        return None;
    }

    let label = obj.get("label").and_then(Value::as_str).unwrap_or("");
    let current_zones: Vec<&str> = obj
        .get("current_zones")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();

    // Check alert tier first
    if cam.review.alerts.enabled {
        let label_ok = cam
            .review
            .alerts
            .labels
            .as_ref()
            .is_none_or(|ls| ls.iter().any(|l| l == label));
        let zone_ok = cam.review.alerts.required_zones.is_empty()
            || current_zones
                .iter()
                .any(|z| cam.review.alerts.required_zones.iter().any(|rz| rz == z));
        if label_ok && zone_ok {
            return Some(Severity::Alert);
        }
    }

    // Check detection tier
    if cam.review.detections.enabled {
        let label_ok = cam
            .review
            .detections
            .labels
            .as_ref()
            .is_none_or(|ls| ls.iter().any(|l| l == label));
        let zone_ok = cam.review.detections.required_zones.is_empty()
            || current_zones.iter().any(|z| {
                cam.review
                    .detections
                    .required_zones
                    .iter()
                    .any(|rz| rz == z)
            });
        if label_ok && zone_ok {
            return Some(Severity::Detection);
        }
    }

    None
}

/// Exact port of `frigate/util/image.py:calculate_16_9_crop`.
pub fn calculate_16_9_crop(
    frame_w: u32,
    frame_h: u32,
    boxes: &[[i32; 4]],
) -> Option<(u32, u32, u32, u32)> {
    if boxes.is_empty() || frame_w == 0 || frame_h == 0 {
        return None;
    }
    let mut min_x = i32::MAX;
    let mut min_y = i32::MAX;
    let mut max_x = i32::MIN;
    let mut max_y = i32::MIN;
    for b in boxes {
        min_x = min_x.min(b[0]);
        min_y = min_y.min(b[1]);
        max_x = max_x.max(b[2]);
        max_y = max_y.max(b[3]);
    }
    let min_size = 200.0;
    let mut x_size = (((max_x - min_x) as f64) * 1.25).max(min_size) as i32;
    let mut y_size = (((max_y - min_y) as f64) * 1.25).max(min_size) as i32;

    if (frame_w as f64 / frame_h as f64) > (16.0 / 9.0)
        && (x_size as f64 / y_size.max(1) as f64) > 4.0
    {
        return None;
    }

    let aspect_y = ((9.0 / 16.0) * x_size as f64) as i32;
    if aspect_y < y_size || aspect_y > frame_h as i32 {
        x_size = (((16.0 / 9.0) * y_size as f64) as i32 / 4) * 4;
        if (x_size as f64 / y_size.max(1) as f64) > 1.8 {
            return None;
        }
    } else {
        y_size = (aspect_y / 4) * 4;
    }

    let x_size = x_size.clamp(4, frame_w as i32);
    let y_size = y_size.clamp(4, frame_h as i32);

    let cx = (min_x + max_x) / 2;
    let cy = (min_y + max_y) / 2;
    let x_offset = (cx - x_size / 2).clamp(0, (frame_w as i32 - x_size).max(0));
    let y_offset = (cy - y_size / 2).clamp(0, (frame_h as i32 - y_size).max(0));

    Some((
        x_offset as u32,
        y_offset as u32,
        (x_offset + x_size) as u32,
        (y_offset + y_size) as u32,
    ))
}

/// Convert an I420 (YUV420p) frame region to RGB, resize to `THUMB_HEIGHT`, and
/// atomically write WebP to `dest`.
fn write_review_thumb_from_yuv(
    yuv: &[u8],
    frame_w: u32,
    frame_h: u32,
    crop: Option<(u32, u32, u32, u32)>,
    dest: &Path,
) -> bool {
    let y_plane_len = (frame_w as usize) * (frame_h as usize);
    let uv_plane_len = y_plane_len / 4;
    if yuv.len() < y_plane_len + 2 * uv_plane_len || frame_w < 2 || frame_h < 2 {
        return false;
    }

    let (x1, y1, x2, y2) = crop.unwrap_or((0, 0, frame_w, frame_h));
    let cw = x2.saturating_sub(x1).max(1);
    let ch = y2.saturating_sub(y1).max(1);

    let y_plane = &yuv[..y_plane_len];
    let u_plane = &yuv[y_plane_len..y_plane_len + uv_plane_len];
    let v_plane = &yuv[y_plane_len + uv_plane_len..y_plane_len + 2 * uv_plane_len];
    let half_w = (frame_w / 2) as usize;

    let mut rgb = ImageBuffer::<Rgb<u8>, Vec<u8>>::new(cw, ch);
    for dy in 0..ch {
        let sy = (y1 + dy).min(frame_h - 1) as usize;
        let uv_row = (sy / 2) * half_w;
        let y_row = sy * frame_w as usize;
        for dx in 0..cw {
            let sx = (x1 + dx).min(frame_w - 1) as usize;
            let yv = y_plane[y_row + sx] as f32;
            let uv_idx = uv_row + (sx / 2);
            let u = u_plane[uv_idx] as f32 - 128.0;
            let v = v_plane[uv_idx] as f32 - 128.0;
            let r = (yv + 1.402 * v).clamp(0.0, 255.0) as u8;
            let g = (yv - 0.344_136 * u - 0.714_136 * v).clamp(0.0, 255.0) as u8;
            let b = (yv + 1.772 * u).clamp(0.0, 255.0) as u8;
            rgb.put_pixel(dx, dy, Rgb([r, g, b]));
        }
    }

    let target_w = (((THUMB_HEIGHT as f64) * (cw as f64) / (ch as f64)) as u32).max(1);
    let resized = image::imageops::resize(&rgb, target_w, THUMB_HEIGHT, FilterType::Triangle);

    let mut webp_buf = Vec::new();
    let mut cursor = std::io::Cursor::new(&mut webp_buf);
    if image::DynamicImage::ImageRgb8(resized)
        .write_to(&mut cursor, image::ImageFormat::WebP)
        .is_err()
    {
        return false;
    }

    if let Some(parent) = dest.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let file_name = dest
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("thumb.webp");
    let tmp = dest.with_file_name(format!(".{file_name}.{}.tmp", std::process::id()));
    if fs::write(&tmp, &webp_buf).is_err() {
        let _ = fs::remove_file(&tmp);
        return false;
    }
    if fs::rename(&tmp, dest).is_err() {
        let _ = fs::remove_file(&tmp);
        return false;
    }
    true
}

/// Reads YUV420p frames from `/dev/shm` validated against `{camera}_frame_times`.
pub struct ShmFrameReader {
    ledgers: HashMap<String, Mmap>,
}

impl Default for ShmFrameReader {
    fn default() -> Self {
        Self::new()
    }
}

impl ShmFrameReader {
    pub fn new() -> Self {
        Self {
            ledgers: HashMap::new(),
        }
    }

    pub fn close_camera(&mut self, camera: &str) {
        self.ledgers.remove(camera);
    }

    fn check_ledger(&mut self, camera: &str, slot: usize, expected_time: f64) -> bool {
        for attempt in 0..2 {
            if !self.ledgers.contains_key(camera) {
                let path = PathBuf::from(format!("/dev/shm/{camera}_frame_times"));
                let Ok(file) = fs::File::open(&path) else {
                    return false;
                };
                let Ok(mmap) = (unsafe { Mmap::map(&file) }) else {
                    return false;
                };
                self.ledgers.insert(camera.to_string(), mmap);
            }
            if let Some(mmap) = self.ledgers.get(camera) {
                let off = slot * 8;
                if off + 8 <= mmap.len() {
                    let ts = f64::from_ne_bytes(mmap[off..off + 8].try_into().unwrap());
                    if (ts - expected_time).abs() < 1e-6 {
                        return true;
                    }
                }
            }
            if attempt == 0 {
                // Reopen ledger once in case camera was recreated
                self.ledgers.remove(camera);
            }
        }
        false
    }

    pub fn read_frame(
        &mut self,
        camera: &str,
        frame_name: &str,
        frame_time: f64,
    ) -> Option<Vec<u8>> {
        if frame_name.is_empty() {
            return None;
        }
        if let Some(idx_str) = frame_name.rsplit("_frame").next()
            && let Ok(slot) = idx_str.parse::<usize>()
            && !self.check_ledger(camera, slot, frame_time)
        {
            return None;
        }
        let path = PathBuf::from(format!("/dev/shm/{frame_name}"));
        fs::read(&path).ok()
    }
}

#[derive(Debug, Clone)]
pub struct PendingReviewSegment {
    pub id: String,
    pub camera: String,
    pub start_time: f64,
    pub severity: Severity,
    pub frame_path: PathBuf,
    pub detections: HashMap<String, String>,
    pub sub_labels: HashMap<String, String>,
    pub zones: Vec<String>,
    pub audio: HashSet<String>,
    pub classification_state_changes: Vec<Value>,
    pub last_alert_time: Option<f64>,
    pub last_detection_time: Option<f64>,
    pub frame_active_count: usize,
    pub has_frame: bool,
    pub thumb_time: Option<f64>,
    pub pending_detections: Vec<PendingReviewSegment>,
}

impl PendingReviewSegment {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        clips_dir: &Path,
        camera: &str,
        frame_time: f64,
        severity: Severity,
        detections: HashMap<String, String>,
        sub_labels: HashMap<String, String>,
        zones: Vec<String>,
        audio: HashSet<String>,
    ) -> Self {
        let id = generate_frigate_id(frame_time);
        let frame_path = clips_dir
            .join("review")
            .join(format!("thumb-{camera}-{id}.webp"));
        Self {
            id,
            camera: camera.to_string(),
            start_time: frame_time,
            severity,
            frame_path,
            detections,
            sub_labels,
            zones,
            audio,
            classification_state_changes: Vec::new(),
            last_alert_time: if severity == Severity::Alert {
                Some(frame_time)
            } else {
                None
            },
            last_detection_time: Some(frame_time),
            frame_active_count: 0,
            has_frame: false,
            thumb_time: None,
            pending_detections: Vec::new(),
        }
    }

    pub fn add_object(&mut self, obj: &Value, all_attributes: &[String]) {
        let Some(id) = obj.get("id").and_then(Value::as_str) else {
            return;
        };
        let label = obj.get("label").and_then(Value::as_str).unwrap_or("");
        let sub_label = obj
            .get("sub_label")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());

        match sub_label {
            None => {
                self.detections.insert(id.to_string(), label.to_string());
            }
            Some(sl) if all_attributes.iter().any(|a| a == sl) => {
                self.detections.insert(id.to_string(), sl.to_string());
            }
            Some(sl) => {
                self.detections
                    .insert(id.to_string(), format!("{label}-verified"));
                self.sub_labels.insert(id.to_string(), sl.to_string());
            }
        }

        if let Some(cz) = obj.get("current_zones").and_then(Value::as_array) {
            for z in cz.iter().filter_map(Value::as_str) {
                if !self.zones.iter().any(|existing| existing == z) {
                    self.zones.push(z.to_string());
                }
            }
        }
    }

    pub fn add_manual_detection(&mut self, info: &Value) {
        let Some(event_id) = info.get("event_id").and_then(Value::as_str) else {
            return;
        };
        let label = info.get("label").and_then(Value::as_str).unwrap_or("api");
        let sub_label = info
            .get("sub_label")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());
        if let Some(sl) = sub_label {
            self.detections
                .insert(event_id.to_string(), format!("{label}-verified"));
            self.sub_labels.insert(event_id.to_string(), sl.to_string());
        } else {
            self.detections
                .insert(event_id.to_string(), label.to_string());
        }
    }

    pub fn update_frame(&mut self, cam: &CameraCoreConfig, yuv: &[u8], objects: &[&Value]) {
        let (Some(w), Some(h)) = (cam.detect.width, cam.detect.height) else {
            return;
        };
        let boxes: Vec<[i32; 4]> = objects
            .iter()
            .filter_map(|o| o.get("box").and_then(Value::as_array))
            .filter(|a| a.len() >= 4)
            .filter_map(|a| {
                Some([
                    a[0].as_i64()? as i32,
                    a[1].as_i64()? as i32,
                    a[2].as_i64()? as i32,
                    a[3].as_i64()? as i32,
                ])
            })
            .collect();
        let Some(crop) = calculate_16_9_crop(w, h, &boxes) else {
            return;
        };
        if write_review_thumb_from_yuv(yuv, w, h, Some(crop), &self.frame_path) {
            self.frame_active_count = objects.len();
            self.thumb_time = Some(now_unix_f64());
            self.has_frame = true;
        }
    }

    pub fn save_full_frame(&mut self, cam: &CameraCoreConfig, yuv: &[u8]) {
        let (Some(w), Some(h)) = (cam.detect.width, cam.detect.height) else {
            return;
        };
        if write_review_thumb_from_yuv(yuv, w, h, None, &self.frame_path) {
            self.has_frame = true;
        }
    }

    pub fn get_data(&self, ended: bool) -> Value {
        let end_time = if !ended {
            None
        } else if self.severity == Severity::Alert {
            self.last_alert_time.or(self.last_detection_time)
        } else {
            self.last_detection_time.or(self.last_alert_time)
        };

        let mut det_keys: Vec<&String> = self.detections.keys().collect();
        det_keys.sort();
        let mut unique_objects: Vec<String> = Vec::new();
        let mut verified_objects: Vec<String> = Vec::new();
        for k in &det_keys {
            let v = &self.detections[*k];
            if !unique_objects.contains(v) {
                unique_objects.push(v.clone());
            }
            if v.contains("-verified") {
                verified_objects.push(v.clone());
            }
        }
        let mut sub_labels: Vec<String> = self.sub_labels.values().cloned().collect();
        sub_labels.sort();
        let mut audio: Vec<String> = self.audio.iter().cloned().collect();
        audio.sort();

        json!({
            "id": self.id,
            "camera": self.camera,
            "start_time": self.start_time,
            "end_time": end_time,
            "severity": self.severity.as_str(),
            "thumb_path": self.frame_path.to_string_lossy(),
            "data": {
                "detections": det_keys,
                "objects": unique_objects,
                "verified_objects": verified_objects,
                "sub_labels": sub_labels,
                "zones": self.zones,
                "audio": audio,
                "classification_state_changes": self.classification_state_changes,
                "thumb_time": self.thumb_time,
                "metadata": Value::Null,
            }
        })
    }
}

type ReviewPubSink = Box<dyn Fn(&str, &Value) + Send>;

pub struct ReviewSegmentMaintainer {
    config: Arc<RwLock<CoreConfig>>,
    db: CoreDb,
    dispatcher: Arc<CoreDispatcher>,
    active_segments: HashMap<String, PendingReviewSegment>,
    indefinite_events: HashMap<String, HashMap<String, String>>,
    recent_classification_changes: HashMap<String, Vec<Value>>,
    frame_reader: ShmFrameReader,
    review_pub_sink: Option<ReviewPubSink>,
    last_camera_state: HashMap<String, (bool, bool)>, // (enabled, record.enabled)
}

impl ReviewSegmentMaintainer {
    pub fn new(
        config: Arc<RwLock<CoreConfig>>,
        db: CoreDb,
        dispatcher: Arc<CoreDispatcher>,
    ) -> Self {
        let last_camera_state = config
            .read()
            .unwrap()
            .cameras
            .iter()
            .map(|(k, v)| (k.clone(), (v.enabled, v.record.enabled)))
            .collect();
        Self {
            config,
            db,
            dispatcher,
            active_segments: HashMap::new(),
            indefinite_events: HashMap::new(),
            recent_classification_changes: HashMap::new(),
            frame_reader: ShmFrameReader::new(),
            review_pub_sink: None,
            last_camera_state,
        }
    }

    pub fn set_review_pub_sink(&mut self, sink: impl Fn(&str, &Value) + Send + 'static) {
        self.review_pub_sink = Some(Box::new(sink));
    }

    pub fn run(mut self, stop: StopSignal) {
        let (clips_dir, proxy_sub, proxy_pub) = {
            let cfg = self.config.read().unwrap();
            (
                cfg.clips_dir.clone(),
                cfg.ipc.proxy_sub.clone(),
                cfg.ipc.proxy_pub.clone(),
            )
        };
        let _ = fs::create_dir_all(clips_dir.join("review"));
        let _ = self.db.clear_ongoing_review_segments(now_unix_f64());

        let ctx = zmq::Context::new();
        let sub = ctx.socket(zmq::SUB).expect("review detection SUB socket");
        let _ = sub.set_linger(0);
        let _ = sub.set_rcvtimeo(1000);
        let _ = sub.set_subscribe(b"detection/");
        if let Err(e) = sub.connect(&proxy_sub) {
            crate::error!("ReviewSegmentMaintainer connect {proxy_sub} failed: {e}");
            return;
        }

        let pub_rev = ctx.socket(zmq::PUB).expect("review PUB socket");
        let _ = pub_rev.set_linger(0);
        let _ = pub_rev.connect(&proxy_pub);
        let pub_arc = Arc::new(std::sync::Mutex::new(pub_rev));
        let pub_clone = pub_arc.clone();
        self.set_review_pub_sink(move |camera, review_update| {
            let msg = format!("review/{camera} {review_update}");
            if let Ok(sock) = pub_clone.lock() {
                let _ = sock.send(&msg, 0);
            }
        });

        while !stop.is_stopped() {
            self.reconcile_config_changes();

            match sub.recv_string(0) {
                Ok(Ok(raw)) => {
                    if let Some((topic, body)) = raw.split_once(' ')
                        && let Ok(payload) = serde_json::from_str::<Value>(body)
                    {
                        self.handle_detection_message(topic, &payload);
                    }
                }
                Err(zmq::Error::EAGAIN) => {}
                Err(e) => {
                    crate::warning!("ReviewSegmentMaintainer recv error: {e}");
                    if stop.wait_timeout(Duration::from_millis(200)) {
                        break;
                    }
                }
                Ok(Err(_)) => {}
            }
        }
    }

    fn reconcile_config_changes(&mut self) {
        let current: HashMap<String, (bool, bool)> = self
            .config
            .read()
            .unwrap()
            .cameras
            .iter()
            .map(|(k, v)| (k.clone(), (v.enabled, v.record.enabled)))
            .collect();

        let removed: Vec<String> = self
            .last_camera_state
            .keys()
            .filter(|k| !current.contains_key(*k))
            .cloned()
            .collect();
        for cam in removed {
            self.forcibly_end_segment(&cam);
            self.frame_reader.close_camera(&cam);
            self.indefinite_events.remove(&cam);
            self.recent_classification_changes.remove(&cam);
        }

        let changed: Vec<String> = current
            .iter()
            .filter_map(|(k, v)| {
                self.last_camera_state
                    .get(k)
                    .filter(|old| *old != v)
                    .map(|_| k.clone())
            })
            .collect();
        for cam in changed {
            self.forcibly_end_segment(&cam);
        }

        self.last_camera_state = current;
    }

    pub fn handle_detection_message(&mut self, topic: &str, payload: &Value) {
        let sub_topic = topic.strip_prefix("detection/").unwrap_or(topic);
        let Some(arr) = payload.as_array() else {
            return;
        };
        let Some(camera) = arr.first().and_then(Value::as_str) else {
            return;
        };

        let (cam_cfg, clips_dir, all_attributes) = {
            let cfg = self.config.read().unwrap();
            let Some(cam) = cfg.cameras.get(camera) else {
                return;
            };
            if !cam.enabled || !cam.record.enabled {
                return;
            }
            (
                cam.clone(),
                cfg.clips_dir.clone(),
                cfg.all_attributes.clone(),
            )
        };

        if sub_topic == "classification_state" {
            if let Some(change) = arr.get(1) {
                self.handle_classification_state_change(camera, change);
            }
            return;
        }

        // Check if active segment's severity tier was disabled
        if let Some(seg) = self.active_segments.get(camera) {
            let disabled = (seg.severity == Severity::Alert && !cam_cfg.review.alerts.enabled)
                || (seg.severity == Severity::Detection && !cam_cfg.review.detections.enabled);
            if disabled {
                self.forcibly_end_segment(camera);
                return;
            }
        }

        match sub_topic {
            "video" if arr.len() >= 4 => {
                let frame_name = arr[1].as_str().unwrap_or("");
                let frame_time = arr[2].as_f64().unwrap_or(0.0);
                let objects = arr[3].as_array().map(Vec::as_slice).unwrap_or(&[]);
                self.handle_video(
                    camera,
                    &cam_cfg,
                    &clips_dir,
                    &all_attributes,
                    frame_name,
                    frame_time,
                    objects,
                );
            }
            "audio" if arr.len() >= 4 => {
                let frame_time = arr[1].as_f64().unwrap_or(0.0);
                let audio_dets: Vec<String> = arr[3]
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .filter_map(Value::as_str)
                            .map(String::from)
                            .collect()
                    })
                    .unwrap_or_default();
                self.handle_audio(camera, &cam_cfg, &clips_dir, frame_time, &audio_dets);
            }
            "api" | "lpr" if arr.len() >= 3 => {
                let frame_time = arr[1].as_f64().unwrap_or(0.0);
                let info = &arr[2];
                self.handle_manual(
                    camera,
                    &cam_cfg,
                    &clips_dir,
                    sub_topic == "lpr",
                    frame_time,
                    info,
                );
            }
            _ => {}
        }
    }

    fn handle_classification_state_change(&mut self, camera: &str, change: &Value) {
        let ts = change
            .get("timestamp")
            .and_then(Value::as_f64)
            .unwrap_or_else(now_unix_f64);

        if let Some(mut seg) = self.active_segments.remove(camera) {
            let prev_data = seg.get_data(false);
            seg.classification_state_changes.push(change.clone());
            self.publish_segment_update(&seg, &prev_data);
            self.active_segments.insert(camera.to_string(), seg);
        } else {
            let buf = self
                .recent_classification_changes
                .entry(camera.to_string())
                .or_default();
            buf.retain(|c| {
                c.get("timestamp").and_then(Value::as_f64).unwrap_or(0.0)
                    >= ts - CLASSIFICATION_STATE_PRE_ROLL
            });
            buf.push(change.clone());
        }
    }

    fn activate_segment(&mut self, mut segment: PendingReviewSegment) {
        let cam = segment.camera.clone();
        if let Some(mut recent) = self.recent_classification_changes.remove(&cam) {
            let cutoff = segment.start_time - CLASSIFICATION_STATE_PRE_ROLL;
            recent.retain(|c| c.get("timestamp").and_then(Value::as_f64).unwrap_or(0.0) >= cutoff);
            segment.classification_state_changes.extend(recent);
        }
        self.active_segments.insert(cam, segment);
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_video(
        &mut self,
        camera: &str,
        cam_cfg: &CameraCoreConfig,
        clips_dir: &Path,
        all_attributes: &[String],
        frame_name: &str,
        frame_time: f64,
        objects: &[Value],
    ) {
        let mut alerts: Vec<&Value> = Vec::new();
        let mut detections: Vec<&Value> = Vec::new();
        for obj in objects {
            match get_review_severity(frame_time, cam_cfg, obj) {
                Some(Severity::Alert) => alerts.push(obj),
                Some(Severity::Detection) => detections.push(obj),
                None => {}
            }
        }
        let has_active = !alerts.is_empty() || !detections.is_empty();

        if let Some(mut seg) = self.active_segments.remove(camera) {
            let prev_data = seg.get_data(false);
            let mut should_update_state = false;
            let mut should_update_image = false;

            if has_active {
                if !alerts.is_empty() {
                    seg.last_alert_time = Some(
                        seg.last_alert_time
                            .map_or(frame_time, |prev| prev.max(frame_time)),
                    );
                    if seg.severity != Severity::Alert {
                        seg.severity = Severity::Alert;
                        should_update_state = true;
                        should_update_image = true;
                    }
                    if !seg.pending_detections.is_empty() {
                        for pending in seg.pending_detections.drain(..) {
                            seg.detections.extend(pending.detections);
                            seg.sub_labels.extend(pending.sub_labels);
                            for z in pending.zones {
                                if !seg.zones.contains(&z) {
                                    seg.zones.push(z);
                                }
                            }
                            let _ = fs::remove_file(&pending.frame_path);
                        }
                        should_update_state = true;
                    }
                }
                if !detections.is_empty() {
                    seg.last_detection_time = Some(
                        seg.last_detection_time
                            .map_or(frame_time, |prev| prev.max(frame_time)),
                    );
                }

                let mut pending_objects: Vec<&Value> = Vec::new();
                for obj in alerts.iter().copied() {
                    seg.add_object(obj, all_attributes);
                }
                for obj in detections.iter().copied() {
                    if seg.severity == Severity::Alert
                        && let Some(lat) = seg.last_alert_time
                    {
                        if frame_time > lat {
                            pending_objects.push(obj);
                        }
                        let obj_start =
                            obj.get("start_time").and_then(Value::as_f64).unwrap_or(0.0);
                        if obj_start > lat {
                            continue;
                        }
                    }
                    seg.add_object(obj, all_attributes);
                }

                if !pending_objects.is_empty() {
                    let need_new = match seg.pending_detections.last() {
                        None => true,
                        Some(last) => {
                            let ldt = last.last_detection_time.unwrap_or(last.start_time);
                            frame_time > ldt + cam_cfg.review.detections.cutoff_time
                        }
                    };
                    if need_new {
                        seg.pending_detections.push(PendingReviewSegment::new(
                            clips_dir,
                            camera,
                            frame_time,
                            Severity::Detection,
                            HashMap::new(),
                            HashMap::new(),
                            Vec::new(),
                            HashSet::new(),
                        ));
                    }
                    if let Some(pending) = seg.pending_detections.last_mut() {
                        pending.last_detection_time = Some(frame_time);
                        for obj in &pending_objects {
                            pending.add_object(obj, all_attributes);
                        }
                        if pending_objects.len() > pending.frame_active_count
                            && let Some(yuv) =
                                self.frame_reader.read_frame(camera, frame_name, frame_time)
                        {
                            pending.update_frame(cam_cfg, &yuv, &pending_objects);
                        }
                    }
                }

                let all_active_count = alerts.len() + detections.len();
                if all_active_count > seg.frame_active_count {
                    should_update_state = true;
                    should_update_image = true;
                }
                let curr_sub_labels = seg.get_data(false)["data"]["sub_labels"].clone();
                if prev_data["data"]["sub_labels"] != curr_sub_labels {
                    should_update_state = true;
                }

                if should_update_state {
                    if should_update_image {
                        let mut all_objs = alerts.clone();
                        all_objs.extend(detections.iter().copied());
                        if let Some(yuv) =
                            self.frame_reader.read_frame(camera, frame_name, frame_time)
                        {
                            seg.update_frame(cam_cfg, &yuv, &all_objs);
                            self.publish_segment_update(&seg, &prev_data);
                        } else if !seg.has_frame {
                            // Even without SHM frame (e.g. headless test), still persist state update
                            self.publish_segment_update(&seg, &prev_data);
                        }
                    } else {
                        self.publish_segment_update(&seg, &prev_data);
                    }
                }
            } else if !seg.has_frame
                && let Some(yuv) = self.frame_reader.read_frame(camera, frame_name, frame_time)
            {
                seg.save_full_frame(cam_cfg, &yuv);
                self.publish_segment_update(&seg, &prev_data);
            }

            // Inactivity cutoff checks (alert cutoff fires even if detection activity is present!)
            let alert_expired = seg.severity == Severity::Alert
                && seg
                    .last_alert_time
                    .is_some_and(|lat| frame_time > lat + cam_cfg.review.alerts.cutoff_time);
            let detection_expired = !has_active
                && seg.severity == Severity::Detection
                && seg
                    .last_detection_time
                    .is_some_and(|ldt| frame_time > ldt + cam_cfg.review.detections.cutoff_time);

            if alert_expired {
                self.publish_segment_end(&seg, &prev_data);
                let ongoing_since = frame_time - cam_cfg.review.detections.cutoff_time;
                self.publish_pending_detections(seg.pending_detections, Some(ongoing_since));
            } else if detection_expired {
                self.publish_segment_end(&seg, &prev_data);
            } else {
                self.active_segments.insert(camera.to_string(), seg);
            }
            return;
        }

        // No active segment: check if a new one should start
        if !(cam_cfg.review.alerts.enabled || cam_cfg.review.detections.enabled) || !has_active {
            return;
        }
        let severity = if !alerts.is_empty() {
            Severity::Alert
        } else {
            Severity::Detection
        };
        let mut new_seg = PendingReviewSegment::new(
            clips_dir,
            camera,
            frame_time,
            severity,
            HashMap::new(),
            HashMap::new(),
            Vec::new(),
            HashSet::new(),
        );
        let mut all_objs = alerts;
        all_objs.extend(detections);
        for obj in &all_objs {
            new_seg.add_object(obj, all_attributes);
        }
        if let Some(yuv) = self.frame_reader.read_frame(camera, frame_name, frame_time) {
            new_seg.update_frame(cam_cfg, &yuv, &all_objs);
        }
        self.activate_segment(new_seg);
        if let Some(seg) = self.active_segments.get(camera) {
            self.publish_segment_start(seg);
        }
    }

    fn handle_audio(
        &mut self,
        camera: &str,
        cam_cfg: &CameraCoreConfig,
        clips_dir: &Path,
        frame_time: f64,
        audio_dets: &[String],
    ) {
        if audio_dets.is_empty() {
            return;
        }
        let mut highest: Option<Severity> = None;
        let mut qualifying: HashSet<String> = HashSet::new();
        for audio in audio_dets {
            let is_alert = cam_cfg.review.alerts.enabled
                && cam_cfg
                    .review
                    .alerts
                    .labels
                    .as_ref()
                    .is_some_and(|ls| ls.contains(audio));
            let is_det = cam_cfg.review.detections.enabled
                && cam_cfg
                    .review
                    .detections
                    .labels
                    .as_ref()
                    .is_none_or(|ls| ls.contains(audio));
            if is_alert {
                highest = Some(Severity::Alert);
                qualifying.insert(audio.clone());
            } else if is_det {
                if highest.is_none() {
                    highest = Some(Severity::Detection);
                }
                qualifying.insert(audio.clone());
            }
        }
        let Some(sev) = highest else {
            return;
        };

        if let Some(seg) = self.active_segments.get_mut(camera) {
            seg.audio.extend(qualifying);
            if sev == Severity::Alert {
                seg.severity = Severity::Alert;
                seg.last_alert_time = Some(
                    seg.last_alert_time
                        .map_or(frame_time, |prev| prev.max(frame_time)),
                );
            } else {
                seg.last_detection_time = Some(
                    seg.last_detection_time
                        .map_or(frame_time, |prev| prev.max(frame_time)),
                );
            }
        } else {
            let seg = PendingReviewSegment::new(
                clips_dir,
                camera,
                frame_time,
                sev,
                HashMap::new(),
                HashMap::new(),
                Vec::new(),
                qualifying,
            );
            self.activate_segment(seg);
        }
    }

    fn get_manual_event_severity(cam_cfg: &CameraCoreConfig, label: &str) -> Option<Severity> {
        if cam_cfg.review.alerts.enabled
            && cam_cfg
                .review
                .alerts
                .labels
                .as_ref()
                .is_some_and(|ls| ls.iter().any(|l| l == label))
        {
            return Some(Severity::Alert);
        }
        if cam_cfg.review.detections.enabled
            && cam_cfg
                .review
                .detections
                .labels
                .as_ref()
                .is_some_and(|ls| ls.iter().any(|l| l == label))
        {
            return Some(Severity::Detection);
        }
        if cam_cfg.review.alerts.enabled {
            return Some(Severity::Alert);
        }
        None
    }

    fn handle_manual(
        &mut self,
        camera: &str,
        cam_cfg: &CameraCoreConfig,
        clips_dir: &Path,
        is_lpr: bool,
        frame_time: f64,
        info: &Value,
    ) {
        let state = info.get("state").and_then(Value::as_str).unwrap_or("");
        let label = info.get("label").and_then(Value::as_str).unwrap_or("api");
        let event_id = info.get("event_id").and_then(Value::as_str).unwrap_or("");
        let end_time = info
            .get("end_time")
            .and_then(Value::as_f64)
            .unwrap_or(frame_time);

        match state {
            "end" => {
                if let Some(map) = self.indefinite_events.get_mut(camera) {
                    let existed = map.remove(event_id).is_some();
                    let now_empty = map.is_empty();
                    if let Some(seg) = self.active_segments.get_mut(camera)
                        && existed
                        && now_empty
                    {
                        seg.last_alert_time = Some(end_time);
                        seg.last_detection_time = Some(end_time);
                    }
                }
            }
            "start" => {
                let sev = if is_lpr {
                    if !cam_cfg.review.detections.enabled {
                        return;
                    }
                    Severity::Detection
                } else {
                    let Some(s) = Self::get_manual_event_severity(cam_cfg, label) else {
                        return;
                    };
                    s
                };
                self.indefinite_events
                    .entry(camera.to_string())
                    .or_default()
                    .insert(event_id.to_string(), label.to_string());

                if let Some(mut seg) = self.active_segments.remove(camera) {
                    let prev_data = seg.get_data(false);
                    seg.add_manual_detection(info);
                    if is_lpr {
                        seg.severity = Severity::Detection;
                    } else if sev == Severity::Alert {
                        seg.severity = Severity::Alert;
                    }
                    seg.last_alert_time = Some(INDEFINITE_SENTINEL);
                    seg.last_detection_time = Some(INDEFINITE_SENTINEL);
                    self.publish_segment_update(&seg, &prev_data);
                    self.active_segments.insert(camera.to_string(), seg);
                } else {
                    let mut seg = PendingReviewSegment::new(
                        clips_dir,
                        camera,
                        frame_time,
                        sev,
                        HashMap::new(),
                        HashMap::new(),
                        Vec::new(),
                        HashSet::new(),
                    );
                    seg.add_manual_detection(info);
                    seg.last_alert_time = Some(INDEFINITE_SENTINEL);
                    seg.last_detection_time = Some(INDEFINITE_SENTINEL);
                    self.activate_segment(seg);
                    if let Some(s) = self.active_segments.get(camera) {
                        self.publish_segment_start(s);
                    }
                }
            }
            "complete" => {
                let sev = if is_lpr {
                    if !cam_cfg.review.detections.enabled {
                        return;
                    }
                    Severity::Detection
                } else {
                    let Some(s) = Self::get_manual_event_severity(cam_cfg, label) else {
                        return;
                    };
                    s
                };

                if let Some(mut seg) = self.active_segments.remove(camera) {
                    let prev_data = seg.get_data(false);
                    seg.add_manual_detection(info);
                    if is_lpr {
                        seg.severity = Severity::Detection;
                        seg.last_alert_time = Some(end_time);
                    } else if sev == Severity::Alert {
                        seg.severity = Severity::Alert;
                        seg.last_alert_time = Some(end_time);
                    } else {
                        seg.last_detection_time = Some(end_time);
                    }
                    self.publish_segment_update(&seg, &prev_data);
                    self.active_segments.insert(camera.to_string(), seg);
                } else {
                    let mut seg = PendingReviewSegment::new(
                        clips_dir,
                        camera,
                        frame_time,
                        sev,
                        HashMap::new(),
                        HashMap::new(),
                        Vec::new(),
                        HashSet::new(),
                    );
                    seg.add_manual_detection(info);
                    seg.last_alert_time = Some(end_time);
                    seg.last_detection_time = Some(end_time);
                    self.activate_segment(seg);
                    if let Some(s) = self.active_segments.get(camera) {
                        self.publish_segment_start(s);
                    }
                }
            }
            _ => {}
        }
    }

    pub fn forcibly_end_segment(&mut self, camera: &str) {
        let Some(mut seg) = self.active_segments.remove(camera) else {
            return;
        };
        if let Some(map) = self.indefinite_events.get_mut(camera)
            && !map.is_empty()
        {
            map.clear();
            let now = now_unix_f64();
            if seg
                .last_alert_time
                .is_some_and(|t| t >= INDEFINITE_SENTINEL - 1.0)
            {
                seg.last_alert_time = Some(now);
            }
            if seg
                .last_detection_time
                .is_some_and(|t| t >= INDEFINITE_SENTINEL - 1.0)
            {
                seg.last_detection_time = Some(now);
            }
        }
        let prev_data = seg.get_data(false);
        self.publish_segment_end(&seg, &prev_data);
        self.publish_pending_detections(seg.pending_detections, None);
    }

    fn publish_pending_detections(
        &mut self,
        pending_list: Vec<PendingReviewSegment>,
        ongoing_since: Option<f64>,
    ) {
        for pending in pending_list {
            let cam = pending.camera.clone();
            let ldt = pending.last_detection_time.unwrap_or(pending.start_time);
            self.activate_segment(pending);
            let Some(seg) = self.active_segments.get(&cam) else {
                continue;
            };
            self.publish_segment_start(seg);
            let should_end = ongoing_since.is_none_or(|cutoff| ldt < cutoff);
            if should_end && let Some(seg) = self.active_segments.remove(&cam) {
                let prev = seg.get_data(false);
                self.publish_segment_end(&seg, &prev);
            }
        }
    }

    fn upsert_db_row(&self, row: &Value) {
        let conn = self.db.lock();
        if let Err(e) = conn.execute(
            "INSERT INTO reviewsegment (id, camera, start_time, end_time, severity, thumb_path, data)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
             ON CONFLICT(id) DO UPDATE SET
               camera = excluded.camera,
               start_time = excluded.start_time,
               end_time = excluded.end_time,
               severity = excluded.severity,
               thumb_path = excluded.thumb_path,
               data = excluded.data",
            params![
                row["id"].as_str().unwrap_or(""),
                row["camera"].as_str().unwrap_or(""),
                row["start_time"].as_f64().unwrap_or(0.0),
                row["end_time"].as_f64(),
                row["severity"].as_str().unwrap_or("detection"),
                row["thumb_path"].as_str().unwrap_or(""),
                row["data"].to_string(),
            ],
        ) {
            crate::warning!("ReviewSegmentMaintainer DB upsert failed: {e}");
        }
    }

    fn emit_review_event(&self, camera: &str, status: &str, update: &Value) {
        self.dispatcher.publish(
            "reviews",
            Value::String(update.to_string()),
            false,
            false,
            false,
        );
        self.dispatcher.publish(
            &format!("{camera}/review_status"),
            Value::String(status.to_string()),
            false,
            false,
            false,
        );
        if let Some(sink) = &self.review_pub_sink {
            sink(camera, update);
        }
    }

    fn publish_segment_start(&self, seg: &PendingReviewSegment) {
        let data = seg.get_data(false);
        self.upsert_db_row(&data);
        let update = json!({"type": "new", "before": data, "after": data});
        self.emit_review_event(&seg.camera, seg.severity.upper_str(), &update);
    }

    fn publish_segment_update(&self, seg: &PendingReviewSegment, prev_data: &Value) {
        let data = seg.get_data(false);
        self.upsert_db_row(&data);
        let update = json!({"type": "update", "before": prev_data, "after": data});
        self.emit_review_event(&seg.camera, seg.severity.upper_str(), &update);
    }

    fn publish_segment_end(&self, seg: &PendingReviewSegment, prev_data: &Value) {
        let data = seg.get_data(true);
        self.upsert_db_row(&data);
        let update = json!({"type": "end", "before": prev_data, "after": data});
        self.emit_review_event(&seg.camera, "NONE", &update);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cam() -> CameraCoreConfig {
        let mut cam = CameraCoreConfig {
            enabled: true,
            ..Default::default()
        };
        cam.record.enabled = true;
        cam.detect.width = Some(1280);
        cam.detect.height = Some(720);
        cam.review.alerts.enabled = true;
        cam.review.alerts.labels = Some(vec!["person".to_string()]);
        cam.review.alerts.cutoff_time = 40.0;
        cam.review.detections.enabled = true;
        cam.review.detections.labels = Some(vec!["dog".to_string(), "person".to_string()]);
        cam.review.detections.cutoff_time = 30.0;
        cam
    }

    fn make_obj(id: &str, label: &str, start_time: f64, frame_time: f64) -> Value {
        json!({
            "id": id,
            "label": label,
            "start_time": start_time,
            "frame_time": frame_time,
            "box": [100, 100, 300, 300],
            "motionless_count": 0,
            "position_changes": 2,
            "false_positive": false,
            "current_zones": ["yard"],
            "sub_label": null
        })
    }

    #[test]
    fn alert_ends_at_cutoff_and_splits_subsequent_detection_episodes() {
        let db = CoreDb::open_in_memory().unwrap();
        let mut cfg = CoreConfig::default();
        cfg.cameras.insert("front".to_string(), test_cam());
        let cfg_arc = Arc::new(RwLock::new(cfg));
        let disp = CoreDispatcher::new(cfg_arc.clone());
        let mut maint = ReviewSegmentMaintainer::new(cfg_arc, db.clone(), disp);

        // t=100: alert person starts
        maint.handle_detection_message(
            "detection/video",
            &json!([
                "front",
                "",
                100.0,
                [make_obj("p1", "person", 100.0, 100.0)],
                [],
                []
            ]),
        );
        // t=105: dog detection starts after alert ended -> held in pending_detections[0]
        maint.handle_detection_message(
            "detection/video",
            &json!([
                "front",
                "",
                105.0,
                [make_obj("d1", "dog", 105.0, 105.0)],
                [],
                []
            ]),
        );
        // t=145 (> 100 + 40 alert cutoff, and > 105 + 30 det cutoff): second dog episode -> pending_detections[1]
        maint.handle_detection_message(
            "detection/video",
            &json!([
                "front",
                "",
                145.0,
                [make_obj("d2", "dog", 145.0, 145.0)],
                [],
                []
            ]),
        );

        // Alert ended at 100.0, d1 published & ended at 105.0, d2 stays active!
        assert!(maint.active_segments.contains_key("front"));
        assert_eq!(maint.active_segments["front"].severity, Severity::Detection);

        let rows: Vec<(String, f64, Option<f64>)> = db
            .lock()
            .prepare(
                "SELECT severity, start_time, end_time FROM reviewsegment ORDER BY start_time ASC",
            )
            .unwrap()
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0], ("alert".to_string(), 100.0, Some(100.0)));
        assert_eq!(rows[1], ("detection".to_string(), 105.0, Some(105.0)));
        assert_eq!(rows[2], ("detection".to_string(), 145.0, None));
    }

    #[test]
    fn classification_state_pre_roll_attaches_to_new_segment() {
        let db = CoreDb::open_in_memory().unwrap();
        let mut cfg = CoreConfig::default();
        cfg.cameras.insert("front".to_string(), test_cam());
        let cfg_arc = Arc::new(RwLock::new(cfg));
        let disp = CoreDispatcher::new(cfg_arc.clone());
        let mut maint = ReviewSegmentMaintainer::new(cfg_arc, db.clone(), disp);

        // State change 3s before alert
        maint.handle_detection_message(
            "detection/classification_state",
            &json!(["front", {"model": "garage", "from": "closed", "to": "open", "timestamp": 97.0}]),
        );
        maint.handle_detection_message(
            "detection/video",
            &json!([
                "front",
                "",
                100.0,
                [make_obj("p1", "person", 100.0, 100.0)],
                [],
                []
            ]),
        );

        let data_str: String = db
            .lock()
            .query_row("SELECT data FROM reviewsegment LIMIT 1", [], |r| r.get(0))
            .unwrap();
        let data: Value = serde_json::from_str(&data_str).unwrap();
        assert_eq!(
            data["classification_state_changes"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        assert_eq!(data["classification_state_changes"][0]["to"], json!("open"));
    }

    #[test]
    fn crop_16_9_computes_aligned_box() {
        let crop = calculate_16_9_crop(1280, 720, &[[400, 200, 600, 400]]).unwrap();
        assert!(crop.2 <= 1280 && crop.3 <= 720);
        assert!(crop.2 > crop.0 && crop.3 > crop.1);
    }
}
