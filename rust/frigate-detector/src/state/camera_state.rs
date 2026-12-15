//! Per-camera object state machine, frame cache, snapshot/thumbnail rendering,
//! and MQTT motion state (port of `frigate/camera/state.py` and per-camera
//! callbacks from `frigate/track/object_processing.py`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use super::config::{CameraStateConfig, DrawOptions};
use super::draw::{
    atomic_write_file, blank_thumbnail_bytes, encode_bgr_image, render_current_frame,
    render_snapshot_bytes,
};
use super::geometry::is_better_thumbnail;
use super::tracked_object::{
    DetectionInput, ThumbnailData, TrackedObjectState, should_mqtt_snapshot,
    should_retain_recording, should_save_snapshot,
};
use crate::track::BoxI;
use crate::track::image::{ColorOrder, Image, Interpolation, resize, yuv420_to_rgb};
use crate::warning;

/// Event emitted to ZMQ `event/update` (`[type, state, camera, frame_name, obj_dict, frame_time]`).
#[derive(Debug, Clone)]
pub struct EventUpdateMsg {
    pub state: &'static str, // "start", "update", "end"
    pub camera: String,
    pub frame_name: String,
    pub obj_json: Value,
    pub frame_time: f64,
}

/// MQTT/WS event payload (`events` topic).
#[derive(Debug, Clone)]
pub struct MqttEventMsg {
    pub before: Value,
    pub after: Value,
    pub event_type: &'static str, // "new", "update", "end"
}

/// MQTT snapshot payload (`{camera}/{label}/snapshot`, retained).
#[derive(Debug, Clone)]
pub struct MqttSnapshotMsg {
    pub topic: String,
    pub jpg_bytes: Vec<u8>,
}

/// Snapshot of a tracked object passed to PTZ autotracker math.
#[derive(Debug, Clone)]
pub struct AutotrackObjSnap {
    pub id: String,
    pub label: String,
    pub bbox: BoxI,
    pub centroid: [i64; 2],
    pub region: BoxI,
    pub frame_time: f64,
    pub estimate_velocity: [f64; 4],
    pub entered_zones: Vec<String>,
    pub false_positive: bool,
    pub prev_false_positive: bool,
    pub active: bool,
}

/// Outputs produced by a single `CameraState::update` call.
#[derive(Debug, Default)]
pub struct CameraStateOutputs {
    pub event_updates: Vec<EventUpdateMsg>,
    pub mqtt_events: Vec<MqttEventMsg>,
    pub mqtt_snapshots: Vec<MqttSnapshotMsg>,
    pub mqtt_motion: Option<&'static str>, // Some("ON") or Some("OFF")
    pub camera_activity: Value,
    pub detection_video_objects: Vec<Value>,
    pub autotrack_updates: Vec<AutotrackObjSnap>,
    pub autotrack_ends: Vec<String>,
}

struct CachedFrame {
    yuv: Vec<u8>,
    #[allow(dead_code)]
    object_id: String,
}

/// Exact key wrapper for `f64` frame timestamps in `frame_cache`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct TimeKey(u64);

impl TimeKey {
    fn from_f64(t: f64) -> Self {
        Self(t.to_bits())
    }
    fn as_f64(self) -> f64 {
        f64::from_bits(self.0)
    }
}

pub struct CameraState {
    pub name: String,
    pub config: CameraStateConfig,
    pub tracked_objects: BTreeMap<String, TrackedObjectState>,
    pub best_objects: HashMap<String, TrackedObjectState>,
    frame_cache: HashMap<TimeKey, CachedFrame>,
    current_frame: Vec<u8>,
    pub current_frame_time: f64,
    pub motion_boxes: Vec<BoxI>,
    pub regions: Vec<BoxI>,
    pub previous_frame_id: Option<String>,
    last_motion_detected: f64,
    last_frame_shape: (i64, i64),
    pub autotracked_obj_id: Option<String>,
}

impl CameraState {
    pub fn new(name: String, config: CameraStateConfig) -> Self {
        let shape = (config.height, config.width);
        let yuv_len = ((config.width.max(0) * config.height.max(0)) as usize) * 3 / 2;
        Self {
            name,
            config,
            tracked_objects: BTreeMap::new(),
            best_objects: HashMap::new(),
            frame_cache: HashMap::new(),
            current_frame: vec![0u8; yuv_len],
            current_frame_time: 0.0,
            motion_boxes: Vec::new(),
            regions: Vec::new(),
            previous_frame_id: None,
            last_motion_detected: 0.0,
            last_frame_shape: shape,
            autotracked_obj_id: None,
        }
    }

    pub fn update_config(&mut self, config: CameraStateConfig) {
        self.config = config;
        // Refresh thumbnail_attributes on existing objects if attributes_map changed
        for obj in self.tracked_objects.values_mut() {
            obj.thumbnail_attributes = self
                .config
                .attributes_map
                .get(&obj.label)
                .map(|attrs| {
                    attrs
                        .iter()
                        .filter(|a| self.config.non_logo_attributes.iter().any(|n| n == *a))
                        .cloned()
                        .collect()
                })
                .unwrap_or_default();
        }
    }

    pub fn finished(&mut self, obj_id: &str) {
        self.tracked_objects.remove(obj_id);
    }

    pub fn frame_cache_times(&self) -> Vec<f64> {
        let mut times: Vec<f64> = self.frame_cache.keys().map(|k| k.as_f64()).collect();
        times.sort_by(|a, b| a.total_cmp(b));
        times
    }

    fn discard_stale_resolution_state(&mut self, detections: &[DetectionInput]) -> bool {
        let shape = (self.config.height, self.config.width);
        if shape != self.last_frame_shape {
            self.tracked_objects.clear();
            self.motion_boxes.clear();
            self.regions.clear();
            self.last_frame_shape = shape;
        }
        let w = self.config.width;
        let h = self.config.height;
        if w > 0 && h > 0 {
            for det in detections {
                if det.bbox[2] > w || det.bbox[3] > h {
                    return true;
                }
            }
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        frame_name: &str,
        frame_time: f64,
        current_frame: Option<&[u8]>,
        detections: Vec<DetectionInput>,
        motion_boxes: Vec<BoxI>,
        regions: Vec<BoxI>,
        now_ts: Option<f64>,
        write_disk: bool,
    ) -> Option<CameraStateOutputs> {
        if self.discard_stale_resolution_state(&detections) {
            return None;
        }

        let mut out = CameraStateOutputs::default();
        let has_valid_frame = current_frame.is_some();

        let mut det_map: BTreeMap<String, DetectionInput> = BTreeMap::new();
        for d in detections {
            det_map.insert(d.id.clone(), d);
        }

        let prev_ids: HashSet<String> = self.tracked_objects.keys().cloned().collect();
        let curr_ids: HashSet<String> = det_map.keys().cloned().collect();

        let mut new_ids: Vec<String> = curr_ids.difference(&prev_ids).cloned().collect();
        new_ids.sort();
        let mut updated_ids: Vec<String> = curr_ids.intersection(&prev_ids).cloned().collect();
        updated_ids.sort();
        let mut removed_ids: Vec<String> = prev_ids.difference(&curr_ids).cloned().collect();
        removed_ids.sort();

        // 1. New objects
        for id in new_ids {
            let det = det_map.remove(&id).unwrap();
            let mut new_obj = TrackedObjectState::new(self.name.clone(), &self.config, det);
            if let Some(yuv) = current_frame {
                self.frame_cache.insert(
                    TimeKey::from_f64(frame_time),
                    CachedFrame {
                        yuv: yuv.to_vec(),
                        object_id: id.clone(),
                    },
                );
            }
            new_obj.thumbnail_data = Some(ThumbnailData {
                frame_time,
                bbox: new_obj.bbox,
                area: new_obj.area,
                region: new_obj.region,
                score: new_obj.score,
                attributes: new_obj.current_attributes.clone(),
                current_estimated_speed: 0.0,
                velocity_angle: 0.0,
                recognized_license_plate: None,
                recognized_license_plate_score: None,
            });
            let object_type = new_obj.label.clone();

            self.handle_mqtt_snapshot(&new_obj, &object_type, &mut out);

            out.event_updates.push(EventUpdateMsg {
                state: "start",
                camera: self.name.clone(),
                frame_name: frame_name.to_string(),
                obj_json: new_obj.to_json_value(),
                frame_time,
            });

            self.tracked_objects.insert(id, new_obj);
        }

        // 2. Updated objects
        for id in updated_ids {
            let det = det_map.remove(&id).unwrap();
            let flags = {
                let obj = self.tracked_objects.get_mut(&id).unwrap();
                obj.update(&self.config, frame_time, det, has_valid_frame)
            };

            if flags.autotracker_update || flags.significant_change {
                let obj = self.tracked_objects.get(&id).unwrap();
                out.autotrack_updates.push(autotrack_snap(obj));
            }

            if flags.thumb_update
                && let Some(yuv) = current_frame
            {
                let obj = self.tracked_objects.get_mut(&id).unwrap();
                if obj
                    .thumbnail_data
                    .as_ref()
                    .is_some_and(|td| td.frame_time == frame_time)
                {
                    self.frame_cache
                        .entry(TimeKey::from_f64(frame_time))
                        .or_insert_with(|| CachedFrame {
                            yuv: yuv.to_vec(),
                            object_id: id.clone(),
                        });
                }
                obj.last_updated = frame_time;
            }

            let should_publish = {
                let obj = self.tracked_objects.get(&id).unwrap();
                let mut publish_threshold = 5.0;
                if (obj.label == "person"
                    && self.config.face_recognition_min_obj_area > 0
                    && obj.area >= self.config.face_recognition_min_obj_area
                    && obj.sub_label.is_none())
                    || (self.config.lp_objects.iter().any(|l| l == &obj.label)
                        && self.config.lpr_min_obj_area > 0
                        && obj.area >= self.config.lpr_min_obj_area
                        && obj.sub_label.is_none()
                        && obj.recognized_license_plate.is_none())
                {
                    publish_threshold = 1.0;
                }
                (frame_time - obj.last_published > publish_threshold
                    && obj.last_updated > obj.last_published)
                    || flags.significant_change
                    || flags.path_update
            };

            if should_publish {
                let obj = self.tracked_objects.get_mut(&id).unwrap();
                obj.has_snapshot = should_save_snapshot(&self.config, obj);
                obj.has_clip = should_retain_recording(&self.config, obj);
                let after = obj.to_json_value();
                let prev_fp = obj
                    .previous
                    .get("false_positive")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                let before = std::mem::replace(&mut obj.previous, after.clone());
                out.mqtt_events.push(MqttEventMsg {
                    before,
                    after: after.clone(),
                    event_type: if prev_fp { "new" } else { "update" },
                });
                out.event_updates.push(EventUpdateMsg {
                    state: "update",
                    camera: self.name.clone(),
                    frame_name: frame_name.to_string(),
                    obj_json: after,
                    frame_time,
                });
                obj.last_published = frame_time;
            }

            let need_zone_snapshot = {
                let obj = self.tracked_objects.get_mut(&id).unwrap();
                if obj.new_zone_entered && !obj.false_positive {
                    let hit = !self.config.mqtt.required_zones.is_empty()
                        && obj
                            .entered_zones
                            .iter()
                            .any(|z| self.config.mqtt.required_zones.iter().any(|rz| rz == z));
                    obj.new_zone_entered = false;
                    hit
                } else {
                    false
                }
            };
            if need_zone_snapshot {
                let obj = self.tracked_objects.get(&id).unwrap().clone();
                let label = obj.label.clone();
                self.handle_mqtt_snapshot(&obj, &label, &mut out);
            }
        }

        // 3. Removed objects
        for id in removed_ids {
            let needs_end = self
                .tracked_objects
                .get(&id)
                .is_some_and(|o| o.end_time.is_none());
            if needs_end {
                let (has_snap, has_clip, is_fp, after, before) = {
                    let obj = self.tracked_objects.get_mut(&id).unwrap();
                    obj.end_time = Some(frame_time);
                    obj.has_snapshot = should_save_snapshot(&self.config, obj);
                    obj.has_clip = should_retain_recording(&self.config, obj);
                    (
                        obj.has_snapshot,
                        obj.has_clip,
                        obj.false_positive,
                        obj.to_json_value(),
                        obj.previous.clone(),
                    )
                };

                if write_disk && let Some(obj) = self.tracked_objects.get(&id) {
                    if has_snap || has_clip {
                        self.write_thumbnail_to_disk(obj);
                    }
                    if has_snap {
                        self.write_snapshot_to_disk(obj);
                    }
                }

                if !is_fp {
                    out.mqtt_events.push(MqttEventMsg {
                        before,
                        after: after.clone(),
                        event_type: "end",
                    });
                    out.autotrack_ends.push(id.clone());
                }

                out.event_updates.push(EventUpdateMsg {
                    state: "end",
                    camera: self.name.clone(),
                    frame_name: frame_name.to_string(),
                    obj_json: after,
                    frame_time,
                });
            }
        }

        // 4. Camera activity & best_objects
        let now = now_ts.unwrap_or_else(unix_now);
        let mut activity_objects: Vec<Value> = Vec::new();
        let mut best_candidates: Vec<(String, TrackedObjectState)> = Vec::new();

        for obj in self.tracked_objects.values() {
            let object_type = obj.label.clone();
            let active = obj.is_active(&self.config);

            if !obj.false_positive {
                let mut label = object_type.clone();
                let mut sub_label: Option<String> = None;

                if let Some((sl, _)) = &obj.sub_label {
                    if self.config.all_attributes.iter().any(|a| a == sl) {
                        label = sl.clone();
                    } else {
                        label = format!("{object_type}-verified");
                        sub_label = Some(sl.clone());
                    }
                }

                activity_objects.push(json!({
                    "id": obj.id,
                    "label": label,
                    "stationary": !active,
                    "area": obj.area,
                    "ratio": obj.ratio,
                    "score": obj.score,
                    "sub_label": sub_label,
                    "current_zones": obj.current_zones,
                }));
            }

            if current_frame.is_none()
                || obj.thumbnail_data.is_none()
                || obj.false_positive
                || obj
                    .thumbnail_data
                    .as_ref()
                    .is_none_or(|td| td.frame_time != frame_time)
            {
                continue;
            }

            let update_best = match self.best_objects.get(&object_type) {
                Some(current_best) => {
                    let cur_td = current_best.thumbnail_data.as_ref();
                    let new_td = obj.thumbnail_data.as_ref();
                    match (cur_td, new_td) {
                        (Some(c), Some(n)) => {
                            is_better_thumbnail(
                                &obj.thumbnail_attributes,
                                c.bbox,
                                c.score,
                                c.area,
                                &c.attributes,
                                n.bbox,
                                n.score,
                                n.area,
                                &n.attributes,
                                self.config.height,
                                self.config.width,
                            ) || (now - c.frame_time) > self.config.best_image_timeout
                        }
                        _ => false,
                    }
                }
                None => true,
            };

            if update_best {
                best_candidates.push((object_type, obj.clone()));
            }
        }

        for (object_type, candidate) in best_candidates {
            self.handle_mqtt_snapshot(&candidate, &object_type, &mut out);
        }

        out.camera_activity = json!({
            "motion": !motion_boxes.is_empty(),
            "objects": activity_objects,
        });

        // 5. Prune frame_cache
        let mut keep: HashSet<TimeKey> = HashSet::new();
        for obj in self.tracked_objects.values() {
            if let Some(td) = &obj.thumbnail_data {
                keep.insert(TimeKey::from_f64(td.frame_time));
            }
        }
        for obj in self.best_objects.values() {
            if let Some(td) = &obj.thumbnail_data {
                keep.insert(TimeKey::from_f64(td.frame_time));
            }
        }
        self.frame_cache.retain(|k, _| keep.contains(k));

        // 6. Commit current frame state & motion MQTT state
        out.mqtt_motion = self.update_mqtt_motion(frame_time, &motion_boxes);
        out.detection_video_objects = self
            .tracked_objects
            .values()
            .map(TrackedObjectState::to_json_value)
            .collect();

        self.motion_boxes = motion_boxes;
        self.regions = regions;
        if let Some(yuv) = current_frame {
            self.current_frame_time = frame_time;
            self.current_frame.clear();
            self.current_frame.extend_from_slice(yuv);
        }
        self.previous_frame_id = Some(frame_name.to_string());

        Some(out)
    }

    fn update_mqtt_motion(
        &mut self,
        frame_time: f64,
        motion_boxes: &[BoxI],
    ) -> Option<&'static str> {
        if !motion_boxes.is_empty() {
            if self.last_motion_detected == 0.0 {
                self.last_motion_detected = frame_time;
                return Some("ON");
            }
            self.last_motion_detected = frame_time;
            return None;
        }
        if self.last_motion_detected > 0.0
            && (frame_time - self.last_motion_detected) >= self.config.motion_mqtt_off_delay
        {
            self.last_motion_detected = 0.0;
            return Some("OFF");
        }
        None
    }

    fn handle_mqtt_snapshot(
        &mut self,
        obj: &TrackedObjectState,
        object_type: &str,
        out: &mut CameraStateOutputs,
    ) {
        if !self.config.mqtt.enabled || !should_mqtt_snapshot(&self.config, obj) {
            self.best_objects.remove(object_type);
            return;
        }

        let Some((jpg_bytes, _)) = self.get_object_img_bytes(
            obj,
            "jpg",
            self.config.mqtt.timestamp,
            self.config.mqtt.bounding_box,
            self.config.mqtt.crop,
            Some(self.config.mqtt.height),
            Some(self.config.mqtt.quality),
        ) else {
            self.best_objects.remove(object_type);
            return;
        };

        out.mqtt_snapshots.push(MqttSnapshotMsg {
            topic: format!("{}/{}/snapshot", self.name, obj.label),
            jpg_bytes: jpg_bytes.clone(),
        });

        if let Some((sl, _)) = &obj.sub_label
            && self.config.all_attribute_logos.iter().any(|l| l == sl)
        {
            out.mqtt_snapshots.push(MqttSnapshotMsg {
                topic: format!("{}/{}/snapshot", self.name, sl),
                jpg_bytes,
            });
        }

        self.best_objects
            .insert(object_type.to_string(), obj.clone());
    }

    pub fn force_end_all_events(&mut self, write_disk: bool) -> CameraStateOutputs {
        let mut out = CameraStateOutputs::default();
        let frame_name = self
            .previous_frame_id
            .clone()
            .unwrap_or_else(|| format!("{}_frame0", self.name));
        let frame_time = self.current_frame_time;
        let ids: Vec<String> = self.tracked_objects.keys().cloned().collect();

        for id in ids {
            let needs_end = self
                .tracked_objects
                .get(&id)
                .is_some_and(|o| o.end_time.is_none());
            if !needs_end {
                continue;
            }
            let (has_snap, has_clip, is_fp, after, before) = {
                let obj = self.tracked_objects.get_mut(&id).unwrap();
                obj.end_time = Some(frame_time);
                obj.has_snapshot = should_save_snapshot(&self.config, obj);
                obj.has_clip = should_retain_recording(&self.config, obj);
                (
                    obj.has_snapshot,
                    obj.has_clip,
                    obj.false_positive,
                    obj.to_json_value(),
                    obj.previous.clone(),
                )
            };
            if write_disk && let Some(obj) = self.tracked_objects.get(&id) {
                if has_snap || has_clip {
                    self.write_thumbnail_to_disk(obj);
                }
                if has_snap {
                    self.write_snapshot_to_disk(obj);
                }
            }
            if !is_fp {
                out.mqtt_events.push(MqttEventMsg {
                    before,
                    after: after.clone(),
                    event_type: "end",
                });
                out.autotrack_ends.push(id.clone());
            }
            out.event_updates.push(EventUpdateMsg {
                state: "end",
                camera: self.name.clone(),
                frame_name: frame_name.clone(),
                obj_json: after,
                frame_time,
            });
        }

        out.camera_activity = json!({
            "enabled": false,
            "motion": 0,
            "objects": [],
        });
        out
    }

    pub fn shutdown(&self) {
        for obj in self.tracked_objects.values() {
            if obj.end_time.is_none() {
                self.write_thumbnail_to_disk(obj);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn get_object_img_bytes(
        &self,
        obj: &TrackedObjectState,
        ext: &str,
        timestamp: bool,
        bounding_box: bool,
        crop: bool,
        height: Option<u32>,
        quality: Option<u8>,
    ) -> Option<(Vec<u8>, f64)> {
        let td = obj.thumbnail_data.as_ref()?;
        let cached = self.frame_cache.get(&TimeKey::from_f64(td.frame_time))?;
        let w = self.config.width.max(1) as usize;
        let h = self.config.height.max(1) as usize;
        if cached.yuv.len() < w * h * 3 / 2 {
            return None;
        }
        let bgr = yuv420_to_rgb(&cached.yuv, w, h, ColorOrder::Bgr);
        let bytes = render_snapshot_bytes(
            &bgr,
            td.frame_time,
            ext,
            timestamp,
            bounding_box,
            crop,
            height,
            quality,
            &obj.label,
            Some(td.bbox),
            Some(td.score),
            Some(td.area),
            &td.attributes,
            self.config.color_for(&obj.label),
            Some(&self.config.timestamp_style),
            td.current_estimated_speed,
        )?;
        Some((bytes, td.frame_time))
    }

    pub fn get_object_thumbnail(&self, obj: &TrackedObjectState, ext: &str) -> Option<Vec<u8>> {
        self.get_object_img_bytes(obj, ext, false, false, true, Some(175), None)
            .map(|(b, _)| b)
            .or_else(|| blank_thumbnail_bytes(ext))
    }

    pub fn get_object_clean_webp(&self, obj: &TrackedObjectState) -> Option<Vec<u8>> {
        self.get_object_img_bytes(
            obj,
            "webp",
            false,
            false,
            false,
            None,
            Some(self.config.snapshots.quality),
        )
        .map(|(b, _)| b)
    }

    pub fn write_snapshot_to_disk(&self, obj: &TrackedObjectState) {
        if self.config.is_replay {
            return;
        }
        let Some(webp) = self.get_object_clean_webp(obj) else {
            return;
        };
        let path = self
            .config
            .clips_dir
            .join(format!("{}-{}-clean.webp", self.name, obj.id));
        if let Err(e) = atomic_write_file(&path, &webp) {
            warning!("Failed writing clean snapshot {}: {e}", path.display());
        }
    }

    pub fn write_thumbnail_to_disk(&self, obj: &TrackedObjectState) {
        if self.name.is_empty() || self.config.is_replay {
            return;
        }
        let Some(thumb) = self.get_object_thumbnail(obj, "webp") else {
            return;
        };
        let path = self
            .config
            .thumb_dir
            .join(&self.name)
            .join(format!("{}.webp", obj.id));
        if let Err(e) = atomic_write_file(&path, &thumb) {
            warning!("Failed writing thumbnail {}: {e}", path.display());
        }
    }

    pub fn get_current_frame(&self, draw_options: &DrawOptions) -> Image {
        let objs: Vec<&TrackedObjectState> = self.tracked_objects.values().collect();
        render_current_frame(
            &self.current_frame,
            &self.config,
            self.current_frame_time,
            &objs,
            &self.motion_boxes,
            &self.regions,
            draw_options,
            self.autotracked_obj_id.as_deref(),
        )
    }

    pub fn save_manual_event_image(&self, bgr_override: Option<&Image>, event_id: &str) {
        let img = match bgr_override {
            Some(f) => f.clone(),
            None => self.get_current_frame(&DrawOptions::default()),
        };

        if let Ok(webp) = encode_bgr_image(&img, "webp", Some(80)) {
            let snap_path = self
                .config
                .clips_dir
                .join(format!("{}-{}-clean.webp", self.name, event_id));
            if let Err(e) = atomic_write_file(&snap_path, &webp) {
                warning!(
                    "Failed writing manual snapshot {}: {e}",
                    snap_path.display()
                );
            }
        }

        let thumb_h = 175usize.min(img.height.max(1));
        let thumb_w = ((thumb_h * img.width.max(1)) / img.height.max(1)).max(1);
        let thumb = resize(&img, thumb_w, thumb_h, Interpolation::Area);
        if let Ok(thumb_bytes) = encode_bgr_image(&thumb, "webp", Some(60)) {
            let thumb_path = self
                .config
                .thumb_dir
                .join(&self.name)
                .join(format!("{event_id}.webp"));
            if let Err(e) = atomic_write_file(&thumb_path, &thumb_bytes) {
                warning!(
                    "Failed writing manual thumbnail {}: {e}",
                    thumb_path.display()
                );
            }
        }
    }
}

fn autotrack_snap(obj: &TrackedObjectState) -> AutotrackObjSnap {
    let prev_fp = obj
        .previous
        .get("false_positive")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    AutotrackObjSnap {
        id: obj.id.clone(),
        label: obj.label.clone(),
        bbox: obj.bbox,
        centroid: obj.centroid,
        region: obj.region,
        frame_time: obj.frame_time,
        estimate_velocity: obj.estimate_velocity,
        entered_zones: obj.entered_zones.clone(),
        false_positive: obj.false_positive,
        prev_false_positive: prev_fp,
        active: obj.active,
    }
}

fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}
