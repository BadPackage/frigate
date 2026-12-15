use std::collections::{BTreeMap, HashMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::config::{CameraStateConfig, ZoneFilterConfig};
use super::geometry::{
    Severity, calculate_real_world_speed, get_review_severity, is_better_thumbnail,
    point_in_polygon, sanitize_float,
};
use crate::track::BoxI;
use crate::track::camera::Attribute;

const EXTENDED_LOITERING_OBJECTS: &[&str] = &["person"];
const LOGO_ELIGIBLE_LABELS: &[&str] = &["car", "motorcycle", "package", "person"];

#[derive(Debug, Clone)]
pub struct DetectionInput {
    pub id: String,
    pub label: String,
    pub score: f64,
    pub bbox: BoxI,
    pub area: i64,
    pub ratio: f64,
    pub region: BoxI,
    pub frame_time: f64,
    pub centroid: [i64; 2],
    pub estimate: BoxI,
    pub estimate_velocity: [f64; 4],
    pub start_time: f64,
    pub motionless_count: i64,
    pub position_changes: i64,
    pub score_history: Vec<f64>,
    pub attributes: Vec<Attribute>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThumbnailData {
    pub frame_time: f64,
    #[serde(rename = "box")]
    pub bbox: BoxI,
    pub area: i64,
    pub region: BoxI,
    pub score: f64,
    pub attributes: Vec<Attribute>,
    pub current_estimated_speed: f64,
    pub velocity_angle: f64,
    pub recognized_license_plate: Option<(String, f64)>,
    pub recognized_license_plate_score: Option<f64>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct UpdateFlags {
    pub thumb_update: bool,
    pub significant_change: bool,
    pub path_update: bool,
    pub autotracker_update: bool,
}

#[derive(Debug, Clone)]
pub struct TrackedObjectState {
    pub camera_name: String,
    pub id: String,
    pub label: String,
    pub frame_time: f64,
    pub start_time: f64,
    pub end_time: Option<f64>,
    pub score: f64,
    pub bbox: BoxI,
    pub area: i64,
    pub ratio: f64,
    pub region: BoxI,
    pub centroid: [i64; 2],
    pub estimate: BoxI,
    pub estimate_velocity: [f64; 4],
    pub motionless_count: i64,
    pub position_changes: i64,
    pub current_attributes: Vec<Attribute>,

    pub sub_label: Option<(String, Option<f64>)>,
    pub recognized_license_plate: Option<(String, f64)>,
    pub recognized_license_plate_score: Option<f64>,
    /// Extra dynamic fields added via `event_metadata/attribute` (e.g. custom classification).
    pub extra_fields: Map<String, Value>,

    pub score_history: Vec<f64>,
    pub computed_score: f64,
    pub top_score: f64,
    pub false_positive: bool,
    pub active: bool,
    pub max_severity: Option<Severity>,
    pub has_clip: bool,
    pub has_snapshot: bool,

    pub zone_presence: HashMap<String, i64>,
    pub zone_loitering: HashMap<String, i64>,
    pub current_zones: Vec<String>,
    pub entered_zones: Vec<String>,
    pub new_zone_entered: bool,
    pub pending_loitering: bool,

    pub attributes: BTreeMap<String, f64>,
    pub thumbnail_attributes: Vec<String>,
    pub thumbnail_data: Option<ThumbnailData>,

    pub last_updated: f64,
    pub last_published: f64,

    pub speed_history: Vec<f64>,
    pub current_estimated_speed: f64,
    pub average_estimated_speed: f64,
    pub velocity_angle: f64,
    pub path_data: Vec<([f64; 2], f64)>,

    pub previous: Value,
}

impl TrackedObjectState {
    pub fn new(camera_name: String, cfg: &CameraStateConfig, input: DetectionInput) -> Self {
        let thumbnail_attributes = cfg
            .attributes_map
            .get(&input.label)
            .map(|attrs| {
                attrs
                    .iter()
                    .filter(|a| cfg.non_logo_attributes.iter().any(|n| n == *a))
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();

        let mut obj = Self {
            camera_name,
            id: input.id,
            label: input.label,
            frame_time: input.frame_time,
            start_time: input.start_time,
            end_time: None,
            score: input.score,
            bbox: input.bbox,
            area: input.area,
            ratio: input.ratio,
            region: input.region,
            centroid: input.centroid,
            estimate: input.estimate,
            estimate_velocity: input.estimate_velocity,
            motionless_count: input.motionless_count,
            position_changes: input.position_changes,
            current_attributes: input.attributes,
            sub_label: None,
            recognized_license_plate: None,
            recognized_license_plate_score: None,
            extra_fields: Map::new(),
            score_history: input.score_history,
            computed_score: 0.0,
            top_score: 0.0,
            false_positive: true,
            active: true,
            max_severity: None,
            has_clip: false,
            has_snapshot: false,
            zone_presence: HashMap::new(),
            zone_loitering: HashMap::new(),
            current_zones: Vec::new(),
            entered_zones: Vec::new(),
            new_zone_entered: false,
            pending_loitering: false,
            attributes: BTreeMap::new(),
            thumbnail_attributes,
            thumbnail_data: None,
            last_updated: 0.0,
            last_published: 0.0,
            speed_history: Vec::new(),
            current_estimated_speed: 0.0,
            average_estimated_speed: 0.0,
            velocity_angle: 0.0,
            path_data: Vec::new(),
            previous: Value::Null,
        };
        obj.previous = obj.to_json_value();
        obj
    }

    pub fn compute_score(&self) -> f64 {
        if self.score_history.is_empty() {
            return 0.0;
        }
        let mut sorted = self.score_history.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let n = sorted.len();
        if n % 2 == 1 {
            sorted[n / 2]
        } else {
            (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
        }
    }

    pub fn is_stationary(&self, cfg: &CameraStateConfig) -> bool {
        self.motionless_count > cfg.effective_stationary_threshold()
    }

    pub fn is_active(&self, cfg: &CameraStateConfig) -> bool {
        !self.is_stationary(cfg)
    }

    fn is_false_positive(&self, cfg: &CameraStateConfig) -> bool {
        if !self.false_positive {
            return false;
        }
        self.computed_score < cfg.threshold_for(&self.label)
    }

    fn zone_filtered(&self, filters: &HashMap<String, ZoneFilterConfig>) -> bool {
        let Some(f) = filters.get(&self.label) else {
            return false;
        };
        if f.min_area > self.area {
            return true;
        }
        if f.max_area < self.area {
            return true;
        }
        if f.threshold > self.computed_score {
            return true;
        }
        if f.min_ratio > self.ratio {
            return true;
        }
        if f.max_ratio < self.ratio {
            return true;
        }
        false
    }

    pub fn update(
        &mut self,
        cfg: &CameraStateConfig,
        current_frame_time: f64,
        input: DetectionInput,
        has_valid_frame: bool,
    ) -> UpdateFlags {
        let mut flags = UpdateFlags::default();

        if input.frame_time != current_frame_time {
            self.score_history.push(0.0);
        } else {
            self.score_history.push(input.score);
        }

        if self.score_history.len() > 10 {
            let drain = self.score_history.len() - 10;
            self.score_history.drain(..drain);
        }

        self.computed_score = self.compute_score();
        if self.computed_score > self.top_score {
            self.top_score = self.computed_score;
        }
        self.false_positive = self.is_false_positive(cfg);
        self.active = self.is_active(cfg);

        if !self.false_positive && has_valid_frame {
            let better = match &self.thumbnail_data {
                None => true,
                Some(cur) => is_better_thumbnail(
                    &self.thumbnail_attributes,
                    cur.bbox,
                    cur.score,
                    cur.area,
                    &cur.attributes,
                    input.bbox,
                    input.score,
                    input.area,
                    &input.attributes,
                    cfg.height,
                    cfg.width,
                ),
            };
            if better && input.frame_time == current_frame_time {
                self.thumbnail_data = Some(ThumbnailData {
                    frame_time: input.frame_time,
                    bbox: input.bbox,
                    area: input.area,
                    region: input.region,
                    score: input.score,
                    attributes: input.attributes.clone(),
                    current_estimated_speed: self.current_estimated_speed,
                    velocity_angle: self.velocity_angle,
                    recognized_license_plate: self.recognized_license_plate.clone(),
                    recognized_license_plate_score: self.recognized_license_plate_score,
                });
                flags.thumb_update = true;
            }
        }

        // Check zones (matching exact Python evaluation order and pre-update field reads)
        let mut current_zones: Vec<String> = Vec::new();
        let bottom_center = [input.centroid[0], input.bbox[3]];
        let detected = input.frame_time == current_frame_time;
        let mut in_loitering_zone = false;
        let mut in_speed_zone = false;

        for (name, zone) in &cfg.zones {
            if !zone.enabled {
                continue;
            }
            if !zone.objects.is_empty() && !zone.objects.iter().any(|o| o == &input.label) {
                continue;
            }

            let zone_score = self.zone_presence.get(name).copied().unwrap_or(0) + 1;

            if point_in_polygon(&zone.contour, bottom_center) {
                let already_in = self.current_zones.iter().any(|z| z == name);
                if already_in || !self.zone_filtered(&zone.filters) {
                    if !zone.distances.is_empty()
                        && input.frame_time == current_frame_time
                        && self.active
                    {
                        let (raw_speed, raw_angle) = calculate_real_world_speed(
                            &zone.contour,
                            &zone.distances,
                            self.estimate_velocity,
                            bottom_center,
                            cfg.detect_fps,
                        );
                        let speed_magnitude = sanitize_float(raw_speed);
                        self.velocity_angle = sanitize_float(raw_angle);

                        if cfg.unit_system == "metric" {
                            self.current_estimated_speed = speed_magnitude * 3.6;
                        } else {
                            self.current_estimated_speed = speed_magnitude * 0.681818;
                        }

                        self.speed_history.push(self.current_estimated_speed);
                        if self.speed_history.len() > 10 {
                            let drain = self.speed_history.len() - 10;
                            self.speed_history.drain(..drain);
                        }
                        self.average_estimated_speed = self.speed_history.iter().sum::<f64>()
                            / (self.speed_history.len() as f64);

                        if zone.speed_threshold.is_none()
                            || zone
                                .speed_threshold
                                .is_some_and(|t| self.average_estimated_speed > t)
                        {
                            in_speed_zone = true;
                        }
                    }

                    if zone_score >= zone.inertia {
                        if !zone.distances.is_empty() && !in_speed_zone {
                            continue;
                        }

                        if EXTENDED_LOITERING_OBJECTS.contains(&self.label.as_str())
                            && zone.loitering_time > 0.0
                        {
                            in_loitering_zone = true;
                        }

                        let loitering_score =
                            self.zone_loitering.get(name).copied().unwrap_or(0) + 1;
                        let loiter_frames = zone.loitering_time * cfg.detect_fps;

                        if (loitering_score as f64) >= loiter_frames && (detected || already_in) {
                            current_zones.push(name.clone());
                            if !self.entered_zones.iter().any(|z| z == name) {
                                self.entered_zones.push(name.clone());
                                self.new_zone_entered = true;
                            }
                        } else {
                            self.zone_loitering.insert(name.clone(), loitering_score);
                            if zone.loitering_time > 0.0 {
                                in_loitering_zone = true;
                            }
                        }
                    } else {
                        self.zone_presence.insert(name.clone(), zone_score);
                    }
                }
            } else if zone_score > 0 && zone_score < zone.inertia {
                self.zone_presence.insert(name.clone(), zone_score - 1);
            }

            if !zone.distances.is_empty() && !current_zones.iter().any(|z| z == name) {
                self.current_estimated_speed = 0.0;
            }
        }

        self.pending_loitering = in_loitering_zone;

        // Maintain attributes (keep highest score per attribute label)
        for attr in &input.attributes {
            let entry = self.attributes.entry(attr.label.clone()).or_insert(0.0);
            if *entry < attr.score {
                *entry = attr.score;
            }
        }

        // Populate sub_label with highest scoring logo
        if LOGO_ELIGIBLE_LABELS.contains(&self.label.as_str()) {
            let mut best_logo: Option<(&str, f64)> = None;
            for logo in &cfg.all_attribute_logos {
                if let Some(&score) = self.attributes.get(logo)
                    && best_logo.is_none_or(|(_, best)| score > best)
                {
                    best_logo = Some((logo.as_str(), score));
                }
            }
            if let Some((max_logo, logo_score)) = best_logo {
                let can_set = match &self.sub_label {
                    None => true,
                    Some((cur, _)) => cur == max_logo,
                };
                if can_set {
                    self.sub_label = Some((max_logo.to_string(), Some(logo_score)));
                }
            }
        }

        // Check for significant change (uses pre-update obj_data fields, matching Python)
        if !self.false_positive {
            let prev_zone_set: HashSet<&str> =
                self.current_zones.iter().map(String::as_str).collect();
            let curr_zone_set: HashSet<&str> = current_zones.iter().map(String::as_str).collect();
            if prev_zone_set != curr_zone_set {
                flags.significant_change = true;
            }

            if self.position_changes != input.position_changes {
                flags.significant_change = true;
            }

            let prev_attr_labels: HashSet<&str> = self
                .current_attributes
                .iter()
                .map(|a| a.label.as_str())
                .collect();
            if input
                .attributes
                .iter()
                .any(|a| !prev_attr_labels.contains(a.label.as_str()))
            {
                flags.significant_change = true;
            }

            let prev_active = self
                .previous
                .get("active")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            if prev_active != self.active {
                flags.significant_change = true;
            }

            let prev_ft = self
                .previous
                .get("frame_time")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            if self.frame_time - prev_ft > 60.0 {
                flags.significant_change = true;
            }

            if self.frame_time - prev_ft >= (1.0 / 3.0) {
                flags.autotracker_update = true;
            }

            if cfg.width > 0 && cfg.height > 0 {
                let w = cfg.width as f64;
                let h = cfg.height as f64;
                let bc = [
                    round4((input.centroid[0] as f64) / w),
                    round4((input.bbox[3] as f64) / h),
                ];
                let threshold = 0.05 * (w * w + h * h).sqrt() / w.max(h);
                if self.path_data.is_empty() {
                    self.path_data.push((bc, input.frame_time));
                    flags.path_update = true;
                } else {
                    let last = self.path_data.last().unwrap().0;
                    let dx = bc[0] - last[0];
                    let dy = bc[1] - last[1];
                    let dist = (dx * dx + dy * dy).sqrt();
                    if dist >= threshold || self.path_data.len() == 1 {
                        self.path_data.push((bc, input.frame_time));
                        flags.path_update = true;
                    }
                }
            }
        }

        // Apply incoming detection update (`self.obj_data.update(obj_data)`)
        self.id = input.id;
        self.label = input.label;
        self.frame_time = input.frame_time;
        self.start_time = input.start_time;
        self.score = input.score;
        self.bbox = input.bbox;
        self.area = input.area;
        self.ratio = input.ratio;
        self.region = input.region;
        self.centroid = input.centroid;
        self.estimate = input.estimate;
        self.estimate_velocity = input.estimate_velocity;
        self.motionless_count = input.motionless_count;
        self.position_changes = input.position_changes;
        self.current_attributes = input.attributes;
        self.current_zones = current_zones;

        let severity = get_review_severity(
            &cfg.review,
            cfg.effective_stationary_threshold(),
            &self.label,
            &self.current_zones,
            self.false_positive,
            detected,
            self.position_changes,
            self.motionless_count,
            self.pending_loitering,
        );
        if severity != self.max_severity
            && (severity == Some(Severity::Alert)
                || (severity == Some(Severity::Detection) && self.max_severity.is_none()))
        {
            self.max_severity = severity;
            flags.significant_change = true;
        }

        flags
    }

    pub fn set_sub_label(&mut self, sub_label: Option<String>, score: Option<f64>) {
        self.sub_label = sub_label.map(|s| (s, score));
    }

    pub fn set_attribute(&mut self, field_name: &str, field_value: Value, score: Option<f64>) {
        if field_name == "recognized_license_plate" {
            if let Some(plate) = field_value.as_str() {
                let s = score.unwrap_or(0.0);
                self.recognized_license_plate = Some((plate.to_string(), s));
                self.recognized_license_plate_score = score;
            } else if field_value.is_null() {
                self.recognized_license_plate = None;
                self.recognized_license_plate_score = None;
            }
            return;
        }
        if let Some(s) = score {
            self.extra_fields
                .insert(field_name.to_string(), json!([field_value, s]));
        } else {
            self.extra_fields
                .insert(field_name.to_string(), field_value);
        }
    }

    pub fn to_json_value(&self) -> Value {
        let sub_label_val = match &self.sub_label {
            None => Value::Null,
            Some((lbl, score)) => json!([lbl, score]),
        };
        let plate_val = match &self.recognized_license_plate {
            None => Value::Null,
            Some((plate, score)) => json!([plate, score]),
        };
        let snapshot_val = match &self.thumbnail_data {
            None => Value::Null,
            Some(td) => serde_json::to_value(td).unwrap_or(Value::Null),
        };
        let max_sev_val = match self.max_severity {
            None => Value::Null,
            Some(Severity::Alert) => Value::String("alert".to_string()),
            Some(Severity::Detection) => Value::String("detection".to_string()),
        };

        let mut map = Map::new();
        map.insert("id".to_string(), json!(self.id));
        map.insert("camera".to_string(), json!(self.camera_name));
        map.insert("frame_time".to_string(), json!(self.frame_time));
        map.insert("snapshot".to_string(), snapshot_val);
        map.insert("snapshot_clean".to_string(), json!(true));
        map.insert("label".to_string(), json!(self.label));
        map.insert("sub_label".to_string(), sub_label_val);
        map.insert("top_score".to_string(), json!(self.top_score));
        map.insert("false_positive".to_string(), json!(self.false_positive));
        map.insert("start_time".to_string(), json!(self.start_time));
        map.insert("end_time".to_string(), json!(self.end_time));
        map.insert("score".to_string(), json!(self.score));
        map.insert("computed_score".to_string(), json!(self.computed_score));
        map.insert("box".to_string(), json!(self.bbox));
        map.insert("area".to_string(), json!(self.area));
        map.insert("ratio".to_string(), json!(self.ratio));
        map.insert("region".to_string(), json!(self.region));
        map.insert("active".to_string(), json!(self.active));
        map.insert("stationary".to_string(), json!(!self.active));
        map.insert("motionless_count".to_string(), json!(self.motionless_count));
        map.insert("position_changes".to_string(), json!(self.position_changes));
        map.insert("current_zones".to_string(), json!(self.current_zones));
        map.insert("entered_zones".to_string(), json!(self.entered_zones));
        map.insert("has_clip".to_string(), json!(self.has_clip));
        map.insert("has_snapshot".to_string(), json!(self.has_snapshot));
        map.insert("attributes".to_string(), json!(self.attributes));
        map.insert(
            "current_attributes".to_string(),
            json!(self.current_attributes),
        );
        map.insert(
            "pending_loitering".to_string(),
            json!(self.pending_loitering),
        );
        map.insert("max_severity".to_string(), max_sev_val);
        map.insert(
            "current_estimated_speed".to_string(),
            json!(self.current_estimated_speed),
        );
        map.insert(
            "average_estimated_speed".to_string(),
            json!(self.average_estimated_speed),
        );
        map.insert("velocity_angle".to_string(), json!(self.velocity_angle));
        map.insert("path_data".to_string(), json!(self.path_data));
        map.insert("recognized_license_plate".to_string(), plate_val);

        for (k, v) in &self.extra_fields {
            if !map.contains_key(k) {
                map.insert(k.clone(), v.clone());
            }
        }

        Value::Object(map)
    }
}

fn round4(val: f64) -> f64 {
    (val * 10_000.0).round_ties_even() / 10_000.0
}

pub fn should_save_snapshot(cfg: &CameraStateConfig, obj: &TrackedObjectState) -> bool {
    if obj.false_positive {
        return false;
    }
    if !cfg.snapshots.enabled {
        return false;
    }
    if obj.position_changes == 0 {
        return false;
    }
    if !cfg.snapshots.required_zones.is_empty()
        && !obj
            .entered_zones
            .iter()
            .any(|z| cfg.snapshots.required_zones.iter().any(|rz| rz == z))
    {
        return false;
    }
    true
}

pub fn should_retain_recording(cfg: &CameraStateConfig, obj: &TrackedObjectState) -> bool {
    if obj.false_positive {
        return false;
    }
    if !cfg.record_enabled {
        return false;
    }
    if obj.position_changes == 0 {
        return false;
    }
    if obj.max_severity.is_none() {
        return false;
    }
    true
}

pub fn should_mqtt_snapshot(cfg: &CameraStateConfig, obj: &TrackedObjectState) -> bool {
    if obj.is_stationary(cfg) {
        return false;
    }
    if !cfg.mqtt.required_zones.is_empty()
        && !obj
            .entered_zones
            .iter()
            .any(|z| cfg.mqtt.required_zones.iter().any(|rz| rz == z))
    {
        return false;
    }
    true
}
