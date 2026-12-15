//! PTZ autotracker motion, velocity validation, target-box prediction, and
//! pan/tilt/zoom math (ported from `frigate/ptz/autotrack.py`).
//!
//! ONVIF SOAP/HTTP execution and startup calibration remain in Python until
//! Step 1.5; this module computes exact move decisions right next to the
//! tracked object state and reads live PTZ timestamps/zoom levels from the
//! shared `/dev/shm/frigate_ptz_{camera}` mmap.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use super::camera_state::AutotrackObjSnap;
use super::config::CameraStateConfig;
use crate::track::BoxI;
use crate::track::numeric::percentile;
use crate::track::regions::iou;

pub const AUTOTRACKING_MAX_AREA_RATIO: f64 = 0.6;
pub const AUTOTRACKING_ZOOM_OUT_HYSTERESIS: f64 = 1.1;
pub const AUTOTRACKING_ZOOM_IN_HYSTERESIS: f64 = 0.95;
pub const AUTOTRACKING_ZOOM_EDGE_THRESHOLD: f64 = 0.05;

pub fn calculate_max_target_box(zoom_factor: f64) -> f64 {
    AUTOTRACKING_MAX_AREA_RATIO.powf(1.0 / zoom_factor)
}

pub fn ptz_moving_at_frame_time(frame_time: f64, ptz_start_time: f64, ptz_stop_time: f64) -> bool {
    (ptz_start_time != 0.0 && frame_time > ptz_start_time)
        && (ptz_stop_time == 0.0 || (ptz_start_time <= frame_time && frame_time <= ptz_stop_time))
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PtzMetricsSnapshot {
    pub start_time: f64,
    pub stop_time: f64,
    pub zoom_level: f64,
    pub min_zoom: f64,
    pub max_zoom: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PtzRuntimeStatus {
    pub initialized: bool,
    pub calibrating: bool,
    #[serde(default)]
    pub intercept: Option<f64>,
    #[serde(default)]
    pub move_coefficients: Vec<f64>,
    #[serde(default)]
    pub zoom_time: f64,
}

impl Default for PtzRuntimeStatus {
    fn default() -> Self {
        Self {
            initialized: false,
            calibrating: false,
            intercept: None,
            move_coefficients: Vec::new(),
            zoom_time: 0.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PtzMoveCommand {
    pub frame_time: f64,
    pub pan: f64,
    pub tilt: f64,
    pub zoom: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PtzAction {
    /// Ask Python `PtzAutoTracker` to run `_autotracker_setup` if not initialized yet.
    InitRequest,
    /// Publish `{camera}/ptz_autotracker/active` = `"ON"` and start tracking `object_id`.
    Active { object_id: String },
    /// Enqueue a PTZ move.
    Move(PtzMoveCommand),
    /// Active tracked object ended.
    End { object_id: String },
}

#[derive(Debug, Clone)]
struct HistoryEntry {
    frame_time: f64,
    bbox: BoxI,
    region: BoxI,
}

#[derive(Debug, Clone, Default)]
pub struct TrackedObjectMetrics {
    pub target_box: Option<f64>,
    pub original_target_box: Option<f64>,
    pub valid_velocity: bool,
    pub velocity: [f64; 4],
    pub distance: f64,
    pub below_distance_threshold: bool,
}

#[derive(Debug, Clone)]
pub struct PtzTrackerMath {
    pub runtime: PtzRuntimeStatus,
    pub tracked_object_id: Option<String>,
    history: VecDeque<HistoryEntry>,
    history_maxlen: usize,
    pub metrics: TrackedObjectMetrics,
}

impl PtzTrackerMath {
    pub fn new(detect_fps: f64) -> Self {
        let maxlen = (detect_fps * 1.5).round().max(1.0) as usize;
        Self {
            runtime: PtzRuntimeStatus::default(),
            tracked_object_id: None,
            history: VecDeque::with_capacity(maxlen),
            history_maxlen: maxlen,
            metrics: TrackedObjectMetrics::default(),
        }
    }

    pub fn update_fps(&mut self, detect_fps: f64) {
        let maxlen = (detect_fps * 1.5).round().max(1.0) as usize;
        self.history_maxlen = maxlen;
        while self.history.len() > maxlen {
            self.history.pop_front();
        }
    }

    pub fn apply_weights_from_config(&mut self, weights: &[f64]) {
        if weights.len() >= 6 {
            self.runtime.intercept = Some(weights[2]);
            self.runtime.move_coefficients = weights[3..weights.len() - 1].to_vec();
            self.runtime.zoom_time = *weights.last().unwrap_or(&0.0);
        }
    }

    pub fn clear_tracking(&mut self) {
        self.tracked_object_id = None;
        self.history.clear();
        self.metrics = TrackedObjectMetrics::default();
    }

    fn push_history(&mut self, entry: HistoryEntry) {
        if self.history_maxlen == 0 {
            return;
        }
        while self.history.len() >= self.history_maxlen {
            self.history.pop_front();
        }
        self.history.push_back(entry);
    }

    pub fn end_object(&mut self, cfg: &CameraStateConfig, obj_id: &str) -> Vec<PtzAction> {
        if !cfg.autotracking.enabled {
            return Vec::new();
        }
        if self.tracked_object_id.as_deref() == Some(obj_id) {
            self.tracked_object_id = None;
            self.metrics = TrackedObjectMetrics::default();
            return vec![PtzAction::End {
                object_id: obj_id.to_string(),
            }];
        }
        Vec::new()
    }

    pub fn autotrack_object(
        &mut self,
        cfg: &CameraStateConfig,
        ptz: PtzMetricsSnapshot,
        obj: &AutotrackObjSnap,
    ) -> Vec<PtzAction> {
        if !cfg.autotracking.enabled {
            return Vec::new();
        }

        if !self.runtime.initialized {
            return vec![PtzAction::InitRequest];
        }

        if self.runtime.calibrating {
            return Vec::new();
        }

        let in_track_labels = cfg.autotracking.track.iter().any(|l| l == &obj.label);
        let in_required_zones = obj
            .entered_zones
            .iter()
            .any(|z| cfg.autotracking.required_zones.iter().any(|rz| rz == z));

        // 1. Brand new object
        if self.tracked_object_id.is_none()
            && in_track_labels
            && in_required_zones
            && !obj.prev_false_positive
            && !obj.false_positive
            && self.history.is_empty()
            && obj.active
        {
            self.tracked_object_id = Some(obj.id.clone());
            self.push_history(HistoryEntry {
                frame_time: obj.frame_time,
                bbox: obj.bbox,
                region: obj.region,
            });
            let mut actions = vec![PtzAction::Active {
                object_id: obj.id.clone(),
            }];
            if let Some(mv) = self.compute_move_ptz(cfg, ptz, obj) {
                actions.push(PtzAction::Move(mv));
            }
            return actions;
        }

        // 2. Already tracking this object
        if self.tracked_object_id.as_deref() == Some(obj.id.as_str())
            && let Some(last) = self.history.back()
            && obj.frame_time != last.frame_time
        {
            self.push_history(HistoryEntry {
                frame_time: obj.frame_time,
                bbox: obj.bbox,
                region: obj.region,
            });
            self.calculate_tracked_object_metrics(cfg, obj);

            if !ptz_moving_at_frame_time(obj.frame_time, ptz.start_time, ptz.stop_time) {
                if self.metrics.below_distance_threshold {
                    if let Some(mv) = self.compute_move_zoom_only(cfg, ptz, obj) {
                        return vec![PtzAction::Move(mv)];
                    }
                } else if let Some(mv) = self.compute_move_ptz(cfg, ptz, obj) {
                    return vec![PtzAction::Move(mv)];
                }
            }
            return Vec::new();
        }

        // 3. Reacquire lost object
        if self.tracked_object_id.is_none()
            && in_track_labels
            && !obj.prev_false_positive
            && !obj.false_positive
            && let Some(last) = self.history.back()
        {
            let last_r = [
                last.region[0] as f64,
                last.region[1] as f64,
                last.region[2] as f64,
                last.region[3] as f64,
            ];
            let obj_b = [
                obj.bbox[0] as f64,
                obj.bbox[1] as f64,
                obj.bbox[2] as f64,
                obj.bbox[3] as f64,
            ];
            if iou(last_r, obj_b) < 0.2 {
                self.tracked_object_id = Some(obj.id.clone());
                self.history.clear();
                self.push_history(HistoryEntry {
                    frame_time: obj.frame_time,
                    bbox: obj.bbox,
                    region: obj.region,
                });
                self.calculate_tracked_object_metrics(cfg, obj);
                if let Some(mv) = self.compute_move_ptz(cfg, ptz, obj) {
                    return vec![PtzAction::Move(mv)];
                }
            }
        }

        Vec::new()
    }

    fn predict_movement_time(&self, pan: f64, tilt: f64) -> f64 {
        if self.runtime.move_coefficients.len() < 2 {
            return 0.0;
        }
        let combined = pan.abs() + tilt.abs();
        self.runtime.move_coefficients[0] + self.runtime.move_coefficients[1] * combined
    }

    fn predict_target_box(&self, cfg: &CameraStateConfig, predicted_time: f64) -> f64 {
        let target_box = self.metrics.target_box.unwrap_or(0.0);
        if predicted_time == 0.0 {
            return target_box;
        }
        let Some(last) = self.history.back() else {
            return target_box;
        };
        let [left, top, right, bottom] = last.bbox;
        let size = (right - left).max(bottom - top) as f64;
        if size <= 0.0 {
            return target_box;
        }
        let frames = cfg.detect_fps * predicted_time;
        let v = self.metrics.velocity;
        let predicted_size = ((right - left) as f64 + frames * (v[2] - v[0]))
            .max((bottom - top) as f64 + frames * (v[3] - v[1]))
            .max(1.0);
        target_box * (predicted_size / size).powf(2.0 * cfg.autotracking.zoom_factor)
    }

    fn calculate_tracked_object_metrics(
        &mut self,
        cfg: &CameraStateConfig,
        obj: &AutotrackObjSnap,
    ) {
        let zoom_factor = cfg.autotracking.zoom_factor;
        let cam_w = cfg.width as f64;
        let cam_h = cfg.height as f64;
        let current_time = obj.frame_time;
        let time_window = 1.5;

        let mut recent: Vec<&HistoryEntry> = self
            .history
            .iter()
            .filter(|e| current_time - e.frame_time <= time_window)
            .collect();
        if recent.is_empty()
            && let Some(last) = self.history.back()
        {
            recent.push(last);
        }

        let areas: Vec<i64> = recent
            .iter()
            .map(|e| {
                let side = (e.bbox[2] - e.bbox[0]).max(e.bbox[3] - e.bbox[1]);
                side * side
            })
            .collect();

        let filtered: Vec<i64> = if areas.len() > 3 {
            let q1 = percentile(&areas, 25.0);
            let q3 = percentile(&areas, 75.0);
            let iqr = q3 - q1;
            let lo = q1 - 1.5 * iqr;
            let hi = q3 + 1.5 * iqr;
            areas
                .into_iter()
                .filter(|&a| {
                    let af = a as f64;
                    af >= lo && af <= hi
                })
                .collect()
        } else {
            areas
        };

        let mut weighted_sum = 0.0;
        let mut weight_total = 0.0;
        for (idx, &a) in filtered.iter().enumerate() {
            let w = (idx + 1) as f64;
            weighted_sum += (a as f64) * w;
            weight_total += w;
        }
        let weighted_area = if weight_total > 0.0 {
            weighted_sum / weight_total
        } else {
            0.0
        };

        let target_box = (weighted_area / (cam_w * cam_h)).powf(zoom_factor);
        self.metrics.target_box = Some(target_box);
        if self.metrics.original_target_box.is_none() {
            self.metrics.original_target_box = Some(target_box);
        }

        let (valid, vel) = self.get_valid_velocity(cfg, obj);
        self.metrics.valid_velocity = valid;
        self.metrics.velocity = vel;
        self.metrics.distance = self.get_distance_threshold(cfg, obj);

        let dx = (obj.centroid[0] as f64) - cam_w / 2.0;
        let dy = (obj.centroid[1] as f64) - cam_h / 2.0;
        let centroid_dist = (dx * dx + dy * dy).sqrt();
        self.metrics.below_distance_threshold = centroid_dist < self.metrics.distance;
    }

    fn touching_frame_edges(cfg: &CameraStateConfig, bbox: BoxI) -> i32 {
        let w = cfg.width as f64;
        let h = cfg.height as f64;
        let e = AUTOTRACKING_ZOOM_EDGE_THRESHOLD;
        let mut count = 0;
        if (bbox[0] as f64) < e * w {
            count += 1;
        }
        if (bbox[2] as f64) > (1.0 - e) * w {
            count += 1;
        }
        if (bbox[1] as f64) < e * h {
            count += 1;
        }
        if (bbox[3] as f64) > (1.0 - e) * h {
            count += 1;
        }
        count
    }

    fn get_valid_velocity(
        &self,
        cfg: &CameraStateConfig,
        obj: &AutotrackObjSnap,
    ) -> (bool, [f64; 4]) {
        let v = obj.estimate_velocity;
        let rounded = [
            v[0].round_ties_even(),
            v[1].round_ties_even(),
            v[2].round_ties_even(),
            v[3].round_ties_even(),
        ];
        if rounded.iter().all(|&x| x == 0.0) {
            return (true, [0.0; 4]);
        }

        let x_mags_thresh = (cfg.width as f64) / cfg.detect_fps / 2.0;
        let y_mags_thresh = (cfg.height as f64) / cfg.detect_fps / 2.0;
        let delta_thresh = 20.0;
        let var_thresh = 10.0;

        let invalid_x = v[0].abs() > x_mags_thresh || v[2].abs() > x_mags_thresh;
        let invalid_y = v[1].abs() > y_mags_thresh || v[3].abs() > y_mags_thresh;
        let invalid_delta =
            (v[0] - v[2]).abs() > delta_thresh || (v[1] - v[3]).abs() > delta_thresh;

        // np.std([[vx0, vy0], [vx1, vy1]], axis=0) = |vx0 - vx1| / 2, |vy0 - vy1| / 2
        let std_x = (v[0] - v[2]).abs() * 0.5;
        let std_y = (v[1] - v[3]).abs() * 0.5;
        let high_var = std_x > var_thresh || std_y > var_thresh;

        if invalid_x || invalid_y || invalid_delta || high_var {
            (false, [0.0; 4])
        } else {
            (true, rounded)
        }
    }

    fn get_distance_threshold(&self, cfg: &CameraStateConfig, obj: &AutotrackObjSnap) -> f64 {
        let obj_w = (obj.bbox[2] - obj.bbox[0]) as f64;
        let obj_h = (obj.bbox[3] - obj.bbox[1]) as f64;
        let max_obj = obj_w.max(obj_h);
        let max_frame = if max_obj == obj_w {
            cfg.width as f64
        } else {
            cfg.height as f64
        };
        let scaling = 1.0 - (max_obj / max_frame).ln();
        let pct = if !cfg.autotracking.movement_weights.is_empty() && self.metrics.valid_velocity {
            0.08
        } else {
            0.03
        };
        pct * max_frame * scaling
    }

    fn should_zoom_in(
        &self,
        cfg: &CameraStateConfig,
        ptz: PtzMetricsSnapshot,
        bbox: BoxI,
        predicted_time: f64,
    ) -> Option<bool> {
        let zoom_factor = cfg.autotracking.zoom_factor;
        let max_target_box = calculate_max_target_box(zoom_factor);
        let cam_w = cfg.width as f64;
        let cam_h = cfg.height as f64;
        let cam_fps = cfg.detect_fps;
        let avg_vel = self.metrics.velocity;

        let (vel_thresh_x, vel_thresh_y) = if !cfg.autotracking.movement_weights.is_empty() {
            let pmt = self.predict_movement_time(1.0, 1.0);
            (cam_w / pmt / cam_fps, cam_h / pmt / cam_fps)
        } else {
            (cam_w * 0.02, cam_h * 0.02)
        };

        let touching = Self::touching_frame_edges(cfg, bbox);
        let below_dist = self.metrics.below_distance_threshold;
        let below_dim = ((bbox[2] - bbox[0]) as f64) <= cam_w * (zoom_factor + 0.1)
            && ((bbox[3] - bbox[1]) as f64) <= cam_h * (zoom_factor + 0.1);
        let below_vel = (avg_vel[0].abs() < vel_thresh_x
            && avg_vel[1].abs() < vel_thresh_y
            && avg_vel[2].abs() < vel_thresh_x
            && avg_vel[3].abs() < vel_thresh_y)
            || avg_vel.iter().all(|&x| x == 0.0);

        let calc_target = self.predict_target_box(cfg, predicted_time);
        let below_area = calc_target < max_target_box;
        let zoom_out_hyst = calc_target > max_target_box * AUTOTRACKING_ZOOM_OUT_HYSTERESIS;
        let zoom_in_hyst = calc_target < max_target_box * AUTOTRACKING_ZOOM_IN_HYSTERESIS;
        let at_max = ptz.zoom_level == ptz.max_zoom;
        let at_min = ptz.zoom_level == ptz.min_zoom;

        if zoom_in_hyst && touching == 0 && below_vel && below_dim && below_area && !at_max {
            return Some(true);
        }

        if ((zoom_out_hyst && !at_max && (!below_area || !below_dim))
            || (zoom_out_hyst && !below_area && at_max)
            || (touching == 1 && (below_dist || !below_dim))
            || touching > 1
            || !below_vel)
            && !at_min
        {
            return Some(false);
        }

        None
    }

    fn get_zoom_amount(
        &self,
        cfg: &CameraStateConfig,
        ptz: PtzMetricsSnapshot,
        obj: &AutotrackObjSnap,
        predicted_box: BoxI,
        predicted_movement_time: f64,
    ) -> f64 {
        let zoom_factor = cfg.autotracking.zoom_factor;
        let max_target_box = calculate_max_target_box(zoom_factor);
        let cam_w = cfg.width as f64;
        let cam_h = cfg.height as f64;
        let side = (obj.bbox[2] - obj.bbox[0]).max(obj.bbox[3] - obj.bbox[1]) as f64;
        let target_box = (side * side) / (cam_w * cam_h);

        let mut zoom = 0.0;
        if cfg.autotracking.zooming == "absolute" {
            if self.metrics.target_box.is_some()
                && let Some(res) = self.should_zoom_in(cfg, ptz, obj.bbox, predicted_movement_time)
            {
                let level = (ptz.max_zoom - ptz.min_zoom) / 20.0;
                if res {
                    zoom = (ptz.zoom_level + level).min(1.0);
                } else {
                    zoom = (ptz.zoom_level - 2.0 * level).max(0.0);
                }
            }
        } else if cfg.autotracking.zooming == "relative" {
            if self.metrics.target_box.is_none() {
                zoom = target_box.powf(zoom_factor);
                if zoom > max_target_box {
                    zoom = -(1.0 - zoom);
                }
            } else {
                let test_box = if !cfg.autotracking.movement_weights.is_empty() {
                    predicted_box
                } else {
                    obj.bbox
                };
                if let Some(res) = self.should_zoom_in(cfg, ptz, test_box, predicted_movement_time)
                {
                    let calc_target = self.predict_target_box(cfg, predicted_movement_time);
                    let ratio = max_target_box / calc_target;
                    zoom = (ratio - 1.0) / (ratio + 1.0);
                    if !res {
                        zoom = if zoom > 0.0 {
                            -(1.0 - zoom)
                        } else {
                            -(zoom * 2.0 + 1.0)
                        };
                    } else {
                        zoom = if zoom > 0.0 {
                            1.0 - zoom
                        } else {
                            zoom * 2.0 + 1.0
                        };
                    }
                }
            }
        }

        zoom
    }

    fn compute_move_ptz(
        &self,
        cfg: &CameraStateConfig,
        ptz: PtzMetricsSnapshot,
        obj: &AutotrackObjSnap,
    ) -> Option<PtzMoveCommand> {
        let cam_w = cfg.width as f64;
        let cam_h = cfg.height as f64;
        let cam_fps = cfg.detect_fps;
        let mut predicted_movement_time = 0.0;
        let mut predicted_box = obj.bbox;

        let mut centroid_x = obj.centroid[0] as f64;
        let mut centroid_y = obj.centroid[1] as f64;
        let mut pan = ((centroid_x / cam_w) - 0.5) * 2.0;
        let mut tilt = (0.5 - (centroid_y / cam_h)) * 2.0;

        let avg_vel = if self.metrics.target_box.is_none() {
            self.get_valid_velocity(cfg, obj).1
        } else {
            self.metrics.velocity
        };

        if !cfg.autotracking.movement_weights.is_empty() {
            predicted_movement_time = self.predict_movement_time(pan, tilt);
            if avg_vel.iter().any(|&x| x != 0.0) {
                for i in 0..4 {
                    predicted_box[i] = ((obj.bbox[i] as f64)
                        + cam_fps * predicted_movement_time * avg_vel[i])
                        .round_ties_even() as i64;
                }
                centroid_x =
                    (((predicted_box[0] + predicted_box[2]) as f64) / 2.0).round_ties_even();
                centroid_y =
                    (((predicted_box[1] + predicted_box[3]) as f64) / 2.0).round_ties_even();
                pan = ((centroid_x / cam_w) - 0.5) * 2.0;
                tilt = (0.5 - (centroid_y / cam_h)) * 2.0;
            }
        }

        let zoom = self.get_zoom_amount(cfg, ptz, obj, predicted_box, predicted_movement_time);

        if !cfg.autotracking.movement_weights.is_empty()
            && cfg.autotracking.zooming == "relative"
            && zoom != 0.0
            && avg_vel.iter().any(|&x| x != 0.0)
        {
            let zoom_change = (1.0 - zoom.abs()) * if zoom >= 0.0 { 1.0 } else { -1.0 };
            let new_zoom = (ptz.zoom_level + zoom_change).clamp(0.0, 1.0);
            let zoom_dist = (new_zoom - ptz.zoom_level).abs();
            let zoom_time = zoom_dist * self.runtime.zoom_time;
            let mut zbox = [0i64; 4];
            for i in 0..4 {
                zbox[i] = ((predicted_box[i] as f64) + cam_fps * zoom_time * avg_vel[i])
                    .round_ties_even() as i64;
            }
            centroid_x = (((zbox[0] + zbox[2]) as f64) / 2.0).round_ties_even();
            centroid_y = (((zbox[1] + zbox[3]) as f64) / 2.0).round_ties_even();
            pan = ((centroid_x / cam_w) - 0.5) * 2.0;
            tilt = (0.5 - (centroid_y / cam_h)) * 2.0;
        }

        Some(PtzMoveCommand {
            frame_time: obj.frame_time,
            pan: pan.clamp(-1.0, 1.0),
            tilt: tilt.clamp(-1.0, 1.0),
            zoom: zoom.clamp(-1.0, 1.0),
        })
    }

    fn compute_move_zoom_only(
        &self,
        cfg: &CameraStateConfig,
        ptz: PtzMetricsSnapshot,
        obj: &AutotrackObjSnap,
    ) -> Option<PtzMoveCommand> {
        if cfg.autotracking.zooming == "disabled" {
            return None;
        }
        let zoom = self.get_zoom_amount(cfg, ptz, obj, obj.bbox, 0.0);
        if zoom == 0.0 {
            return None;
        }
        Some(PtzMoveCommand {
            frame_time: obj.frame_time,
            pan: 0.0,
            tilt: 0.0,
            zoom: zoom.clamp(-1.0, 1.0),
        })
    }
}
