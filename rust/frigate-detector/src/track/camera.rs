//! One camera's tracking pipeline, ported from `process_frames` in
//! frigate/video/detect.py: motion, regions, detection, tracking and
//! attributes, for one frame at a time.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::BoxI;
use super::estimator::MotionEstimator;
use super::motion::{MotionConfig, MotionDetector, PtzMotion};
use super::objects::{ObjectTracker, TrackedObject, TrackerConfig};
use super::ptz::{Transform, moving_at};
use super::regions::{
    Detection, Filter, ObjectFilter, RegionGrid, box_inside, cluster_candidates, cluster_region,
    cluster_region_from_grid, inside_any, intersects_any, is_filtered, min_region_size,
    reduce_detections, startup_regions,
};

/// A camera's tracking settings, as Frigate sends them.
#[derive(Clone, Debug, Deserialize)]
pub struct CameraConfig {
    #[serde(default)]
    pub name: String,
    pub width: usize,
    pub height: usize,
    pub model_width: usize,
    pub model_height: usize,
    #[serde(default = "default_pixel_format")]
    pub input_pixel_format: String,
    pub detect_enabled: bool,
    pub min_initialized: i64,
    pub max_disappeared: i64,
    pub stationary_interval: i64,
    pub stationary_threshold: i64,
    #[serde(default)]
    pub max_frames_default: Option<i64>,
    #[serde(default)]
    pub max_frames_objects: HashMap<String, i64>,
    #[serde(default)]
    pub stationary_classifier: bool,
    pub track: Vec<String>,
    #[serde(default)]
    pub filters: HashMap<String, Filter>,
    /// Attributes per object label (without license plates on LPR cameras).
    #[serde(default)]
    pub attributes_map: HashMap<String, Vec<String>>,
    #[serde(default)]
    pub all_attributes: Vec<String>,
    pub motion: MotionConfig,
    #[serde(default)]
    pub autotracking: Autotracking,
}

fn default_pixel_format() -> String {
    "rgb".to_string()
}

/// The camera's autotracking settings.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Autotracking {
    /// On now: it can be toggled at runtime.
    #[serde(default)]
    pub enabled: bool,
    /// On in the saved config, which picks the trackers.
    #[serde(default)]
    pub enabled_in_config: bool,
    #[serde(default)]
    pub track: Vec<String>,
    /// Zooming on, which needs a homography rather than a translation.
    #[serde(default)]
    pub zooming: bool,
    /// The camera's motion mask at the detect size, as run lengths of the
    /// pixels motion is detected in.
    #[serde(default)]
    pub motion_mask: Option<super::Mask>,
}

impl CameraConfig {
    fn tracker_config(&self) -> TrackerConfig {
        TrackerConfig {
            width: self.width,
            height: self.height,
            min_initialized: self.min_initialized,
            max_disappeared: self.max_disappeared,
            stationary_threshold: self.stationary_threshold,
            max_frames_default: self.max_frames_default,
            max_frames_objects: self.max_frames_objects.clone(),
            stationary_classifier: self.stationary_classifier,
            track: self.track.clone(),
            autotracking_enabled: self.autotracking.enabled,
            autotracking_enabled_in_config: self.autotracking.enabled_in_config,
            autotracking_track: self.autotracking.track.clone(),
        }
    }

    fn object_filters(&self) -> HashMap<String, ObjectFilter> {
        self.filters
            .iter()
            .map(|(label, f)| {
                let mask = f.mask.as_ref().map(|m| m.decode(self.width * self.height));
                (
                    label.clone(),
                    ObjectFilter {
                        filter: f.clone(),
                        mask,
                    },
                )
            })
            .collect()
    }
}

/// One detection from the model: label, score and the box as (ymin, xmin,
/// ymax, xmax) relative to the region.
#[derive(Clone, Debug, PartialEq)]
pub struct RegionDetection {
    pub label: String,
    pub score: f64,
    pub bbox: [f32; 4],
}

/// Runs the model on a region of a frame.
pub trait RegionDetector {
    fn detect(&mut self, frame: &[u8], region: BoxI) -> Vec<RegionDetection>;
}

/// What the PTZ metrics say at a frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct PtzState {
    pub start_time: f64,
    pub stop_time: f64,
    pub motor_stopped: bool,
    /// The autotracker asked for a fresh motion estimate.
    pub reset: bool,
}

/// An attribute assigned to an object.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Attribute {
    pub label: String,
    pub score: f64,
    #[serde(rename = "box")]
    pub bbox: BoxI,
}

/// The tracker's results for a frame, what went on the tracked objects
/// queue.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameResult {
    pub frame_time: f64,
    pub objects: Vec<(TrackedObject, Vec<Attribute>)>,
    pub motion_boxes: Vec<BoxI>,
    pub regions: Vec<BoxI>,
}

/// An object as the Python dict, `id` included.
pub fn object_json(obj: &TrackedObject, attributes: &[Attribute]) -> Value {
    let f = &obj.data.found;
    let v = obj.estimate_velocity;
    json!({
        "id": obj.id,
        "label": f.label,
        "score": f.score,
        "box": f.bbox,
        "area": f.area,
        "ratio": f.ratio,
        "region": f.region,
        "frame_time": obj.data.frame_time,
        "centroid": obj.data.centroid,
        "estimate": obj.estimate,
        "estimate_velocity": [[v[0], v[1]], [v[2], v[3]]],
        "start_time": obj.start_time,
        "motionless_count": obj.motionless_count,
        "position_changes": obj.position_changes,
        "score_history": obj.score_history,
        "attributes": attributes,
    })
}

impl FrameResult {
    /// The queue item `(camera, frame_name, frame_time, objects by id,
    /// motion_boxes, regions)` as JSON.
    pub fn to_json(&self, camera: &str, frame_name: &str) -> Value {
        let objects: serde_json::Map<String, Value> = self
            .objects
            .iter()
            .map(|(o, a)| (o.id.clone(), object_json(o, a)))
            .collect();
        json!([
            camera,
            frame_name,
            self.frame_time,
            objects,
            self.motion_boxes,
            self.regions
        ])
    }
}

/// `TrackedObjectAttribute.find_best_object`: of the objects (id, label and
/// box) an attribute's box sits inside, the smallest, unless two of one label
/// share it.
fn best_object<'a>(
    attribute: BoxI,
    objects: impl Iterator<Item = (&'a str, &'a str, BoxI)>,
) -> Option<&'a str> {
    let mut best: Option<(i64, &str, &str)> = None;

    for (id, label, bbox) in objects {
        if !box_inside(bbox, attribute) {
            continue;
        }

        let area = super::regions::area_i(bbox);

        match best {
            None => best = Some((area, id, label)),
            Some((_, _, best_label)) if best_label == label => return None,
            Some((best_area, _, _)) if area < best_area => best = Some((area, id, label)),
            _ => {}
        }
    }

    best.map(|(_, id, _)| id)
}

pub struct Camera {
    pub config: CameraConfig,
    motion: MotionDetector,
    pub tracker: ObjectTracker,
    filters: HashMap<String, ObjectFilter>,
    region_grid: RegionGrid,
    min_region: i64,
    stationary_frame_counter: i64,
    startup_scan: bool,
    estimator: Option<MotionEstimator>,
}

impl Camera {
    pub fn new(config: CameraConfig, region_grid: RegionGrid) -> Self {
        let motion = MotionDetector::new(config.width, config.height, config.motion.clone());
        let tracker = ObjectTracker::new(config.tracker_config());
        Self {
            filters: config.object_filters(),
            min_region: min_region_size(config.model_width, config.model_height),
            motion,
            tracker,
            region_grid,
            stationary_frame_counter: 0,
            startup_scan: true,
            estimator: None,
            config,
        }
    }

    /// Take new settings. New motion settings restart motion calibration,
    /// and new autotracking settings may rebuild the trackers.
    pub fn update_config(&mut self, config: CameraConfig) {
        if config.motion.mask != self.config.motion.mask
            || format!("{:?}", config.motion) != format!("{:?}", self.config.motion)
        {
            self.motion.update_config(config.motion.clone());
        }

        self.filters = config.object_filters();
        self.min_region = min_region_size(config.model_width, config.model_height);
        self.tracker.config = config.tracker_config();
        self.tracker.sync_trackers();
        self.config = config;
    }

    pub fn set_region_grid(&mut self, grid: RegionGrid) {
        self.region_grid = grid;
    }

    /// Forget every tracked object, as when the camera is disabled.
    pub fn clear(&mut self) {
        self.tracker.clear();
    }

    fn frame_shape(&self) -> (usize, usize) {
        (self.config.height, self.config.width)
    }

    /// `detect`: the model's detections in a region, in frame coordinates,
    /// filtered.
    fn detect_region(
        &self,
        detector: &mut dyn RegionDetector,
        frame: &[u8],
        region: BoxI,
    ) -> Vec<Detection> {
        let (w, h) = (self.config.width as i64, self.config.height as i64);
        let size = (region[2] - region[0]) as f32;
        let mut out = Vec::new();

        for d in detector.detect(frame, region) {
            let b = d.bbox;
            // the model's coordinates are f32, and so was this math
            let x_min = (b[1] * size + region[0] as f32).max(0.0) as i64;
            let y_min = (b[0] * size + region[1] as f32).max(0.0) as i64;
            let x_max = (b[3] * size + region[0] as f32).min((w - 1) as f32) as i64;
            let y_max = (b[2] * size + region[1] as f32).min((h - 1) as f32) as i64;

            if x_min >= w - 1 || y_min >= h - 1 {
                continue;
            }

            let width = x_max - x_min;
            let height = y_max - y_min;
            let det = Detection {
                label: d.label,
                score: d.score,
                bbox: [x_min, y_min, x_max, y_max],
                area: width * height,
                ratio: width as f64 / height.max(1) as f64,
                region,
            };

            if !is_filtered(
                &det,
                &self.config.track,
                &self.filters,
                self.config.width,
                self.config.height,
            ) {
                out.push(det);
            }
        }

        out
    }

    /// The camera transform while an autotracking PTZ moves.
    fn ptz_transform(
        &mut self,
        frame: &[u8],
        frame_time: f64,
        ptz: &PtzState,
        detections: &[Detection],
    ) -> Option<Transform> {
        if !self.config.autotracking.enabled {
            return None;
        }

        let zooming = self.config.autotracking.zooming;
        let estimator = self
            .estimator
            .get_or_insert_with(|| MotionEstimator::new(zooming));

        // a new tracking session, or back at the preset
        if ptz.reset {
            *estimator = MotionEstimator::new(zooming);
        }

        if !moving_at(frame_time, ptz.start_time, ptz.stop_time) {
            return estimator.last();
        }

        let boxes: Vec<BoxI> = detections.iter().map(|d| d.bbox).collect();
        let mask = self
            .config
            .autotracking
            .motion_mask
            .as_ref()
            .map(|m| m.decode(self.config.width * self.config.height));
        estimator.update(
            frame,
            self.config.width,
            self.config.height,
            &boxes,
            mask.as_deref(),
        )
    }

    /// Whether the autotracker should be asked for a fresh estimate.
    pub fn wants_ptz_reset(&mut self) -> bool {
        self.estimator
            .as_mut()
            .is_some_and(|e| e.take_reset_request())
    }

    /// Track one I420 frame.
    pub fn process(
        &mut self,
        frame: &[u8],
        frame_time: f64,
        ptz: &PtzState,
        detector: &mut dyn RegionDetector,
    ) -> FrameResult {
        let shape = self.frame_shape();
        let motion_boxes = self.motion.detect(
            frame,
            PtzMotion {
                autotracking: self.config.autotracking.enabled,
                motor_stopped: ptz.motor_stopped,
                stop_time: ptz.stop_time,
            },
        );
        let mut regions = Vec::new();
        let mut consolidated = Vec::new();

        if !self.config.detect_enabled {
            let transform = self.ptz_transform(frame, frame_time, ptz, &[]);
            self.tracker
                .match_and_update(Some(frame), frame_time, Vec::new(), transform.as_ref());
        } else {
            let threshold = self.config.stationary_threshold;
            let calibrating = self.motion.is_calibrating();

            // every Nth frame, stationary objects are detected again
            let stationary_ids: Vec<String> =
                if self.stationary_frame_counter == self.config.stationary_interval {
                    self.stationary_frame_counter = 0;
                    Vec::new()
                } else {
                    self.stationary_frame_counter += 1;
                    let empty: [BoxI; 0] = [];
                    let motion: &[BoxI] = if calibrating { &empty } else { &motion_boxes };
                    self.tracker
                        .objects
                        .iter()
                        .filter(|o| {
                            o.motionless_count >= threshold
                                && o.disappeared == 0
                                && !intersects_any(o.bbox(), motion)
                        })
                        .map(|o| o.id.clone())
                        .collect()
                };

            let mut object_boxes: Vec<BoxI> = self
                .tracker
                .objects
                .iter()
                .filter(|o| !stationary_ids.contains(&o.id))
                .map(|o| {
                    if o.motionless_count < threshold {
                        o.estimate
                    } else {
                        o.bbox()
                    }
                })
                .collect();
            object_boxes.extend(self.tracker.untracked_object_boxes.iter().copied());

            regions = cluster_candidates(shape, self.min_region, &object_boxes)
                .iter()
                .map(|c| cluster_region(shape, self.min_region, c, &object_boxes))
                .collect();

            let ptz_moving = self.config.autotracking.enabled
                && moving_at(frame_time, ptz.start_time, ptz.stop_time);

            if !calibrating && !ptz_moving {
                let standalone: Vec<BoxI> = motion_boxes
                    .iter()
                    .copied()
                    .filter(|b| !inside_any(*b, &regions))
                    .collect();

                if !standalone.is_empty() {
                    let clusters = cluster_candidates(shape, self.min_region, &standalone);

                    for c in &clusters {
                        regions.push(cluster_region_from_grid(
                            shape,
                            self.min_region,
                            c,
                            &standalone,
                            &self.region_grid,
                        ));
                    }
                }
            }

            if self.startup_scan {
                regions.extend(startup_regions(shape, self.min_region, &self.region_grid));
                self.startup_scan = false;
            }

            // stationary objects stand in for their detections
            let mut detections: Vec<Detection> = self
                .tracker
                .objects
                .iter()
                .filter(|o| stationary_ids.contains(&o.id))
                .map(|o| o.data.found.clone())
                .collect();

            for &region in &regions {
                detections.extend(self.detect_region(detector, frame, region));
            }

            consolidated = reduce_detections(shape, detections);

            if !regions.is_empty() {
                let tracked: Vec<Detection> = consolidated
                    .iter()
                    .filter(|d| !self.config.all_attributes.contains(&d.label))
                    .cloned()
                    .collect();
                let transform = self.ptz_transform(frame, frame_time, ptz, &tracked);
                self.tracker
                    .match_and_update(Some(frame), frame_time, tracked, transform.as_ref());
            } else {
                let current: Vec<Detection> = self
                    .tracker
                    .objects
                    .iter()
                    .filter(|o| o.disappeared == 0)
                    .map(|o| o.data.found.clone())
                    .collect();
                let transform = self.ptz_transform(frame, frame_time, ptz, &current);
                self.tracker
                    .update_frame_times(Some(frame), frame_time, transform.as_ref());
            }
        }

        // each attribute goes to the best matching object, once
        let mut attributes: Vec<Vec<Attribute>> = vec![Vec::new(); self.tracker.objects.len()];

        for d in consolidated
            .iter()
            .filter(|d| self.config.all_attributes.contains(&d.label))
        {
            let candidates = self.tracker.objects.iter().filter(|o| {
                self.config
                    .attributes_map
                    .get(o.label())
                    .is_some_and(|attrs| attrs.contains(&d.label))
            });

            let candidates = candidates.map(|o| (o.id.as_str(), o.label(), o.bbox()));

            if let Some(id) = best_object(d.bbox, candidates)
                && let Some(i) = self.tracker.objects.iter().position(|o| o.id == id)
            {
                attributes[i].push(Attribute {
                    label: d.label.clone(),
                    score: d.score,
                    bbox: d.bbox,
                });
            }
        }

        FrameResult {
            frame_time,
            objects: self
                .tracker
                .objects
                .iter()
                .cloned()
                .zip(attributes)
                .collect(),
            motion_boxes,
            regions,
        }
    }
}

/// The frame name Frigate's frame manager knows a slot by.
pub fn frame_name(camera: &str, slot: u32) -> String {
    format!("{camera}_frame{slot}")
}

#[cfg(test)]
mod tests {
    use super::best_object;

    #[test]
    fn an_attribute_goes_to_the_smaller_overlapping_object() {
        let objects = [
            ("1727785349.150633-408hal", "car", [728, 223, 1266, 719]),
            ("1727785390.499768-9fbhem", "person", [826, 172, 939, 417]),
        ];
        let best = best_object([847, 242, 883, 255], objects.into_iter());
        assert_eq!(best, Some("1727785390.499768-9fbhem"));
    }

    #[test]
    fn an_attribute_shared_by_two_objects_of_a_label_goes_to_neither() {
        let objects = [
            ("a", "car", [0, 0, 100, 100]),
            ("b", "car", [10, 10, 90, 90]),
        ];
        assert_eq!(best_object([20, 20, 30, 30], objects.into_iter()), None);
    }

    #[test]
    fn an_attribute_outside_every_object_goes_to_none() {
        let objects = [("a", "car", [0, 0, 10, 10])];
        assert_eq!(best_object([20, 20, 30, 30], objects.into_iter()), None);
    }
}
