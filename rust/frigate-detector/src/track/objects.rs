//! Frigate's object tracker on top of norfair, ported from
//! frigate/track/norfair_tracker.py: object ids, stationary detection and
//! the trackers per label.

use std::collections::HashMap;

use super::BoxI;
use super::histogram::histogram;
use super::norfair::{
    Detection, DetectionData, FilterSettings, IdSource, Tracker, TrackerSettings,
};
use super::numeric::{percentile, python_float};
use super::ptz::Transform;
use super::regions::{Detection as Found, area_i, iou, to_f};
use super::stationary::{MotionClassifier, Thresholds, thresholds};

/// What selects and configures the trackers.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TrackerConfig {
    pub width: usize,
    pub height: usize,
    pub min_initialized: i64,
    pub max_disappeared: i64,
    pub stationary_threshold: i64,
    pub max_frames_default: Option<i64>,
    pub max_frames_objects: HashMap<String, i64>,
    pub stationary_classifier: bool,
    pub track: Vec<String>,
    /// Autotracking on now (it can be toggled at runtime).
    pub autotracking_enabled: bool,
    /// Autotracking on in the saved config, which picks the trackers.
    pub autotracking_enabled_in_config: bool,
    pub autotracking_track: Vec<String>,
}

impl TrackerConfig {
    fn max_frames(&self, label: &str) -> Option<i64> {
        match self.max_frames_objects.get(label) {
            Some(&v) => Some(v),
            None => self.max_frames_default,
        }
    }
}

/// A tracked object, the dict the Python tracker kept.
#[derive(Clone, Debug, PartialEq)]
pub struct TrackedObject {
    pub id: String,
    pub data: DetectionData,
    pub estimate: BoxI,
    pub estimate_velocity: [f64; 4],
    pub start_time: f64,
    pub motionless_count: i64,
    pub position_changes: i64,
    pub score_history: Vec<f64>,
    pub disappeared: i64,
    track_id: u64,
    position: Position,
    box_history: Vec<BoxI>,
}

impl TrackedObject {
    pub fn label(&self) -> &str {
        &self.data.found.label
    }

    pub fn bbox(&self) -> BoxI {
        self.data.found.bbox
    }
}

/// Where a stationary object is: the last boxes and their spread.
#[derive(Clone, Debug, PartialEq)]
struct Position {
    xmins: Vec<i64>,
    ymins: Vec<i64>,
    xmaxs: Vec<i64>,
    ymaxs: Vec<i64>,
    bounds: [f64; 4],
}

impl Position {
    fn at(b: BoxI) -> Self {
        Self {
            xmins: vec![b[0]],
            ymins: vec![b[1]],
            xmaxs: vec![b[2]],
            ymaxs: vec![b[3]],
            bounds: to_f(b),
        }
    }
}

/// What a norfair object looked like after an update.
struct Snapshot {
    global_id: u64,
    estimate: [f64; 4],
    velocity: [f64; 4],
    data: DetectionData,
    past: Vec<DetectionData>,
}

fn snapshot(o: &super::norfair::TrackedObject) -> Snapshot {
    Snapshot {
        global_id: o.global_id.expect("active objects have ids"),
        estimate: o.estimate(),
        velocity: o.estimate_velocity(),
        data: o.last_detection.data.clone(),
        past: o.past_detections.iter().map(|d| d.data.clone()).collect(),
    }
}

/// The trackers of one label.
struct LabelTrackers {
    label: String,
    fixed: Option<Tracker>,
    ptz: Option<Tracker>,
}

impl LabelTrackers {
    fn active(&mut self) -> &mut Tracker {
        self.ptz
            .as_mut()
            .or(self.fixed.as_mut())
            .expect("a label has a tracker")
    }
}

/// A small random source for the random part of object ids.
struct Random(u64);

impl Random {
    fn new() -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        Self(nanos ^ ((std::process::id() as u64) << 32) | 1)
    }

    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }

    fn id_suffix(&mut self) -> String {
        const CHARS: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789";
        (0..6)
            .map(|_| CHARS[(self.next() % CHARS.len() as u64) as usize] as char)
            .collect()
    }
}

const fn settings(r: f64, q: f64, threshold: f64) -> (FilterSettings, f64) {
    (FilterSettings::new(r, q), threshold)
}

/// The static camera trackers of labels with their own.
const LABEL_SETTINGS: [(&str, (FilterSettings, f64)); 2] = [
    ("car", settings(3.4, 0.03, 2.5)),
    ("license_plate", settings(2.5, 0.05, 3.75)),
];

/// Re-identification: past detections, distance threshold and hit counter.
type Reid = (usize, f64, i64);

/// The autotracking PTZ trackers of labels with their own.
const PTZ_LABEL_SETTINGS: [(&str, (FilterSettings, f64), Reid); 1] =
    [("person", settings(4.5, 0.25, 2.0), (5, 0.5, 10))];

const DEFAULT_SETTINGS: (FilterSettings, f64) = settings(3.4, 0.1, 2.5);
const DEFAULT_PTZ_SETTINGS: (FilterSettings, f64) = settings(4.0, 0.2, 3.0);

/// Frigate's `NorfairTracker`.
pub struct ObjectTracker {
    pub config: TrackerConfig,
    pub objects: Vec<TrackedObject>,
    pub untracked_object_boxes: Vec<BoxI>,
    trackers: Vec<LabelTrackers>,
    default_fixed: Tracker,
    default_ptz: Tracker,
    selection: Option<(bool, Vec<String>)>,
    ids: IdSource,
    classifier: MotionClassifier,
    random: Random,
}

impl ObjectTracker {
    pub fn new(config: TrackerConfig) -> Self {
        let blank = || {
            Tracker::new(TrackerSettings {
                filter: DEFAULT_SETTINGS.0,
                distance_threshold: 0.0,
                hit_counter_max: 0,
                initialization_delay: 0,
                past_detections_length: 4,
                reid: None,
            })
        };
        let mut tracker = Self {
            config,
            objects: Vec::new(),
            untracked_object_boxes: Vec::new(),
            trackers: Vec::new(),
            default_fixed: blank(),
            default_ptz: blank(),
            selection: None,
            ids: IdSource::default(),
            classifier: MotionClassifier::default(),
            random: Random::new(),
        };
        tracker.sync_trackers();
        tracker
    }

    fn tracker_settings(
        &self,
        label: Option<&str>,
        base: (FilterSettings, f64),
        reid: Option<(usize, f64, i64)>,
    ) -> TrackerSettings {
        let mut s = TrackerSettings {
            filter: base.0,
            distance_threshold: base.1,
            hit_counter_max: self.config.max_disappeared,
            initialization_delay: self.config.min_initialized,
            past_detections_length: 4,
            reid: None,
        };

        // objects that never expire can be re-identified
        if let (Some(label), Some((past, threshold, max))) = (label, reid)
            && self.config.max_frames(label).is_none()
        {
            s.past_detections_length = past;
            s.reid = Some((threshold, max));
        }

        s
    }

    /// Rebuild the trackers if the config that selects them changed.
    pub fn sync_trackers(&mut self) {
        let selection = if self.config.autotracking_enabled_in_config {
            let labels = PTZ_LABEL_SETTINGS
                .iter()
                .map(|s| s.0.to_string())
                .filter(|l| self.config.autotracking_track.contains(l))
                .collect();
            (true, labels)
        } else {
            (false, Vec::new())
        };

        if self.selection.as_ref() == Some(&selection) {
            return;
        }

        let (ptz_enabled, ptz_labels) = &selection;
        let mut trackers: Vec<LabelTrackers> = Vec::new();

        for (label, base) in LABEL_SETTINGS {
            if self.config.track.iter().any(|t| t == label) {
                trackers.push(LabelTrackers {
                    label: label.to_string(),
                    fixed: Some(Tracker::new(self.tracker_settings(Some(label), base, None))),
                    ptz: None,
                });
            }
        }

        if *ptz_enabled {
            for (label, base, reid) in PTZ_LABEL_SETTINGS {
                if !ptz_labels.iter().any(|l| l == label) {
                    continue;
                }

                let tracker = Tracker::new(self.tracker_settings(Some(label), base, Some(reid)));

                match trackers.iter_mut().find(|t| t.label == label) {
                    Some(t) => t.ptz = Some(tracker),
                    None => trackers.push(LabelTrackers {
                        label: label.to_string(),
                        fixed: None,
                        ptz: Some(tracker),
                    }),
                }
            }
        }

        self.trackers = trackers;
        self.default_fixed = Tracker::new(self.tracker_settings(None, DEFAULT_SETTINGS, None));
        self.default_ptz = Tracker::new(self.tracker_settings(None, DEFAULT_PTZ_SETTINGS, None));
        self.selection = Some(selection);
    }

    fn default_tracker(&mut self) -> &mut Tracker {
        if self.config.autotracking_enabled_in_config {
            &mut self.default_ptz
        } else {
            &mut self.default_fixed
        }
    }

    fn tracker_for(&mut self, label: &str) -> &mut Tracker {
        match self.trackers.iter().position(|t| t.label == label) {
            Some(i) => self.trackers[i].active(),
            None => self.default_tracker(),
        }
    }

    /// Forget every object, as when the camera is disabled.
    pub fn clear(&mut self) {
        self.objects.clear();
        self.untracked_object_boxes.clear();
        self.classifier.clear();

        for t in &mut self.trackers {
            for tracker in [&mut t.fixed, &mut t.ptz].into_iter().flatten() {
                tracker.objects.clear();
            }
        }

        self.default_fixed.objects.clear();
        self.default_ptz.objects.clear();
    }

    fn index_of(&self, track_id: u64) -> Option<usize> {
        self.objects.iter().position(|o| o.track_id == track_id)
    }

    fn register(&mut self, snap: Snapshot, estimate: BoxI) {
        let id = format!(
            "{}-{}",
            python_float(snap.data.frame_time),
            self.random.id_suffix()
        );
        let boxes: Vec<BoxI> = snap.past.iter().map(|d| d.found.bbox).collect();
        let mut position = Position::at(boxes[0]);
        position.xmins = boxes.iter().map(|b| b[0]).collect();
        position.ymins = boxes.iter().map(|b| b[1]).collect();
        position.xmaxs = boxes.iter().map(|b| b[2]).collect();
        position.ymaxs = boxes.iter().map(|b| b[3]).collect();
        position.bounds = [
            0.0,
            0.0,
            self.config.width as f64,
            self.config.height as f64,
        ];

        self.objects.push(TrackedObject {
            id,
            start_time: snap.data.frame_time,
            data: snap.data,
            estimate,
            estimate_velocity: snap.velocity,
            motionless_count: 0,
            position_changes: 0,
            score_history: snap.past.iter().map(|d| d.found.score).collect(),
            disappeared: 0,
            track_id: snap.global_id,
            position,
            box_history: boxes,
        });
    }

    fn deregister(&mut self, index: usize) {
        let obj = self.objects.remove(index);
        self.classifier.forget(&obj.id);

        // objects that never expire stay in norfair for re-identification
        if self.config.max_frames(obj.label()).is_some() {
            self.tracker_for(obj.label()).remove(obj.track_id);
        }
    }

    /// Whether the object kept its position; resets the position if not.
    fn update_position(
        &mut self,
        index: usize,
        b: BoxI,
        stationary: bool,
        th: Thresholds,
        frame: Option<&[u8]>,
    ) -> bool {
        let (width, height) = (self.config.width, self.config.height);
        let obj = &mut self.objects[index];
        obj.box_history.push(b);

        if obj.box_history.len() > th.max_stationary_history {
            let drop = obj.box_history.len() - th.max_stationary_history;
            obj.box_history.drain(..drop);
        }

        let n = obj.box_history.len() as f64;
        let mut avg = [0.0; 4];

        for (i, a) in avg.iter_mut().enumerate() {
            *a = obj.box_history.iter().map(|h| h[i]).sum::<i64>() as f64 / n;
        }

        let avg_iou = iou(to_f(b), avg);
        let mut by_area = obj.box_history.clone();
        by_area.sort_by_key(|h| area_i(*h));
        let median = by_area[by_area.len() / 2];
        let id = obj.id.clone();
        let history_len = obj.box_history.len();
        let position_bounds = obj.position.bounds;

        // anchor the classifier once the box settled
        if stationary
            && let Some(frame) = frame
            && !self.classifier.has_anchor(&id)
            && history_len >= 5
            && iou(avg, to_f(median)) >= 0.7
        {
            self.classifier
                .ensure_anchor(&id, frame, width, height, median);
        }

        let moved = |classifier: &mut MotionClassifier| -> bool {
            match frame {
                Some(frame) if stationary => !classifier.evaluate(&id, frame, width, height),
                _ => true,
            }
        };

        if avg_iou < th.known_active_iou && moved(&mut self.classifier) {
            self.objects[index].position = Position::at(b);
            return false;
        }

        let threshold = if stationary {
            th.stationary_check_iou
        } else {
            th.active_check_iou
        };

        if avg_iou < threshold
            && iou(position_bounds, to_f(median)) < threshold
            && moved(&mut self.classifier)
        {
            self.objects[index].position = Position::at(b);
            return false;
        }

        let p = &mut self.objects[index].position;

        if p.xmins.len() < 10 {
            p.xmins.push(b[0]);
            p.ymins.push(b[1]);
            p.xmaxs.push(b[2]);
            p.ymaxs.push(b[3]);
            p.bounds = [
                percentile(&p.xmins, 15.0),
                percentile(&p.ymins, 15.0),
                percentile(&p.xmaxs, 85.0),
                percentile(&p.ymaxs, 85.0),
            ];
        }

        true
    }

    fn is_expired(&self, index: usize) -> bool {
        let obj = &self.objects[index];

        match self.config.max_frames(obj.label()) {
            Some(max) => obj.motionless_count - self.config.stationary_threshold > max,
            None => false,
        }
    }

    fn update(&mut self, index: usize, snap: Snapshot, estimate: BoxI, frame: Option<&[u8]>) {
        let th = thresholds(&snap.data.found.label);
        let frame = if th.motion_classifier_enabled {
            frame
        } else {
            None
        };
        let threshold = self.config.stationary_threshold;
        self.objects[index].disappeared = 0;
        let stationary = self.objects[index].motionless_count >= threshold;

        if self.update_position(index, snap.data.found.bbox, stationary, th, frame) {
            self.objects[index].motionless_count += 1;

            if self.is_expired(index) {
                self.deregister(index);
                return;
            }
        } else {
            let obj = &mut self.objects[index];

            // count the first move, then only moves after standing still
            if obj.position_changes == 0 || obj.motionless_count >= threshold {
                obj.position_changes += 1;
            }

            obj.motionless_count = 0;
            obj.box_history.clear();
            let id = obj.id.clone();
            self.classifier.on_active(&id);
        }

        let obj = &mut self.objects[index];
        obj.data = snap.data;
        obj.estimate = estimate;
        obj.estimate_velocity = snap.velocity;
    }

    /// `update_frame_times`: objects seen last frame are assumed still there.
    pub fn update_frame_times(
        &mut self,
        frame: Option<&[u8]>,
        frame_time: f64,
        transform: Option<&Transform>,
    ) {
        let detections = self
            .objects
            .iter()
            .filter(|o| o.disappeared == 0)
            .map(|o| o.data.found.clone())
            .collect();
        self.match_and_update(frame, frame_time, detections, transform);
    }

    /// Track this frame's detections. `frame` is the I420 frame, for the
    /// stationary classifier and re-identification.
    pub fn match_and_update(
        &mut self,
        frame: Option<&[u8]>,
        frame_time: f64,
        detections: Vec<Found>,
        transform: Option<&Transform>,
    ) {
        let frame = if self.config.autotracking_enabled || self.config.stationary_classifier {
            frame
        } else {
            None
        };
        let (width, height) = (self.config.width, self.config.height);
        let mut by_label: Vec<(String, Vec<Detection>)> = Vec::new();

        for found in &detections {
            let b = found.bbox;
            let data = DetectionData {
                found: found.clone(),
                frame_time,
                centroid: [
                    ((b[0] + b[2]) as f64 / 2.0) as i64,
                    ((b[1] + b[3]) as f64 / 2.0) as i64,
                ],
            };
            let embedding = match frame {
                Some(f) if self.config.autotracking_enabled => Some(histogram(f, width, height, b)),
                _ => None,
            };
            let det = Detection::new(data, embedding);

            match by_label.iter_mut().find(|(l, _)| *l == found.label) {
                Some((_, list)) => list.push(det),
                None => by_label.push((found.label.clone(), vec![det])),
            }
        }

        let mut snapshots = Vec::new();
        let labels: Vec<String> = self.trackers.iter().map(|t| t.label.clone()).collect();

        for label in &labels {
            let dets = by_label
                .iter()
                .position(|(l, _)| l == label)
                .map(|i| std::mem::take(&mut by_label[i].1))
                .unwrap_or_default();
            let i = self
                .trackers
                .iter()
                .position(|t| &t.label == label)
                .expect("listed");
            let tracker = self.trackers[i].active();
            snapshots.extend(
                tracker
                    .update(dets, transform, &mut self.ids)
                    .into_iter()
                    .map(snapshot),
            );
        }

        let default_dets: Vec<Detection> = by_label
            .into_iter()
            .filter(|(l, _)| !labels.contains(l))
            .flat_map(|(_, d)| d)
            .collect();
        let ptz = self.config.autotracking_enabled_in_config;
        let default = if ptz {
            &mut self.default_ptz
        } else {
            &mut self.default_fixed
        };
        snapshots.extend(
            default
                .update(default_dets, transform, &mut self.ids)
                .into_iter()
                .map(snapshot),
        );

        let mut active = Vec::with_capacity(snapshots.len());

        for snap in snapshots {
            let e = snap.estimate;
            let estimate = [
                (e[0] as i64).max(0),
                (e[1] as i64).max(0),
                (e[2] as i64).min(width as i64 - 1),
                (e[3] as i64).min(height as i64 - 1),
            ];
            active.push(snap.global_id);

            match self.index_of(snap.global_id) {
                None => self.register(snap, estimate),
                // not detected this frame
                Some(i) if snap.data.frame_time != frame_time => {
                    let obj = &mut self.objects[i];
                    obj.disappeared += 1;

                    // the estimate drifts at times; keep only sane ones
                    if estimate[0] < estimate[2] && estimate[1] < estimate[3] {
                        obj.estimate = estimate;
                    }
                }
                Some(i) => self.update(i, snap, estimate, frame),
            }
        }

        let mut i = 0;

        while i < self.objects.len() {
            if active.contains(&self.objects[i].track_id) {
                i += 1;
            } else {
                self.deregister(i);
            }
        }

        let tracked: Vec<BoxI> = self.objects.iter().map(|o| o.bbox()).collect();
        self.untracked_object_boxes = detections
            .iter()
            .map(|d| d.bbox)
            .filter(|b| !tracked.contains(b))
            .collect();
    }
}
