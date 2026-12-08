//! The parts of the norfair tracker Frigate used (norfair 2.3): its Kalman
//! filter, greedy matching, initialization delay, hit counters and
//! re-identification, with Frigate's distance functions.

use super::histogram::correlation;
use super::ptz::Transform;
use super::regions::Detection as Found;

/// What a detection carried through the tracker, as Frigate's `data`.
#[derive(Clone, Debug, PartialEq)]
pub struct DetectionData {
    pub found: Found,
    pub frame_time: f64,
    pub centroid: [i64; 2],
}

/// A norfair `Detection` of two points: the box corners.
#[derive(Clone, Debug)]
pub struct Detection {
    pub points: [f64; 4],
    pub absolute_points: [f64; 4],
    pub label: String,
    pub embedding: Option<Vec<f32>>,
    pub data: DetectionData,
    age: i64,
}

impl Detection {
    pub fn new(data: DetectionData, embedding: Option<Vec<f32>>) -> Self {
        let b = data.found.bbox;
        let points = [b[0] as f64, b[1] as f64, b[2] as f64, b[3] as f64];
        Self {
            points,
            absolute_points: points,
            label: data.found.label.clone(),
            embedding,
            data,
            age: 0,
        }
    }
}

/// norfair's `OptimizedKalmanFilter` for four coordinates, all measured on
/// every hit, so the per coordinate variances stay equal.
#[derive(Clone, Debug)]
pub struct KalmanFilter {
    x: [f64; 8],
    pos_variance: f64,
    pos_vel_covariance: f64,
    vel_variance: f64,
    q: f64,
    r: f64,
}

/// The settings of a filter, as `OptimizedKalmanFilterFactory` took them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FilterSettings {
    pub r: f64,
    pub q: f64,
}

impl FilterSettings {
    pub const fn new(r: f64, q: f64) -> Self {
        Self { r, q }
    }
}

impl KalmanFilter {
    fn new(settings: FilterSettings, points: [f64; 4]) -> Self {
        let mut x = [0.0; 8];
        x[..4].copy_from_slice(&points);
        Self {
            x,
            pos_variance: 10.0,
            pos_vel_covariance: 0.0,
            vel_variance: 1.0,
            q: settings.q,
            r: settings.r,
        }
    }

    fn predict(&mut self) {
        for i in 0..4 {
            self.x[i] += self.x[4 + i];
        }
    }

    fn update(&mut self, z: [f64; 4]) {
        let vel_plus_cov = self.pos_vel_covariance + self.vel_variance;
        let added = self.pos_variance + self.pos_vel_covariance + vel_plus_cov + self.q + self.r;
        let r_over_added = self.r / added;
        let vel_over_added = vel_plus_cov / added;

        for (i, &zi) in z.iter().enumerate() {
            let error = zi - self.x[i];
            self.x[i] += (1.0 - r_over_added) * error;
            self.x[4 + i] += vel_over_added * error;
        }

        self.pos_variance = (1.0 - r_over_added) * self.r;
        self.pos_vel_covariance = vel_over_added * self.r;
        self.vel_variance += self.q - vel_over_added * vel_over_added * added;
    }
}

/// A norfair `TrackedObject`.
#[derive(Clone, Debug)]
pub struct TrackedObject {
    hit_counter: i64,
    hit_counter_max: i64,
    initialization_delay: i64,
    reid_hit_counter_max: Option<i64>,
    reid_hit_counter: Option<i64>,
    pub last_detection: Detection,
    age: i64,
    pub is_initializing: bool,
    pub global_id: Option<u64>,
    pub past_detections: Vec<Detection>,
    past_detections_length: usize,
    filter: KalmanFilter,
    pub label: String,
    abs_to_rel: Option<Transform>,
}

impl TrackedObject {
    fn hit_counter_is_positive(&self) -> bool {
        self.hit_counter >= 0
    }

    fn reid_hit_counter_is_positive(&self) -> bool {
        self.reid_hit_counter.is_none_or(|c| c >= 0)
    }

    fn tracker_step(&mut self) {
        match self.reid_hit_counter {
            None => {
                if self.hit_counter <= 0 {
                    self.reid_hit_counter = self.reid_hit_counter_max;
                }
            }
            Some(c) => self.reid_hit_counter = Some(c - 1),
        }

        self.hit_counter -= 1;
        self.age += 1;
        self.filter.predict();
    }

    /// The box the filter expects, in the coordinates of the current frame.
    pub fn estimate(&self) -> [f64; 4] {
        let mut positions = [0.0; 4];
        positions.copy_from_slice(&self.filter.x[..4]);

        match &self.abs_to_rel {
            Some(t) => t.abs_to_rel(positions),
            None => positions,
        }
    }

    pub fn estimate_velocity(&self) -> [f64; 4] {
        let mut v = [0.0; 4];
        v.copy_from_slice(&self.filter.x[4..]);
        v
    }

    fn add_to_past_detections(&mut self, mut detection: Detection) {
        if self.past_detections_length == 0 {
            return;
        }

        if self.past_detections.len() < self.past_detections_length {
            detection.age = self.age;
            self.past_detections.push(detection);
        } else if self.age >= self.past_detections[0].age * self.past_detections_length as i64 {
            self.past_detections.remove(0);
            detection.age = self.age;
            self.past_detections.push(detection);
        }
    }

    fn hit(&mut self, detection: Detection, ids: &mut IdSource) {
        self.add_to_past_detections(detection.clone());
        let z = detection.absolute_points;
        self.last_detection = detection;
        self.hit_counter = (self.hit_counter + 2).min(self.hit_counter_max);

        if self.is_initializing && self.hit_counter > self.initialization_delay {
            self.is_initializing = false;
            self.global_id = Some(ids.next());
        }

        self.filter.update(z);
    }

    fn merge(&mut self, other: TrackedObject) {
        self.reid_hit_counter = None;
        self.hit_counter = 2;
        self.last_detection = other.last_detection;
        self.filter = other.filter;

        for past in other.past_detections {
            self.add_to_past_detections(past);
        }
    }

    fn update_transform(&mut self, transform: Option<&Transform>) {
        if let Some(t) = transform {
            self.abs_to_rel = Some(t.clone());
        }
    }
}

/// Hands out the ids of objects that finish initializing. norfair counted
/// them per process, which was one camera.
#[derive(Debug, Default)]
pub struct IdSource {
    count: u64,
}

impl IdSource {
    fn next(&mut self) -> u64 {
        self.count += 1;
        self.count
    }
}

/// Frigate's distance between a detection and an estimate: the bottom
/// center's move relative to the estimate's size, and the size ratios.
pub fn frigate_distance(detection: [f64; 4], estimate: [f64; 4]) -> f64 {
    let est_dim = [estimate[2] - estimate[0], estimate[3] - estimate[1]];
    let det_dim = [detection[2] - detection[0], detection[3] - detection[1]];

    if !est_dim.iter().chain(&det_dim).all(|v| v.is_finite())
        || est_dim[0] <= 0.0
        || est_dim[1] <= 0.0
        || det_dim[0] <= 0.0
        || det_dim[1] <= 0.0
    {
        return f64::INFINITY;
    }

    let det_pos = [
        (detection[0] + detection[2]) / 2.0,
        detection[1].max(detection[3]),
    ];
    let est_pos = [
        (estimate[0] + estimate[2]) / 2.0,
        estimate[1].max(estimate[3]),
    ];
    let dx = (det_pos[0] - est_pos[0]) / est_dim[0];
    let dy = (det_pos[1] - est_pos[1]) / est_dim[1];
    let ratio = |a: f64, b: f64| a.max(b) / a.min(b) - 1.0;
    let w = ratio(est_dim[0], det_dim[0]);
    let h = ratio(est_dim[1], det_dim[1]);
    (dx * dx + dy * dy + w * w + h * h).sqrt()
}

/// Frigate's re-identification distance: one minus the best histogram
/// correlation under 0.5, or 1.
fn histogram_distance(candidate: &TrackedObject, object: &TrackedObject) -> f64 {
    let embedding = object.last_detection.embedding.as_ref().or_else(|| {
        object
            .past_detections
            .iter()
            .rev()
            .find_map(|d| d.embedding.as_ref())
    });
    let Some(embedding) = embedding else {
        return 1.0;
    };

    for past in &candidate.past_detections {
        let Some(other) = &past.embedding else {
            continue;
        };
        let distance = 1.0 - correlation(embedding, other);

        if distance < 0.5 {
            return distance;
        }
    }

    1.0
}

/// norfair's greedy matching: repeatedly take the smallest distance under
/// the threshold. Rows are candidates, columns objects; distances are f32 as
/// norfair stored them.
fn match_greedy(mut matrix: Vec<f32>, cols: usize, threshold: f64) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();

    if matrix.is_empty() {
        return pairs;
    }

    let rows = matrix.len() / cols;
    let blocked = (threshold + 1.0) as f32;

    loop {
        let (mut best, mut at) = (f32::INFINITY, 0);

        for (i, &v) in matrix.iter().enumerate() {
            if v < best {
                best = v;
                at = i;
            }
        }

        if (best as f64) >= threshold {
            break;
        }

        let (r, c) = (at / cols, at % cols);
        pairs.push((r, c));

        for v in &mut matrix[r * cols..(r + 1) * cols] {
            *v = blocked;
        }

        for row in 0..rows {
            matrix[row * cols + c] = blocked;
        }
    }

    pairs
}

/// The settings of one norfair `Tracker`.
#[derive(Clone, Debug, PartialEq)]
pub struct TrackerSettings {
    pub filter: FilterSettings,
    pub distance_threshold: f64,
    pub hit_counter_max: i64,
    pub initialization_delay: i64,
    pub past_detections_length: usize,
    /// Re-identification threshold and hit counter max.
    pub reid: Option<(f64, i64)>,
}

/// A norfair `Tracker` with a scalar distance.
#[derive(Debug)]
pub struct Tracker {
    pub settings: TrackerSettings,
    pub objects: Vec<TrackedObject>,
}

impl Tracker {
    pub fn new(settings: TrackerSettings) -> Self {
        Self {
            settings,
            objects: Vec::new(),
        }
    }

    /// Match detections to the objects at `indices`, updating the matched
    /// ones. Returns the unmatched detections, and the matched and unmatched
    /// object indices.
    fn match_detections(
        &mut self,
        indices: &[usize],
        detections: Vec<Detection>,
        ids: &mut IdSource,
    ) -> (Vec<Detection>, Vec<usize>, Vec<usize>) {
        if detections.is_empty() {
            return (Vec::new(), Vec::new(), indices.to_vec());
        }

        let cols = indices.len();
        let mut matrix = vec![f32::INFINITY; detections.len() * cols];

        for (r, det) in detections.iter().enumerate() {
            for (c, &o) in indices.iter().enumerate() {
                let obj = &self.objects[o];

                if det.label == obj.label {
                    matrix[r * cols + c] = frigate_distance(det.points, obj.estimate()) as f32;
                }
            }
        }

        let pairs = if cols == 0 {
            Vec::new()
        } else {
            match_greedy(matrix, cols, self.settings.distance_threshold)
        };

        if pairs.is_empty() {
            return (detections, Vec::new(), indices.to_vec());
        }

        let mut matched_rows = vec![false; detections.len()];
        let mut matched_cols = vec![false; cols];

        for &(r, c) in &pairs {
            matched_rows[r] = true;
            matched_cols[c] = true;
        }

        let mut slots: Vec<Option<Detection>> = detections.into_iter().map(Some).collect();
        let mut matched = Vec::new();

        for &(r, c) in &pairs {
            let det = slots[r].take().expect("each row matches once");
            self.objects[indices[c]].hit(det, ids);
            matched.push(indices[c]);
        }

        let unmatched_dets = slots.into_iter().flatten().collect();
        let unmatched_objs = indices
            .iter()
            .zip(&matched_cols)
            .filter(|(_, m)| !**m)
            .map(|(&i, _)| i)
            .collect();
        (unmatched_dets, matched, unmatched_objs)
    }

    /// Merge initializing objects that look like lost ones into them.
    fn reidentify(&mut self, objects: &[usize], candidates: &[usize]) {
        let Some((threshold, _)) = self.settings.reid else {
            return;
        };

        if candidates.is_empty() || objects.is_empty() {
            return;
        }

        let cols = objects.len();
        let mut matrix = vec![f32::INFINITY; candidates.len() * cols];

        for (r, &cand) in candidates.iter().enumerate() {
            for (c, &o) in objects.iter().enumerate() {
                let (cand, obj) = (&self.objects[cand], &self.objects[o]);

                if cand.label == obj.label {
                    matrix[r * cols + c] = histogram_distance(cand, obj) as f32;
                }
            }
        }

        let mut removed = Vec::new();

        for (r, c) in match_greedy(matrix, cols, threshold) {
            let candidate = self.objects[candidates[r]].clone();
            self.objects[objects[c]].merge(candidate);
            removed.push(candidates[r]);
        }

        removed.sort_unstable();

        for i in removed.into_iter().rev() {
            self.objects.remove(i);
        }
    }

    /// norfair's `Tracker.update`: step every object, match the detections,
    /// and start objects for the rest. Returns the active objects.
    pub fn update(
        &mut self,
        mut detections: Vec<Detection>,
        transform: Option<&Transform>,
        ids: &mut IdSource,
    ) -> Vec<&TrackedObject> {
        if let Some(t) = transform {
            for det in &mut detections {
                det.absolute_points = t.rel_to_abs(det.absolute_points);
            }
        }

        let mut alive = Vec::new();
        let mut dead = Vec::new();

        if self.settings.reid.is_none() {
            self.objects.retain(|o| o.hit_counter_is_positive());
            alive.extend(0..self.objects.len());
        } else {
            self.objects.retain(|o| o.reid_hit_counter_is_positive());

            for (i, o) in self.objects.iter().enumerate() {
                if o.hit_counter_is_positive() {
                    alive.push(i);
                } else {
                    dead.push(i);
                }
            }
        }

        for obj in &mut self.objects {
            obj.tracker_step();
            obj.update_transform(transform);
        }

        let initialized: Vec<usize> = alive
            .iter()
            .copied()
            .filter(|&i| !self.objects[i].is_initializing)
            .collect();
        let initializing: Vec<usize> = alive
            .iter()
            .copied()
            .filter(|&i| self.objects[i].is_initializing)
            .collect();
        let (unmatched, _, unmatched_initialized) =
            self.match_detections(&initialized, detections, ids);
        let (unmatched, matched_initializing, _) =
            self.match_detections(&initializing, unmatched, ids);

        let mut reid_objects = unmatched_initialized;
        reid_objects.extend(dead);
        self.reidentify(&reid_objects, &matched_initializing);

        for det in unmatched {
            let s = &self.settings;
            let is_initializing = 1 <= s.initialization_delay;
            let filter = KalmanFilter::new(s.filter, det.absolute_points);
            let label = det.label.clone();
            let past = if s.past_detections_length > 0 {
                vec![det.clone()]
            } else {
                Vec::new()
            };
            let mut obj = TrackedObject {
                hit_counter: 1,
                hit_counter_max: s.hit_counter_max,
                initialization_delay: s.initialization_delay,
                reid_hit_counter_max: s.reid.map(|(_, max)| max),
                reid_hit_counter: None,
                last_detection: det,
                age: 0,
                is_initializing,
                global_id: None,
                past_detections: past,
                past_detections_length: s.past_detections_length,
                filter,
                label,
                abs_to_rel: None,
            };

            if !is_initializing {
                obj.global_id = Some(ids.next());
            }

            obj.update_transform(transform);
            self.objects.push(obj);
        }

        self.objects
            .iter()
            .filter(|o| !o.is_initializing && o.hit_counter_is_positive())
            .collect()
    }

    /// Stop tracking an object, as Frigate did for expired ones.
    pub fn remove(&mut self, global_id: u64) {
        self.objects.retain(|o| o.global_id != Some(global_id));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matching_is_greedy_on_the_smallest_distance() {
        let matrix = vec![1.0, 0.5, 0.2, 3.0];
        assert_eq!(match_greedy(matrix, 2, 2.5), vec![(1, 0), (0, 1)]);
    }

    #[test]
    fn distance_is_zero_for_the_same_box() {
        assert_eq!(
            frigate_distance([0.0, 0.0, 10.0, 20.0], [0.0, 0.0, 10.0, 20.0]),
            0.0
        );
        assert!(frigate_distance([0.0, 0.0, 0.0, 20.0], [0.0, 0.0, 10.0, 20.0]).is_infinite());
    }
}
