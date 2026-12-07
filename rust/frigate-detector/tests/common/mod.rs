//! What the tracker tests share: the scenario fixtures and the synthetic
//! frames and stand in detector they were recorded with.

#![allow(dead_code)]

use std::path::Path;

use frigate_detector::track::BoxI;
use frigate_detector::track::camera::{CameraConfig, RegionDetection, RegionDetector};
use frigate_detector::track::regions::RegionGrid;
use serde::Deserialize;
use serde_json::Value;

pub type GroundTruth = (String, i64, i64, i64, i64, f64, i64);

#[derive(Deserialize)]
pub struct Spec {
    pub width: usize,
    pub height: usize,
    pub noise: u32,
    pub frames: Vec<Vec<GroundTruth>>,
    pub brightness: Vec<i64>,
    pub grid: RegionGrid,
}

#[derive(Deserialize)]
pub struct Expected {
    pub frame_time: f64,
    pub objects: Vec<Value>,
    pub motion_boxes: Vec<BoxI>,
    pub regions: Vec<BoxI>,
}

#[derive(Deserialize)]
pub struct Scenario {
    pub spec: Spec,
    pub config: CameraConfig,
    pub results: Vec<Expected>,
}

fn hash_noise(x: u32, y: u32, t: u64) -> u32 {
    let salt = (t.wrapping_mul(83492791) & 0xFFFF_FFFF) as u32;
    let mut h = x.wrapping_mul(73856093) ^ y.wrapping_mul(19349663) ^ salt;
    h ^= h >> 13;
    h = h.wrapping_mul(0x5BD1E995);
    h ^ (h >> 15)
}

/// Frame t of a scenario, drawn as `synth_frame` draws it.
pub fn synth_frame(spec: &Spec, t: usize) -> Vec<u8> {
    let (w, h) = (spec.width, spec.height);
    let amp = spec.noise as i64;
    let mut frame = vec![0u8; w * h * 3 / 2];

    for y in 0..h {
        for x in 0..w {
            let n = (hash_noise(x as u32, y as u32, t as u64) % (2 * spec.noise + 1)) as i64 - amp;
            let base =
                40 + (x as i64 * 100) / w as i64 + (y as i64 * 60) / h as i64 + spec.brightness[t];
            frame[y * w + x] = (base + n).clamp(0, 255) as u8;
        }
    }

    for (_, x1, y1, x2, y2, _, intensity) in &spec.frames[t] {
        for y in (*y1).max(0)..(*y2).min(h as i64) {
            for x in (*x1).max(0)..(*x2).min(w as i64) {
                let v = intensity + ((x + y) % 3) * 6;
                frame[y as usize * w + x as usize] = v.clamp(0, 255) as u8;
            }
        }
    }

    for (i, v) in frame[w * h..].iter_mut().enumerate() {
        *v = (128 + ((i + t) % 9) as i64 - 4) as u8;
    }

    frame
}

/// The objects whose centers lie in a region, clipped to it, as
/// `fake_detect` reports them.
pub struct FakeDetector {
    pub truth: Vec<GroundTruth>,
}

impl RegionDetector for FakeDetector {
    fn detect(&mut self, _frame: &[u8], region: BoxI) -> Vec<RegionDetection> {
        let size = (region[2] - region[0]) as f64;
        let mut found: Vec<RegionDetection> = self
            .truth
            .iter()
            .filter(|(_, x1, y1, x2, y2, _, _)| {
                let cx = (x1 + x2) as f64 / 2.0;
                let cy = (y1 + y2) as f64 / 2.0;
                region[0] as f64 <= cx
                    && cx < region[2] as f64
                    && region[1] as f64 <= cy
                    && cy < region[3] as f64
            })
            .map(|(label, x1, y1, x2, y2, score, _)| RegionDetection {
                label: label.clone(),
                score: *score as f32 as f64,
                bbox: [
                    ((y1 - region[1]) as f64 / size).max(0.0) as f32,
                    ((x1 - region[0]) as f64 / size).max(0.0) as f32,
                    ((y2 - region[1]) as f64 / size).min(1.0) as f32,
                    ((x2 - region[0]) as f64 / size).min(1.0) as f32,
                ],
            })
            .collect();
        found.sort_by(|a, b| b.score.total_cmp(&a.score));
        found.truncate(20);
        found
    }
}

/// A scenario fixture, `default`, `classifier_max_frames` or `skip_motion`.
pub fn scenario(name: &str) -> Scenario {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/tracker")
        .join(format!("scenario-{name}.json"));
    serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap()
}

/// The time of frame t of a scenario.
pub fn frame_time(t: usize) -> f64 {
    1700000000.0 + t as f64 * 0.2
}
