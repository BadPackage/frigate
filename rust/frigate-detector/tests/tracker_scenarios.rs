//! Whole camera pipelines against the Python tracker: the same synthetic
//! scenes, through motion detection, regions, a stand in detector and
//! tracking, must give the same tracked objects frame by frame.
//!
//! The fixtures come from `gen_tracker_fixtures.py` (see tracker_parity.rs).

use std::path::Path;

use frigate_detector::track::BoxI;
use frigate_detector::track::camera::{
    Camera, CameraConfig, PtzState, RegionDetection, RegionDetector, object_json,
};
use frigate_detector::track::regions::RegionGrid;
use serde::Deserialize;
use serde_json::Value;

type GroundTruth = (String, i64, i64, i64, i64, f64, i64);

#[derive(Deserialize)]
struct Spec {
    width: usize,
    height: usize,
    noise: u32,
    frames: Vec<Vec<GroundTruth>>,
    brightness: Vec<i64>,
    grid: RegionGrid,
}

#[derive(Deserialize)]
struct Expected {
    frame_time: f64,
    objects: Vec<Value>,
    motion_boxes: Vec<BoxI>,
    regions: Vec<BoxI>,
}

#[derive(Deserialize)]
struct Scenario {
    spec: Spec,
    config: CameraConfig,
    results: Vec<Expected>,
}

fn hash_noise(x: u32, y: u32, t: u64) -> u32 {
    let salt = (t.wrapping_mul(83492791) & 0xFFFF_FFFF) as u32;
    let mut h = x.wrapping_mul(73856093) ^ y.wrapping_mul(19349663) ^ salt;
    h ^= h >> 13;
    h = h.wrapping_mul(0x5BD1E995);
    h ^ (h >> 15)
}

/// Frame t of a scenario, drawn as `synth_frame` draws it.
fn synth_frame(spec: &Spec, t: usize) -> Vec<u8> {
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
struct FakeDetector {
    truth: Vec<GroundTruth>,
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

fn close(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            let (x, y) = (x.as_f64().unwrap(), y.as_f64().unwrap());
            x == y || (x - y).abs() <= 1e-9 * x.abs().max(y.abs())
        }
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(a, b)| close(a, b))
        }
        _ => a == b,
    }
}

fn check(name: &str) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/tracker")
        .join(format!("scenario-{name}.json"));
    let scenario: Scenario =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let spec = &scenario.spec;
    let mut camera = Camera::new(scenario.config.clone(), spec.grid.clone());
    let mut detector = FakeDetector { truth: Vec::new() };
    assert_eq!(scenario.results.len(), spec.frames.len());
    let mut objects_seen = 0;

    for (t, expected) in scenario.results.iter().enumerate() {
        let frame = synth_frame(spec, t);
        let frame_time = 1700000000.0 + t as f64 * 0.2;
        assert_eq!(frame_time, expected.frame_time);
        detector.truth = spec.frames[t].clone();
        let result = camera.process(&frame, frame_time, &PtzState::default(), &mut detector);

        assert_eq!(
            result.motion_boxes, expected.motion_boxes,
            "{name} frame {t}: motion boxes"
        );

        let mut regions = result.regions.clone();
        let mut expected_regions = expected.regions.clone();
        regions.sort();
        expected_regions.sort();
        assert_eq!(regions, expected_regions, "{name} frame {t}: regions");

        assert_eq!(
            result.objects.len(),
            expected.objects.len(),
            "{name} frame {t}: objects\n  rust   {:?}\n  python {:?}",
            result
                .objects
                .iter()
                .map(|(o, _)| (o.label(), o.bbox()))
                .collect::<Vec<_>>(),
            expected
                .objects
                .iter()
                .map(|o| (&o["label"], &o["box"]))
                .collect::<Vec<_>>(),
        );

        for ((obj, attributes), want) in result.objects.iter().zip(&expected.objects) {
            let mut got = object_json(obj, attributes);
            assert!(
                got["id"]
                    .as_str()
                    .unwrap()
                    .starts_with(&format!("{}-", want["start_time"])),
                "{name} frame {t}: id {} for start time {}",
                got["id"],
                want["start_time"]
            );
            got["id"] = Value::Null;

            for (key, value) in want.as_object().unwrap() {
                assert!(
                    close(&got[key], value),
                    "{name} frame {t}: {key} is {}, Python gave {value}\n  rust   {got}\n  python {want}",
                    got[key]
                );
            }

            assert_eq!(
                got.as_object().unwrap().len(),
                want.as_object().unwrap().len()
            );
            objects_seen += 1;
        }
    }

    assert!(objects_seen > 50, "{name}: too few objects to compare");
}

#[test]
fn default_scenario_matches_python() {
    check("default");
}

#[test]
fn classifier_and_max_frames_scenario_matches_python() {
    check("classifier_max_frames");
}

#[test]
fn skip_motion_scenario_matches_python() {
    check("skip_motion");
}
