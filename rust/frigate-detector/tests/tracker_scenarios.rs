//! Whole camera pipelines against the Python tracker: the same synthetic
//! scenes, through motion detection, regions, a stand in detector and
//! tracking, must give the same tracked objects frame by frame.
//!
//! The fixtures come from `gen_tracker_fixtures.py` (see tracker_parity.rs).

mod common;

use common::{FakeDetector, frame_time, scenario, synth_frame};
use frigate_detector::track::camera::{Camera, PtzState, object_json};
use serde_json::Value;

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
    let scenario = scenario(name);
    let spec = &scenario.spec;
    let mut camera = Camera::new(scenario.config.clone(), spec.grid.clone());
    let mut detector = FakeDetector { truth: Vec::new() };
    assert_eq!(scenario.results.len(), spec.frames.len());
    let mut objects_seen = 0;

    for (t, expected) in scenario.results.iter().enumerate() {
        let frame = synth_frame(spec, t);
        let frame_time = frame_time(t);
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
