//! The decoders against outputs recorded from Frigate's Python detectors.
//!
//! The fixtures come from `gen_fixtures.py`, run against the last commit that
//! had the Python detectors.

use std::path::Path;

use frigate_detector::decode::{ModelType, Output, decode};
use serde::Deserialize;

const TOLERANCE: f32 = 1e-4;

#[derive(Deserialize)]
struct Fixture {
    model_type: ModelType,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    seed: u64,
    width: usize,
    height: usize,
    outputs: Vec<Output>,
    expected: Output,
    detections: usize,
}

fn check(name: &str) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(format!("{name}.json"));
    let fixture: Fixture = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert!(!fixture.cases.is_empty());

    for case in fixture.cases {
        let actual = decode(fixture.model_type, &case.outputs, case.width, case.height)
            .unwrap_or_else(|e| panic!("{name} seed {}: {e}", case.seed));
        let found = actual.iter().filter(|row| row[1] > 0.0).count();
        assert_eq!(
            found, case.detections,
            "{name} seed {}: detection count",
            case.seed
        );

        for (i, (row, expected)) in actual
            .iter()
            .zip(case.expected.data.as_chunks::<6>().0)
            .enumerate()
        {
            for (j, (a, e)) in row.iter().zip(expected).enumerate() {
                assert!(
                    (a - e).abs() <= TOLERANCE,
                    "{name} seed {}: row {i} column {j} is {a}, Python gave {e}\n  rust   {row:?}\n  python {expected:?}",
                    case.seed
                );
            }
        }
    }
}

#[test]
fn dfine() {
    check("dfine");
}

#[test]
fn rfdetr() {
    check("rfdetr");
}

#[test]
fn yolonas() {
    check("yolonas");
}

#[test]
fn yolo_generic_nms() {
    check("yolo-generic-nms");
}

#[test]
fn yolo_generic_nms_transposed() {
    check("yolo-generic-nms-transposed");
}

#[test]
fn yolo_generic_multipart() {
    check("yolo-generic-multipart");
}

#[test]
fn yolox() {
    check("yolox");
}

#[test]
fn ssd() {
    check("ssd");
}

#[test]
fn ssd_postprocess() {
    check("ssd-postprocess");
}
