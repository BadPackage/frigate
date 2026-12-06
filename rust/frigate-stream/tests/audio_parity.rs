//! Audio detection against what Frigate's Python audio detector did with the
//! TFLite model, recorded by `gen_audio_fixtures.py`.
//!
//! The levels and the labels heard, published and reported as activity are
//! checked against the recorded TFLite scores everywhere. The ONNX model is
//! checked against those scores too when it and ONNX Runtime are at hand:
//!
//!     FRIGATE_AUDIO_MODEL=/path/to/cpu_audio_model.onnx \
//!     ORT_DYLIB_PATH=/path/to/libonnxruntime.so cargo test --test audio_parity

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use base64::Engine;
use frigate_stream::classify::{self, CHUNK_SAMPLES};
use frigate_stream::config::AudioConfig;
use frigate_stream::model::{Model, init_runtime};
use serde::Deserialize;

/// The int8 model's scores move in steps of 1/256, and one step of its
/// logits moves a score near 0.5 by up to 22 of those. Float differences in
/// the spectrogram can shift a logit by a step, rarely.
const SCORE_TOLERANCE: f32 = 22.0 / 256.0;

#[derive(Deserialize)]
struct Fixture {
    configs: BTreeMap<String, Config>,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Config {
    min_volume: f64,
    listen: Vec<String>,
    filters: BTreeMap<String, Filter>,
    labelmap: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct Filter {
    threshold: f64,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    pcm: String,
    score_steps: Vec<i32>,
    rms: f64,
    dbfs: f64,
    results: BTreeMap<String, Expected>,
}

#[derive(Deserialize)]
struct Expected {
    heard: Vec<(String, f32)>,
    published: Option<Vec<String>>,
    activity: Vec<(String, f32)>,
}

impl Config {
    fn audio(&self) -> AudioConfig {
        AudioConfig {
            enabled: true,
            min_volume: self.min_volume,
            listen: self.listen.clone(),
            thresholds: self
                .filters
                .iter()
                .map(|(label, filter)| (label.clone(), filter.threshold))
                .collect(),
            labelmap: self
                .labelmap
                .iter()
                .map(|(index, label)| (index.parse().unwrap(), label.clone()))
                .collect(),
            threads: 1,
        }
    }
}

impl Case {
    fn samples(&self) -> Vec<i16> {
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(&self.pcm)
            .unwrap();
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| i16::from_le_bytes(b))
            .collect()
    }

    fn scores(&self) -> Vec<f32> {
        self.score_steps.iter().map(|&s| s as f32 / 256.0).collect()
    }
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fixture() -> Fixture {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/audio.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Labels with their scores, best first; numpy orders tied scores as it
/// likes, so ties are put in label order on both sides.
fn sorted(mut detections: Vec<(String, f32)>) -> Vec<(String, f32)> {
    detections.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    detections
}

type Labeled = Vec<(String, f32)>;

/// What audio detection does with a chunk's scores, as the fixture records
/// it: the labels heard, the labels published and the activity reported.
fn run(
    scores: &[f32],
    rms: f64,
    config: &AudioConfig,
    labels: &[String],
) -> (Labeled, Option<Vec<String>>, Labeled) {
    if rms < config.min_volume {
        return (Vec::new(), None, Vec::new());
    }

    let labels = classify::merge_labels(labels, &config.labelmap);
    let heard = classify::heard(scores, &labels);
    let found = classify::detections(&heard, config);
    let mut published: Vec<String> = found.iter().map(|(l, _)| l.clone()).collect();
    published.sort();
    (sorted(heard), Some(published), sorted(found))
}

fn check_results(case: &Case, scores: &[f32], fixture: &Fixture, labels: &[String], source: &str) {
    for (key, config) in &fixture.configs {
        let expected = &case.results[key];
        let (heard, published, activity) = run(scores, case.rms, &config.audio(), labels);
        let mut expected_published = expected.published.clone();

        if let Some(published) = &mut expected_published {
            published.sort();
        }

        let what = format!("{} with the {key} config from {source}", case.name);
        assert_eq!(heard, sorted(expected.heard.clone()), "{what}: heard");
        assert_eq!(published, expected_published, "{what}: published");
        assert_eq!(
            activity,
            sorted(expected.activity.clone()),
            "{what}: activity"
        );
    }
}

#[test]
fn levels_match_python() {
    for case in fixture().cases {
        let samples = case.samples();
        assert_eq!(samples.len(), CHUNK_SAMPLES);
        let (rms, dbfs) = classify::levels(&samples);

        assert!(
            (rms - case.rms).abs() <= 1e-5 * case.rms.max(1.0),
            "{}: rms {rms}, Python gave {}",
            case.name,
            case.rms
        );
        assert!(
            (dbfs - case.dbfs).abs() <= 1e-4,
            "{}: dBFS {dbfs}, Python gave {}",
            case.name,
            case.dbfs
        );
    }
}

#[test]
fn detections_match_python() {
    let fixture = fixture();
    let labels = classify::load_labels(&root().join("audio-labelmap.txt")).unwrap();

    for case in &fixture.cases {
        check_results(case, &case.scores(), &fixture, &labels, "the TFLite scores");
    }
}

#[test]
fn the_onnx_model_matches_tflite() {
    let (Some(model), Some(library)) = (
        std::env::var_os("FRIGATE_AUDIO_MODEL"),
        std::env::var_os("ORT_DYLIB_PATH"),
    ) else {
        eprintln!("FRIGATE_AUDIO_MODEL or ORT_DYLIB_PATH is not set, skipping the model");
        return;
    };

    let fixture = fixture();
    let labels = classify::load_labels(&root().join("audio-labelmap.txt")).unwrap();
    let env = init_runtime(Path::new(&library)).unwrap();
    let mut model = Model::load(&env, Path::new(&model), 1).unwrap();
    let mut exact = 0;

    for case in &fixture.cases {
        let samples = case.samples();
        let scores = model.scores(classify::waveform(&samples)).unwrap();
        let expected = case.scores();
        let worst = scores
            .iter()
            .zip(&expected)
            .map(|(a, e)| (a - e).abs())
            .fold(0.0, f32::max);

        assert!(
            worst <= SCORE_TOLERANCE,
            "{}: a score is off by {worst}",
            case.name
        );

        if worst == 0.0 {
            exact += 1;
        }

        check_results(case, &scores, &fixture, &labels, "the ONNX model");
    }

    eprintln!(
        "{exact} of {} cases match TFLite exactly",
        fixture.cases.len()
    );
}
