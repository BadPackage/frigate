//! The zipformer live transcriber against what sherpa-onnx gave Python
//! (fixtures from tests/gen_zipformer_fixtures.py).
//!
//! The features are checked always. The transcripts need the model and
//! ONNX Runtime: set FRIGATE_ZIPFORMER_DIR to a model cache directory
//! holding sherpa-onnx/{encoder,decoder,joiner}.onnx, tokens.txt and the
//! model repo's test_wavs/, and ORT_DYLIB_PATH to libonnxruntime.

use std::path::{Path, PathBuf};

use base64::Engine;
use frigate_stream::transcribe::fbank::{FEATURE_DIM, Fbank};
use frigate_stream::transcribe::{BackendKind, TranscriptionConfig, zipformer};
use serde::Deserialize;

const FIXTURE: &str = include_str!("fixtures/zipformer.json");
const CHUNK: usize = 15600;

#[derive(Deserialize)]
struct Fixture {
    fbank: Features,
    transcripts: Vec<Case>,
}

#[derive(Deserialize)]
struct Features {
    frames: usize,
    features: String,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    parts: Vec<String>,
    published: Vec<(usize, String, bool)>,
}

fn fixture() -> Fixture {
    serde_json::from_str(FIXTURE).unwrap()
}

/// The generator's triangle wave with noise.
fn signal() -> Vec<i16> {
    let mut state: u64 = 12345;

    (0..2 * CHUNK)
        .map(|n| {
            state = (1103515245 * state + 12345) % (1 << 31);
            let noise = ((state >> 16) % 2001) as i64 - 1000;
            let phase = (n % 160) as i64;
            let triangle = if phase < 80 {
                phase * 150
            } else {
                (160 - phase) * 150
            } - 6000;
            (triangle + noise) as i16
        })
        .collect()
}

#[test]
fn features_match_kaldi_native_fbank() {
    let fixture = fixture();
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(&fixture.fbank.features)
        .unwrap();
    let expected: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let mut fbank = Fbank::new();

    for chunk in signal().chunks(CHUNK) {
        let samples: Vec<f32> = chunk.iter().map(|&s| s as f32 / 32768.0).collect();
        fbank.accept(&samples);
    }

    assert_eq!(fbank.frames_ready(), fixture.fbank.frames);
    let mut worst = 0.0f32;

    for (index, want) in expected.as_chunks::<FEATURE_DIM>().0.iter().enumerate() {
        let got = fbank.frame(index).unwrap();

        for (g, w) in got.iter().zip(want) {
            worst = worst.max((g - w).abs());
        }
    }

    assert!(worst < 1e-3, "largest feature difference {worst}");
}

fn read_wav(path: &Path) -> Vec<i16> {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    // the test wavs are plain 44 byte headers of 16 kHz mono 16-bit PCM
    let mut pos = 12;

    while pos + 8 <= data.len() {
        let id = &data[pos..pos + 4];
        let size = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize;

        if id == b"data" {
            return data[pos + 8..pos + 8 + size]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| i16::from_le_bytes(*b))
                .collect();
        }

        pos += 8 + size + (size & 1);
    }

    panic!("{} has no data chunk", path.display());
}

fn model_dir() -> Option<PathBuf> {
    let dir = std::env::var_os("FRIGATE_ZIPFORMER_DIR")?;
    std::env::var_os("ORT_DYLIB_PATH")?;
    Some(PathBuf::from(dir))
}

#[test]
fn transcripts_match_sherpa_onnx() {
    let Some(dir) = model_dir() else {
        eprintln!("skipped: FRIGATE_ZIPFORMER_DIR and ORT_DYLIB_PATH are not set");
        return;
    };

    let library = PathBuf::from(std::env::var_os("ORT_DYLIB_PATH").unwrap());
    let env = frigate_stream::model::init_runtime(&library).unwrap();
    let config = TranscriptionConfig {
        backend: BackendKind::Zipformer,
        language: "en".into(),
        device: "CPU".into(),
        model_dir: dir.clone(),
        enrichment_socket: None,
        genai: None,
    };
    let backend = zipformer::backend(&config, Some(&env)).unwrap();

    for case in fixture().transcripts {
        let mut samples = Vec::new();

        for part in &case.parts {
            if part == "3 s" {
                samples.extend(std::iter::repeat_n(0i16, 3 * 16000));
            } else {
                samples.extend(read_wav(&dir.join("test_wavs").join(part)));
            }
        }

        let mut transcriber = backend.transcriber("test", 0.0).unwrap();
        let mut published = Vec::new();
        let started = std::time::Instant::now();

        for (index, chunk) in samples.as_chunks::<CHUNK>().0.iter().enumerate() {
            if let Some(update) = transcriber.accept(chunk).unwrap() {
                published.push((index, update.text.clone(), update.endpoint));

                if update.endpoint {
                    transcriber.reset();
                }
            }
        }

        let audio = samples.len() as f64 / 16000.0;
        eprintln!(
            "{}: {:.1} s of audio in {:.2} s",
            case.name,
            audio,
            started.elapsed().as_secs_f64()
        );
        assert_eq!(published, case.published, "{}", case.name);
    }
}
