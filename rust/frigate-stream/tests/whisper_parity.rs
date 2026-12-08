//! The Whisper live transcriber against what Frigate's Python code gave
//! (fixtures from tests/gen_whisper_fixtures.py: faster-whisper tiny behind
//! whisper_online, fed 0.975 s chunks).
//!
//! The log-mel features are checked always. The rest needs the models and
//! ONNX Runtime: set FRIGATE_WHISPER_DIR to a model cache directory (the
//! models are downloaded into its whisper-onnx/ when missing) holding the
//! fixture's speech in wavs/, and ORT_DYLIB_PATH to libonnxruntime.

use std::path::{Path, PathBuf};

use frigate_stream::transcribe::whisper::mel::Mel;
use frigate_stream::transcribe::whisper::tokenizer::WhisperTokenizer;
use frigate_stream::transcribe::{BackendKind, TranscriptionConfig, whisper};
use serde::Deserialize;
use serde_json::Value;

const FIXTURE: &str = include_str!("fixtures/whisper.json");
const CHUNK: usize = 15600;

#[derive(Deserialize)]
struct Fixture {
    layout: Vec<Value>,
    cases: Vec<Case>,
    tokenizer: Tokens,
    mel: MelReference,
}

#[derive(Deserialize)]
struct Case {
    language: String,
    events: Vec<Value>,
}

#[derive(Deserialize)]
struct Tokens {
    encode: Vec<(String, Vec<u32>)>,
    non_speech_tokens: Vec<u32>,
    split_to_word_tokens: Vec<Split>,
}

/// Tokens, their words and each word's tokens.
type Split = (Vec<u32>, Vec<String>, Vec<Vec<u32>>);

#[derive(Deserialize)]
struct MelReference {
    pcm: Vec<i16>,
    frames: usize,
    features: Vec<Vec<f32>>,
}

fn fixture() -> Fixture {
    serde_json::from_str(FIXTURE).unwrap()
}

#[test]
fn features_match_faster_whisper() {
    let reference = fixture().mel;
    let audio: Vec<f32> = reference.pcm.iter().map(|&s| s as f32 / 32768.0).collect();
    let features = Mel::new().features(&audio).drop_last();
    assert_eq!(features.frames, reference.frames);
    let mut worst = 0.0f32;

    for (frame, mels) in reference.features.iter().enumerate() {
        for (mel, want) in mels.iter().enumerate() {
            let got = features.data[mel * features.frames + frame];
            worst = worst.max((got - want).abs());
        }
    }

    assert!(worst < 1e-4, "largest feature difference {worst}");
}

fn setup() -> Option<(PathBuf, PathBuf)> {
    let dir = PathBuf::from(std::env::var_os("FRIGATE_WHISPER_DIR")?);
    let library = PathBuf::from(std::env::var_os("ORT_DYLIB_PATH")?);
    Some((dir, library))
}

fn read_wav(path: &Path) -> Vec<i16> {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut pos = 12;

    while pos + 8 <= data.len() {
        let size = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize;

        if &data[pos..pos + 4] == b"data" {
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

fn words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|w| {
            w.chars()
                .filter(|c| c.is_alphanumeric())
                .collect::<String>()
                .to_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect()
}

/// Word error rate of `got` against `want`.
fn wer(want: &[String], got: &[String]) -> f64 {
    let mut row: Vec<usize> = (0..=got.len()).collect();

    for (i, w) in want.iter().enumerate() {
        let mut previous = row[0];
        row[0] = i + 1;

        for (j, g) in got.iter().enumerate() {
            let substitution = previous + usize::from(w != g);
            previous = row[j + 1];
            row[j + 1] = substitution.min(row[j] + 1).min(row[j + 1] + 1);
        }
    }

    row[got.len()] as f64 / want.len().max(1) as f64
}

#[test]
fn the_tokenizer_matches_faster_whisper() {
    let Some((dir, _)) = setup() else {
        eprintln!("skipped: FRIGATE_WHISPER_DIR and ORT_DYLIB_PATH are not set");
        return;
    };
    let path = dir.join("whisper-onnx/tokenizer.json");

    if !path.is_file() {
        eprintln!("skipped: {} is missing", path.display());
        return;
    }

    let tokenizer = WhisperTokenizer::load(&path).unwrap();
    let reference = fixture().tokenizer;

    for (text, ids) in &reference.encode {
        assert_eq!(&tokenizer.encode(text), ids, "{text:?}");
    }

    let suppressed = tokenizer.suppressed();
    assert!(
        reference
            .non_speech_tokens
            .iter()
            .all(|t| suppressed.contains(t))
    );
    assert_eq!(suppressed.len(), reference.non_speech_tokens.len() + 6);

    for (tokens, words, groups) in &reference.split_to_word_tokens {
        // faster-whisper splits the text tokens with end of text appended
        let mut tokens = tokens.clone();
        tokens.push(tokenizer.eot);
        let split = tokenizer.split_to_words(&tokens);
        let got: Vec<&String> = split.iter().map(|(w, _)| w).collect();
        let got_groups: Vec<&Vec<u32>> = split.iter().map(|(_, g)| g).collect();
        assert_eq!(got, words.iter().collect::<Vec<_>>(), "{tokens:?}");
        assert_eq!(got_groups, groups.iter().collect::<Vec<_>>());
    }
}

#[test]
fn transcripts_follow_faster_whisper() {
    let Some((dir, library)) = setup() else {
        eprintln!("skipped: FRIGATE_WHISPER_DIR and ORT_DYLIB_PATH are not set");
        return;
    };
    let fixture = fixture();
    let mut samples: Vec<i16> = Vec::new();

    for part in &fixture.layout {
        if let Some(seconds) = part.get("silence").and_then(Value::as_f64) {
            samples.extend(std::iter::repeat_n(0, (seconds * 16000.0) as usize));
        } else {
            let name = part["wav"].as_str().unwrap();
            samples.extend(read_wav(&dir.join("wavs").join(name)));
        }
    }

    // the end of the audio closes the utterance, as the generator does
    let env = frigate_stream::model::init_runtime(&library).unwrap();

    for case in &fixture.cases {
        let config = TranscriptionConfig {
            backend: BackendKind::Whisper,
            language: case.language.clone(),
            device: "CPU".into(),
            model_dir: dir.clone(),
            enrichment_socket: None,
            genai: None,
        };
        let backend = whisper::backend(&config, Some(&env)).unwrap();
        let mut transcriber = backend.transcriber("test", 0.0).unwrap();
        let started = std::time::Instant::now();
        let mut published = Vec::new();

        for (index, chunk) in samples.as_chunks::<CHUNK>().0.iter().enumerate() {
            if let Some(update) = transcriber.accept(chunk).unwrap() {
                eprintln!("{index:>3} {} {}", update.endpoint, update.text);
                published.push(update.text.clone());

                if update.endpoint {
                    let tail = transcriber.reset().unwrap_or_default();
                    published.push(tail);
                }
            }
        }

        let elapsed = started.elapsed().as_secs_f64();
        let audio = samples.len() as f64 / 16000.0;
        let want = case
            .events
            .iter()
            .filter_map(|e| e.get("text").and_then(Value::as_str))
            .next_back()
            .unwrap();
        let got = published
            .iter()
            .rev()
            .find(|t| !t.trim().is_empty())
            .cloned()
            .unwrap_or_default();
        let rate = wer(&words(want), &words(&got));

        eprintln!(
            "language {}: {audio:.1} s of audio in {elapsed:.1} s (real time factor {:.2}), WER {:.1}%",
            case.language,
            elapsed / audio,
            rate * 100.0
        );
        eprintln!("want: {want}\ngot:  {got}");
        // greedy decoding where faster-whisper searched 5 beams: "dishonoured"
        // for "dishonored" is the one word apart now
        assert!(rate < 0.05, "word error rate {rate}");
    }
}
