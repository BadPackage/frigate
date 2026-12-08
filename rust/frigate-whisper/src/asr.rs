//! What whisper_online's FasterWhisperASR asked of faster-whisper's
//! BatchedInferencePipeline: the speech in a buffer, found by the VAD and
//! collected into chunks of up to 30 seconds, each transcribed without
//! timestamps after the prompt, with word times and each chunk's no speech
//! probability.
//!
//! Two things differ from faster-whisper, which ran CTranslate2:
//! - decoding is greedy where it searched 5 beams;
//! - word times are spread over the chunk's speech by word length, where it
//!   aligned them with the decoder's cross attention, which the ONNX export
//!   doesn't expose. The streaming policy only compares them to within a
//!   second, and they still fall inside the speech the VAD found.

use std::path::Path;
use std::sync::Mutex;

use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::{DynValue, Tensor};
use serde::{Deserialize, Serialize};

use crate::mel::{Features, Mel, N_FRAMES, N_MELS};
use crate::tokenizer::{WhisperTokenizer, merge_punctuations};
use crate::vad::{TimestampsMap, Vad, collect_chunks};
use crate::{cpu_session, lock};

/// The model's maximum sequence length.
const MAX_LENGTH: usize = 448;
const HEAD_DIM: usize = 64;
/// Segments with no-speech probability above this threshold are filtered out.
const MAX_NO_SPEECH_PROB: f32 = 0.9;

/// A transcribed segment with its words, on the buffer's timeline.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Segment {
    pub end: f64,
    pub no_speech_prob: f32,
    /// (start, end, word with its leading space)
    pub words: Vec<(f64, f64, String)>,
}

/// Transcribed text and resolved ISO language code for a recording clip.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecordingTranscript {
    pub text: String,
    pub language: String,
}

pub struct Asr {
    encoder: Mutex<Session>,
    decoder: Mutex<Session>,
    decoder_inputs: Vec<String>,
    layers: usize,
    tokenizer: WhisperTokenizer,
    suppressed: Vec<u32>,
    vad: Vad,
    mel: Mel,
}

/// Where the model's files are.
pub struct Files<'a> {
    pub encoder: &'a Path,
    pub decoder: &'a Path,
    pub tokenizer: &'a Path,
    pub vad: &'a Path,
}

/// Joins non-silent recording segments into a single clean transcript string.
pub fn format_recording_transcript(segments: &[Segment]) -> String {
    segments
        .iter()
        .filter(|segment| segment.no_speech_prob <= MAX_NO_SPEECH_PROB)
        .map(|segment| {
            let text: String = segment
                .words
                .iter()
                .map(|(_, _, word)| word.as_str())
                .collect();
            text.trim().to_string()
        })
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

impl Asr {
    /// Loads encoder and decoder sessions using `load_model_session`, keeping
    /// Silero VAD on a 1-thread CPU session.
    pub fn load_with<F>(
        env: &Environment,
        files: &Files<'_>,
        load_model_session: F,
    ) -> Result<Self, String>
    where
        F: Fn(&Path) -> Result<Session, String>,
    {
        let encoder = load_model_session(files.encoder)?;
        let decoder = load_model_session(files.decoder)?;
        let decoder_inputs: Vec<String> = decoder
            .inputs()
            .iter()
            .map(|input| input.name().to_string())
            .collect();
        let layers = decoder_inputs
            .iter()
            .filter(|name| name.starts_with("past_key_values.") && name.ends_with(".decoder.key"))
            .count();
        let tokenizer = WhisperTokenizer::load(files.tokenizer)?;
        let suppressed = tokenizer.suppressed();

        Ok(Self {
            encoder: Mutex::new(encoder),
            decoder: Mutex::new(decoder),
            decoder_inputs,
            layers,
            suppressed,
            tokenizer,
            vad: Vad::load(env, files.vad)?,
            mel: Mel::new(),
        })
    }

    /// Loads encoder and decoder on CPU with `threads` intra-op threads.
    pub fn load_cpu(env: &Environment, files: &Files<'_>, threads: usize) -> Result<Self, String> {
        Self::load_with(env, files, |path| {
            cpu_session(env, path, threads, GraphOptimizationLevel::Level3)
        })
    }

    pub fn tokenizer(&self) -> &WhisperTokenizer {
        &self.tokenizer
    }

    /// Resolves an optional ISO language string (`""` or `"auto"` or unknown -> `None`).
    pub fn resolve_language_id(&self, language: Option<&str>) -> Option<u32> {
        let code = language?.trim();
        if code.is_empty() || code.eq_ignore_ascii_case("auto") {
            return None;
        }
        self.tokenizer
            .language(code)
            .or_else(|| self.tokenizer.language(&code.to_ascii_lowercase()))
    }

    /// The encoder output for 30 seconds of features.
    fn encode(&self, features: &Features) -> Result<DynValue, String> {
        let fail = |e: ort::Error| e.to_string();
        let input =
            Tensor::from_array(([1, N_MELS, N_FRAMES], features.encoder_input())).map_err(fail)?;
        let mut encoder = lock(&self.encoder);
        let mut outputs = encoder.run(ort::inputs![input]).map_err(fail)?;
        let name = outputs.keys().next().unwrap_or_default().to_string();
        outputs
            .remove(&name)
            .ok_or_else(|| "the encoder gave no output".to_string())
    }

    /// One decoder run: the logits of the last position (and of `extra`,
    /// if asked), with the caches replaced by the new ones.
    fn step(
        &self,
        hidden: &DynValue,
        tokens: &[u32],
        cache: &mut Option<Vec<DynValue>>,
        extra: Option<usize>,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>), String> {
        let fail = |e: ort::Error| e.to_string();
        let ids: Vec<i64> = tokens.iter().map(|&t| t as i64).collect();
        let input_ids = Tensor::from_array(([1, ids.len()], ids)).map_err(fail)?;
        let use_cache = Tensor::from_array(([1], vec![cache.is_some()])).map_err(fail)?;
        let heads = hidden
            .try_extract_tensor::<f32>()
            .map_err(fail)?
            .0
            .get(2)
            .map_or(6, |d| *d as usize / HEAD_DIM);
        let empty: Vec<DynValue> = if cache.is_none() {
            (0..self.layers * 4)
                .map(|_| {
                    Tensor::from_array(([1, heads, 0, HEAD_DIM], Vec::<f32>::new()))
                        .map(Into::into)
                        .map_err(fail)
                })
                .collect::<Result<_, _>>()?
        } else {
            Vec::new()
        };
        let past = cache.as_ref().unwrap_or(&empty);

        let mut inputs: Vec<(&str, ort::session::SessionInputValue<'_>)> = Vec::new();
        let mut past_index = 0;

        for name in &self.decoder_inputs {
            let value: ort::session::SessionInputValue<'_> = match name.as_str() {
                "input_ids" => (&input_ids).into(),
                "encoder_hidden_states" => hidden.into(),
                "use_cache_branch" => (&use_cache).into(),
                _ => {
                    let value = past
                        .get(past_index)
                        .ok_or_else(|| format!("no cache for {name}"))?;
                    past_index += 1;
                    value.into()
                }
            };
            inputs.push((name.as_str(), value));
        }

        let mut decoder = lock(&self.decoder);
        let mut outputs = decoder.run(inputs).map_err(fail)?;
        let (shape, logits) = outputs["logits"]
            .try_extract_tensor::<f32>()
            .map_err(fail)?;
        let vocab = shape[2] as usize;
        let positions = shape[1] as usize;
        let last = logits[(positions - 1) * vocab..positions * vocab].to_vec();
        let extra = extra.map(|p| logits[p * vocab..(p + 1) * vocab].to_vec());

        // the presents in the past's order; the encoder's stay from the first run
        let mut next = Vec::with_capacity(self.layers * 4);

        for (i, name) in self
            .decoder_inputs
            .iter()
            .filter(|n| n.starts_with("past_key_values."))
            .enumerate()
        {
            let present = name.replacen("past_key_values.", "present.", 1);

            if name.contains(".encoder.")
                && let Some(old) = cache.as_mut()
            {
                next.push(std::mem::replace(&mut old[i], empty_value()?));
            } else {
                next.push(
                    outputs
                        .remove(&present)
                        .ok_or_else(|| format!("the decoder gave no {present}"))?,
                );
            }
        }

        *cache = Some(next);
        Ok((last, extra))
    }

    /// The most likely language of the first 30 seconds of features.
    fn detect_language(&self, features: &Features) -> Result<u32, String> {
        let hidden = self.encode(features)?;
        let mut cache = None;
        let (logits, _) = self.step(&hidden, &[self.tokenizer.sot], &mut cache, None)?;

        self.tokenizer
            .languages
            .iter()
            .map(|(id, _)| *id)
            .max_by(|a, b| logits[*a as usize].total_cmp(&logits[*b as usize]))
            .ok_or_else(|| "the model has no languages".to_string())
    }

    /// Greedy decoding after the prompt: the text tokens and the no speech
    /// probability at the start of transcript.
    fn generate(&self, hidden: &DynValue, prompt: &[u32]) -> Result<(Vec<u32>, f32), String> {
        let sot_index = prompt
            .iter()
            .position(|&t| t == self.tokenizer.sot)
            .unwrap_or(0);
        let mut cache = None;
        let (mut logits, sot_logits) = self.step(hidden, prompt, &mut cache, Some(sot_index))?;
        let no_speech_prob = sot_logits
            .map(|l| softmax_at(&l, self.tokenizer.no_speech as usize))
            .unwrap_or(0.0);
        let start_step = prompt.len() - 1;
        let max_new = (MAX_LENGTH / 2).min(MAX_LENGTH.saturating_sub(start_step));
        let mut tokens = Vec::new();

        for step in 0..max_new {
            for &id in &self.suppressed {
                logits[id as usize] = f32::NEG_INFINITY;
            }

            if step == 0 {
                // suppress_blank: no leading space or end of text
                logits[220] = f32::NEG_INFINITY;
                logits[self.tokenizer.eot as usize] = f32::NEG_INFINITY;
            }

            let next = argmax(&logits) as u32;

            if next == self.tokenizer.eot {
                break;
            }

            tokens.push(next);

            if step + 1 < max_new {
                logits = self.step(hidden, &[next], &mut cache, None)?.0;
            }
        }

        Ok((tokens, no_speech_prob))
    }

    /// Transcribes a buffer of 16 kHz audio and returns both the timed segments
    /// and the resolved ISO language code (empty when no speech is detected).
    pub fn transcribe_with_language(
        &self,
        audio: &[f32],
        prompt: &str,
        language: Option<u32>,
    ) -> Result<(Vec<Segment>, String), String> {
        let speeches = self.vad.speech(audio)?;

        if speeches.is_empty() {
            return Ok((Vec::new(), String::new()));
        }

        let chunks = collect_chunks(audio, &speeches);
        let features: Vec<Features> = chunks
            .iter()
            .map(|chunk| self.mel.features(&chunk.audio).drop_last())
            .collect();

        let language_id = match language {
            Some(id) => id,
            None => self.detect_language(&Features::concat(&features))?,
        };
        let language_code = self
            .tokenizer
            .language_code(language_id)
            .unwrap_or_default()
            .to_string();

        let mut tokens = Vec::new();
        let previous = self.tokenizer.encode(prompt);

        if !previous.is_empty() {
            tokens.push(self.tokenizer.sot_prev);
            let keep = previous.len().min(MAX_LENGTH / 2 - 1);
            tokens.extend_from_slice(&previous[previous.len() - keep..]);
        }

        tokens.extend([
            self.tokenizer.sot,
            language_id,
            self.tokenizer.transcribe,
            self.tokenizer.no_timestamps,
        ]);

        let map = TimestampsMap::new(&speeches);
        let mut segments = Vec::new();

        for (chunk, features) in chunks.iter().zip(&features) {
            let hidden = self.encode(features)?;
            let (text_tokens, no_speech_prob) = self.generate(&hidden, &tokens)?;
            let words = self.words(&text_tokens, chunk.offset, chunk.duration, &map);
            let end = match words.last() {
                Some((_, end, _)) => *end,
                None => {
                    let end = chunk.offset + chunk.duration;
                    map.original_time(end, map.chunk_index(end, true))
                }
            };

            segments.push(Segment {
                end,
                no_speech_prob,
                words,
            });
        }

        Ok((segments, language_code))
    }

    /// The segments of a buffer of 16 kHz audio. `language` None detects
    /// it; the prompt is the text before the buffer.
    pub fn transcribe(
        &self,
        audio: &[f32],
        prompt: &str,
        language: Option<u32>,
    ) -> Result<Vec<Segment>, String> {
        self.transcribe_with_language(audio, prompt, language)
            .map(|(segments, _)| segments)
    }

    /// Transcribes a complete 16 kHz mono recording clip into a trimmed text
    /// transcript and resolved language code.
    pub fn transcribe_recording(
        &self,
        audio: &[f32],
        language: Option<&str>,
    ) -> Result<RecordingTranscript, String> {
        let lang_id = self.resolve_language_id(language);
        let (segments, resolved_language) = self.transcribe_with_language(audio, "", lang_id)?;
        let text = format_recording_transcript(&segments);
        Ok(RecordingTranscript {
            text,
            language: resolved_language,
        })
    }

    /// The chunk's words, timed by their share of its letters.
    fn words(
        &self,
        tokens: &[u32],
        offset: f64,
        duration: f64,
        map: &TimestampsMap,
    ) -> Vec<(f64, f64, String)> {
        let mut words: Vec<String> = self
            .tokenizer
            .split_to_words(tokens)
            .into_iter()
            .map(|(word, _)| word)
            .collect();
        merge_punctuations(&mut words);
        words.retain(|word| !word.is_empty());

        let weight = |w: &String| w.trim().chars().count().max(1) as f64;
        let total: f64 = words.iter().map(weight).sum();
        let mut at = 0.0;

        words
            .into_iter()
            .map(|word| {
                let share = weight(&word) / total * duration;
                let start = offset + at;
                let end = start + share;
                at += share;
                let index = map.chunk_index((start + end) / 2.0, false);
                (
                    map.original_time(round2(start), index),
                    map.original_time(round2(end), index),
                    word,
                )
            })
            .collect()
    }
}

fn empty_value() -> Result<DynValue, String> {
    Tensor::from_array(([0usize], Vec::<f32>::new()))
        .map(Into::into)
        .map_err(|e| e.to_string())
}

fn round2(value: f64) -> f64 {
    (value * 100.0).round_ties_even() / 100.0
}

fn argmax(values: &[f32]) -> usize {
    let mut best = 0;

    for (i, value) in values.iter().enumerate() {
        if *value > values[best] {
            best = i;
        }
    }

    best
}

fn softmax_at(logits: &[f32], index: usize) -> f32 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits.iter().map(|&l| ((l - max) as f64).exp()).sum();
    (((logits[index] - max) as f64).exp() / sum) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_recording_transcript_filters_no_speech_and_joins_segments() {
        let segments = vec![
            Segment {
                end: 1.5,
                no_speech_prob: 0.1,
                words: vec![
                    (0.0, 0.7, " Hello".to_string()),
                    (0.7, 1.5, " world.".to_string()),
                ],
            },
            Segment {
                end: 3.0,
                no_speech_prob: 0.95,
                words: vec![(1.6, 3.0, " hallucination".to_string())],
            },
            Segment {
                end: 4.0,
                no_speech_prob: 0.5,
                words: vec![(3.1, 4.0, "   ".to_string())],
            },
            Segment {
                end: 6.0,
                no_speech_prob: 0.9,
                words: vec![
                    (4.5, 5.2, " Testing".to_string()),
                    (5.2, 6.0, " one two.".to_string()),
                ],
            },
        ];

        assert_eq!(
            format_recording_transcript(&segments),
            "Hello world. Testing one two."
        );
        assert_eq!(format_recording_transcript(&[]), "");
    }
}
