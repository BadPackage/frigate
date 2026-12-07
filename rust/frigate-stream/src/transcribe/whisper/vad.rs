//! faster-whisper's voice activity detection, as its batched pipeline used
//! it: the Silero VAD v6 model it ships, `get_speech_timestamps` with the
//! pipeline's options, `collect_chunks` and the map that puts times in the
//! speech-only audio back on the original timeline.

use std::path::Path;
use std::sync::Mutex;

use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;

use crate::hub::lock;
use crate::model::cpu_session;

const SAMPLE_RATE: f64 = 16000.0;
const WINDOW: usize = 512;
const CONTEXT: usize = 64;
const STATE: usize = 128;
/// Windows per run, as faster-whisper batches them.
const BATCH: usize = 10000;

/// The batched pipeline's VadOptions: max_speech_duration_s is the chunk
/// length and min_silence_duration_ms 160; the rest are the defaults.
const THRESHOLD: f32 = 0.5;
const NEG_THRESHOLD: f32 = 0.35;
const MIN_SPEECH_MS: f64 = 0.0;
const MAX_SPEECH_S: f64 = 30.0;
const MIN_SILENCE_MS: f64 = 160.0;
const SPEECH_PAD_MS: f64 = 400.0;

/// The longest audio collected into one chunk, in seconds.
pub const CHUNK_SECONDS: f64 = 30.0;

pub struct Vad {
    session: Mutex<Session>,
}

/// A stretch of speech, in samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Speech {
    pub start: i64,
    pub end: i64,
}

/// Speech collected into one chunk for the model.
pub struct Chunk {
    pub audio: Vec<f32>,
    /// Seconds into the speech-only timeline.
    pub offset: f64,
    pub duration: f64,
}

impl Vad {
    pub fn load(env: &ort::environment::Environment, path: &Path) -> Result<Self, String> {
        let session = cpu_session(env, path, 1, GraphOptimizationLevel::Level3)?;
        Ok(Self {
            session: Mutex::new(session),
        })
    }

    /// The speech probability of each 512 sample window, each seen with the
    /// 64 samples before it.
    fn probabilities(&self, audio: &[f32]) -> Result<Vec<f32>, String> {
        let fail = |e: ort::Error| e.to_string();
        // np.pad to a whole window, which adds a full one to an exact fit
        let mut padded = audio.to_vec();
        padded.resize(audio.len() + WINDOW - audio.len() % WINDOW, 0.0);
        let windows = padded.len() / WINDOW;
        let mut batched = Vec::with_capacity(windows * (WINDOW + CONTEXT));

        for i in 0..windows {
            if i == 0 {
                batched.extend(std::iter::repeat_n(0.0, CONTEXT));
            } else {
                batched.extend_from_slice(&padded[i * WINDOW - CONTEXT..i * WINDOW]);
            }

            batched.extend_from_slice(&padded[i * WINDOW..(i + 1) * WINDOW]);
        }

        let mut h = vec![0.0f32; STATE];
        let mut c = vec![0.0f32; STATE];
        let mut probabilities = Vec::with_capacity(windows);
        let mut session = lock(&self.session);
        let row = WINDOW + CONTEXT;

        for start in (0..windows).step_by(BATCH) {
            let end = (start + BATCH).min(windows);
            let input =
                Tensor::from_array(([end - start, row], batched[start * row..end * row].to_vec()))
                    .map_err(fail)?;
            let hs = Tensor::from_array(([1, 1, STATE], h.clone())).map_err(fail)?;
            let cs = Tensor::from_array(([1, 1, STATE], c.clone())).map_err(fail)?;
            let outputs = session
                .run(ort::inputs!["input" => input, "h" => hs, "c" => cs])
                .map_err(fail)?;
            let (_, probs) = outputs[0].try_extract_tensor::<f32>().map_err(fail)?;
            probabilities.extend_from_slice(probs);
            h = outputs[1]
                .try_extract_tensor::<f32>()
                .map_err(fail)?
                .1
                .to_vec();
            c = outputs[2]
                .try_extract_tensor::<f32>()
                .map_err(fail)?
                .1
                .to_vec();
        }

        Ok(probabilities)
    }

    /// `get_speech_timestamps` with the batched pipeline's options.
    pub fn speech(&self, audio: &[f32]) -> Result<Vec<Speech>, String> {
        Ok(speech_timestamps(&self.probabilities(audio)?, audio.len()))
    }
}

pub fn speech_timestamps(probabilities: &[f32], audio_length: usize) -> Vec<Speech> {
    let window = WINDOW as i64;
    let min_speech_samples = SAMPLE_RATE * MIN_SPEECH_MS / 1000.0;
    let speech_pad_samples = SAMPLE_RATE * SPEECH_PAD_MS / 1000.0;
    let max_speech_samples = SAMPLE_RATE * MAX_SPEECH_S - WINDOW as f64 - 2.0 * speech_pad_samples;
    let min_silence_samples = SAMPLE_RATE * MIN_SILENCE_MS / 1000.0;
    let min_silence_samples_at_max_speech = SAMPLE_RATE * 98.0 / 1000.0;
    let audio_length = audio_length as i64;

    let mut triggered = false;
    let mut speeches: Vec<Speech> = Vec::new();
    let mut current: Option<i64> = None;
    let mut temp_end: i64 = 0;
    let mut prev_end: i64 = 0;
    let mut next_start: i64 = 0;

    for (i, &probability) in probabilities.iter().enumerate() {
        let at = window * i as i64;

        if probability >= THRESHOLD && temp_end != 0 {
            temp_end = 0;

            if next_start < prev_end {
                next_start = at;
            }
        }

        if probability >= THRESHOLD && !triggered {
            triggered = true;
            current = Some(at);
            continue;
        }

        if triggered && current.is_some_and(|start| (at - start) as f64 > max_speech_samples) {
            let start = current.expect("checked");

            if prev_end != 0 {
                speeches.push(Speech {
                    start,
                    end: prev_end,
                });
                current = None;

                if next_start < prev_end {
                    triggered = false;
                } else {
                    current = Some(next_start);
                }

                prev_end = 0;
                next_start = 0;
                temp_end = 0;
            } else {
                speeches.push(Speech { start, end: at });
                current = None;
                prev_end = 0;
                next_start = 0;
                temp_end = 0;
                triggered = false;
                continue;
            }
        }

        if probability < NEG_THRESHOLD && triggered {
            if temp_end == 0 {
                temp_end = at;
            }

            if (at - temp_end) as f64 > min_silence_samples_at_max_speech {
                prev_end = temp_end;
            }

            if ((at - temp_end) as f64) < min_silence_samples {
                continue;
            }

            if let Some(start) = current
                && (temp_end - start) as f64 > min_speech_samples
            {
                speeches.push(Speech {
                    start,
                    end: temp_end,
                });
            }

            current = None;
            prev_end = 0;
            next_start = 0;
            temp_end = 0;
            triggered = false;
        }
    }

    if let Some(start) = current
        && (audio_length - start) as f64 > min_speech_samples
    {
        speeches.push(Speech {
            start,
            end: audio_length,
        });
    }

    let count = speeches.len();

    for i in 0..count {
        if i == 0 {
            speeches[i].start = (speeches[i].start as f64 - speech_pad_samples).max(0.0) as i64;
        }

        if i != count - 1 {
            let silence = speeches[i + 1].start - speeches[i].end;

            if (silence as f64) < 2.0 * speech_pad_samples {
                speeches[i].end += silence.div_euclid(2);
                speeches[i + 1].start = (speeches[i + 1].start - silence.div_euclid(2)).max(0);
            } else {
                speeches[i].end =
                    (audio_length as f64).min(speeches[i].end as f64 + speech_pad_samples) as i64;
                speeches[i + 1].start =
                    (speeches[i + 1].start as f64 - speech_pad_samples).max(0.0) as i64;
            }
        } else {
            speeches[i].end =
                (audio_length as f64).min(speeches[i].end as f64 + speech_pad_samples) as i64;
        }
    }

    speeches
}

/// `collect_chunks`: speech joined into chunks of at most 30 seconds.
pub fn collect_chunks(audio: &[f32], speeches: &[Speech]) -> Vec<Chunk> {
    let max = (CHUNK_SECONDS * SAMPLE_RATE) as i64;

    if speeches.is_empty() {
        return vec![Chunk {
            audio: Vec::new(),
            offset: 0.0,
            duration: 0.0,
        }];
    }

    let mut chunks = Vec::new();
    let mut current: Vec<f32> = Vec::new();
    let mut current_duration: i64 = 0;
    let mut total: i64 = 0;
    let slice = |s: &Speech| &audio[s.start as usize..(s.end as usize).min(audio.len())];

    for speech in speeches {
        let length = speech.end - speech.start;

        if current_duration + length > max {
            chunks.push(Chunk {
                audio: std::mem::take(&mut current),
                offset: total as f64 / SAMPLE_RATE,
                duration: current_duration as f64 / SAMPLE_RATE,
            });
            total += current_duration;
            current = slice(speech).to_vec();
            current_duration = length;
        } else {
            current.extend_from_slice(slice(speech));
            current_duration += length;
        }
    }

    chunks.push(Chunk {
        audio: current,
        offset: total as f64 / SAMPLE_RATE,
        duration: current_duration as f64 / SAMPLE_RATE,
    });
    chunks
}

/// `SpeechTimestampsMap`: from the speech-only timeline back to the audio's.
pub struct TimestampsMap {
    chunk_end_sample: Vec<i64>,
    total_silence_before: Vec<f64>,
}

impl TimestampsMap {
    pub fn new(speeches: &[Speech]) -> Self {
        let mut previous_end = 0;
        let mut silent = 0;
        let mut chunk_end_sample = Vec::new();
        let mut total_silence_before = Vec::new();

        for speech in speeches {
            silent += speech.start - previous_end;
            previous_end = speech.end;
            chunk_end_sample.push(speech.end - silent);
            total_silence_before.push(silent as f64 / SAMPLE_RATE);
        }

        Self {
            chunk_end_sample,
            total_silence_before,
        }
    }

    pub fn chunk_index(&self, time: f64, is_end: bool) -> usize {
        let sample = (time * SAMPLE_RATE) as i64;

        if is_end && let Some(index) = self.chunk_end_sample.iter().position(|&s| s == sample) {
            return index;
        }

        // bisect_right
        let index = self.chunk_end_sample.partition_point(|&s| s <= sample);
        index.min(self.chunk_end_sample.len().saturating_sub(1))
    }

    pub fn original_time(&self, time: f64, chunk_index: usize) -> f64 {
        let before = self
            .total_silence_before
            .get(chunk_index)
            .copied()
            .unwrap_or(0.0);
        round2(before + time)
    }
}

fn round2(value: f64) -> f64 {
    (value * 100.0).round_ties_even() / 100.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speech_is_padded_and_short_gaps_split_evenly() {
        // 10 windows of speech, 20 of silence, 10 of speech, then silence
        let mut probabilities = vec![0.9; 10];
        probabilities.extend(vec![0.1; 20]);
        probabilities.extend(vec![0.9; 10]);
        probabilities.extend(vec![0.1; 20]);
        let speeches = speech_timestamps(&probabilities, 60 * 512);

        // speech ends where the silence began (5120 and 20480); the 10240
        // sample gap is under twice the 6400 sample padding, so it is
        // split in half, and the last speech is padded to 26880
        assert_eq!(
            speeches,
            [
                Speech {
                    start: 0,
                    end: 10240
                },
                Speech {
                    start: 10240,
                    end: 26880
                }
            ]
        );
    }

    #[test]
    fn chunks_hold_at_most_thirty_seconds() {
        let audio = vec![0.0; 40 * 16000];
        let speeches = [
            Speech {
                start: 0,
                end: 20 * 16000,
            },
            Speech {
                start: 21 * 16000,
                end: 35 * 16000,
            },
        ];
        let chunks = collect_chunks(&audio, &speeches);

        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].duration, 20.0);
        assert_eq!(chunks[1].offset, 20.0);
        assert_eq!(chunks[1].duration, 14.0);

        let map = TimestampsMap::new(&speeches);
        // 25 s into the speech is 26 s into the audio: 1 s of silence before
        assert_eq!(map.original_time(25.0, map.chunk_index(25.0, false)), 26.0);
    }
}
