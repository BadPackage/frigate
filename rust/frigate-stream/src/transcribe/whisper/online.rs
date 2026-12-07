//! whisper_online's streaming policy (`HypothesisBuffer` and
//! `OnlineASRProcessor` with segment trimming at 15 s), on the words a
//! transcription of the whole audio buffer gives each time a chunk arrives.
//! A word is committed once two transcriptions in a row agree on it.

use super::asr::Segment;

/// (start, end, text)
pub type Word = (f64, f64, String);

const SAMPLE_RATE: f64 = 16000.0;
/// Segments are trimmed off the buffer once it is longer than this.
const TRIM_SECONDS: f64 = 15.0;
/// How much committed text goes into the prompt.
const PROMPT_CHARS: usize = 200;
/// Without speech the buffer is kept to this much audio, so a quiet camera
/// isn't transcribed over an ever longer buffer. Python kept it all.
const SILENT_SECONDS: f64 = 5.0;
/// New words that start this long before the last committed word ended are
/// taken as already committed. Python allowed 0.1 s on CTranslate2's
/// aligned word times; the times here are estimates (see asr.rs), and at
/// 0.1 s a word whose estimate moved back was lost.
const TOLERANCE: f64 = 0.5;

#[derive(Default)]
struct HypothesisBuffer {
    commited_in_buffer: Vec<Word>,
    buffer: Vec<Word>,
    new: Vec<Word>,
    last_commited_time: f64,
}

impl HypothesisBuffer {
    fn insert(&mut self, new: Vec<Word>, offset: f64) {
        self.new = new
            .into_iter()
            .map(|(a, b, t)| (a + offset, b + offset, t))
            .filter(|(a, _, _)| *a > self.last_commited_time - TOLERANCE)
            .collect();

        let Some((a, _, _)) = self.new.first() else {
            return;
        };

        if (a - self.last_commited_time).abs() >= 1.0 || self.commited_in_buffer.is_empty() {
            return;
        }

        // the start of the new words repeats the end of what was committed
        let cn = self.commited_in_buffer.len();
        let nn = self.new.len();

        for i in 1..=cn.min(nn).min(5) {
            let committed: Vec<&str> = self.commited_in_buffer[cn - i..]
                .iter()
                .map(|w| w.2.as_str())
                .collect();
            let tail: Vec<&str> = self.new[..i].iter().map(|w| w.2.as_str()).collect();

            if committed.join(" ") == tail.join(" ") {
                self.new.drain(..i);
                break;
            }
        }
    }

    fn flush(&mut self) -> Vec<Word> {
        let mut commit = Vec::new();

        while let Some((na, nb, nt)) = self.new.first().cloned() {
            if self.buffer.first().is_none_or(|b| b.2 != nt) {
                break;
            }

            self.last_commited_time = nb;
            commit.push((na, nb, nt));
            self.buffer.remove(0);
            self.new.remove(0);
        }

        self.buffer = std::mem::take(&mut self.new);
        self.commited_in_buffer.extend(commit.iter().cloned());
        commit
    }

    fn pop_commited(&mut self, time: f64) {
        let keep = self
            .commited_in_buffer
            .iter()
            .position(|w| w.1 > time)
            .unwrap_or(self.commited_in_buffer.len());
        self.commited_in_buffer.drain(..keep);
    }
}

#[derive(Default)]
pub struct OnlineProcessor {
    audio: Vec<f32>,
    transcript: HypothesisBuffer,
    offset: f64,
    commited: Vec<Word>,
}

/// What the transcriber needs from a model: the segments of a buffer.
pub trait Transcribe {
    fn transcribe(&self, audio: &[f32], prompt: &str) -> Result<Vec<Segment>, String>;
}

impl OnlineProcessor {
    /// `init()`: start over at the beginning.
    pub fn init(&mut self) {
        *self = Self::default();
    }

    pub fn insert_audio_chunk(&mut self, audio: &[f32]) {
        self.audio.extend_from_slice(audio);
    }

    /// Up to 200 characters of committed text from before the buffer.
    fn prompt(&self) -> String {
        let mut k = self.commited.len().saturating_sub(1);

        while k > 0 && self.commited[k - 1].1 > self.offset {
            k -= 1;
        }

        let mut prompt = Vec::new();
        let mut length = 0;

        for word in self.commited[..k].iter().rev() {
            if length >= PROMPT_CHARS {
                break;
            }

            length += word.2.chars().count() + 1;
            prompt.push(word.2.as_str());
        }

        prompt.reverse();
        prompt.concat()
    }

    /// Transcribes the buffer and returns the newly committed text.
    pub fn process_iter(&mut self, asr: &dyn Transcribe) -> Result<String, String> {
        let prompt = self.prompt();
        let segments = asr.transcribe(&self.audio, &prompt)?;

        // FasterWhisperASR.ts_words
        let words: Vec<Word> = segments
            .iter()
            .filter(|s| s.no_speech_prob <= 0.9)
            .flat_map(|s| s.words.iter().cloned())
            .collect();

        self.transcript.insert(words, self.offset);
        let committed = self.transcript.flush();
        self.commited.extend(committed.iter().cloned());

        if self.audio.len() as f64 / SAMPLE_RATE > TRIM_SECONDS {
            self.chunk_completed_segment(&segments);
        }

        if segments.is_empty() && self.transcript.buffer.is_empty() {
            let excess = self.audio.len() as f64 / SAMPLE_RATE - SILENT_SECONDS;

            if excess > 0.0 {
                self.chunk_at(self.offset + excess);
            }
        }

        Ok(committed.iter().map(|w| w.2.as_str()).collect())
    }

    fn chunk_completed_segment(&mut self, segments: &[Segment]) {
        let Some(last) = self.commited.last() else {
            return;
        };

        let t = last.1;
        let mut ends: Vec<f64> = segments.iter().map(|s| s.end).collect();

        if ends.len() > 1 {
            let mut e = ends[ends.len() - 2] + self.offset;

            while ends.len() > 2 && e > t {
                ends.pop();
                e = ends[ends.len() - 2] + self.offset;
            }

            if e <= t {
                self.chunk_at(e);
            }
        }
    }

    fn chunk_at(&mut self, time: f64) {
        self.transcript.pop_commited(time);
        let cut = (((time - self.offset) * SAMPLE_RATE) as usize).min(self.audio.len());
        self.audio.drain(..cut);
        self.offset = time;
        // words before the cut can't come back
        self.transcript.last_commited_time = self.transcript.last_commited_time.max(time);
    }

    /// The uncommitted text, when processing ends.
    pub fn finish(&mut self) -> String {
        let text = self
            .transcript
            .buffer
            .iter()
            .map(|w| w.2.as_str())
            .collect();
        self.offset += self.audio.len() as f64 / SAMPLE_RATE;
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    /// Gives queued word lists as one segment each.
    struct Script(RefCell<Vec<Vec<Word>>>);

    impl Transcribe for Script {
        fn transcribe(&self, _audio: &[f32], _prompt: &str) -> Result<Vec<Segment>, String> {
            let words = self.0.borrow_mut().remove(0);
            Ok(vec![Segment {
                end: words.last().map_or(0.0, |w| w.1),
                no_speech_prob: 0.0,
                words,
            }])
        }
    }

    fn w(a: f64, b: f64, t: &str) -> Word {
        (a, b, t.to_string())
    }

    #[test]
    fn words_commit_once_two_transcriptions_agree() {
        let asr = Script(RefCell::new(vec![
            vec![w(0.0, 0.5, " After"), w(0.5, 1.0, " early")],
            vec![
                w(0.0, 0.5, " After"),
                w(0.5, 1.0, " early"),
                w(1.0, 1.5, " night"),
            ],
            vec![
                w(0.0, 0.5, " After"),
                w(0.5, 1.0, " early"),
                w(1.0, 1.6, " nightfall,"),
            ],
        ]));
        let mut online = OnlineProcessor::default();
        online.insert_audio_chunk(&[0.0; 16000]);

        assert_eq!(online.process_iter(&asr).unwrap(), "");
        assert_eq!(online.process_iter(&asr).unwrap(), " After early");
        // " night" became " nightfall,": not agreed yet
        assert_eq!(online.process_iter(&asr).unwrap(), "");
        assert_eq!(online.finish(), " nightfall,");
    }

    #[test]
    fn a_repeated_committed_word_is_skipped() {
        let mut buffer = HypothesisBuffer {
            commited_in_buffer: vec![w(0.0, 0.5, " the"), w(0.5, 1.0, " cat")],
            last_commited_time: 1.0,
            ..Default::default()
        };
        buffer.insert(vec![w(0.95, 1.2, " cat"), w(1.2, 1.5, " sat")], 0.0);
        assert_eq!(buffer.new, vec![w(1.2, 1.5, " sat")]);
    }
}
