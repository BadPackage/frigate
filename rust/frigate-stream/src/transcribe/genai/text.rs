//! The audio and transcript helpers of the GenAI path, ported from
//! `frigate/util/audio.py` (`pcm16_to_wav`, `clean_transcript`,
//! `stitch_transcripts`, `resolve_language`) and the silence gate of
//! `__process_audio_genai`.

/// Sentinel meaning "let the model work out the language".
pub const AUTO_LANGUAGE: &str = "auto";

/// Ceiling on the run of words the stitcher treats as an overlap between two
/// consecutive windows. A window holds about two seconds of speech, so at a
/// fast talker's pace it tops out around this many words, and a whole window
/// can legitimately be redundant.
const MAX_STITCH_NGRAM: usize = 16;

/// How many trailing committed words the stitcher may discard to find an
/// alignment. Those words came from the newest audio, which the next window
/// re-covers, so when the provider got one of them wrong it would otherwise
/// block every alignment and the whole phrase would duplicate.
const MAX_STITCH_REVISE: usize = 3;

/// A revision deletes text that was already published, so it has to clear a
/// higher bar than a plain append: one coincidentally shared word is not
/// enough evidence to throw committed words away.
const MIN_STITCH_REVISE_RUN: usize = 2;

/// Wraps mono int16 PCM samples in a WAV container, byte for byte what
/// Python's `wave` module writes.
pub fn pcm16_to_wav(samples: &[i16], sample_rate: u32) -> Vec<u8> {
    let data_len = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + samples.len() * 2);

    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    // WAVE_FORMAT_PCM, one channel
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());

    for sample in samples {
        out.extend_from_slice(&sample.to_le_bytes());
    }

    out
}

/// The window's RMS exactly as the Python gate computed it:
/// `np.sqrt(np.mean(np.square(window.astype(np.float32))))`. numpy does that
/// in float32 with pairwise summation, and the result is compared against
/// min_volume, so the same rounding keeps a window on the same side of it.
pub fn window_rms(window: &[i16]) -> f64 {
    let squares: Vec<f32> = window
        .iter()
        .map(|&s| {
            let s = f32::from(s);
            s * s
        })
        .collect();

    // np.add.reduce starts from the identity, then adds the pairwise sum
    let sum = 0.0f32 + pairwise_sum(&squares);
    // the mean is float32 too: the count converts to float32 before dividing
    let mean = sum / squares.len() as f32;

    f64::from(mean.sqrt())
}

/// numpy's float32 pairwise summation (`@TYPE@_pairwise_sum`, block of 128,
/// unrolled by 8).
fn pairwise_sum(a: &[f32]) -> f32 {
    const BLOCK: usize = 128;
    let n = a.len();

    if n < 8 {
        // numpy starts from -0.0 so a lone -0.0 survives
        let mut res = -0.0f32;

        for &value in a {
            res += value;
        }

        res
    } else if n <= BLOCK {
        let mut r = [0.0f32; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;

        while i < n - (n % 8) {
            for (j, acc) in r.iter_mut().enumerate() {
                *acc += a[i + j];
            }

            i += 8;
        }

        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));

        for &value in &a[i..] {
            res += value;
        }

        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;

        pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
    }
}

/// Whether Python's `str.split()` splits on `c`. That is Unicode White_Space
/// plus the four ASCII information separators, which Rust's
/// `char::is_whitespace` leaves out.
fn is_py_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

/// Python's argument-less `str.split()`.
fn py_split(text: &str) -> impl Iterator<Item = &str> {
    text.split(is_py_space).filter(|word| !word.is_empty())
}

/// Python's `" ".join(text.split())`.
fn collapse_whitespace(text: &str) -> String {
    py_split(text).collect::<Vec<_>>().join(" ")
}

/// Where the tag starting at the '<' at `start` ends (just past its '>'), for
/// the regex `<[^<>]*>`, or None when no tag starts there.
fn tag_end(bytes: &[u8], start: usize) -> Option<usize> {
    let close = bytes[start + 1..]
        .iter()
        .position(|&b| b == b'<' || b == b'>')?;
    let close = start + 1 + close;

    (bytes[close] == b'>').then_some(close + 1)
}

/// Strips provider control markup and any preamble from a raw transcript.
///
/// A window with no speech often still comes back as the preamble alone
/// ("language English<asr_text>"), which must reduce to an empty string so it
/// is treated as silence rather than committed as spoken words.
pub fn clean_transcript(text: Option<&str>) -> String {
    let Some(mut text) = text.filter(|t| !t.is_empty()) else {
        return String::new();
    };

    // Everything up to and including the last opening tag is metadata. An
    // opening tag is `<(?![/|])[^<>]*>`: closing tags and pipe-delimited
    // special tokens mark where the text ends, so text before them stays.
    // '<' and '>' are ASCII, so byte positions are char boundaries.
    let bytes = text.as_bytes();
    let mut last_opening_end = None;
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] == b'<'
            && !matches!(bytes.get(i + 1), Some(b'/' | b'|'))
            && let Some(end) = tag_end(bytes, i)
        {
            last_opening_end = Some(end);
            i = end;
            continue;
        }

        i += 1;
    }

    if let Some(end) = last_opening_end {
        text = &text[end..];
    }

    // drop closing tags and special tokens wherever they landed
    let bytes = text.as_bytes();
    let mut stripped = String::with_capacity(text.len());
    let mut copied = 0;
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] == b'<'
            && let Some(end) = tag_end(bytes, i)
        {
            stripped.push_str(&text[copied..i]);
            stripped.push(' ');
            copied = end;
            i = end;
            continue;
        }

        i += 1;
    }

    stripped.push_str(&text[copied..]);

    collapse_whitespace(&stripped)
}

/// Comparison key for overlap matching: Python's
/// `word.strip(string.punctuation).casefold()`, or the word itself when that
/// leaves nothing, since a token of pure punctuation would otherwise match
/// any other.
///
/// Providers re-transcribe the shared audio at a window seam independently,
/// so the same word comes back capitalized differently or with different
/// edge punctuation ("work." vs "Work"); those must not defeat the match.
fn overlap_key(word: &str) -> String {
    let key =
        caseless::default_case_fold_str(word.trim_matches(|c: char| c.is_ascii_punctuation()));

    if key.is_empty() {
        word.to_string()
    } else {
        key
    }
}

/// Locates the speech `incoming` shares with the end of `committed`: the
/// length of the longest run that is a suffix of `committed` and occurs
/// anywhere in `incoming`, and the index just past that run in `incoming`.
/// (0, 0) when nothing matches.
///
/// Prefers the longest run so a real overlap is not cut short, and within
/// one length the earliest position, so a phrase genuinely spoken twice keeps
/// its second utterance.
fn find_overlap(committed: &[String], incoming: &[String]) -> (usize, usize) {
    let max_run = MAX_STITCH_NGRAM.min(committed.len()).min(incoming.len());

    for length in (1..=max_run).rev() {
        let tail = &committed[committed.len() - length..];

        for start in 0..=incoming.len() - length {
            if &incoming[start..start + length] == tail {
                return (length, start + length);
            }
        }
    }

    (0, 0)
}

/// Appends `incoming` to `committed`, dropping the speech they share.
///
/// Consecutive overlapped windows re-transcribe the same audio at their seam,
/// so the tail of one and the newest one name the same words. The longest
/// run that is a suffix of `committed` and occurs anywhere in `incoming` is
/// found, and only what follows it is kept. Searching all of `incoming`
/// matters: the provider often renders the first shared word or two
/// differently, which leaves the real overlap in the middle of the window.
pub fn stitch_transcripts(committed: &str, incoming: &str) -> String {
    let incoming_words: Vec<&str> = py_split(incoming).collect();

    if incoming_words.is_empty() {
        return committed.to_string();
    }

    let committed_words: Vec<&str> = py_split(committed).collect();

    if committed_words.is_empty() {
        return incoming_words.join(" ");
    }

    let committed_keys: Vec<String> = committed_words.iter().map(|w| overlap_key(w)).collect();
    let incoming_keys: Vec<String> = incoming_words.iter().map(|w| overlap_key(w)).collect();

    let join = |kept: &[&str], appended: &[&str]| -> String {
        kept.iter()
            .chain(appended.iter())
            .copied()
            .collect::<Vec<_>>()
            .join(" ")
    };

    let (length, consumed) = find_overlap(&committed_keys, &incoming_keys);

    if length > 0 {
        return join(&committed_words, &incoming_words[consumed..]);
    }

    // Nothing aligns. Retry against a shortened committed tail: one word the
    // provider got wrong at the end of the previous window otherwise blocks
    // every alignment, and the re-transcribed phrase duplicates behind it.
    let mut best: Option<(usize, usize, usize)> = None;
    let max_drop = MAX_STITCH_REVISE.min(committed_keys.len().saturating_sub(1));

    for drop in 1..=max_drop {
        let (length, consumed) = find_overlap(
            &committed_keys[..committed_keys.len() - drop],
            &incoming_keys,
        );

        if length < MIN_STITCH_REVISE_RUN {
            continue;
        }

        // longest run wins; ties go to the smallest revision
        if best.is_none_or(|(best_length, _, _)| length > best_length) {
            best = Some((length, drop, consumed));
        }
    }

    match best {
        None => join(&committed_words, &incoming_words),
        Some((_, drop, consumed)) => join(
            &committed_words[..committed_words.len() - drop],
            &incoming_words[consumed..],
        ),
    }
}

/// Turns a configured language into an explicit code, or None for
/// auto-detect.
pub fn resolve_language(language: Option<&str>) -> Option<&str> {
    match language {
        None | Some("") | Some(AUTO_LANGUAGE) => None,
        Some(language) => Some(language),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    /// Recorded from the Python helpers by tests/gen_genai_fixtures.py.
    const FIXTURE: &str = include_str!("../../../tests/fixtures/genai.json");

    #[derive(Deserialize)]
    struct Fixture {
        clean: Vec<(Option<String>, String)>,
        stitch: Vec<(String, String, String)>,
        language: Vec<(Option<String>, Option<String>)>,
        wav: Vec<Wav>,
        rms: Vec<Rms>,
    }

    #[derive(Deserialize)]
    struct Wav {
        start: i32,
        step: i32,
        count: i32,
        rate: u32,
        wav: String,
    }

    #[derive(Deserialize)]
    struct Rms {
        seed: u64,
        count: usize,
        shift: u32,
        rms: f64,
    }

    fn fixture() -> Fixture {
        serde_json::from_str(FIXTURE).unwrap()
    }

    /// The fixture generator's LCG samples.
    fn lcg_samples(seed: u64, count: usize, shift: u32) -> Vec<i16> {
        let mut state = seed;

        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 48) as u16 as i16) >> shift
            })
            .collect()
    }

    #[test]
    fn clean_transcript_matches_python() {
        for (input, expected) in fixture().clean {
            assert_eq!(
                clean_transcript(input.as_deref()),
                expected,
                "input {input:?}"
            );
        }
    }

    #[test]
    fn clean_transcript_strips_the_preamble() {
        assert_eq!(
            clean_transcript(Some("language English<asr_text>Yeah, that works.")),
            "Yeah, that works."
        );
        assert_eq!(clean_transcript(Some("language English<asr_text>")), "");
        assert_eq!(clean_transcript(None), "");
    }

    #[test]
    fn stitch_transcripts_matches_python() {
        let cases = fixture().stitch;
        assert!(cases.len() > 400);

        for (committed, incoming, expected) in cases {
            assert_eq!(
                stitch_transcripts(&committed, &incoming),
                expected,
                "committed {committed:?} incoming {incoming:?}"
            );
        }
    }

    /// The cases of frigate/test/test_audio_util.py, spelled out.
    #[test]
    fn stitch_transcripts_python_test_cases() {
        let cases = [
            (
                "the quick brown",
                "brown fox jumps",
                "the quick brown fox jumps",
            ),
            (
                "and then the quick brown",
                "the quick brown fox",
                "and then the quick brown fox",
            ),
            (
                "hello there",
                "general kenobi",
                "hello there general kenobi",
            ),
            ("the quick brown fox", "brown fox", "the quick brown fox"),
            ("", "first words", "first words"),
            ("already here", "", "already here"),
            ("  spaced   out  ", "out again", "spaced out again"),
            (
                "this is just gonna be a fun time",
                "It's gonna be a fun time.",
                "this is just gonna be a fun time",
            ),
            (
                "well anyway one two three four five six",
                "one two three four five six seven",
                "well anyway one two three four five six seven",
            ),
            (
                "a b c fun time",
                "fun time fun time",
                "a b c fun time fun time",
            ),
            ("go go go", "go go go", "go go go"),
            (
                "Yeah. this is Jessica.",
                "This is just gonna be fun.",
                "Yeah. this is just gonna be fun.",
            ),
            (
                "the cat sat on a mat",
                "a dog barked",
                "the cat sat on a mat a dog barked",
            ),
        ];

        for (committed, incoming, expected) in cases {
            assert_eq!(stitch_transcripts(committed, incoming), expected);
        }
    }

    #[test]
    fn resolve_language_matches_python() {
        for (input, expected) in fixture().language {
            assert_eq!(resolve_language(input.as_deref()), expected.as_deref());
        }
    }

    #[test]
    fn pcm16_to_wav_matches_python() {
        for case in fixture().wav {
            let samples: Vec<i16> = (0..case.count)
                .map(|i| (case.start + case.step * i) as i16)
                .collect();
            let wav = pcm16_to_wav(&samples, case.rate);
            let hex: String = wav.iter().map(|b| format!("{b:02x}")).collect();

            assert_eq!(hex, case.wav);
        }
    }

    #[test]
    fn window_rms_matches_numpy() {
        for case in fixture().rms {
            let samples = lcg_samples(case.seed, case.count, case.shift);

            assert_eq!(
                window_rms(&samples).to_bits(),
                case.rms.to_bits(),
                "seed {}",
                case.seed
            );
        }
    }
}
