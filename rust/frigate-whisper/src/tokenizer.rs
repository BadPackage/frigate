//! Whisper's tokenizer as faster-whisper's `Tokenizer` wraps the Hugging
//! Face one: special token ids, prompt encoding, decoding text tokens, the
//! non-speech tokens it suppresses and the split of tokens into words.

use std::path::Path;

use tokenizers::Tokenizer;

const PUNCTUATION: &str = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";

pub struct WhisperTokenizer {
    hf: Tokenizer,
    pub eot: u32,
    pub sot: u32,
    pub sot_prev: u32,
    pub sot_lm: u32,
    pub no_speech: u32,
    pub no_timestamps: u32,
    pub transcribe: u32,
    pub translate: u32,
    /// The language tokens and their codes, in id order.
    pub languages: Vec<(u32, String)>,
}

impl WhisperTokenizer {
    pub fn load(path: &Path) -> Result<Self, String> {
        let hf = Tokenizer::from_file(path)
            .map_err(|e| format!("failed to load {}: {e}", path.display()))?;
        let id = |token: &str| {
            hf.token_to_id(token)
                .ok_or_else(|| format!("the tokenizer has no {token}"))
        };
        let sot = id("<|startoftranscript|>")?;
        // older tokenizers call it <|nocaptions|>, as CTranslate2 knows
        let no_speech = id("<|nospeech|>").or_else(|_| id("<|nocaptions|>"))?;
        // CTranslate2's count: the language tokens sit right after SOT
        let count = no_speech.saturating_sub(sot + 5);
        let languages = (sot + 1..=sot + count)
            .filter_map(|id| {
                let token = hf.id_to_token(id)?;
                let code = token.strip_prefix("<|")?.strip_suffix("|>")?.to_string();
                Some((id, code))
            })
            .collect();

        Ok(Self {
            eot: id("<|endoftext|>")?,
            sot,
            sot_prev: id("<|startofprev|>")?,
            sot_lm: id("<|startoflm|>")?,
            no_speech,
            no_timestamps: id("<|notimestamps|>")?,
            transcribe: id("<|transcribe|>")?,
            translate: id("<|translate|>")?,
            languages,
            hf,
        })
    }

    pub fn language(&self, code: &str) -> Option<u32> {
        self.languages
            .iter()
            .find(|(_, c)| c == code)
            .map(|(id, _)| *id)
    }

    pub fn language_code(&self, id: u32) -> Option<&str> {
        self.languages
            .iter()
            .find(|(token_id, _)| *token_id == id)
            .map(|(_, code)| code.as_str())
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.hf
            .encode(text, false)
            .map(|encoding| encoding.get_ids().to_vec())
            .unwrap_or_default()
    }

    /// The tokens' text; special tokens are skipped, as faster-whisper's
    /// decode_with_timestamps does through the Hugging Face default.
    fn decode_with_timestamps(&self, tokens: &[u32]) -> String {
        self.hf.decode(tokens, true).unwrap_or_default()
    }

    /// The tokens faster-whisper suppresses with `suppress_tokens=[-1]`:
    /// speaker tags and non-speech annotations, plus the task tokens.
    pub fn suppressed(&self) -> Vec<u32> {
        let mut symbols: Vec<String> = "\"#()*+/:;<=>@[\\]^_`{|}~「」『』"
            .chars()
            .map(String::from)
            .collect();
        symbols.extend(
            "<< >> <<< >>> -- --- -( -[ (' (\" (( )) ((( ))) [[ ]] {{ }} ♪♪ ♪♪♪"
                .split(' ')
                .map(String::from),
        );
        let miscellaneous: Vec<String> = "♩♪♫♬♭♮♯".chars().map(String::from).collect();
        let mut result: Vec<u32> = Vec::new();

        for text in [" -", " '"] {
            result.extend(self.encode(text).first());
        }

        for symbol in symbols.iter().chain(&miscellaneous) {
            let misc = miscellaneous.contains(symbol);

            for tokens in [self.encode(symbol), self.encode(&format!(" {symbol}"))] {
                if tokens.len() == 1 || misc {
                    result.extend(tokens.first());
                }
            }
        }

        result.extend([
            self.transcribe,
            self.translate,
            self.sot,
            self.sot_prev,
            self.sot_lm,
            self.no_speech,
        ]);
        result.sort_unstable();
        result.dedup();
        result
    }

    /// `split_tokens_on_unicode`: tokens grouped so each group decodes to
    /// whole characters.
    fn split_on_unicode(&self, tokens: &[u32]) -> Vec<(String, Vec<u32>)> {
        let full = self.decode_with_timestamps(tokens);
        let full: Vec<char> = full.chars().collect();
        let mut out = Vec::new();
        let mut current = Vec::new();
        let mut offset = 0;

        for &token in tokens {
            current.push(token);
            let decoded = self.decode_with_timestamps(&current);
            let replacement = decoded
                .chars()
                .position(|c| c == '\u{fffd}')
                .map(|i| i + offset);

            if replacement.is_none_or(|i| full.get(i) == Some(&'\u{fffd}')) {
                offset += decoded.chars().count();
                out.push((decoded, std::mem::take(&mut current)));
            }
        }

        out
    }

    /// `split_tokens_on_spaces`: words begin at a space, a punctuation mark
    /// or a special token.
    pub fn split_to_words(&self, tokens: &[u32]) -> Vec<(String, Vec<u32>)> {
        let mut words: Vec<(String, Vec<u32>)> = Vec::new();

        for (subword, subword_tokens) in self.split_on_unicode(tokens) {
            let special = subword_tokens.first().is_some_and(|&t| t >= self.eot);
            let with_space = subword.starts_with(' ');
            let trimmed = subword.trim();
            let punctuation = trimmed.chars().count() <= 1 && PUNCTUATION.contains(trimmed);

            match words.last_mut() {
                Some(last) if !(special || with_space || punctuation) => {
                    last.0.push_str(&subword);
                    last.1.extend(subword_tokens);
                }
                _ => words.push((subword, subword_tokens)),
            }
        }

        words
    }
}

/// faster-whisper's defaults for `merge_punctuations`.
pub const PREPENDED: &str = "\"'“¿([{-";
pub const APPENDED: &str = "\"'.。,，!！?？:：”)]}、";

/// Joins leading punctuation to the following word and trailing punctuation
/// to the preceding one, leaving empty words behind as faster-whisper does.
pub fn merge_punctuations(words: &mut [String]) {
    if words.len() >= 2 {
        let mut i = words.len() as isize - 2;
        let mut j = words.len() - 1;

        while i >= 0 {
            let previous = words[i as usize].clone();

            if previous.starts_with(' ') && PREPENDED.contains(previous.trim()) {
                words[j] = previous + &words[j];
                words[i as usize].clear();
            } else {
                j = i as usize;
            }

            i -= 1;
        }
    }

    let mut i = 0;
    let mut j = 1;

    while j < words.len() {
        let following = words[j].clone();

        if !words[i].ends_with(' ') && APPENDED.contains(following.as_str()) {
            words[i].push_str(&following);
            words[j].clear();
        } else {
            i = j;
        }

        j += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn merged(words: &[&str]) -> Vec<String> {
        let mut words: Vec<String> = words.iter().map(|w| w.to_string()).collect();
        merge_punctuations(&mut words);
        words
    }

    #[test]
    fn punctuation_joins_its_neighbors() {
        assert_eq!(
            merged(&[" Hello", ",", " world", "."]),
            [" Hello,", "", " world.", ""]
        );
        assert_eq!(merged(&[" \"", "Hi", "\""]), ["", " \"Hi\"", ""]);
    }
}
