//! Live transcription with the streaming zipformer (model_size small), in
//! place of sherpa-onnx's `OnlineRecognizer` that Python ran.
//!
//! The model is `csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26`
//! in the files and directory Python used, so an existing download is
//! reused. This follows sherpa-onnx's C++ for that model: kaldi fbank
//! features ([`super::fbank`]), the encoder run on fixed chunks of frames
//! with its caches built from the model's metadata, greedy search over the
//! joiner, and the three endpoint rules with the settings Python gave them.
//! The three sessions are shared by every camera; a camera keeps its
//! features, encoder caches and tokens.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::{DynValue, Tensor};

use super::download::{self, Remote};
use super::fbank::{FEATURE_DIM, Fbank};
use super::{Backend, Transcriber, TranscriptionConfig, Update};
use crate::hub::lock;
use crate::model::cpu_session;

const REPO: &str = "csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26";
/// (Frigate's file name, the repo's file name)
const FILES: [(&str, &str); 4] = [
    (
        "encoder.onnx",
        "encoder-epoch-99-avg-1-chunk-16-left-128.onnx",
    ),
    (
        "decoder.onnx",
        "decoder-epoch-99-avg-1-chunk-16-left-128.onnx",
    ),
    (
        "joiner.onnx",
        "joiner-epoch-99-avg-1-chunk-16-left-128.onnx",
    ),
    ("tokens.txt", "tokens.txt"),
];
/// AudioTranscriptionModelRunner's num_threads.
const THREADS: usize = 2;
const BLANK: i64 = 0;
/// The encoder subsamples the 10 ms frames by 4.
const SUBSAMPLING: usize = 4;
const FRAME_SECONDS: f32 = 0.01;

/// sherpa-onnx's EndpointRule with Python's settings.
struct Rule {
    must_contain_nonsilence: bool,
    min_trailing_silence: f32,
    min_utterance_length: f32,
}

const RULES: [Rule; 3] = [
    // 2.4 s of silence ends an utterance, even with nothing decoded
    Rule {
        must_contain_nonsilence: false,
        min_trailing_silence: 2.4,
        min_utterance_length: 0.0,
    },
    // 1.2 s of silence after something was decoded
    Rule {
        must_contain_nonsilence: true,
        min_trailing_silence: 1.2,
        min_utterance_length: 0.0,
    },
    // an utterance 300 s long
    Rule {
        must_contain_nonsilence: false,
        min_trailing_silence: 0.0,
        min_utterance_length: 300.0,
    },
];

fn is_endpoint(processed_frames: usize, trailing_blanks: usize) -> bool {
    let utterance = processed_frames as f32 * FRAME_SECONDS;
    let silence = (trailing_blanks * SUBSAMPLING) as f32 * FRAME_SECONDS;

    RULES.iter().any(|rule| {
        (utterance > silence || !rule.must_contain_nonsilence)
            && silence >= rule.min_trailing_silence
            && utterance >= rule.min_utterance_length
    })
}

pub fn backend(
    config: &TranscriptionConfig,
    env: Option<&Environment>,
) -> Result<Arc<dyn Backend>, String> {
    let env = env.ok_or("the zipformer needs ONNX Runtime")?;
    let dir = config.model_dir.join("sherpa-onnx");
    let endpoint = download::hf_endpoint();
    let remotes: Vec<Remote<'_>> = FILES
        .iter()
        .map(|(local, remote)| Remote {
            path: dir.join(local),
            url: format!("{endpoint}/{REPO}/resolve/main/{remote}"),
            sha256: None,
        })
        .collect();
    download::ensure(&remotes)?;

    Ok(Arc::new(Shared(Arc::new(Zipformer::load(env, &dir)?))))
}

/// The encoder's streaming geometry and caches, from its metadata.
#[derive(Clone, Debug, PartialEq)]
struct Meta {
    encoder_dims: Vec<i64>,
    query_head_dims: Vec<i64>,
    value_head_dims: Vec<i64>,
    num_heads: Vec<i64>,
    num_encoder_layers: Vec<i64>,
    cnn_module_kernels: Vec<i64>,
    left_context_len: Vec<i64>,
    /// Feature frames per encoder run.
    chunk: usize,
    /// Feature frames the stream advances per run.
    shift: usize,
}

impl Meta {
    fn read(session: &Session) -> Result<Self, String> {
        let metadata = session.metadata().map_err(|e| e.to_string())?;
        let get = |key: &str| {
            metadata
                .custom(key)
                .ok_or_else(|| format!("the encoder has no '{key}' metadata"))
        };
        let list = |key: &str| -> Result<Vec<i64>, String> {
            get(key)?
                .split(',')
                .map(|v| v.trim().parse().map_err(|e| format!("{key}: {e}")))
                .collect()
        };
        let number = |key: &str| -> Result<usize, String> {
            get(key)?.trim().parse().map_err(|e| format!("{key}: {e}"))
        };

        Ok(Self {
            encoder_dims: list("encoder_dims")?,
            query_head_dims: list("query_head_dims")?,
            value_head_dims: list("value_head_dims")?,
            num_heads: list("num_heads")?,
            num_encoder_layers: list("num_encoder_layers")?,
            cnn_module_kernels: list("cnn_module_kernels")?,
            left_context_len: list("left_context_len")?,
            chunk: number("T")?,
            shift: number("decode_chunk_len")?,
        })
    }

    /// GetEncoderInitStates: six caches per layer, then the embedding cache
    /// and the processed length.
    fn initial_states(&self) -> Vec<State> {
        let mut states = Vec::new();

        for i in 0..self.encoder_dims.len() {
            let left = self.left_context_len[i];
            let key = self.query_head_dims[i] * self.num_heads[i];
            let value = self.value_head_dims[i] * self.num_heads[i];
            let nonlin = 3 * self.encoder_dims[i] / 4;
            let conv = self.cnn_module_kernels[i] / 2;

            for _ in 0..self.num_encoder_layers[i] {
                states.push(State::zeros(vec![left, 1, key]));
                states.push(State::zeros(vec![1, 1, left, nonlin]));
                states.push(State::zeros(vec![left, 1, value]));
                states.push(State::zeros(vec![left, 1, value]));
                states.push(State::zeros(vec![1, self.encoder_dims[i], conv]));
                states.push(State::zeros(vec![1, self.encoder_dims[i], conv]));
            }
        }

        let embed = (((FEATURE_DIM as i64 - 1) / 2) - 1) / 2;
        states.push(State::zeros(vec![1, 128, 3, embed]));
        states.push(State::Lengths(vec![0]));
        states
    }
}

/// An encoder cache, held between runs.
#[derive(Clone, Debug)]
enum State {
    Floats(Vec<i64>, Vec<f32>),
    Lengths(Vec<i64>),
}

impl State {
    fn zeros(shape: Vec<i64>) -> Self {
        let len = shape.iter().product::<i64>() as usize;
        State::Floats(shape, vec![0.0; len])
    }

    fn value(&self) -> Result<DynValue, String> {
        match self {
            State::Floats(shape, data) => Tensor::from_array((shape.clone(), data.clone()))
                .map(Into::into)
                .map_err(|e| e.to_string()),
            State::Lengths(data) => Tensor::from_array(([data.len()], data.clone()))
                .map(Into::into)
                .map_err(|e| e.to_string()),
        }
    }

    fn from_value(value: &DynValue) -> Result<Self, String> {
        if let Ok((shape, data)) = value.try_extract_tensor::<f32>() {
            return Ok(State::Floats(shape.to_vec(), data.to_vec()));
        }

        let (_, data) = value
            .try_extract_tensor::<i64>()
            .map_err(|e| e.to_string())?;
        Ok(State::Lengths(data.to_vec()))
    }
}

struct Zipformer {
    encoder: Mutex<Session>,
    decoder: Mutex<Session>,
    joiner: Mutex<Session>,
    encoder_inputs: Vec<String>,
    meta: Meta,
    /// Token text by id, the leading ▁ already a space.
    tokens: Vec<String>,
    unk: Option<i64>,
    context: usize,
    vocab: usize,
}

impl Zipformer {
    fn load(env: &Environment, dir: &Path) -> Result<Self, String> {
        let session = |name: &str| {
            cpu_session(
                env,
                &dir.join(name),
                THREADS,
                GraphOptimizationLevel::Level3,
            )
        };
        let encoder = session("encoder.onnx")?;
        let decoder = session("decoder.onnx")?;
        let joiner = session("joiner.onnx")?;
        let meta = Meta::read(&encoder)?;

        let decoder_meta = decoder.metadata().map_err(|e| e.to_string())?;
        let custom = |key: &str| -> Result<usize, String> {
            decoder_meta
                .custom(key)
                .ok_or_else(|| format!("the decoder has no '{key}' metadata"))?
                .trim()
                .parse()
                .map_err(|e| format!("{key}: {e}"))
        };
        let context = custom("context_size")?;
        let vocab = custom("vocab_size")?;
        drop(decoder_meta);

        let text = std::fs::read_to_string(dir.join("tokens.txt"))
            .map_err(|e| format!("failed to read tokens.txt: {e}"))?;
        let (tokens, unk) = parse_tokens(&text)?;

        if tokens.len() < vocab {
            return Err(format!(
                "tokens.txt has {} tokens, the model {vocab}",
                tokens.len()
            ));
        }

        let encoder_inputs = encoder
            .inputs()
            .iter()
            .map(|input| input.name().to_string())
            .collect::<Vec<_>>();
        let expected = meta.initial_states().len() + 1;

        if encoder_inputs.len() != expected {
            return Err(format!(
                "the encoder takes {} inputs, its metadata describes {expected}",
                encoder_inputs.len()
            ));
        }

        Ok(Self {
            encoder: Mutex::new(encoder),
            decoder: Mutex::new(decoder),
            joiner: Mutex::new(joiner),
            encoder_inputs,
            meta,
            tokens,
            unk,
            context,
            vocab,
        })
    }

    /// The encoder output of one chunk of frames, (frames, dim), and the
    /// caches for the next one.
    fn encode(
        &self,
        features: Vec<f32>,
        states: &[State],
    ) -> Result<(usize, Vec<f32>, Vec<State>), String> {
        let fail = |e: ort::Error| e.to_string();
        let x = Tensor::from_array(([1, self.meta.chunk, FEATURE_DIM], features)).map_err(fail)?;
        let mut inputs: Vec<(&str, DynValue)> = Vec::with_capacity(states.len() + 1);
        inputs.push((self.encoder_inputs[0].as_str(), x.into()));

        for (name, state) in self.encoder_inputs[1..].iter().zip(states) {
            inputs.push((name.as_str(), state.value()?));
        }

        let mut encoder = lock(&self.encoder);
        let outputs = encoder.run(inputs).map_err(fail)?;
        let (shape, out) = outputs[0].try_extract_tensor::<f32>().map_err(fail)?;
        let frames = shape.get(1).copied().unwrap_or(0) as usize;
        let out = out.to_vec();
        let next = (1..outputs.len())
            .map(|i| State::from_value(&outputs[i]))
            .collect::<Result<Vec<_>, _>>()?;

        Ok((frames, out, next))
    }

    fn decode(&self, context: &[i64]) -> Result<Vec<f32>, String> {
        let fail = |e: ort::Error| e.to_string();
        let input = Tensor::from_array(([1, context.len()], context.to_vec())).map_err(fail)?;
        let mut decoder = lock(&self.decoder);
        let outputs = decoder.run(ort::inputs![input]).map_err(fail)?;
        let (_, out) = outputs[0].try_extract_tensor::<f32>().map_err(fail)?;
        Ok(out.to_vec())
    }

    fn join(&self, encoder_out: &[f32], decoder_out: &[f32]) -> Result<Vec<f32>, String> {
        let fail = |e: ort::Error| e.to_string();
        let encoder_out =
            Tensor::from_array(([1, encoder_out.len()], encoder_out.to_vec())).map_err(fail)?;
        let decoder_out =
            Tensor::from_array(([1, decoder_out.len()], decoder_out.to_vec())).map_err(fail)?;
        let mut joiner = lock(&self.joiner);
        let outputs = joiner
            .run(ort::inputs![encoder_out, decoder_out])
            .map_err(fail)?;
        let (_, logits) = outputs[0].try_extract_tensor::<f32>().map_err(fail)?;
        Ok(logits.to_vec())
    }

    /// The decoder's empty context: unknown tokens, then a blank.
    fn empty_tokens(&self) -> Vec<i64> {
        let mut tokens = vec![-1; self.context];

        if let Some(last) = tokens.last_mut() {
            *last = BLANK;
        }

        tokens
    }
}

/// tokens.txt: "<symbol> <id>" per line.
fn parse_tokens(text: &str) -> Result<(Vec<String>, Option<i64>), String> {
    let mut by_id: HashMap<usize, String> = HashMap::new();

    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let (symbol, id) = line
            .rsplit_once(char::is_whitespace)
            .ok_or_else(|| format!("bad tokens.txt line: {line}"))?;
        let id: usize = id
            .trim()
            .parse()
            .map_err(|_| format!("bad tokens.txt line: {line}"))?;
        by_id.insert(id, symbol.to_string());
    }

    let count = by_id.keys().max().map_or(0, |max| max + 1);
    let mut tokens = vec![String::new(); count];
    let mut unk = None;

    for (id, symbol) in by_id {
        if symbol == "<unk>" {
            unk = Some(id as i64);
        }

        // for BPE models sherpa-onnx turns a leading ▁ into a space
        tokens[id] = match symbol.strip_prefix('\u{2581}') {
            Some(rest) => format!(" {rest}"),
            None => symbol,
        };
    }

    Ok((tokens, unk))
}

/// The shared model behind an Arc, so transcribers can hold it.
struct Shared(Arc<Zipformer>);

impl Backend for Shared {
    fn transcriber(&self, _camera: &str, _min_volume: f64) -> Result<Box<dyn Transcriber>, String> {
        Ok(Box::new(Stream::new(self.0.clone())))
    }
}

/// One camera's recognizer stream.
struct Stream {
    model: Arc<Zipformer>,
    fbank: Fbank,
    states: Vec<State>,
    /// Frames decoded since the last reset, and where that began.
    processed: usize,
    start: usize,
    /// The decoder's context, then what was decoded.
    tokens: Vec<i64>,
    trailing_blanks: usize,
    decoder_out: Option<Vec<f32>>,
}

impl Stream {
    fn new(model: Arc<Zipformer>) -> Self {
        Self {
            fbank: Fbank::new(),
            states: model.meta.initial_states(),
            processed: 0,
            start: 0,
            tokens: model.empty_tokens(),
            trailing_blanks: 0,
            decoder_out: None,
            model,
        }
    }

    fn ready(&self) -> bool {
        self.processed + self.model.meta.chunk < self.fbank.frames_ready() - self.start
    }

    /// One encoder run and greedy search over its frames.
    fn decode_chunk(&mut self) -> Result<(), String> {
        let model = self.model.clone();
        let meta = &model.meta;
        let first = self.start + self.processed;
        let mut features = Vec::with_capacity(meta.chunk * FEATURE_DIM);

        for index in first..first + meta.chunk {
            let frame = self
                .fbank
                .frame(index)
                .ok_or_else(|| format!("feature frame {index} is gone"))?;
            features.extend_from_slice(frame);
        }

        self.processed += meta.shift;
        // frames before the next chunk are never read again
        self.fbank.drop_before(self.start + self.processed);

        let (frames, encoder_out, states) = model.encode(features, &self.states)?;
        self.states = states;

        if frames == 0 {
            return Ok(());
        }

        let dim = encoder_out.len() / frames;
        let mut decoder_out = match self.decoder_out.take() {
            Some(out) => out,
            None => model.decode(&self.tokens[self.tokens.len() - model.context..])?,
        };

        for frame in encoder_out.chunks_exact(dim) {
            let logits = model.join(frame, &decoder_out)?;
            let y = argmax(&logits[..model.vocab.min(logits.len())]) as i64;

            if y != BLANK && Some(y) != model.unk {
                self.tokens.push(y);
                self.trailing_blanks = 0;
                decoder_out = model.decode(&self.tokens[self.tokens.len() - model.context..])?;
            } else {
                self.trailing_blanks += 1;
            }
        }

        self.decoder_out = Some(decoder_out);
        Ok(())
    }

    fn text(&self) -> String {
        self.tokens[self.model.context..]
            .iter()
            .filter(|&&id| Some(id) != self.model.unk)
            .filter_map(|&id| self.model.tokens.get(id as usize))
            .map(String::as_str)
            .collect()
    }

    /// OnlineRecognizerTransducerImpl::Reset: the decoder keeps its last
    /// tokens as context when there are any; the encoder caches stay.
    fn reset_stream(&mut self) {
        let context = self.model.context;

        self.tokens = if self.tokens.len() > context {
            self.tokens[self.tokens.len() - context..].to_vec()
        } else {
            self.model.empty_tokens()
        };
        self.trailing_blanks = 0;
        self.decoder_out = None;
        self.start += self.processed;
        self.processed = 0;
    }
}

/// The first index of the largest value, as std::max_element finds it.
fn argmax(values: &[f32]) -> usize {
    let mut best = 0;

    for (i, value) in values.iter().enumerate() {
        if *value > values[best] {
            best = i;
        }
    }

    best
}

impl Transcriber for Stream {
    fn accept(&mut self, chunk: &[i16]) -> Result<Option<Update>, String> {
        // Python only scaled a chunk with a sample outside [-1, 1], so a
        // chunk of near digital silence went in as full scale noise; every
        // chunk is scaled here
        let samples: Vec<f32> = chunk.iter().map(|&s| s as f32 / 32768.0).collect();
        self.fbank.accept(&samples);

        while self.ready() {
            self.decode_chunk()?;
        }

        let text = self.text().trim().to_string();

        if text.is_empty() {
            return Ok(None);
        }

        let endpoint = is_endpoint(self.processed, self.trailing_blanks);

        if endpoint {
            // Python reset the stream here and again in reset()
            self.reset_stream();
        }

        Ok(Some(Update { text, endpoint }))
    }

    fn reset(&mut self) -> Option<String> {
        self.reset_stream();
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoint_rules_match_sherpa() {
        // all silence (the utterance is no longer than it): 2.4 s, which 60
        // blank frames of 40 ms miss by float rounding, as in sherpa-onnx
        assert!(!is_endpoint(240, 60));
        assert!(is_endpoint(244, 61));
        // something decoded: 1.2 s of trailing silence
        assert!(!is_endpoint(500, 30));
        assert!(is_endpoint(500, 31));
        // 300 s, whatever the silence
        assert!(is_endpoint(30000, 0));
        assert!(!is_endpoint(29999, 0));
    }

    #[test]
    fn tokens_turn_their_leading_marker_into_a_space() {
        let (tokens, unk) =
            parse_tokens("<blk> 0\n<sos/eos> 1\n<unk> 2\nS 3\n\u{2581}THE 4\n").unwrap();
        assert_eq!(tokens[4], " THE");
        assert_eq!(tokens[3], "S");
        assert_eq!(unk, Some(2));
    }

    #[test]
    fn argmax_takes_the_first_maximum() {
        assert_eq!(argmax(&[0.0, 2.0, 2.0, 1.0]), 1);
        assert_eq!(argmax(&[3.0]), 0);
    }
}
