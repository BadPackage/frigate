use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

use super::{Backend, GenAiConfig, Transcriber, TranscriptionConfig, Update};
use crate::debug;

mod gemini;
mod http;
mod llamacpp;
mod openai;
mod text;

#[cfg(test)]
mod mock;

use text::{clean_transcript, pcm16_to_wav, resolve_language, stitch_transcripts};

/// Chunks per GenAI request. The window advances one chunk at a time, so two
/// chunks means a 50% overlap: every word lands whole in at least one
/// window, which whisper-family models need to avoid hallucinating on a
/// clipped clip.
pub const GENAI_WINDOW_CHUNKS: usize = 2;

const SAMPLE_RATE: u32 = 16000;

/// A committed transcript longer than this that ends a sentence is an
/// endpoint; there is no VAD on this path, so this mirrors the Whisper
/// branch's heuristic.
const ENDPOINT_LENGTH: usize = 300;

/// A provider's `transcribe()`: the transcript of a WAV payload, or None
/// when there is none. Failures are logged inside, as the Python plugins
/// log them, and come back as None.
pub(crate) trait Provider: Send + Sync {
    fn transcribe(&self, audio: &[u8], language: Option<&str>) -> Option<String>;
}

/// Builds the configured provider. Its HTTP agent and (for llama.cpp) its
/// probe of the server are shared by every camera.
pub fn backend(
    config: &TranscriptionConfig,
    _env: Option<&ort::environment::Environment>,
) -> Result<Arc<dyn Backend>, String> {
    let genai = config.genai.as_ref().ok_or(
        "live transcription is set to a GenAI provider, but no transcribe provider was given",
    )?;

    let provider = provider(genai)?;
    let language = resolve_language(Some(&config.language)).map(str::to_string);

    Ok(Arc::new(GenAiBackend { provider, language }))
}

fn provider(config: &GenAiConfig) -> Result<Arc<dyn Provider>, String> {
    let timeout = (config.timeout.is_finite() && config.timeout > 0.0)
        .then(|| Duration::from_secs_f64(config.timeout));

    let provider: Arc<dyn Provider> = match config.provider.as_str() {
        "openai" => Arc::new(openai::OpenAi::new(config, http::Http::new(timeout))?),
        "azure_openai" => Arc::new(openai::OpenAi::azure(config, http::Http::new(timeout))?),
        "gemini" => Arc::new(gemini::Gemini::new(config, Some(config.timeout))?),
        "llamacpp" => Arc::new(llamacpp::LlamaCpp::new(config, http::Http::new(timeout))),
        other => {
            return Err(format!(
                "GenAI provider '{other}' does not support audio transcription"
            ));
        }
    };

    Ok(provider)
}

struct GenAiBackend {
    provider: Arc<dyn Provider>,
    language: Option<String>,
}

impl Backend for GenAiBackend {
    fn transcriber(&self, camera: &str, min_volume: f64) -> Result<Box<dyn Transcriber>, String> {
        Ok(Box::new(GenAiTranscriber::new(
            self.provider.clone(),
            self.language.clone(),
            camera,
            min_volume,
        )))
    }
}

struct GenAiTranscriber {
    provider: Arc<dyn Provider>,
    language: Option<String>,
    camera: String,
    min_volume: f64,
    window: VecDeque<Vec<i16>>,
    committed: String,
    /// A gap ended the utterance, so the chunk after the gap is dropped:
    /// Python consumed it while closing the utterance rather than buffering
    /// it.
    skip_next: bool,
}

impl GenAiTranscriber {
    fn new(
        provider: Arc<dyn Provider>,
        language: Option<String>,
        camera: &str,
        min_volume: f64,
    ) -> Self {
        GenAiTranscriber {
            provider,
            language,
            camera: camera.to_string(),
            min_volume,
            window: VecDeque::with_capacity(GENAI_WINDOW_CHUNKS),
            committed: String::new(),
            skip_next: false,
        }
    }

    fn end_utterance(&self) -> Option<Update> {
        (!self.committed.is_empty()).then(|| Update {
            text: self.committed.clone(),
            endpoint: true,
        })
    }

    fn transcribe_window(&mut self) -> Option<Update> {
        let window: Vec<i16> = self.window.iter().flatten().copied().collect();
        let rms = text::window_rms(&window);

        if rms < self.min_volume {
            debug!(
                "Window RMS {rms:.1} below min_volume, skipping transcription for {}",
                self.camera
            );
            return self.end_utterance();
        }

        let wav = pcm16_to_wav(&window, SAMPLE_RATE);
        let transcript = self.provider.transcribe(&wav, self.language.as_deref());

        // cleaning comes first: a silent window often comes back as the
        // model's preamble alone, which is silence, not a word to commit
        let cleaned = clean_transcript(transcript.as_deref());

        if cleaned.is_empty() {
            return self.end_utterance();
        }

        self.committed = stitch_transcripts(&self.committed, &cleaned);

        let endpoint = self.committed.ends_with(['.', '!', '?'])
            && self.committed.chars().count() > ENDPOINT_LENGTH;

        debug!(
            "GenAI transcription for {}: '{}'",
            self.camera, self.committed
        );

        Some(Update {
            text: self.committed.clone(),
            endpoint,
        })
    }
}

impl Transcriber for GenAiTranscriber {
    fn accept(&mut self, chunk: &[i16]) -> Result<Option<Update>, String> {
        if self.skip_next {
            self.skip_next = false;
            return Ok(None);
        }

        if self.window.len() == GENAI_WINDOW_CHUNKS {
            self.window.pop_front();
        }

        self.window.push_back(chunk.to_vec());

        if self.window.len() < GENAI_WINDOW_CHUNKS {
            return Ok(None);
        }

        Ok(self.transcribe_window())
    }

    fn gap(&mut self) -> Option<Update> {
        // Chunks were discarded between what is buffered and the next one,
        // so joining them would splice non-adjacent audio into one window
        // and destroy the overlap the stitcher depends on.
        self.window.clear();

        let update = self.end_utterance();
        self.skip_next = update.is_some();
        update
    }

    fn reset(&mut self) -> Option<String> {
        self.committed.clear();
        self.window.clear();
        debug!("Stream reset");
        None
    }
}

#[cfg(test)]
mod tests;
