//! The llama.cpp provider: `LlamaCppClient.transcribe` from
//! frigate/genai/plugins/llama_cpp.py, with the model probe its
//! `_init_provider` runs (which decides whether the model takes audio) and
//! the manager's throttled re-initialization while the provider is missing.

use std::sync::Mutex;
use std::time::{Duration, Instant};

use base64::Engine;
use serde_json::{Value, json};

use super::Provider;
use super::http::{Failure, Http, Multipart, Reply, ordered_object, py_str, py_strip, truthy};
use crate::transcribe::GenAiConfig;
use crate::{debug, error, info, warning};

const PROMPT: &str = "Transcribe the speech in this audio verbatim. Respond with the transcript only, and with nothing at all if there is no speech.";

/// The model probe's own timeout, separate from the request timeout.
const PROBE_TIMEOUT: Duration = Duration::from_secs(10);

/// GenAIClient.REINIT_INTERVAL: how often a provider that failed to
/// initialize is tried again.
const REINIT_INTERVAL: Duration = Duration::from_secs(60);

/// What `_init_provider` found.
struct State {
    /// The server URL; None when there is no base_url or the server says the
    /// model does not exist.
    server: Option<String>,
    supports_audio: bool,
    last_init_attempt: Instant,
}

pub struct LlamaCpp {
    http: Http,
    base_url: Option<String>,
    api_key: Option<String>,
    model: String,
    provider_options: serde_json::Map<String, Value>,
    state: Mutex<State>,
}

impl LlamaCpp {
    /// Builds the client and probes the server, like constructing
    /// LlamaCppClient does.
    pub fn new(config: &GenAiConfig, http: Http) -> Self {
        let provider_options = match &config.provider_options {
            Value::Object(options) => options.clone(),
            _ => serde_json::Map::new(),
        };

        let client = LlamaCpp {
            http,
            base_url: config.base_url.clone(),
            api_key: config.api_key.clone(),
            model: config.model.clone(),
            provider_options,
            state: Mutex::new(State {
                server: None,
                supports_audio: false,
                last_init_attempt: Instant::now(),
            }),
        };

        let state = client.init_provider();
        *client.state.lock().unwrap() = state;

        client
    }

    /// Bearer auth when an API key is configured.
    fn auth_headers(&self) -> Vec<(String, String)> {
        match self.api_key.as_deref().filter(|key| !key.is_empty()) {
            Some(key) => vec![("Authorization".to_string(), format!("Bearer {key}"))],
            None => Vec::new(),
        }
    }

    /// The configured base_url without trailing slashes or /v1.
    fn server_url(&self) -> Option<String> {
        let base_url = self.base_url.as_deref().filter(|url| !url.is_empty())?;
        let base_url = base_url.trim_end_matches('/');

        Some(base_url.strip_suffix("/v1").unwrap_or(base_url).to_string())
    }

    fn init_provider(&self) -> State {
        let mut state = State {
            server: None,
            supports_audio: false,
            last_init_attempt: Instant::now(),
        };

        let Some(server) = self.server_url() else {
            return state;
        };

        let Some(supports_audio) = self.supports_audio(&server) else {
            return state;
        };

        info!(
            "llama.cpp model '{}' initialized for transcription, audio: {supports_audio}",
            self.model
        );

        state.server = Some(server);
        state.supports_audio = supports_audio;
        state
    }

    fn get(&self, url: &str) -> Result<Value, String> {
        let reply = self
            .http
            .get(url, &self.auth_headers(), Some(PROBE_TIMEOUT))
            .map_err(|e| e.to_string())?;

        raise_for_status(&reply, url)?;
        reply.json()
    }

    /// Whether the model accepts audio, from /v1/models' input modalities
    /// with /props as the fallback (`_get_model_info`). None when the server
    /// lists its models and the configured one is not among them.
    fn supports_audio(&self, server: &str) -> Option<bool> {
        let mut vision = false;
        let mut audio = false;

        match self.find_model(server) {
            Ok(Some(entry)) => {
                if let Some(Value::Array(modalities)) = entry
                    .get("architecture")
                    .filter(|a| truthy(a))
                    .and_then(|a| a.get("input_modalities"))
                {
                    vision = modalities.iter().any(|m| m == "image");
                    audio = modalities.iter().any(|m| m == "audio");
                }
            }
            Ok(None) => return None,
            Err(e) => warning!(
                "Failed to query llama.cpp /v1/models endpoint: {e}. Model validation skipped."
            ),
        }

        match self.props(server) {
            Ok(props) => {
                if !(vision || audio) {
                    let modalities = props.get("modalities");

                    // props.get("modalities", {}).get("audio") on a
                    // non-object raises, which only logs
                    match modalities {
                        None => {}
                        Some(Value::Object(modalities)) => {
                            audio = modalities.get("audio").is_some_and(truthy);
                        }
                        Some(_) => {
                            warning!(
                                "Failed to query llama.cpp /props endpoint: unexpected modalities"
                            )
                        }
                    }
                }
            }
            Err(e) => warning!("Failed to query llama.cpp /props endpoint: {e}"),
        }

        Some(audio)
    }

    /// The /v1/models entry whose id or alias is the configured model.
    /// Ok(None) when the list does not have it.
    fn find_model(&self, server: &str) -> Result<Option<Value>, String> {
        let models = self.get(&format!("{server}/v1/models"))?;

        let Value::Object(models) = models else {
            return Err("unexpected /v1/models response".to_string());
        };

        let data = match models.get("data") {
            None => Vec::new(),
            Some(Value::Array(data)) => data.clone(),
            Some(_) => return Err("unexpected /v1/models response".to_string()),
        };

        let mut available = Vec::new();

        for model in &data {
            let Value::Object(model) = model else {
                return Err("unexpected /v1/models entry".to_string());
            };

            let mut ids = vec![model.get("id").cloned().unwrap_or(Value::Null)];

            if let Some(Value::Array(aliases)) = model.get("aliases") {
                ids.extend(aliases.iter().cloned());
            }

            if ids
                .iter()
                .any(|id| id.as_str() == Some(self.model.as_str()))
            {
                return Ok(Some(Value::Object(model.clone())));
            }

            available.extend(ids.iter().map(|id| match id {
                Value::Null => "unknown".to_string(),
                other => py_str(other),
            }));
        }

        error!(
            "Model '{}' not found on llama.cpp server. Available models: {available:?}",
            self.model
        );

        Ok(None)
    }

    /// /props, or llama-swap's per-model /upstream/{model}/props.
    fn props(&self, server: &str) -> Result<Value, String> {
        let query: String = url::form_urlencoded::Serializer::new(String::new())
            .append_pair("model", &self.model)
            .finish();

        self.get(&format!("{server}/props?{query}"))
            .or_else(|_| self.get(&format!("{server}/upstream/{}/props", self.model)))
    }

    /// The server URL and audio support, after re-initializing a provider
    /// that is still missing once REINIT_INTERVAL has passed
    /// (`GenAIClient.ensure_provider`).
    fn ensure_provider(&self) -> (Option<String>, bool) {
        let mut state = self.state.lock().unwrap();

        if state.server.is_none() && state.last_init_attempt.elapsed() >= REINIT_INTERVAL {
            *state = self.init_provider();

            if state.server.is_some() {
                info!("GenAI provider llamacpp is now available");
            }
        }

        (state.server.clone(), state.supports_audio)
    }

    fn post(
        &self,
        url: &str,
        headers: Vec<(String, String)>,
        body: &[u8],
    ) -> Result<Reply, String> {
        let mut all = self.auth_headers();
        all.extend(headers);

        self.http.post(url, &all, body, None).map_err(|e| match e {
            Failure::Timeout => "timed out".to_string(),
            other => other.to_string(),
        })
    }

    /// The OpenAI-compatible transcriptions route, served for any
    /// audio-capable model (ggml-org/llama.cpp#21863). It takes the language
    /// as a native field, the only thing dedicated ASR models honor.
    fn transcribe_route(
        &self,
        server: &str,
        audio: &[u8],
        language: Option<&str>,
    ) -> Result<Option<String>, String> {
        let mut form = Multipart::new()
            .text("model", &self.model)
            .text("response_format", "json");

        if let Some(language) = language {
            form = form.text("language", language);
        }

        let (content_type, body) = form.file("file", "audio.wav", "audio/wav", audio).finish();
        let url = format!("{server}/v1/audio/transcriptions");
        let reply = self.post(
            &url,
            vec![("Content-Type".to_string(), content_type)],
            &body,
        )?;

        if reply.status == 404 {
            debug!(
                "llama.cpp server has no /v1/audio/transcriptions route, using chat completions"
            );
            return Ok(self.transcribe_via_chat(server, audio, language));
        }

        raise_for_status(&reply, &url)?;

        let text = match reply.json()? {
            Value::Object(result) => result.get("text").cloned(),
            _ => None,
        };

        Ok(text
            .filter(truthy)
            .map(|text| py_strip(&py_str(&text)).to_string())
            .filter(|text| !text.is_empty()))
    }

    /// Chat completions with an input_audio part, for servers that predate
    /// the transcriptions route. Errors are logged here, as in Python.
    fn transcribe_via_chat(
        &self,
        server: &str,
        audio: &[u8],
        language: Option<&str>,
    ) -> Option<String> {
        match self.chat(server, audio, language) {
            Ok(text) => text,
            Err(e) => {
                warning!("llama.cpp returned an error: {e}");
                None
            }
        }
    }

    fn chat(
        &self,
        server: &str,
        audio: &[u8],
        language: Option<&str>,
    ) -> Result<Option<String>, String> {
        let mut prompt = PROMPT.to_string();

        if let Some(language) = language {
            prompt.push_str(&format!(" The speech is in language '{language}'."));
        }

        let encoded = base64::engine::general_purpose::STANDARD.encode(audio);
        let messages = json!([{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "input_audio", "input_audio": {"data": encoded, "format": "wav"}},
            ],
        }]);

        // provider_options ride along at the top level and may override
        let mut entries = vec![
            ("model".to_string(), Value::String(self.model.clone())),
            ("messages".to_string(), messages),
        ];
        entries.extend(
            self.provider_options
                .iter()
                .map(|(k, v)| (k.clone(), v.clone())),
        );
        let payload = ordered_object(entries);

        let url = format!("{server}/v1/chat/completions");
        let reply = self.post(
            &url,
            vec![("Content-Type".to_string(), "application/json".to_string())],
            payload.as_bytes(),
        )?;

        raise_for_status(&reply, &url)?;

        let result = reply.json()?;
        let Some(choice) = result
            .as_object()
            .and_then(|r| r.get("choices"))
            .and_then(Value::as_array)
            .and_then(|choices| choices.first())
        else {
            return Ok(None);
        };

        let Some(content) = choice
            .as_object()
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("content"))
            .filter(|c| truthy(c))
        else {
            return Ok(None);
        };

        let Some(content) = content.as_str() else {
            return Err("message content is not a string".to_string());
        };

        let content = py_strip(content);
        Ok((!content.is_empty()).then(|| content.to_string()))
    }
}

/// httpx's `raise_for_status` for anything but a 2xx.
fn raise_for_status(reply: &Reply, url: &str) -> Result<(), String> {
    if reply.is_success() {
        return Ok(());
    }

    let kind = match reply.status {
        100..=199 => "Informational response",
        300..=399 => "Redirect response",
        400..=499 => "Client error",
        _ => "Server error",
    };

    Err(format!("{kind} '{}' for url '{url}'", reply.status))
}

impl Provider for LlamaCpp {
    fn transcribe(&self, audio: &[u8], language: Option<&str>) -> Option<String> {
        let (server, supports_audio) = self.ensure_provider();

        let Some(server) = server else {
            warning!(
                "llama.cpp provider has not been initialized, audio will not be transcribed. Check your llama.cpp configuration."
            );
            return None;
        };

        if !supports_audio {
            warning!(
                "llama.cpp model '{}' does not accept audio input",
                self.model
            );
            return None;
        }

        match self.transcribe_route(&server, audio, language) {
            Ok(text) => text,
            Err(e) => {
                warning!("llama.cpp returned an error: {e}");
                None
            }
        }
    }
}
