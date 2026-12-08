//! The Gemini provider: `GeminiClient.transcribe` from
//! frigate/genai/plugins/gemini.py, sending what google-genai's
//! `models.generate_content` sends for a prompt and an inline audio part.

use std::thread;
use std::time::Duration;

use base64::Engine;
use serde_json::{Value, json};

use super::Provider;
use super::http::{Failure, Http, Reply, env, option_str, ordered_object, py_strip, snippet};
use crate::transcribe::GenAiConfig;
use crate::{debug, warning};

/// Gemini requests carrying inline data are capped at about 20 MB in total;
/// staying well under it makes an oversized request a log line, not a 400.
pub const GEMINI_MAX_INLINE_BYTES: usize = 15 * 1024 * 1024;

const PROMPT: &str = "Transcribe the speech in this audio verbatim. Respond with the transcript only, and with nothing at all if there is no speech.";

const DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com/";
/// google-genai's GOOGLE_AI_API_DEFAULT_VERSION.
const DEFAULT_API_VERSION: &str = "v1";

/// google-genai's own retry defaults, for fields a configured retry_options
/// leaves out.
const SDK_RETRY_ATTEMPTS: u32 = 5;
const SDK_RETRY_INITIAL_DELAY: f64 = 1.0;
const SDK_RETRY_MAX_DELAY: f64 = 60.0;
const SDK_RETRY_EXP_BASE: f64 = 2.0;
const SDK_RETRY_JITTER: f64 = 1.0;
const SDK_RETRY_CODES: [u16; 6] = [408, 429, 500, 502, 503, 504];

/// tenacity's `wait_exponential_jitter` and `stop_after_attempt`, as
/// google-genai configures them.
#[derive(Clone, Debug, PartialEq)]
struct RetryOptions {
    attempts: u32,
    initial_delay: f64,
    max_delay: f64,
    exp_base: f64,
    jitter: f64,
    codes: Vec<u16>,
}

impl RetryOptions {
    /// What Frigate's GeminiClient passes as http_options.retry_options.
    fn frigate() -> Self {
        RetryOptions {
            attempts: 3,
            initial_delay: 1.0,
            max_delay: 60.0,
            exp_base: 2.0,
            jitter: 1.0,
            codes: vec![429, 500, 502, 503, 504],
        }
    }

    /// A provider_options retry_options object, which replaces Frigate's
    /// wholesale; fields it leaves out take the SDK defaults.
    fn from_value(value: &Value) -> Self {
        let number =
            |key: &str, default: f64| value.get(key).and_then(Value::as_f64).unwrap_or(default);
        let attempts = match value.get("attempts").and_then(Value::as_u64) {
            // zero attempts means one
            Some(0) => 1,
            Some(n) => n.min(u64::from(u32::MAX)) as u32,
            None => SDK_RETRY_ATTEMPTS,
        };
        let codes = value
            .get("http_status_codes")
            .and_then(Value::as_array)
            .map(|codes| {
                codes
                    .iter()
                    .filter_map(Value::as_u64)
                    .map(|c| c as u16)
                    .collect::<Vec<_>>()
            })
            .filter(|codes| !codes.is_empty())
            .unwrap_or_else(|| SDK_RETRY_CODES.to_vec());

        RetryOptions {
            attempts,
            initial_delay: number("initial_delay", SDK_RETRY_INITIAL_DELAY),
            max_delay: number("max_delay", SDK_RETRY_MAX_DELAY),
            exp_base: number("exp_base", SDK_RETRY_EXP_BASE),
            jitter: number("jitter", SDK_RETRY_JITTER),
            codes,
        }
    }

    /// The wait after attempt `attempt` (counted from 1) failed.
    fn wait(&self, attempt: u32, random: f64) -> f64 {
        let jitter = random * self.jitter;
        let result = self.initial_delay * self.exp_base.powi(attempt as i32 - 1) + jitter;
        let result = if result.is_finite() {
            result
        } else {
            self.max_delay
        };

        result.min(self.max_delay).max(0.0)
    }
}

pub struct Gemini {
    http: Http,
    /// The generateContent URL, or why the model name was refused.
    url: Result<String, String>,
    headers: Vec<(String, String)>,
    retry: RetryOptions,
}

impl Gemini {
    /// `genai.Client(api_key=..., http_options=HttpOptions(timeout, retry_options,
    /// **provider_options))`. The configured base_url is not used, as in
    /// Python; a base_url in provider_options is.
    pub fn new(config: &GenAiConfig, http_timeout: Option<f64>) -> Result<Self, String> {
        let options = &config.provider_options;

        let api_key = config
            .api_key
            .clone()
            .filter(|key| !key.is_empty())
            .or_else(|| env("GOOGLE_API_KEY").filter(|key| !key.is_empty()))
            .or_else(|| env("GEMINI_API_KEY").filter(|key| !key.is_empty()))
            .ok_or("No API key was provided. Please pass a valid API key.")?;
        let api_key = py_strip(&api_key).to_string();

        let base_url = option_str(options, "base_url")
            .filter(|url| !url.is_empty())
            .map(str::to_string)
            .or_else(|| env("GOOGLE_GEMINI_BASE_URL"))
            .unwrap_or_else(|| DEFAULT_BASE_URL.to_string());

        let api_version = match option_str(options, "api_version") {
            Some(version) => version.to_string(),
            None => match env("GOOGLE_GENAI_API_VERSION") {
                Some(version) if version == "beta" => "v1beta".to_string(),
                Some(version) if !version.is_empty() => version,
                _ => DEFAULT_API_VERSION.to_string(),
            },
        };

        let mut headers = vec![
            ("Content-Type".to_string(), "application/json".to_string()),
            ("x-goog-api-key".to_string(), api_key),
        ];

        if let Some(Value::Object(extra)) = options.get("headers") {
            for (name, value) in extra {
                if let Some(value) = value.as_str() {
                    // a dict merge: same-cased keys replace, others add
                    headers.retain(|(existing, _)| existing != name);
                    headers.push((name.clone(), value.to_string()));
                }
            }
        }

        // HttpOptions.timeout is in milliseconds; Frigate sets
        // int(timeout * 1000) unless provider_options overrides it
        let timeout_ms = match options.get("timeout") {
            Some(value) if !value.is_null() => value.as_f64(),
            _ => http_timeout.map(|seconds| (seconds * 1000.0).trunc()),
        };
        let timeout = timeout_ms.filter(|ms| *ms > 0.0).map(|ms| ms / 1000.0);

        if let Some(seconds) = timeout
            && !headers.iter().any(|(name, _)| name == "X-Server-Timeout")
        {
            headers.push((
                "X-Server-Timeout".to_string(),
                format!("{}", seconds.ceil() as u64),
            ));
        }

        let retry = match options.get("retry_options") {
            Some(value) if value.is_object() => RetryOptions::from_value(value),
            _ => RetryOptions::frigate(),
        };

        let url = model_path(&config.model).map(|model| {
            let path = if api_version.is_empty() {
                format!("{model}:generateContent")
            } else {
                format!("{api_version}/{model}:generateContent")
            };

            join_url_path(&base_url, &path)
        });

        Ok(Gemini {
            http: Http::new(timeout.map(Duration::from_secs_f64)),
            url,
            headers,
            retry,
        })
    }

    #[cfg(test)]
    pub fn url(&self) -> Result<&str, &str> {
        self.url.as_deref().map_err(String::as_str)
    }

    /// The generateContent body for the prompt and one inline audio part,
    /// in the SDK's field order (and its mixed `inlineData`/`mime_type`
    /// spelling).
    fn body(audio: &[u8], language: Option<&str>) -> String {
        let mut prompt = PROMPT.to_string();

        if let Some(language) = language {
            prompt.push_str(&format!(" The speech is in language '{language}'."));
        }

        let audio = base64::engine::general_purpose::STANDARD.encode(audio);
        let contents = json!([{
            "parts": [
                {"text": prompt},
                {"inlineData": {"data": audio, "mime_type": "audio/wav"}},
            ],
            "role": "user",
        }]);

        ordered_object(vec![
            ("contents".to_string(), contents),
            ("generationConfig".to_string(), json!({"candidateCount": 1})),
        ])
    }

    /// One request with google-genai's tenacity retry: the configured status
    /// codes and transport timeouts or connect errors are retried.
    fn send(&self, url: &str, body: &[u8]) -> Result<Reply, Error> {
        let mut attempt = 1;

        loop {
            let retryable = match self.http.post(url, &self.headers, body, None) {
                Ok(reply) if reply.is_success() => return Ok(reply),
                Ok(reply) => {
                    if !self.retry.codes.contains(&reply.status) {
                        return Err(Error::Api(api_error(&reply)));
                    }

                    Error::Api(api_error(&reply))
                }
                Err(Failure::Other(e)) => return Err(Error::Unexpected(e)),
                Err(failure) => Error::Unexpected(failure.to_string()),
            };

            if attempt >= self.retry.attempts {
                return Err(retryable);
            }

            let wait = self.retry.wait(attempt, rand::random::<f64>());
            debug!("Retrying Gemini transcription request in {wait:.2} seconds");
            thread::sleep(Duration::from_secs_f64(wait));
            attempt += 1;
        }
    }
}

/// How the request failed, which picks Python's log line.
enum Error {
    /// `errors.APIError`
    Api(String),
    /// anything else
    Unexpected(String),
}

/// The text of google-genai's APIError: "{code} {status}. {details}".
fn api_error(reply: &Reply) -> String {
    let status = reply
        .json()
        .ok()
        .and_then(|body| {
            body.get("error")
                .and_then(|e| e.get("status"))
                .and_then(Value::as_str)
                .map(str::to_string)
        })
        .unwrap_or_default();

    format!("{} {status}. {}", reply.status, snippet(reply))
}

impl Provider for Gemini {
    fn transcribe(&self, audio: &[u8], language: Option<&str>) -> Option<String> {
        if audio.len() > GEMINI_MAX_INLINE_BYTES {
            warning!(
                "Audio payload of {} bytes exceeds the Gemini inline limit; skipping transcription",
                audio.len()
            );
            return None;
        }

        let url = match &self.url {
            Ok(url) => url,
            Err(e) => {
                warning!("An unexpected error occurred with Gemini: {e}");
                return None;
            }
        };

        let body = Self::body(audio, language);

        let reply = match self.send(url, body.as_bytes()) {
            Ok(reply) => reply,
            Err(Error::Api(e)) => {
                warning!("Gemini returned an error: {e}");
                return None;
            }
            Err(Error::Unexpected(e)) => {
                warning!("An unexpected error occurred with Gemini: {e}");
                return None;
            }
        };

        let response = match reply.json() {
            Ok(response) => response,
            Err(e) => {
                warning!("An unexpected error occurred with Gemini: {e}");
                return None;
            }
        };

        let transcript = response_text(&response)?;
        let transcript = py_strip(&transcript);

        (!transcript.is_empty()).then(|| transcript.to_string())
    }
}

/// `GenerateContentResponse.text`: the first candidate's text parts joined,
/// skipping thoughts, or None when it has no text part.
fn response_text(response: &Value) -> Option<String> {
    let parts = response
        .get("candidates")?
        .as_array()?
        .first()?
        .get("content")?
        .get("parts")?
        .as_array()?;

    let mut text = String::new();
    let mut any_text = false;

    for part in parts {
        let Some(part_text) = part.get("text").and_then(Value::as_str) else {
            continue;
        };

        if part.get("thought").and_then(Value::as_bool) == Some(true) {
            continue;
        }

        any_text = true;
        text.push_str(part_text);
    }

    any_text.then_some(text)
}

/// `t_model` for the Gemini API: bare names live under `models/`.
fn model_path(model: &str) -> Result<String, String> {
    if model.is_empty() {
        return Err("model is required.".to_string());
    }

    if model.contains("..") || model.contains('?') || model.contains('&') {
        return Err("invalid model parameter.".to_string());
    }

    if model.starts_with("models/") || model.starts_with("tunedModels/") {
        Ok(model.to_string())
    } else {
        Ok(format!("models/{model}"))
    }
}

/// google-genai's `join_url_path`: the base URL's path without its trailing
/// slash, a slash, then `path`, keeping the base's query.
fn join_url_path(base_url: &str, path: &str) -> String {
    let path = path.strip_prefix('/').unwrap_or(path);
    let (before_query, query) = match base_url.split_once('?') {
        Some((before, query)) => (before, Some(query)),
        None => (base_url, None),
    };
    let base = before_query.strip_suffix('/').unwrap_or(before_query);

    match query {
        Some(query) => format!("{base}/{path}?{query}"),
        None => format!("{base}/{path}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_names_like_t_model() {
        assert_eq!(
            model_path("gemini-2.0-flash").unwrap(),
            "models/gemini-2.0-flash"
        );
        assert_eq!(model_path("models/x").unwrap(), "models/x");
        assert_eq!(model_path("tunedModels/x").unwrap(), "tunedModels/x");
        assert!(model_path("a?b").is_err());
        assert!(model_path("../x").is_err());
        assert!(model_path("").is_err());
    }

    #[test]
    fn joins_urls_like_the_sdk() {
        assert_eq!(
            join_url_path(DEFAULT_BASE_URL, "v1/models/m:generateContent"),
            "https://generativelanguage.googleapis.com/v1/models/m:generateContent"
        );
        assert_eq!(join_url_path("http://h:1", "v1/x"), "http://h:1/v1/x");
        assert_eq!(
            join_url_path("http://h/proxy/", "/v1/x"),
            "http://h/proxy/v1/x"
        );
    }

    #[test]
    fn waits_like_tenacity() {
        let retry = RetryOptions::frigate();

        assert_eq!(retry.wait(1, 0.0), 1.0);
        assert_eq!(retry.wait(2, 0.0), 2.0);
        assert_eq!(retry.wait(3, 0.5), 4.5);
        assert_eq!(retry.wait(10, 1.0), 60.0);
    }

    #[test]
    fn retry_options_fill_in_sdk_defaults() {
        let retry = RetryOptions::from_value(&json!({"attempts": 0, "max_delay": 5}));

        assert_eq!(retry.attempts, 1);
        assert_eq!(retry.max_delay, 5.0);
        assert_eq!(retry.initial_delay, 1.0);
        assert_eq!(retry.codes, SDK_RETRY_CODES.to_vec());
    }

    #[test]
    fn response_text_skips_thoughts_and_non_text() {
        let response = json!({"candidates": [{"content": {"parts": [
            {"text": "thinking", "thought": true},
            {"inlineData": {"data": ""}},
            {"text": " a"},
            {"text": "b "},
        ]}}, {"content": {"parts": [{"text": "second"}]}}]});

        assert_eq!(response_text(&response).as_deref(), Some(" ab "));
        assert_eq!(response_text(&json!({"candidates": []})), None);
        assert_eq!(response_text(&json!({})), None);
        assert_eq!(
            response_text(
                &json!({"candidates": [{"content": {"parts": [{"thought": true, "text": "x"}]}}]})
            ),
            None
        );
    }
}
