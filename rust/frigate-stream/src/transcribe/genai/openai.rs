//! The OpenAI and Azure OpenAI providers: `OpenAIClient.transcribe` from
//! frigate/genai/plugins/openai.py (and azure-openai.py, which inherits it),
//! sending what openai-python's `audio.transcriptions.create` sends.

use std::thread;
use std::time::Duration;

use serde_json::Value;

use super::Provider;
use super::http::{Failure, Http, Multipart, Reply, env, option_str, py_strip, snippet};
use crate::transcribe::GenAiConfig;
use crate::{debug, warning};

/// gpt-transcribe replaced the singular `language` field with a `languages`
/// array and rejects a request that sends both. Older transcription models
/// (gpt-4o-transcribe, gpt-4o-mini-transcribe, whisper-1) still take the
/// singular form.
const LANGUAGES_ARRAY_MODEL_PREFIX: &str = "gpt-transcribe";

const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";

/// openai-python's DEFAULT_MAX_RETRIES.
const DEFAULT_MAX_RETRIES: u32 = 2;
const INITIAL_RETRY_DELAY: f64 = 0.5;
const MAX_RETRY_DELAY: f64 = 8.0;
/// Server-directed delays past this are not waited out.
const MAX_RETRY_AFTER_DELAY: f64 = 120.0;

/// The `unreserved` set plus what openai-python's `path_template` leaves
/// unquoted in a path segment.
const PATH_SAFE: &[u8] = b"-._~!$&'()*+,;=:@";

pub struct OpenAi {
    http: Http,
    /// The transcriptions URL, query included.
    url: String,
    /// Everything but Content-Type, which depends on the multipart boundary.
    headers: Vec<(String, String)>,
    model: String,
    max_retries: u32,
}

impl OpenAi {
    /// `OpenAI(api_key=..., **provider_options)` with the config's base_url
    /// taking precedence, and the environment fallbacks the SDK applies.
    pub fn new(config: &GenAiConfig, http: Http) -> Result<Self, String> {
        let options = &config.provider_options;

        // provider_options may carry api_key and override the configured one,
        // as `{"api_key": ..., **provider_opts}` does
        let api_key = match options.get("api_key") {
            Some(value) => value.as_str().map(str::to_string),
            None => config.api_key.clone(),
        }
        .or_else(|| env("OPENAI_API_KEY"))
        .filter(|key| !key.is_empty())
        .ok_or_else(|| {
            "Missing credentials. Please pass an `api_key`, or set the OPENAI_API_KEY \
             environment variable"
                .to_string()
        })?;

        let base_url = config
            .base_url
            .clone()
            .filter(|url| !url.is_empty())
            .or_else(|| option_str(options, "base_url").map(str::to_string))
            .or_else(|| env("OPENAI_BASE_URL"))
            .unwrap_or_else(|| DEFAULT_BASE_URL.to_string());

        let mut url = with_trailing_slash(&base_url) + "audio/transcriptions";

        if let Some(Value::Object(query)) = options.get("default_query") {
            url = append_query(&url, query);
        }

        let defaults = match options.get("default_headers") {
            Some(Value::Object(defaults)) => Some(defaults),
            _ => None,
        };
        let headers = sdk_headers(
            ("Authorization".to_string(), format!("Bearer {api_key}")),
            option_str(options, "organization").map(str::to_string),
            option_str(options, "project").map(str::to_string),
            defaults,
        );

        let max_retries = options
            .get("max_retries")
            .and_then(Value::as_u64)
            .map_or(DEFAULT_MAX_RETRIES, |n| n.min(1000) as u32);

        Ok(OpenAi {
            http,
            url,
            headers,
            model: config.model.clone(),
            max_retries,
        })
    }

    /// `AzureOpenAI(api_key, api_version, azure_endpoint)` from the configured
    /// base_url: api-version comes from its query string and the endpoint is
    /// its scheme and host. provider_options are not used, as in Python.
    pub fn azure(config: &GenAiConfig, http: Http) -> Result<Self, String> {
        let parsed = UrlParts::parse(config.base_url.as_deref().unwrap_or(""));
        let api_version = parsed
            .query_value("api-version")
            .ok_or("Azure OpenAI base_url is missing api-version.")?;
        let endpoint = format!("{}://{}/", parsed.scheme, parsed.netloc);

        // An explicit key wins; otherwise the SDK prefers an AD token from
        // the environment over a key from it.
        let auth = match &config.api_key {
            Some(key) => ("api-key".to_string(), key.clone()),
            None => match (env("AZURE_OPENAI_AD_TOKEN"), env("AZURE_OPENAI_API_KEY")) {
                (Some(token), _) => ("Authorization".to_string(), format!("Bearer {token}")),
                (None, Some(key)) => ("api-key".to_string(), key),
                (None, None) => {
                    return Err("Missing credentials. Please pass an `api_key`, or set the \
                         AZURE_OPENAI_API_KEY or AZURE_OPENAI_AD_TOKEN environment variable"
                        .to_string());
                }
            },
        };

        // the SDK routes /audio/transcriptions through the deployment named
        // by the model, under {endpoint}/openai
        let url = format!(
            "{}/openai/deployments/{}/audio/transcriptions?api-version={}",
            endpoint.trim_end_matches('/'),
            quote(&config.model, PATH_SAFE),
            quote(&api_version, b"-._~!$'()*+,;:@/?")
        );

        Ok(OpenAi {
            http,
            url,
            headers: sdk_headers(auth, None, None, None),
            model: config.model.clone(),
            max_retries: DEFAULT_MAX_RETRIES,
        })
    }

    #[cfg(test)]
    pub fn url(&self) -> &str {
        &self.url
    }

    /// The multipart body `audio.transcriptions.create` builds, fields in its
    /// order: model, language, response_format, the extra_body fields, file.
    fn form(&self, audio: &[u8], language: Option<&str>) -> (String, Vec<u8>) {
        let languages_array = py_strip(&self.model)
            .to_lowercase()
            .starts_with(LANGUAGES_ARRAY_MODEL_PREFIX);
        let mut form = Multipart::new().text("model", &self.model);

        if let Some(language) = language
            && !languages_array
        {
            form = form.text("language", language);
        }

        // runtime_options are chat-completion parameters; the transcriptions
        // endpoint rejects unknown fields, so they are deliberately not sent
        form = form.text("response_format", "text");

        if let Some(language) = language
            && languages_array
        {
            // extra_body={"languages": [language]}, flattened the way the
            // SDK flattens arrays into form fields
            form = form.text("languages[]", language);
        }

        form.file("file", "audio.wav", "audio/wav", audio).finish()
    }

    /// One request with openai-python's retry policy: connection errors,
    /// timeouts, 408, 409, 429 and 5xx are retried with exponential backoff,
    /// or after the server's Retry-After.
    fn send(&self, content_type: &str, body: &[u8]) -> Result<Reply, String> {
        let mut headers = self.headers.clone();
        headers.push(("Content-Type".to_string(), content_type.to_string()));

        for retries_taken in 0..=self.max_retries {
            let remaining = self.max_retries - retries_taken;

            match self.http.post(&self.url, &headers, body, None) {
                Ok(reply) if reply.is_success() => return Ok(reply),
                Ok(reply) => {
                    if remaining > 0 && should_retry(&reply) {
                        self.sleep(retries_taken, Some(&reply));
                        continue;
                    }

                    return Err(format!(
                        "Error code: {} - {}",
                        reply.status,
                        snippet(&reply)
                    ));
                }
                Err(failure) => {
                    if remaining > 0 {
                        self.sleep(retries_taken, None);
                        continue;
                    }

                    return Err(match failure {
                        Failure::Timeout => "Request timed out.".to_string(),
                        Failure::Connect(e) => format!("Connection error. ({e})"),
                        Failure::Other(e) => e,
                    });
                }
            }
        }

        unreachable!("the last attempt always returns")
    }

    fn sleep(&self, retries_taken: u32, reply: Option<&Reply>) {
        let delay = retry_delay(retries_taken, reply, rand::random::<f64>());
        debug!(
            "Retrying transcription request in {delay:.2} seconds (retry {} of {})",
            retries_taken + 1,
            self.max_retries
        );
        thread::sleep(Duration::from_secs_f64(delay));
    }
}

impl Provider for OpenAi {
    fn transcribe(&self, audio: &[u8], language: Option<&str>) -> Option<String> {
        let (content_type, body) = self.form(audio, language);

        let reply = match self.send(&content_type, &body) {
            Ok(reply) => reply,
            Err(e) => {
                warning!("OpenAI returned an error: {e}");
                return None;
            }
        };

        let text = parse_text(&reply)?;
        Some(py_strip(&text).to_string())
    }
}

/// The transcript of a `response_format="text"` reply: the body itself.
/// Some compatible servers answer with the JSON object form anyway, which
/// Python meant to read as its `text` field.
fn parse_text(reply: &Reply) -> Option<String> {
    let body = reply.text();

    let text = match serde_json::from_str::<Value>(&body) {
        Ok(Value::Object(object)) => match object.get("text") {
            Some(Value::String(text)) => text.clone(),
            _ => body,
        },
        _ => body,
    };

    (!text.is_empty()).then_some(text)
}

/// `_should_retry` of openai-python's base client.
fn should_retry(reply: &Reply) -> bool {
    if let Some(after) = retry_after(reply)
        && after.is_finite()
        && after > MAX_RETRY_AFTER_DELAY
    {
        return false;
    }

    // the server may say outright whether to retry
    match reply.header("x-should-retry") {
        Some("true") => return true,
        Some("false") => return false,
        _ => {}
    }

    matches!(reply.status, 408 | 409 | 429) || reply.status >= 500
}

/// `_calculate_retry_timeout`: the server's delay when it gives a sane one,
/// else 0.5 s doubling per retry up to 8 s, less up to 25% jitter.
fn retry_delay(retries_taken: u32, reply: Option<&Reply>, random: f64) -> f64 {
    if let Some(after) = reply.and_then(retry_after)
        && after.is_finite()
        && after > 0.0
        && after <= MAX_RETRY_AFTER_DELAY
    {
        return after;
    }

    let sleep =
        (INITIAL_RETRY_DELAY * 2f64.powi(retries_taken.min(1000) as i32)).min(MAX_RETRY_DELAY);
    let jitter = 1.0 - 0.25 * random;

    (sleep * jitter).max(0.0)
}

/// Seconds from retry-after-ms, then retry-after as a number, then as an
/// HTTP date.
fn retry_after(reply: &Reply) -> Option<f64> {
    for (header, divisor) in [("retry-after-ms", 1000.0), ("retry-after", 1.0)] {
        let Some(value) = reply.header(header) else {
            continue;
        };

        if let Ok(delay) = value.trim().parse::<f64>() {
            return Some(delay / divisor);
        }
    }

    let date = reply.header("retry-after")?;
    let when = jiff::fmt::rfc2822::parse(date).ok()?;
    let now = jiff::Timestamp::now();

    Some((when.timestamp().as_millisecond() - now.as_millisecond()) as f64 / 1000.0)
}

fn with_trailing_slash(url: &str) -> String {
    if url.ends_with('/') {
        url.to_string()
    } else {
        format!("{url}/")
    }
}

fn append_query(url: &str, query: &serde_json::Map<String, Value>) -> String {
    let mut pairs = url::form_urlencoded::Serializer::new(String::new());

    for (key, value) in query {
        match value {
            Value::Null => {}
            Value::Array(items) => {
                for item in items {
                    pairs.append_pair(&format!("{key}[]"), &query_value(item));
                }
            }
            other => {
                pairs.append_pair(key, &query_value(other));
            }
        }
    }

    let pairs = pairs.finish();

    if pairs.is_empty() {
        url.to_string()
    } else if url.contains('?') {
        format!("{url}&{pairs}")
    } else {
        format!("{url}?{pairs}")
    }
}

fn query_value(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Bool(b) => b.to_string(),
        other => other.to_string(),
    }
}

/// The headers every openai-python client sends: auth, Accept, the
/// organization and project (from the environment when not given), then
/// OPENAI_CUSTOM_HEADERS and `default_headers` over them. The SDK's
/// X-Stainless telemetry headers describe a Python runtime and are left out.
fn sdk_headers(
    auth: (String, String),
    organization: Option<String>,
    project: Option<String>,
    defaults: Option<&serde_json::Map<String, Value>>,
) -> Vec<(String, String)> {
    let mut headers = vec![auth, ("Accept".to_string(), "application/json".to_string())];

    if let Some(organization) = organization.or_else(|| env("OPENAI_ORG_ID")) {
        headers.push(("OpenAI-Organization".to_string(), organization));
    }

    if let Some(project) = project.or_else(|| env("OPENAI_PROJECT_ID")) {
        headers.push(("OpenAI-Project".to_string(), project));
    }

    let mut custom: Vec<(String, String)> = Vec::new();

    if let Some(lines) = env("OPENAI_CUSTOM_HEADERS") {
        for line in lines.split('\n') {
            if let Some((name, value)) = line.split_once(':') {
                custom.push((name.trim().to_string(), value.trim().to_string()));
            }
        }
    }

    for (name, value) in defaults.into_iter().flatten() {
        if let Some(value) = value.as_str() {
            custom.push((name.clone(), value.to_string()));
        }
    }

    for (name, value) in custom {
        set_header(&mut headers, name, value);
    }

    headers
}

/// Replaces a header case-insensitively, or adds it.
fn set_header(headers: &mut Vec<(String, String)>, name: String, value: String) {
    headers.retain(|(existing, _)| !existing.eq_ignore_ascii_case(&name));
    headers.push((name, value));
}

/// Python's `urllib.parse.quote(value, safe=...)`.
fn quote(value: &str, safe: &[u8]) -> String {
    let mut out = String::with_capacity(value.len());

    for &byte in value.as_bytes() {
        if byte.is_ascii_alphanumeric() || safe.contains(&byte) {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }

    out
}

/// The pieces of a URL as Python's `urlparse` splits them, which is laxer
/// than a full URL parser: the netloc is kept verbatim.
struct UrlParts {
    scheme: String,
    netloc: String,
    query: String,
}

impl UrlParts {
    fn parse(url: &str) -> Self {
        let mut rest = url;

        let without_fragment = rest.split_once('#').map_or(rest, |(before, _)| before);
        rest = without_fragment;

        let mut scheme = String::new();

        if let Some((candidate, after)) = rest.split_once(':')
            && candidate
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic())
            && candidate
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
        {
            scheme = candidate.to_ascii_lowercase();
            rest = after;
        }

        let mut netloc = String::new();

        if let Some(after) = rest.strip_prefix("//") {
            let end = after.find(['/', '?']).unwrap_or(after.len());
            netloc = after[..end].to_string();
            rest = &after[end..];
        }

        let query = rest
            .split_once('?')
            .map_or(String::new(), |(_, query)| query.to_string());

        UrlParts {
            scheme,
            netloc,
            query,
        }
    }

    /// The first non-blank value of `key`, as `parse_qs(query)[key][0]`.
    fn query_value(&self, key: &str) -> Option<String> {
        url::form_urlencoded::parse(self.query.as_bytes())
            .find(|(name, value)| name == key && !value.is_empty())
            .map(|(_, value)| value.into_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reply(status: u16, headers: &[(&str, &str)], body: &str) -> Reply {
        Reply {
            status,
            headers: headers
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
            body: body.as_bytes().to_vec(),
        }
    }

    #[test]
    fn retries_what_the_sdk_retries() {
        assert!(should_retry(&reply(408, &[], "")));
        assert!(should_retry(&reply(409, &[], "")));
        assert!(should_retry(&reply(429, &[], "")));
        assert!(should_retry(&reply(503, &[], "")));
        assert!(!should_retry(&reply(400, &[], "")));
        assert!(!should_retry(&reply(404, &[], "")));
        assert!(should_retry(&reply(400, &[("x-should-retry", "true")], "")));
        assert!(!should_retry(&reply(
            500,
            &[("x-should-retry", "false")],
            ""
        )));
        assert!(!should_retry(&reply(429, &[("retry-after", "121")], "")));
    }

    #[test]
    fn backs_off_like_the_sdk() {
        assert_eq!(retry_delay(0, None, 0.0), 0.5);
        assert_eq!(retry_delay(1, None, 0.0), 1.0);
        assert_eq!(retry_delay(5, None, 0.0), 8.0);
        assert_eq!(retry_delay(0, None, 1.0), 0.375);

        let server = reply(429, &[("retry-after-ms", "1500")], "");
        assert_eq!(retry_delay(0, Some(&server), 0.0), 1.5);

        let server = reply(429, &[("Retry-After", "3")], "");
        assert_eq!(retry_delay(0, Some(&server), 0.0), 3.0);

        // out of range server delays fall back to the backoff
        let server = reply(429, &[("retry-after", "0")], "");
        assert_eq!(retry_delay(1, Some(&server), 0.0), 1.0);
    }

    #[test]
    fn reads_an_http_date_retry_after() {
        let when = jiff::Timestamp::now() + jiff::SignedDuration::from_secs(30);
        let date = jiff::fmt::rfc2822::to_string(&when.to_zoned(jiff::tz::TimeZone::UTC)).unwrap();
        let after = retry_after(&reply(429, &[("retry-after", &date)], "")).unwrap();

        assert!((28.0..=30.0).contains(&after), "{after}");
    }

    #[test]
    fn parses_azure_base_urls_like_urlparse() {
        let parts = UrlParts::parse("https://Example.openai.azure.com/?api-version=2024-06-01");
        assert_eq!(parts.scheme, "https");
        assert_eq!(parts.netloc, "Example.openai.azure.com");
        assert_eq!(
            parts.query_value("api-version").as_deref(),
            Some("2024-06-01")
        );

        let parts =
            UrlParts::parse("HTTP://host:8080/openai/x?a=1&api-version=&api-version=v2#frag");
        assert_eq!(parts.scheme, "http");
        assert_eq!(parts.netloc, "host:8080");
        assert_eq!(parts.query_value("api-version").as_deref(), Some("v2"));

        assert_eq!(UrlParts::parse("").query_value("api-version"), None);
    }

    #[test]
    fn quotes_like_python() {
        assert_eq!(quote("my deployment/x", PATH_SAFE), "my%20deployment%2Fx");
        assert_eq!(quote("a:b@c", PATH_SAFE), "a:b@c");
    }

    #[test]
    fn text_response_forms() {
        assert_eq!(
            parse_text(&reply(200, &[], " hi \n")).as_deref(),
            Some(" hi \n")
        );
        assert_eq!(
            parse_text(&reply(200, &[], r#"{"text": " obj "}"#)).as_deref(),
            Some(" obj ")
        );
        assert_eq!(parse_text(&reply(200, &[], "")), None);
        // JSON that is not the object form is a transcript like any other
        assert_eq!(parse_text(&reply(200, &[], "42")).as_deref(), Some("42"));
    }

    #[test]
    fn default_query_is_appended() {
        let query = serde_json::json!({"a": "x y", "b": [1, 2], "c": true});
        let url = append_query(
            "http://h/v1/audio/transcriptions",
            query.as_object().unwrap(),
        );

        assert_eq!(
            url,
            "http://h/v1/audio/transcriptions?a=x+y&b%5B%5D=1&b%5B%5D=2&c=true"
        );
    }
}
