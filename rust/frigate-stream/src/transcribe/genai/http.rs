//! The HTTP plumbing the providers share: one blocking ureq agent, requests
//! with httpx-like timeouts, multipart bodies and the bits of Python
//! semantics (truthiness, error strings) the providers' parsing relies on.

use std::fmt;
use std::time::Duration;

use serde_json::Value;
use ureq::Agent;
use ureq::config::RedirectAuthHeaders;

/// Responses past this are not transcripts; ureq's own default is 10 MB too.
const MAX_BODY: u64 = 10 * 1024 * 1024;

/// A finished exchange, whatever its status.
pub struct Reply {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Reply {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }

    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    pub fn is_success(&self) -> bool {
        (200..300).contains(&self.status)
    }

    pub fn json(&self) -> Result<Value, String> {
        serde_json::from_slice(&self.body).map_err(|e| format!("invalid JSON response: {e}"))
    }
}

/// Why no reply came back. Messages carry no URL, header or body, so they
/// are safe to log.
#[derive(Debug)]
pub enum Failure {
    Timeout,
    /// Could not connect (DNS, refused, TLS); the SDKs retry these.
    Connect(String),
    Other(String),
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Failure::Timeout => write!(f, "request timed out"),
            Failure::Connect(e) => write!(f, "connection error: {e}"),
            Failure::Other(e) => write!(f, "{e}"),
        }
    }
}

impl From<ureq::Error> for Failure {
    fn from(error: ureq::Error) -> Self {
        match error {
            ureq::Error::Timeout(_) => Failure::Timeout,
            ureq::Error::Io(e) if e.kind() == std::io::ErrorKind::TimedOut => Failure::Timeout,
            ureq::Error::HostNotFound | ureq::Error::ConnectionFailed => {
                Failure::Connect(error.to_string())
            }
            ureq::Error::Io(e) => Failure::Connect(e.to_string()),
            #[allow(unreachable_patterns)]
            ureq::Error::Tls(_) | ureq::Error::Rustls(_) => Failure::Connect(error.to_string()),
            other => Failure::Other(other.to_string()),
        }
    }
}

/// The one agent every camera's requests go through.
pub struct Http {
    agent: Agent,
    timeout: Option<Duration>,
}

impl Http {
    /// `timeout` applies like an httpx timeout: to connecting and to each
    /// read and write, rather than to the request as a whole. None waits
    /// forever.
    pub fn new(timeout: Option<Duration>) -> Self {
        let agent = Agent::config_builder()
            // statuses are the providers' to interpret
            .http_status_as_error(false)
            // httpx keeps Authorization on a same-origin redirect
            .redirect_auth_headers(RedirectAuthHeaders::SameHost)
            .build()
            .new_agent();

        Http { agent, timeout }
    }

    /// GET with the agent's timeout unless `timeout` overrides it.
    pub fn get(
        &self,
        url: &str,
        headers: &[(String, String)],
        timeout: Option<Duration>,
    ) -> Result<Reply, Failure> {
        let timeout = timeout.or(self.timeout);
        let mut request = self.agent.get(url);

        for (key, value) in headers {
            request = request.header(key.as_str(), value.as_str());
        }

        let response = request
            .config()
            .timeout_resolve(timeout)
            .timeout_connect(timeout)
            .timeout_per_read(timeout)
            .timeout_per_write(timeout)
            .build()
            .call()?;

        read(response)
    }

    /// POST of `body` with the agent's timeout unless `timeout` overrides it.
    pub fn post(
        &self,
        url: &str,
        headers: &[(String, String)],
        body: &[u8],
        timeout: Option<Duration>,
    ) -> Result<Reply, Failure> {
        let timeout = timeout.or(self.timeout);
        let mut request = self.agent.post(url);

        for (key, value) in headers {
            request = request.header(key.as_str(), value.as_str());
        }

        let response = request
            .config()
            .timeout_resolve(timeout)
            .timeout_connect(timeout)
            .timeout_per_read(timeout)
            .timeout_per_write(timeout)
            .build()
            .send(body)?;

        read(response)
    }
}

fn read(mut response: ureq::http::Response<ureq::Body>) -> Result<Reply, Failure> {
    let status = response.status().as_u16();
    let headers = response
        .headers()
        .iter()
        .map(|(key, value)| {
            (
                key.as_str().to_string(),
                String::from_utf8_lossy(value.as_bytes()).into_owned(),
            )
        })
        .collect();
    let body = response
        .body_mut()
        .with_config()
        .limit(MAX_BODY)
        .read_to_vec()?;

    Ok(Reply {
        status,
        headers,
        body,
    })
}

/// A multipart/form-data body laid out the way httpx writes one: text
/// fields first, in order, then files.
pub struct Multipart {
    boundary: String,
    body: Vec<u8>,
}

impl Multipart {
    pub fn new() -> Self {
        // httpx draws 16 random bytes and hex-encodes them
        let bytes: [u8; 16] = rand::random();
        let boundary = bytes.iter().map(|b| format!("{b:02x}")).collect();

        Multipart {
            boundary,
            body: Vec::new(),
        }
    }

    pub fn text(mut self, name: &str, value: &str) -> Self {
        self.body.extend_from_slice(
            format!(
                "--{}\r\nContent-Disposition: form-data; name=\"{}\"\r\n\r\n",
                self.boundary,
                escape_param(name)
            )
            .as_bytes(),
        );
        self.body.extend_from_slice(value.as_bytes());
        self.body.extend_from_slice(b"\r\n");
        self
    }

    pub fn file(mut self, name: &str, filename: &str, content_type: &str, data: &[u8]) -> Self {
        self.body.extend_from_slice(
            format!(
                "--{}\r\nContent-Disposition: form-data; name=\"{}\"; filename=\"{}\"\r\nContent-Type: {}\r\n\r\n",
                self.boundary,
                escape_param(name),
                escape_param(filename),
                content_type
            )
            .as_bytes(),
        );
        self.body.extend_from_slice(data);
        self.body.extend_from_slice(b"\r\n");
        self
    }

    /// The Content-Type header value and the body.
    pub fn finish(mut self) -> (String, Vec<u8>) {
        self.body
            .extend_from_slice(format!("--{}--\r\n", self.boundary).as_bytes());

        (
            format!("multipart/form-data; boundary={}", self.boundary),
            self.body,
        )
    }
}

/// httpx's quoting of a Content-Disposition parameter: quotes and control
/// characters (other than escape) are percent-encoded, backslashes doubled.
fn escape_param(value: &str) -> String {
    let mut out = String::with_capacity(value.len());

    for c in value.chars() {
        match c {
            '"' => out.push_str("%22"),
            '\\' => out.push_str("\\\\"),
            '\x1b' => out.push(c),
            c if (c as u32) < 0x20 => out.push_str(&format!("%{:02X}", c as u32)),
            c => out.push(c),
        }
    }

    out
}

/// A JSON object serialized with its keys in the given order, as Python's
/// dicts keep them (serde_json's own map sorts them). A later key replaces an
/// earlier one in place, like a `{**a, **b}` merge.
pub fn ordered_object(entries: Vec<(String, Value)>) -> String {
    let mut merged: Vec<(String, Value)> = Vec::with_capacity(entries.len());

    for (key, value) in entries {
        match merged.iter_mut().find(|(existing, _)| *existing == key) {
            Some(slot) => slot.1 = value,
            None => merged.push((key, value)),
        }
    }

    let fields: Vec<String> = merged
        .iter()
        .map(|(key, value)| format!("{}:{}", Value::String(key.clone()), value))
        .collect();

    format!("{{{}}}", fields.join(","))
}

/// Python's truthiness of a parsed JSON value.
pub fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Python's `str()` of a parsed JSON value, close enough for a transcript.
pub fn py_str(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::Null => "None".to_string(),
        other => other.to_string(),
    }
}

/// Python's `str.strip()`: surrounding whitespace by Python's definition.
pub fn py_strip(text: &str) -> &str {
    text.trim_matches(|c: char| c.is_whitespace() || ('\x1c'..='\x1f').contains(&c))
}

/// A string option from a provider_options object, if set to a string.
pub fn option_str<'a>(options: &'a Value, key: &str) -> Option<&'a str> {
    options.get(key).and_then(Value::as_str)
}

/// The value of an environment variable, if set (even to "").
pub fn env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// The text of a response body for an error message, cut short.
pub fn snippet(reply: &Reply) -> String {
    const LIMIT: usize = 500;
    let text = reply.text();
    let text = py_strip(&text);

    match text.char_indices().nth(LIMIT) {
        Some((cut, _)) => format!("{}...", &text[..cut]),
        None => text.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multipart_matches_httpx_layout() {
        let mut form =
            Multipart::new()
                .text("model", "m")
                .file("file", "audio.wav", "audio/wav", b"RIFF");
        form.boundary = "b0".to_string();
        let (content_type, body) = form.finish();

        // the boundary was already written with the random value; rebuild
        // with a fixed one to compare the layout
        assert!(content_type.starts_with("multipart/form-data; boundary="));

        let mut fixed = Multipart {
            boundary: "b0".to_string(),
            body: Vec::new(),
        }
        .text("model", "m")
        .file("file", "audio.wav", "audio/wav", b"RIFF");
        fixed.boundary = "b0".to_string();
        let (content_type, fixed_body) = fixed.finish();

        assert_eq!(content_type, "multipart/form-data; boundary=b0");
        assert_eq!(
            fixed_body,
            b"--b0\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nm\r\n\
              --b0\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\n\
              Content-Type: audio/wav\r\n\r\nRIFF\r\n--b0--\r\n"
        );
        assert!(body.ends_with(b"--b0--\r\n"));
    }

    #[test]
    fn escapes_params_like_httpx() {
        assert_eq!(escape_param("a\"b\\c\nd"), "a%22b\\\\c%0Ad");
    }

    #[test]
    fn ordered_object_keeps_order_and_merges_in_place() {
        let json = ordered_object(vec![
            ("model".into(), Value::from("m")),
            ("messages".into(), Value::from(1)),
            ("n_predict".into(), Value::from(5)),
            ("model".into(), Value::from("override")),
        ]);

        assert_eq!(json, r#"{"model":"override","messages":1,"n_predict":5}"#);
    }

    #[test]
    fn truthiness_matches_python() {
        assert!(!truthy(&Value::Null));
        assert!(!truthy(&Value::from("")));
        assert!(!truthy(&Value::from(0)));
        assert!(!truthy(&serde_json::json!([])));
        assert!(truthy(&Value::from(" ")));
        assert!(truthy(&Value::from(2)));
    }
}
