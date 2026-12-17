//! Google Gemini REST GenAI client (`x-goog-api-key`, `v1beta/{model}:generateContent`,
//! `GET /v1beta/models`, tool calling with `thoughtSignature` preservation, retries).

use std::collections::BTreeMap;
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64_STD;
use serde_json::{Map, Value, json};

use super::{ChatResult, ChatToolCall};

#[derive(Debug, Clone)]
pub struct GeminiClient {
    pub base_url: String,
    pub api_version: String,
    pub api_key: String,
    pub model: String,
    pub runtime_options: BTreeMap<String, Value>,
    pub timeout: Duration,
}

impl GeminiClient {
    pub fn new(
        base_url: Option<&str>,
        api_key: Option<&str>,
        model: &str,
        provider_options: BTreeMap<String, Value>,
        runtime_options: BTreeMap<String, Value>,
        timeout: Duration,
    ) -> Self {
        let base = base_url
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .or_else(|| {
                provider_options
                    .get("base_url")
                    .and_then(Value::as_str)
                    .map(String::from)
            })
            .or_else(|| std::env::var("GOOGLE_GEMINI_BASE_URL").ok())
            .unwrap_or_else(|| "https://generativelanguage.googleapis.com".to_string());

        let api_version = provider_options
            .get("api_version")
            .and_then(Value::as_str)
            .map(String::from)
            .or_else(|| std::env::var("GOOGLE_GENAI_API_VERSION").ok())
            .unwrap_or_else(|| "v1beta".to_string());

        let key = api_key
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .or_else(|| std::env::var("GOOGLE_API_KEY").ok())
            .or_else(|| std::env::var("GEMINI_API_KEY").ok())
            .unwrap_or_default();

        Self {
            base_url: base.trim_end_matches('/').to_string(),
            api_version,
            api_key: key,
            model: model.to_string(),
            runtime_options,
            timeout,
        }
    }

    fn model_path(&self) -> String {
        if self.model.starts_with("models/") || self.model.starts_with("tunedModels/") {
            self.model.clone()
        } else {
            format!("models/{}", self.model)
        }
    }

    fn agent(&self) -> ureq::Agent {
        ureq::Agent::config_builder()
            .timeout_global(Some(self.timeout))
            .http_status_as_error(false)
            .build()
            .new_agent()
    }

    pub fn list_models(&self) -> Result<Vec<String>, String> {
        let agent = self.agent();
        let mut models = Vec::new();
        let mut page_token: Option<String> = None;

        for _ in 0..10 {
            let mut url = format!("{}/{}/models", self.base_url, self.api_version);
            if let Some(ref pt) = page_token {
                url.push_str(&format!("?pageToken={pt}"));
            }
            let mut resp = agent
                .get(&url)
                .header("x-goog-api-key", &self.api_key)
                .call()
                .map_err(|e| format!("Gemini HTTP error: {e}"))?;
            let status = resp.status().as_u16();
            let text = resp
                .body_mut()
                .read_to_string()
                .map_err(|e| format!("Read error: {e}"))?;
            if !(200..300).contains(&status) {
                return Err(format!("Gemini HTTP {status}: {text}"));
            }
            let val: Value = serde_json::from_str(&text).map_err(|e| format!("JSON: {e}"))?;
            if let Some(arr) = val.get("models").and_then(Value::as_array) {
                for m in arr {
                    if let Some(name) = m.get("name").and_then(Value::as_str) {
                        models.push(name.to_string());
                    }
                }
            }
            page_token = val
                .get("nextPageToken")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(String::from);
            if page_token.is_none() {
                break;
            }
        }
        models.sort();
        models.dedup();
        Ok(models)
    }

    pub fn send_vision(
        &self,
        prompt: &str,
        images_jpeg: &[Vec<u8>],
        response_schema: Option<&Value>,
    ) -> Result<String, String> {
        let mut parts = vec![json!({ "text": prompt })];
        for img in images_jpeg {
            parts.push(json!({
                "inlineData": {
                    "mimeType": "image/jpeg",
                    "data": B64_STD.encode(img),
                }
            }));
        }
        let mut gen_cfg = Map::new();
        gen_cfg.insert("candidateCount".to_string(), json!(1));
        if let Some(schema) = response_schema {
            gen_cfg.insert("responseMimeType".to_string(), json!("application/json"));
            gen_cfg.insert("responseSchema".to_string(), schema.clone());
        }
        for (k, v) in &self.runtime_options {
            gen_cfg.insert(k.clone(), v.clone());
        }

        let body = json!({
            "contents": [{ "role": "user", "parts": parts }],
            "generationConfig": Value::Object(gen_cfg),
        });
        let parsed = self.post_generate_content(&body)?;
        Ok(parsed.content.unwrap_or_default())
    }

    pub fn chat_with_tools(
        &self,
        messages: &[Value],
        tools: &[Value],
        tool_choice: Option<&str>,
    ) -> Result<ChatResult, String> {
        let mut contents = Vec::new();
        let mut system_prefix = String::new();

        for msg in messages {
            let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
            match role {
                "system" => {
                    if let Some(s) = msg.get("content").and_then(Value::as_str) {
                        if !system_prefix.is_empty() {
                            system_prefix.push('\n');
                        }
                        system_prefix.push_str(s);
                    }
                }
                "user" => {
                    let mut parts = Vec::new();
                    if !system_prefix.is_empty() {
                        parts.push(json!({ "text": std::mem::take(&mut system_prefix) }));
                    }
                    match msg.get("content") {
                        Some(Value::String(s)) => parts.push(json!({ "text": s })),
                        Some(Value::Array(arr)) => {
                            for item in arr {
                                let t = item.get("type").and_then(Value::as_str).unwrap_or("");
                                if t == "text"
                                    && let Some(s) = item.get("text").and_then(Value::as_str)
                                {
                                    parts.push(json!({ "text": s }));
                                } else if t == "image_url"
                                    && let Some(u) = item
                                        .get("image_url")
                                        .and_then(|x| x.get("url"))
                                        .and_then(Value::as_str)
                                    && let Some(rest) = u.strip_prefix("data:")
                                    && let Some((mime, b64)) = rest.split_once(";base64,")
                                {
                                    parts.push(json!({
                                        "inlineData": { "mimeType": mime, "data": b64 }
                                    }));
                                }
                            }
                        }
                        _ => {}
                    }
                    if parts.is_empty() {
                        parts.push(json!({ "text": " " }));
                    }
                    contents.push(json!({ "role": "user", "parts": parts }));
                }
                "assistant" => {
                    let mut parts = Vec::new();
                    if let Some(s) = msg.get("content").and_then(Value::as_str)
                        && !s.is_empty()
                    {
                        parts.push(json!({ "text": s }));
                    }
                    if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
                        for tc in tcs {
                            let func = tc.get("function").unwrap_or(tc);
                            let name = func.get("name").and_then(Value::as_str).unwrap_or("");
                            let args = match func.get("arguments") {
                                Some(Value::String(s)) => {
                                    serde_json::from_str(s).unwrap_or_else(|_| json!({}))
                                }
                                Some(other) => other.clone(),
                                None => json!({}),
                            };
                            let mut part = Map::new();
                            part.insert(
                                "functionCall".to_string(),
                                json!({ "name": name, "args": args }),
                            );
                            if let Some(sig) = tc.get("thought_signature").and_then(Value::as_str) {
                                part.insert("thoughtSignature".to_string(), json!(sig));
                            }
                            parts.push(Value::Object(part));
                        }
                    }
                    if !parts.is_empty() {
                        contents.push(json!({ "role": "model", "parts": parts }));
                    }
                }
                "tool" => {
                    let name = msg
                        .get("name")
                        .or_else(|| msg.get("tool_call_id"))
                        .and_then(Value::as_str)
                        .unwrap_or("tool");
                    let content = msg.get("content").cloned().unwrap_or(Value::Null);
                    contents.push(json!({
                        "role": "user",
                        "parts": [{
                            "functionResponse": {
                                "name": name,
                                "response": { "result": content },
                            }
                        }]
                    }));
                }
                _ => {}
            }
        }

        let mut body = Map::new();
        body.insert("contents".to_string(), Value::Array(contents));
        body.insert(
            "generationConfig".to_string(),
            json!({
                "candidateCount": 1,
                "thinkingConfig": { "includeThoughts": true },
            }),
        );

        if !tools.is_empty() {
            let decls: Vec<Value> = tools
                .iter()
                .filter_map(|t| t.get("function").cloned())
                .collect();
            if !decls.is_empty() {
                body.insert(
                    "tools".to_string(),
                    json!([{ "functionDeclarations": decls }]),
                );
                let mode = match tool_choice.unwrap_or("auto") {
                    "none" => "NONE",
                    "required" => "ANY",
                    _ => "AUTO",
                };
                body.insert(
                    "toolConfig".to_string(),
                    json!({ "functionCallingConfig": { "mode": mode } }),
                );
            }
        }

        self.post_generate_content(&Value::Object(body))
    }

    fn post_generate_content(&self, body: &Value) -> Result<ChatResult, String> {
        let url = format!(
            "{}/{}/{}:generateContent",
            self.base_url,
            self.api_version,
            self.model_path()
        );
        let payload = serde_json::to_string(body).map_err(|e| e.to_string())?;
        let agent = self.agent();
        let timeout_hdr = self.timeout.as_secs().max(1).to_string();

        let mut last_err = String::new();
        for attempt in 0..3u32 {
            let resp = agent
                .post(&url)
                .header("Content-Type", "application/json")
                .header("x-goog-api-key", &self.api_key)
                .header("X-Server-Timeout", &timeout_hdr)
                .send(&payload);

            match resp {
                Ok(mut r) => {
                    let status = r.status().as_u16();
                    let text = r.body_mut().read_to_string().unwrap_or_default();
                    if (200..300).contains(&status) {
                        return parse_gemini_response(&text);
                    }
                    last_err = format!("Gemini HTTP {status}: {text}");
                    if !matches!(status, 429 | 500 | 502 | 503 | 504) || attempt == 2 {
                        return Err(last_err);
                    }
                }
                Err(e) => {
                    last_err = format!("Gemini request failed: {e}");
                    if attempt == 2 {
                        return Err(last_err);
                    }
                }
            }
            std::thread::sleep(Duration::from_secs(1 << attempt));
        }
        Err(last_err)
    }
}

fn parse_gemini_response(text: &str) -> Result<ChatResult, String> {
    let val: Value = serde_json::from_str(text).map_err(|e| format!("JSON parse: {e}"))?;
    let cand = val
        .get("candidates")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .ok_or_else(|| "Gemini response missing candidates".to_string())?;

    let mut content_parts = Vec::new();
    let mut reasoning_parts = Vec::new();
    let mut tool_calls = Vec::new();

    if let Some(parts) = cand
        .get("content")
        .and_then(|c| c.get("parts"))
        .and_then(Value::as_array)
    {
        for part in parts {
            if let Some(t) = part.get("text").and_then(Value::as_str) {
                if part.get("thought").and_then(Value::as_bool) == Some(true) {
                    reasoning_parts.push(t.to_string());
                } else {
                    content_parts.push(t.to_string());
                }
            }
            if let Some(fc) = part.get("functionCall") {
                let name = fc
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let args = fc.get("args").cloned().unwrap_or_else(|| json!({}));
                let sig = part
                    .get("thoughtSignature")
                    .and_then(Value::as_str)
                    .map(String::from);
                tool_calls.push(ChatToolCall {
                    id: name.clone(),
                    name,
                    arguments: args,
                    thought_signature: sig,
                });
            }
        }
    }

    let raw_reason = cand
        .get("finishReason")
        .and_then(Value::as_str)
        .unwrap_or("STOP");
    let finish_reason = if !tool_calls.is_empty() {
        "tool_calls".to_string()
    } else {
        match raw_reason {
            "STOP" => "stop".to_string(),
            "MAX_TOKENS" => "length".to_string(),
            "SAFETY" | "RECITATION" => "error".to_string(),
            other => other.to_ascii_lowercase(),
        }
    };

    Ok(ChatResult {
        content: if content_parts.is_empty() {
            None
        } else {
            Some(content_parts.join(""))
        },
        reasoning: if reasoning_parts.is_empty() {
            None
        } else {
            Some(reasoning_parts.join(""))
        },
        tool_calls,
        finish_reason,
    })
}
