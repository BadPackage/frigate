//! OpenAI-compatible GenAI client covering OpenAI, Azure OpenAI, Ollama, and llama.cpp.

use std::collections::BTreeMap;
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64_STD;
use percent_encoding::{NON_ALPHANUMERIC, utf8_percent_encode};
use serde_json::{Map, Value, json};

use super::{ChatResult, ChatToolCall, GenAiProviderKind};

#[derive(Debug, Clone)]
pub struct OpenAiClient {
    pub kind: GenAiProviderKind,
    pub base_url: String,
    pub api_key: String,
    pub model: String,
    pub api_version: Option<String>,
    pub provider_options: BTreeMap<String, Value>,
    pub runtime_options: BTreeMap<String, Value>,
    pub timeout: Duration,
}

impl OpenAiClient {
    pub fn new(
        kind: GenAiProviderKind,
        base_url: Option<&str>,
        api_key: Option<&str>,
        model: &str,
        provider_options: BTreeMap<String, Value>,
        runtime_options: BTreeMap<String, Value>,
        timeout: Duration,
    ) -> Result<Self, String> {
        let mut api_version = None;
        let raw_base = base_url
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .or_else(|| {
                provider_options
                    .get("base_url")
                    .and_then(Value::as_str)
                    .map(String::from)
            })
            .unwrap_or_else(|| match kind {
                GenAiProviderKind::OpenAi => "https://api.openai.com/v1".to_string(),
                GenAiProviderKind::Ollama => "http://localhost:11434/v1".to_string(),
                GenAiProviderKind::LlamaCpp => "http://localhost:8080/v1".to_string(),
                _ => String::new(),
            });

        let resolved_base = if kind == GenAiProviderKind::AzureOpenAi {
            let parsed = url::Url::parse(&raw_base)
                .map_err(|e| format!("Invalid Azure OpenAI base_url: {e}"))?;
            api_version = parsed
                .query_pairs()
                .find(|(k, _)| k == "api-version")
                .map(|(_, v)| v.into_owned());
            if api_version.is_none() {
                return Err("Azure OpenAI base_url must include ?api-version=...".to_string());
            }
            let host = parsed
                .host_str()
                .ok_or_else(|| "Azure OpenAI base_url missing host".to_string())?;
            let port_part = parsed.port().map(|p| format!(":{p}")).unwrap_or_default();
            format!("{}://{}{}", parsed.scheme(), host, port_part)
        } else {
            let trimmed = raw_base.trim_end_matches('/');
            if kind == GenAiProviderKind::LlamaCpp && !trimmed.ends_with("/v1") {
                format!("{trimmed}/v1")
            } else {
                trimmed.to_string()
            }
        };

        let key = api_key
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .or_else(|| match kind {
                GenAiProviderKind::OpenAi => std::env::var("OPENAI_API_KEY").ok(),
                GenAiProviderKind::AzureOpenAi => std::env::var("AZURE_OPENAI_API_KEY").ok(),
                _ => None,
            })
            .unwrap_or_default();

        Ok(Self {
            kind,
            base_url: resolved_base,
            api_key: key,
            model: model.to_string(),
            api_version,
            provider_options,
            runtime_options,
            timeout,
        })
    }

    fn endpoint(&self, route: &str) -> String {
        if self.kind == GenAiProviderKind::AzureOpenAi {
            let ver = self.api_version.as_deref().unwrap_or("2024-06-01");
            if route == "models" {
                return format!("{}/openai/models?api-version={ver}", self.base_url);
            }
            let dep = utf8_percent_encode(&self.model, NON_ALPHANUMERIC);
            return format!(
                "{}/openai/deployments/{dep}/{route}?api-version={ver}",
                self.base_url
            );
        }
        format!("{}/{route}", self.base_url.trim_end_matches('/'))
    }

    fn agent(&self) -> ureq::Agent {
        ureq::Agent::config_builder()
            .timeout_global(Some(self.timeout))
            .http_status_as_error(false)
            .build()
            .new_agent()
    }

    pub fn list_models(&self) -> Result<Vec<String>, String> {
        let url = self.endpoint("models");
        let agent = self.agent();
        let mut req = agent.get(&url);
        if !self.api_key.is_empty() {
            if self.kind == GenAiProviderKind::AzureOpenAi {
                req = req.header("api-key", &self.api_key);
            } else {
                req = req.header("Authorization", &format!("Bearer {}", self.api_key));
            }
        }
        let mut resp = req.call().map_err(|e| format!("HTTP error: {e}"))?;
        let status = resp.status().as_u16();
        let text = resp
            .body_mut()
            .read_to_string()
            .map_err(|e| format!("Read error: {e}"))?;
        if !(200..300).contains(&status) {
            return Err(format!("Provider returned HTTP {status}: {text}"));
        }
        let val: Value = serde_json::from_str(&text).map_err(|e| format!("JSON error: {e}"))?;
        let mut models = Vec::new();
        if let Some(arr) = val.get("data").and_then(Value::as_array) {
            for item in arr {
                if let Some(id) = item.get("id").and_then(Value::as_str) {
                    models.push(id.to_string());
                }
                if let Some(aliases) = item.get("aliases").and_then(Value::as_array) {
                    for a in aliases.iter().filter_map(Value::as_str) {
                        models.push(a.to_string());
                    }
                }
            }
        }
        models.sort();
        models.dedup();
        Ok(models)
    }

    pub fn context_size(&self) -> usize {
        if let Some(cs) = self
            .provider_options
            .get("context_size")
            .and_then(Value::as_u64)
        {
            return cs as usize;
        }
        if self.kind == GenAiProviderKind::AzureOpenAi
            || self.model.to_ascii_lowercase().contains("gpt")
        {
            128_000
        } else {
            8_192
        }
    }

    pub fn send_vision(
        &self,
        prompt: &str,
        images_jpeg: &[Vec<u8>],
        response_schema: Option<&Value>,
    ) -> Result<String, String> {
        let mut parts = vec![json!({ "type": "text", "text": prompt })];
        for img in images_jpeg {
            let b64 = B64_STD.encode(img);
            parts.push(json!({
                "type": "image_url",
                "image_url": {
                    "url": format!("data:image/jpeg;base64,{b64}"),
                    "detail": "low",
                }
            }));
        }
        let messages = vec![json!({ "role": "user", "content": parts })];
        let res = self.chat_with_tools(&messages, &[], None, response_schema)?;
        Ok(res.content.or(res.reasoning).unwrap_or_default())
    }

    pub fn chat_with_tools(
        &self,
        messages: &[Value],
        tools: &[Value],
        tool_choice: Option<&str>,
        response_schema: Option<&Value>,
    ) -> Result<ChatResult, String> {
        let url = self.endpoint("chat/completions");
        let mut body = Map::new();
        body.insert("model".to_string(), json!(self.model));
        body.insert("messages".to_string(), Value::Array(messages.to_vec()));

        if !tools.is_empty() {
            let cleaned_tools: Vec<Value> = tools
                .iter()
                .map(|t| {
                    let mut c = t.clone();
                    if let Some(obj) = c.as_object_mut() {
                        obj.remove("access");
                    }
                    c
                })
                .collect();
            body.insert("tools".to_string(), Value::Array(cleaned_tools));
            body.insert(
                "tool_choice".to_string(),
                json!(tool_choice.unwrap_or("auto")),
            );
        }

        if let Some(schema) = response_schema {
            let mut strict_schema = schema.clone();
            if let Some(sobj) = strict_schema.as_object_mut() {
                sobj.insert("additionalProperties".to_string(), json!(false));
            }
            body.insert(
                "response_format".to_string(),
                json!({
                    "type": "json_schema",
                    "json_schema": {
                        "name": "review_metadata",
                        "strict": true,
                        "schema": strict_schema,
                    }
                }),
            );
        }

        for (k, v) in &self.runtime_options {
            body.insert(k.clone(), v.clone());
        }

        let agent = self.agent();
        let mut req = agent.post(&url).header("Content-Type", "application/json");
        if !self.api_key.is_empty() {
            if self.kind == GenAiProviderKind::AzureOpenAi {
                req = req.header("api-key", &self.api_key);
            } else {
                req = req.header("Authorization", &format!("Bearer {}", self.api_key));
            }
        }

        let payload = serde_json::to_string(&Value::Object(body)).map_err(|e| e.to_string())?;
        let mut resp = req
            .send(&payload)
            .map_err(|e| format!("OpenAI request failed: {e}"))?;
        let status = resp.status().as_u16();
        let text = resp
            .body_mut()
            .read_to_string()
            .map_err(|e| format!("Read error: {e}"))?;
        if !(200..300).contains(&status) {
            return Err(format!("OpenAI HTTP {status}: {text}"));
        }

        let val: Value = serde_json::from_str(&text).map_err(|e| format!("JSON parse: {e}"))?;
        let choice = val
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .ok_or_else(|| "OpenAI response missing choices".to_string())?;
        let msg = choice.get("message").unwrap_or(&Value::Null);
        let content = msg.get("content").and_then(Value::as_str).map(String::from);
        let reasoning = msg
            .get("reasoning_content")
            .or_else(|| msg.get("reasoning"))
            .and_then(Value::as_str)
            .map(String::from);
        let finish_reason = choice
            .get("finish_reason")
            .and_then(Value::as_str)
            .unwrap_or("stop")
            .to_string();

        let mut tool_calls = Vec::new();
        if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
            for tc in tcs {
                let id = tc
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let func = tc.get("function").unwrap_or(&Value::Null);
                let name = func
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let args = match func.get("arguments") {
                    Some(Value::String(s)) => serde_json::from_str(s).unwrap_or_else(|_| json!({})),
                    Some(other) => other.clone(),
                    None => json!({}),
                };
                tool_calls.push(ChatToolCall {
                    id,
                    name,
                    arguments: args,
                    thought_signature: None,
                });
            }
        }

        Ok(ChatResult {
            content,
            reasoning,
            tool_calls,
            finish_reason,
        })
    }
}
