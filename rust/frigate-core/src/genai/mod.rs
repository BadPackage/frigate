//! Native Rust GenAI manager covering OpenAI-compatible providers (OpenAI,
//! Azure OpenAI, Ollama, llama.cpp) and Google Gemini.

pub mod gemini;
pub mod openai;

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use frigate_config::types::GenAiProviderConfig;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use gemini::GeminiClient;
use openai::OpenAiClient;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenAiProviderKind {
    OpenAi,
    AzureOpenAi,
    Ollama,
    LlamaCpp,
    Gemini,
}

impl GenAiProviderKind {
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "openai" => Some(Self::OpenAi),
            "azure_openai" | "azure-openai" => Some(Self::AzureOpenAi),
            "ollama" => Some(Self::Ollama),
            "llamacpp" | "llama_cpp" | "llama-cpp" => Some(Self::LlamaCpp),
            "gemini" => Some(Self::Gemini),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thought_signature: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatResult {
    pub content: Option<String>,
    pub reasoning: Option<String>,
    pub tool_calls: Vec<ChatToolCall>,
    pub finish_reason: String,
}

#[derive(Debug, Clone)]
pub enum ProviderClient {
    OpenAi(OpenAiClient),
    Gemini(GeminiClient),
}

impl ProviderClient {
    pub fn from_config(cfg: &GenAiProviderConfig, timeout: Duration) -> Result<Self, String> {
        let kind = GenAiProviderKind::parse(&cfg.provider)
            .ok_or_else(|| format!("Unknown provider '{}'", cfg.provider))?;
        match kind {
            GenAiProviderKind::Gemini => Ok(Self::Gemini(GeminiClient::new(
                cfg.base_url.as_deref(),
                cfg.api_key.as_deref(),
                &cfg.model,
                cfg.provider_options.clone(),
                cfg.runtime_options.clone(),
                timeout,
            ))),
            other => Ok(Self::OpenAi(OpenAiClient::new(
                other,
                cfg.base_url.as_deref(),
                cfg.api_key.as_deref(),
                &cfg.model,
                cfg.provider_options.clone(),
                cfg.runtime_options.clone(),
                timeout,
            )?)),
        }
    }

    pub fn list_models(&self) -> Result<Vec<String>, String> {
        match self {
            Self::OpenAi(c) => c.list_models(),
            Self::Gemini(c) => c.list_models(),
        }
    }

    pub fn context_size(&self) -> usize {
        match self {
            Self::OpenAi(c) => c.context_size(),
            Self::Gemini(_) => 1_000_000,
        }
    }

    pub fn send_vision(
        &self,
        prompt: &str,
        images_jpeg: &[Vec<u8>],
        response_schema: Option<&Value>,
    ) -> Result<String, String> {
        match self {
            Self::OpenAi(c) => c.send_vision(prompt, images_jpeg, response_schema),
            Self::Gemini(c) => c.send_vision(prompt, images_jpeg, response_schema),
        }
    }

    pub fn chat_with_tools(
        &self,
        messages: &[Value],
        tools: &[Value],
        tool_choice: Option<&str>,
    ) -> Result<ChatResult, String> {
        match self {
            Self::OpenAi(c) => c.chat_with_tools(messages, tools, tool_choice, None),
            Self::Gemini(c) => c.chat_with_tools(messages, tools, tool_choice),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct VlmWatchJob {
    pub id: String,
    pub job_type: String,
    pub status: String,
    pub start_time: f64,
    pub end_time: Option<f64>,
    pub error_message: Option<String>,
    pub results: Option<Value>,
    pub camera: String,
    pub condition: String,
    pub max_duration_minutes: u32,
    pub labels: Vec<String>,
    pub zones: Vec<String>,
    pub last_reasoning: Option<String>,
    pub notification_message: Option<String>,
    pub iteration_count: u32,
    pub username: String,
}

/// Manages configured GenAI provider clients across roles (`chat`, `descriptions`,
/// `embeddings`, `transcribe`) and the active VLM monitor job.
pub struct GenAiManager {
    providers: RwLock<BTreeMap<String, GenAiProviderConfig>>,
    vlm_job: Mutex<Option<VlmWatchJob>>,
}

impl GenAiManager {
    pub fn new(providers: BTreeMap<String, GenAiProviderConfig>) -> Arc<Self> {
        Arc::new(Self {
            providers: RwLock::new(providers),
            vlm_job: Mutex::new(None),
        })
    }

    pub fn update_providers(&self, providers: BTreeMap<String, GenAiProviderConfig>) {
        if let Ok(mut guard) = self.providers.write() {
            *guard = providers;
        }
    }

    pub fn saved_api_key(&self, name: &str) -> Option<String> {
        self.providers
            .read()
            .ok()
            .and_then(|g| g.get(name).and_then(|p| p.api_key.clone()))
    }

    pub fn client_for_role(
        &self,
        role: &str,
    ) -> Option<(String, GenAiProviderConfig, ProviderClient)> {
        let guard = self.providers.read().ok()?;
        for (name, cfg) in guard.iter() {
            if cfg.roles.iter().any(|r| r == role)
                && let Ok(client) = ProviderClient::from_config(cfg, Duration::from_secs(60))
            {
                return Some((name.clone(), cfg.clone(), client));
            }
        }
        None
    }

    pub fn list_models(&self) -> Value {
        let snapshot = self.providers.read().map(|g| g.clone()).unwrap_or_default();
        let mut out = Map::new();
        for (name, cfg) in snapshot {
            let models = ProviderClient::from_config(&cfg, Duration::from_secs(10))
                .and_then(|c| c.list_models())
                .unwrap_or_default();
            out.insert(name, json!(models));
        }
        Value::Object(out)
    }

    pub fn role_info(&self) -> Value {
        let mut out = Map::new();
        for role in ["descriptions", "chat", "embeddings", "transcribe"] {
            if let Some((name, cfg, client)) = self.client_for_role(role) {
                out.insert(
                    role.to_string(),
                    json!({
                        "provider": cfg.provider,
                        "name": name,
                        "model": cfg.model,
                        "context_size": client.context_size(),
                    }),
                );
            }
        }
        Value::Object(out)
    }

    pub fn probe(&self, cfg: &GenAiProviderConfig) -> Result<Vec<String>, String> {
        let client = ProviderClient::from_config(cfg, Duration::from_secs(10))?;
        client.list_models()
    }

    pub fn get_vlm_job(&self) -> Option<VlmWatchJob> {
        self.vlm_job.lock().ok().and_then(|g| g.clone())
    }

    pub fn set_vlm_job(&self, job: Option<VlmWatchJob>) {
        if let Ok(mut g) = self.vlm_job.lock() {
            *g = job;
        }
    }
}

/// Built-in OpenAI-compatible tool definitions exposed by `GET /chat/tools`
/// and used by `POST /chat/completion`.
pub fn default_chat_tool_definitions() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
            "access": "read",
            "function": {
                "name": "search_objects",
                "description": "Search tracked objects in the Frigate database by camera, label, sub_label, zone, or time range.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "cameras": { "type": "array", "items": { "type": "string" } },
                        "labels": { "type": "array", "items": { "type": "string" } },
                        "sub_labels": { "type": "array", "items": { "type": "string" } },
                        "after": { "type": "number" },
                        "before": { "type": "number" },
                        "limit": { "type": "integer", "default": 20 }
                    }
                }
            }
        }),
        json!({
            "type": "function",
            "access": "read",
            "function": {
                "name": "get_categorized_object_names",
                "description": "List known face names, recognized license plates, and custom classification labels.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "object_type": { "type": "string" }
                    }
                }
            }
        }),
        json!({
            "type": "function",
            "access": "read",
            "function": {
                "name": "find_similar_objects",
                "description": "Find visually or semantically similar tracked objects using Frigate embeddings.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string" },
                        "event_id": { "type": "string" },
                        "limit": { "type": "integer", "default": 10 }
                    }
                }
            }
        }),
        json!({
            "type": "function",
            "access": "write",
            "function": {
                "name": "set_camera_state",
                "description": "Toggle a camera feature such as detect, motion, recordings, snapshots, or notifications.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "camera": { "type": "string" },
                        "feature": { "type": "string" },
                        "state": { "type": "string", "enum": ["ON", "OFF"] }
                    },
                    "required": ["camera", "feature", "state"]
                }
            }
        }),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provider_kind_parsing_and_azure_url_validation() {
        assert_eq!(
            GenAiProviderKind::parse("azure_openai"),
            Some(GenAiProviderKind::AzureOpenAi)
        );
        assert_eq!(
            GenAiProviderKind::parse("gemini"),
            Some(GenAiProviderKind::Gemini)
        );
        let err = OpenAiClient::new(
            GenAiProviderKind::AzureOpenAi,
            Some("https://example.openai.azure.com/"),
            Some("k"),
            "gpt-4o",
            BTreeMap::new(),
            BTreeMap::new(),
            Duration::from_secs(5),
        );
        assert!(err.is_err());

        let ok = OpenAiClient::new(
            GenAiProviderKind::AzureOpenAi,
            Some("https://example.openai.azure.com/?api-version=2024-06-01"),
            Some("k"),
            "gpt-4o",
            BTreeMap::new(),
            BTreeMap::new(),
            Duration::from_secs(5),
        );
        assert!(ok.is_ok());
    }
}
