//! The GenAI transcriber's window, gate, gap and endpoint handling against a
//! fake provider, and each provider's request against a local mock server.

use std::sync::Mutex;

use serde_json::json;

use super::mock::{Canned, MockServer};
use super::*;
use crate::classify::CHUNK_SAMPLES;

/// Answers with queued transcripts and records the WAV payloads it got.
struct Fake {
    replies: Mutex<VecDeque<Option<String>>>,
    calls: Mutex<Vec<(usize, Option<String>)>>,
}

impl Fake {
    fn new(replies: &[Option<&str>]) -> Arc<Self> {
        Arc::new(Fake {
            replies: Mutex::new(replies.iter().map(|r| r.map(str::to_string)).collect()),
            calls: Mutex::new(Vec::new()),
        })
    }

    fn calls(&self) -> usize {
        self.calls.lock().unwrap().len()
    }
}

impl Provider for Fake {
    fn transcribe(&self, audio: &[u8], language: Option<&str>) -> Option<String> {
        self.calls
            .lock()
            .unwrap()
            .push((audio.len(), language.map(str::to_string)));
        self.replies.lock().unwrap().pop_front().flatten()
    }
}

fn transcriber(fake: &Arc<Fake>, min_volume: f64) -> GenAiTranscriber {
    GenAiTranscriber::new(fake.clone(), Some("en".into()), "front", min_volume)
}

fn loud() -> Vec<i16> {
    vec![2000; CHUNK_SAMPLES]
}

fn quiet() -> Vec<i16> {
    vec![10; CHUNK_SAMPLES]
}

fn update(text: &str, endpoint: bool) -> Option<Update> {
    Some(Update {
        text: text.into(),
        endpoint,
    })
}

#[test]
fn waits_for_a_full_window_then_slides_by_a_chunk() {
    let fake = Fake::new(&[Some("hello there"), Some("there friend")]);
    let mut t = transcriber(&fake, 100.0);

    assert_eq!(t.accept(&loud()).unwrap(), None);
    assert_eq!(fake.calls(), 0);
    assert_eq!(t.accept(&loud()).unwrap(), update("hello there", false));
    assert_eq!(
        t.accept(&loud()).unwrap(),
        update("hello there friend", false)
    );

    let calls = fake.calls.lock().unwrap();
    // two chunks of 16-bit samples plus the 44 byte WAV header, every time
    assert!(calls.iter().all(|(len, _)| *len == 44 + 4 * CHUNK_SAMPLES));
    assert!(calls.iter().all(|(_, lang)| lang.as_deref() == Some("en")));
}

#[test]
fn a_quiet_window_ends_the_utterance_without_a_request() {
    let fake = Fake::new(&[Some("hello"), Some("hello")]);
    let mut t = transcriber(&fake, 100.0);

    // nothing committed: a quiet window publishes nothing
    t.accept(&quiet()).unwrap();
    assert_eq!(t.accept(&quiet()).unwrap(), None);
    assert_eq!(fake.calls(), 0);

    // one loud chunk lifts the window over the gate
    assert_eq!(t.accept(&loud()).unwrap(), update("hello", false));
    assert_eq!(t.accept(&quiet()).unwrap(), update("hello", false));
    assert_eq!(t.accept(&quiet()).unwrap(), update("hello", true));
    assert_eq!(fake.calls(), 2);
}

#[test]
fn an_empty_or_failed_transcript_ends_the_utterance() {
    let fake = Fake::new(&[Some("words"), None, Some("<asr_text>")]);
    let mut t = transcriber(&fake, 0.0);

    t.accept(&loud()).unwrap();
    assert_eq!(t.accept(&loud()).unwrap(), update("words", false));
    assert_eq!(t.accept(&loud()).unwrap(), update("words", true));
    // only a preamble, which cleaning removes, is silence too
    assert_eq!(t.accept(&loud()).unwrap(), update("words", true));
}

#[test]
fn a_long_sentence_is_an_endpoint_and_reset_starts_over() {
    let long = format!("{}.", "word ".repeat(70).trim_end());
    let fake = Fake::new(&[Some(&long), Some("next")]);
    let mut t = transcriber(&fake, 0.0);

    t.accept(&loud()).unwrap();
    assert_eq!(t.accept(&loud()).unwrap(), update(&long, true));
    assert_eq!(t.reset(), None);

    // the window was cleared too: the next request waits for two new chunks
    assert_eq!(t.accept(&loud()).unwrap(), None);
    assert_eq!(t.accept(&loud()).unwrap(), update("next", false));
}

#[test]
fn a_short_sentence_is_not_an_endpoint() {
    let fake = Fake::new(&[Some("Hello there.")]);
    let mut t = transcriber(&fake, 0.0);

    t.accept(&loud()).unwrap();
    assert_eq!(t.accept(&loud()).unwrap(), update("Hello there.", false));
}

#[test]
fn a_gap_closes_the_utterance_and_restarts_the_window() {
    let fake = Fake::new(&[Some("before"), Some("after")]);
    let mut t = transcriber(&fake, 0.0);

    t.accept(&loud()).unwrap();
    t.accept(&loud()).unwrap();
    assert_eq!(t.gap(), update("before", true));
    t.reset();

    // Python consumed the chunk after the gap while closing the utterance
    assert_eq!(t.accept(&loud()).unwrap(), None);
    assert_eq!(t.accept(&loud()).unwrap(), None);
    assert_eq!(t.accept(&loud()).unwrap(), update("after", false));
}

#[test]
fn a_gap_with_nothing_committed_only_clears_the_window() {
    let fake = Fake::new(&[Some("x")]);
    let mut t = transcriber(&fake, 0.0);

    t.accept(&loud()).unwrap();
    assert_eq!(t.gap(), None);
    assert_eq!(t.accept(&loud()).unwrap(), None);
    assert_eq!(t.accept(&loud()).unwrap(), update("x", false));
}

fn config(provider: &str, base_url: Option<String>, options: serde_json::Value) -> GenAiConfig {
    GenAiConfig {
        provider: provider.into(),
        base_url,
        api_key: Some("sk-test".into()),
        model: "whisper-1".into(),
        timeout: 5.0,
        provider_options: options,
    }
}

/// The value of a multipart text field.
fn field(body: &str, name: &str) -> Option<String> {
    let marker = format!("name=\"{name}\"\r\n\r\n");
    let start = body.find(&marker)? + marker.len();
    let end = body[start..].find("\r\n")?;
    Some(body[start..start + end].to_string())
}

#[test]
fn openai_posts_a_multipart_transcription() {
    let server = MockServer::start(vec![Canned::text("  hello world \n")]);
    let openai = config("openai", Some(format!("{}/v1", server.base)), json!({}));
    let provider = provider(&openai).unwrap();

    let text = provider.transcribe(&pcm16_to_wav(&[0; 4], SAMPLE_RATE), Some("de"));
    assert_eq!(text.as_deref(), Some("hello world"));

    let request = &server.requests()[0];
    assert_eq!(request.method, "POST");
    assert_eq!(request.path, "/v1/audio/transcriptions");
    assert_eq!(request.header("authorization"), Some("Bearer sk-test"));

    let body = request.body_text();
    assert!(body.contains(&format!("--{}", request.boundary())));
    assert_eq!(field(&body, "model").as_deref(), Some("whisper-1"));
    assert_eq!(field(&body, "response_format").as_deref(), Some("text"));
    assert_eq!(field(&body, "language").as_deref(), Some("de"));
    assert!(body.contains("filename=\"audio.wav\""));
    assert!(body.contains("Content-Type: audio/wav"));
}

#[test]
fn openai_reads_the_object_form_too() {
    let server = MockServer::start(vec![Canned::json(r#"{"text": " hi "}"#)]);
    let openai = config("openai", Some(server.base.clone()), json!({}));

    let text = provider(&openai).unwrap().transcribe(b"RIFF", None);
    assert_eq!(text.as_deref(), Some("hi"));
    assert_eq!(field(&server.requests()[0].body_text(), "language"), None);
}

#[test]
fn azure_uses_the_deployment_route_and_api_key_header() {
    let server = MockServer::start(vec![Canned::text("hallo")]);
    let azure = config(
        "azure_openai",
        Some(format!(
            "{}/openai/deployments/x?api-version=2024-06-01",
            server.base
        )),
        json!({}),
    );

    let text = provider(&azure).unwrap().transcribe(b"RIFF", None);
    assert_eq!(text.as_deref(), Some("hallo"));

    let request = &server.requests()[0];
    assert_eq!(
        request.path,
        "/openai/deployments/whisper-1/audio/transcriptions?api-version=2024-06-01"
    );
    assert_eq!(request.header("api-key"), Some("sk-test"));
}

#[test]
fn azure_needs_an_api_version() {
    let azure = config(
        "azure_openai",
        Some("https://x.openai.azure.com/".into()),
        json!({}),
    );
    assert!(provider(&azure).is_err());
}

#[test]
fn gemini_sends_the_prompt_and_inline_audio() {
    let server = MockServer::start(vec![Canned::json(
        r#"{"candidates": [{"content": {"parts": [{"text": " guten tag "}]}}]}"#,
    )]);
    let mut gemini = config("gemini", None, json!({"base_url": server.base}));
    gemini.model = "gemini-2.5-flash".into();

    let text = provider(&gemini)
        .unwrap()
        .transcribe(b"RIFFwav", Some("de"));
    assert_eq!(text.as_deref(), Some("guten tag"));

    let request = &server.requests()[0];
    assert_eq!(request.method, "POST");
    assert_eq!(request.path, "/v1/models/gemini-2.5-flash:generateContent");
    assert_eq!(request.header("x-goog-api-key"), Some("sk-test"));

    let body = request.json();
    let parts = &body["contents"][0]["parts"];
    assert!(
        parts[0]["text"]
            .as_str()
            .unwrap()
            .ends_with("The speech is in language 'de'.")
    );
    let inline = &parts[1]["inlineData"];
    assert_eq!(inline["data"], "UklGRndhdg==");
    assert_eq!(body["generationConfig"]["candidateCount"], 1);
}

#[test]
fn ollama_cannot_transcribe() {
    assert!(provider(&config("ollama", None, json!({}))).is_err());
}

fn llama_probe(audio: bool) -> Vec<Canned> {
    let modalities = if audio {
        r#"["text", "audio"]"#
    } else {
        r#"["text"]"#
    };

    vec![
        Canned::json(&format!(
            r#"{{"data": [{{"id": "whisper-1", "architecture": {{"input_modalities": {modalities}}}}}]}}"#
        )),
        Canned::json(r#"{"modalities": {}}"#),
    ]
}

#[test]
fn llamacpp_uses_the_transcriptions_route() {
    let mut canned = llama_probe(true);
    canned.push(Canned::json(r#"{"text": " hola "}"#));
    let server = MockServer::start(canned);
    let llama = config("llamacpp", Some(format!("{}/v1/", server.base)), json!({}));

    let text = provider(&llama).unwrap().transcribe(b"RIFF", Some("es"));
    assert_eq!(text.as_deref(), Some("hola"));

    let requests = server.requests();
    assert_eq!(requests[0].path, "/v1/models");
    assert_eq!(requests[2].path, "/v1/audio/transcriptions");
    assert_eq!(requests[2].header("authorization"), Some("Bearer sk-test"));
    let body = requests[2].body_text();
    assert_eq!(field(&body, "response_format").as_deref(), Some("json"));
    assert_eq!(field(&body, "language").as_deref(), Some("es"));
}

#[test]
fn llamacpp_falls_back_to_chat_on_404() {
    let mut canned = llama_probe(true);
    canned.push(Canned::status(404));
    canned.push(Canned::json(
        r#"{"choices": [{"message": {"content": " from chat "}}]}"#,
    ));
    let server = MockServer::start(canned);
    let llama = config(
        "llamacpp",
        Some(server.base.clone()),
        json!({"temperature": 0}),
    );

    let text = provider(&llama).unwrap().transcribe(b"RIFF", None);
    assert_eq!(text.as_deref(), Some("from chat"));

    let chat = &server.requests()[3];
    assert_eq!(chat.path, "/v1/chat/completions");
    let body = chat.json();
    assert_eq!(body["model"], "whisper-1");
    assert_eq!(body["temperature"], 0);
    let content = &body["messages"][0]["content"];
    assert_eq!(content[1]["type"], "input_audio");
    assert_eq!(content[1]["input_audio"]["format"], "wav");
    assert_eq!(content[1]["input_audio"]["data"], "UklGRg==");
}

#[test]
fn llamacpp_skips_a_model_without_audio() {
    let server = MockServer::start(llama_probe(false));
    let llama = config("llamacpp", Some(server.base.clone()), json!({}));

    assert_eq!(provider(&llama).unwrap().transcribe(b"RIFF", None), None);
    // only the probe: no transcription request was sent
    assert_eq!(server.requests().len(), 2);
}

#[test]
fn backend_resolves_auto_to_no_language() {
    let server = MockServer::start(vec![Canned::text("ok")]);
    let config = TranscriptionConfig {
        backend: super::super::BackendKind::Genai,
        language: "auto".into(),
        device: "CPU".into(),
        model_dir: "/tmp".into(),
        enrichment_socket: None,
        genai: Some(config("openai", Some(server.base.clone()), json!({}))),
    };

    let backend = backend(&config, None).unwrap();
    let mut t = backend.transcriber("front", 0.0).unwrap();
    t.accept(&loud()).unwrap();
    assert_eq!(t.accept(&loud()).unwrap(), update("ok", false));
    assert_eq!(field(&server.requests()[0].body_text(), "language"), None);
}

#[test]
fn openai_retries_a_429_as_the_sdk_does() {
    let server = MockServer::start(vec![
        Canned::status(429).header("retry-after-ms", "10"),
        Canned::text("second try"),
    ]);
    let openai = config("openai", Some(server.base.clone()), json!({}));

    let text = provider(&openai).unwrap().transcribe(b"RIFF", None);
    assert_eq!(text.as_deref(), Some("second try"));
    assert_eq!(server.requests().len(), 2);
}

#[test]
fn a_timed_out_request_is_no_transcript() {
    let server = MockServer::start(vec![
        Canned::text("too late").delayed(std::time::Duration::from_secs(2)),
    ]);
    let mut openai = config(
        "openai",
        Some(server.base.clone()),
        json!({"max_retries": 0}),
    );
    openai.timeout = 0.2;

    assert_eq!(provider(&openai).unwrap().transcribe(b"RIFF", None), None);
}

#[test]
fn default_urls_are_the_sdks() {
    let openai =
        openai::OpenAi::new(&config("openai", None, json!({})), http::Http::new(None)).unwrap();
    assert_eq!(
        openai.url(),
        "https://api.openai.com/v1/audio/transcriptions"
    );

    let mut gemini = config("gemini", None, json!({}));
    gemini.model = "gemini-2.5-flash".into();
    let gemini = gemini::Gemini::new(&gemini, Some(5.0)).unwrap();
    assert_eq!(
        gemini.url(),
        Ok("https://generativelanguage.googleapis.com/v1/models/gemini-2.5-flash:generateContent")
    );
}
