//! Live transcription with Whisper (model_size large), in place of Python's
//! FasterWhisperASR and whisper_online's OnlineASRProcessor.
//!
//! When an enrichment Unix socket is configured, `frigate-stream` delegates
//! Whisper inference to `frigate-detector` via `whisper_transcribe_segments`
//! so `frigate-stream` never creates a CUDA context or duplicates Whisper
//! weights in VRAM. When no enrichment socket is configured (standalone or
//! parity tests), it runs local CPU ONNX sessions via `frigate-whisper`.

pub use frigate_whisper::{asr, mel, tokenizer};

use std::io::{ErrorKind, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use frigate_whisper::{
    Asr, OnlineProcessor, Segment, Transcribe, WhisperModelSize, ensure_model_files,
};
use ort::environment::Environment;
use serde::{Deserialize, Serialize};

use super::{Backend, Transcriber, TranscriptionConfig, Update};
use crate::hub::lock;
use crate::{info, warning};

/// A committed sentence ends an utterance once this much text came before.
const ENDPOINT_LENGTH: usize = 300;
/// How long to wait for the `frigate-detector` enrichment socket to appear.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const CONNECT_RETRY_DELAY: Duration = Duration::from_millis(100);
/// Read/write timeout on the enrichment RPC socket (covers first model download).
const IO_TIMEOUT: Duration = Duration::from_secs(300);
/// Maximum JSON response header accepted from `frigate-detector` (16 MiB).
const MAX_HEADER_BYTES: usize = 16 * 1024 * 1024;

pub fn backend(
    config: &TranscriptionConfig,
    env: Option<&Environment>,
) -> Result<Arc<dyn Backend>, String> {
    if let Some(socket_path) = &config.enrichment_socket {
        let remote = RemoteWhisper::connect(
            socket_path.clone(),
            config.device.clone(),
            config.language.clone(),
            config.model_dir.clone(),
            CONNECT_TIMEOUT,
            IO_TIMEOUT,
        )?;
        info!(
            "Whisper live transcription connected to frigate-detector ({})",
            socket_path.display()
        );
        return Ok(Arc::new(WhisperBackend {
            asr: Arc::new(remote),
        }));
    }

    let env = env.ok_or("Whisper needs ONNX Runtime")?;
    if config.device.eq_ignore_ascii_case("GPU") || config.device.eq_ignore_ascii_case("CUDA") {
        warning!("Whisper was set to run on the GPU without an enrichment socket; using the CPU");
    }

    let size = WhisperModelSize::Tiny;
    let paths = ensure_model_files(&config.model_dir, size, |url| {
        info!("Downloading {url}");
    })?;
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get().min(4));
    let asr = Asr::load_cpu(env, &paths.as_files(), threads)?;
    let language = match config.language.trim() {
        "" => None,
        code if code.eq_ignore_ascii_case("auto") => None,
        code => match asr.resolve_language_id(Some(code)) {
            Some(id) => Some(id),
            None => {
                warning!("Whisper doesn't know the language '{code}'; detecting it instead");
                None
            }
        },
    };

    info!("Whisper {} is ready on the CPU", size.as_str());

    Ok(Arc::new(WhisperBackend {
        asr: Arc::new(LocalWhisper {
            asr: Arc::new(asr),
            language,
        }),
    }))
}

struct WhisperBackend {
    asr: Arc<dyn Transcribe + Send + Sync>,
}

impl Backend for WhisperBackend {
    fn transcriber(&self, _camera: &str, _min_volume: f64) -> Result<Box<dyn Transcriber>, String> {
        Ok(Box::new(WhisperTranscriber {
            asr: self.asr.clone(),
            online: OnlineProcessor::default(),
            segments: Vec::new(),
        }))
    }
}

/// Local CPU Whisper backend used when no enrichment socket is configured.
struct LocalWhisper {
    asr: Arc<Asr>,
    language: Option<u32>,
}

impl Transcribe for LocalWhisper {
    fn transcribe(&self, audio: &[f32], prompt: &str) -> Result<Vec<Segment>, String> {
        self.asr.transcribe(audio, prompt, self.language)
    }
}

#[derive(Serialize)]
struct SegmentsRequest<'a> {
    op: &'static str,
    prompt: &'a str,
    language: Option<&'a str>,
    device: &'a str,
    model_size: &'static str,
    model_dir: &'a Path,
    audio_bytes: usize,
}

#[derive(Deserialize)]
struct SegmentsResponse {
    ok: bool,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    device: String,
    #[serde(default)]
    model_size: String,
    #[serde(default)]
    segments: Vec<Segment>,
}

enum RpcError {
    /// Connection dropped or reset; caller should reconnect and retry once.
    Disconnect(String),
    /// Non-retryable transport or framing error; drop socket.
    Transport(String),
    /// Application-level error returned by the server; socket remains in sync.
    Server(String),
}

fn is_disconnect(err: &std::io::Error) -> bool {
    matches!(
        err.kind(),
        ErrorKind::BrokenPipe
            | ErrorKind::UnexpectedEof
            | ErrorKind::ConnectionReset
            | ErrorKind::ConnectionAborted
    )
}

fn classify_io_error(context: &str, err: std::io::Error) -> RpcError {
    let msg = format!("{context}: {err}");
    if is_disconnect(&err) {
        RpcError::Disconnect(msg)
    } else {
        RpcError::Transport(msg)
    }
}

fn read_exact_retry<R: Read>(reader: &mut R, mut buf: &mut [u8]) -> std::io::Result<()> {
    while !buf.is_empty() {
        match reader.read(buf) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    ErrorKind::UnexpectedEof,
                    "unexpected EOF from enrichment socket",
                ));
            }
            Ok(n) => buf = &mut buf[n..],
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn connect_socket(
    path: &Path,
    connect_timeout: Duration,
    io_timeout: Duration,
) -> Result<UnixStream, String> {
    let deadline = Instant::now() + connect_timeout;

    loop {
        match UnixStream::connect(path) {
            Ok(stream) => {
                stream
                    .set_read_timeout(Some(io_timeout))
                    .map_err(|e| format!("failed to set enrichment read timeout: {e}"))?;
                stream
                    .set_write_timeout(Some(io_timeout))
                    .map_err(|e| format!("failed to set enrichment write timeout: {e}"))?;
                return Ok(stream);
            }
            Err(e)
                if matches!(
                    e.kind(),
                    ErrorKind::NotFound
                        | ErrorKind::ConnectionRefused
                        | ErrorKind::ConnectionReset
                        | ErrorKind::Interrupted
                ) && Instant::now() < deadline =>
            {
                let remaining = deadline.saturating_duration_since(Instant::now());
                std::thread::sleep(CONNECT_RETRY_DELAY.min(remaining));
            }
            Err(e) => {
                return Err(format!(
                    "failed to connect to enrichment socket {}: {e}",
                    path.display()
                ));
            }
        }
    }
}

/// Remote Whisper backend talking to `frigate-detector`'s enrichment RPC server.
struct RemoteWhisper {
    socket_path: PathBuf,
    device: String,
    language: String,
    model_dir: PathBuf,
    connect_timeout: Duration,
    io_timeout: Duration,
    stream: Mutex<Option<UnixStream>>,
    logged_ready: AtomicBool,
}

impl RemoteWhisper {
    fn connect(
        socket_path: PathBuf,
        device: String,
        language: String,
        model_dir: PathBuf,
        connect_timeout: Duration,
        io_timeout: Duration,
    ) -> Result<Self, String> {
        let stream = connect_socket(&socket_path, connect_timeout, io_timeout)?;
        Ok(Self {
            socket_path,
            device,
            language,
            model_dir,
            connect_timeout,
            io_timeout,
            stream: Mutex::new(Some(stream)),
            logged_ready: AtomicBool::new(false),
        })
    }

    fn call_once(
        stream: &mut UnixStream,
        header_bytes: &[u8],
        payload: &[u8],
    ) -> Result<SegmentsResponse, RpcError> {
        let header_len = u32::try_from(header_bytes.len())
            .map_err(|_| RpcError::Transport("request header size exceeds u32".to_string()))?;

        stream
            .write_all(&header_len.to_le_bytes())
            .map_err(|e| classify_io_error("failed to write enrichment frame length", e))?;
        stream
            .write_all(header_bytes)
            .map_err(|e| classify_io_error("failed to write enrichment frame header", e))?;
        if !payload.is_empty() {
            stream
                .write_all(payload)
                .map_err(|e| classify_io_error("failed to write enrichment audio payload", e))?;
        }
        stream
            .flush()
            .map_err(|e| classify_io_error("failed to flush enrichment frame", e))?;

        let mut len_buf = [0u8; 4];
        read_exact_retry(stream, &mut len_buf)
            .map_err(|e| classify_io_error("failed to read enrichment response length", e))?;
        let resp_len = u32::from_le_bytes(len_buf) as usize;
        if resp_len == 0 || resp_len > MAX_HEADER_BYTES {
            return Err(RpcError::Transport(format!(
                "invalid enrichment response header size {resp_len}"
            )));
        }

        let mut resp_bytes = vec![0u8; resp_len];
        read_exact_retry(stream, &mut resp_bytes)
            .map_err(|e| classify_io_error("failed to read enrichment response header", e))?;

        let response: SegmentsResponse = serde_json::from_slice(&resp_bytes)
            .map_err(|e| RpcError::Transport(format!("invalid enrichment response JSON: {e}")))?;

        if !response.ok {
            return Err(RpcError::Server(response.error.unwrap_or_else(|| {
                "whisper_transcribe_segments failed".to_string()
            })));
        }

        Ok(response)
    }
}

impl Transcribe for RemoteWhisper {
    fn transcribe(&self, audio: &[f32], prompt: &str) -> Result<Vec<Segment>, String> {
        let mut payload = Vec::with_capacity(audio.len() * 4);
        for &sample in audio {
            payload.extend_from_slice(&sample.to_le_bytes());
        }

        let request = SegmentsRequest {
            op: "whisper_transcribe_segments",
            prompt,
            language: (!self.language.is_empty()).then_some(self.language.as_str()),
            device: &self.device,
            model_size: "auto",
            model_dir: &self.model_dir,
            audio_bytes: payload.len(),
        };
        let header_bytes = serde_json::to_vec(&request)
            .map_err(|e| format!("failed to encode whisper request: {e}"))?;

        let mut guard = lock(&self.stream);

        for attempt in 0..2 {
            if guard.is_none() {
                let conn =
                    connect_socket(&self.socket_path, self.connect_timeout, self.io_timeout)?;
                *guard = Some(conn);
            }

            let stream = guard.as_mut().expect("connected");
            match Self::call_once(stream, &header_bytes, &payload) {
                Ok(resp) => {
                    if !self.logged_ready.swap(true, Ordering::AcqRel) {
                        info!("Whisper {} is ready on {}", resp.model_size, resp.device);
                    }
                    return Ok(resp.segments);
                }
                Err(RpcError::Disconnect(msg)) => {
                    *guard = None;
                    if attempt == 0 {
                        continue;
                    }
                    return Err(msg);
                }
                Err(RpcError::Transport(msg)) => {
                    *guard = None;
                    return Err(msg);
                }
                Err(RpcError::Server(msg)) => {
                    return Err(msg);
                }
            }
        }

        Err("whisper_transcribe_segments failed after reconnect".to_string())
    }
}

struct WhisperTranscriber {
    asr: Arc<dyn Transcribe + Send + Sync>,
    online: OnlineProcessor,
    /// The committed texts of this utterance.
    segments: Vec<String>,
}

impl Transcriber for WhisperTranscriber {
    fn accept(&mut self, chunk: &[i16]) -> Result<Option<Update>, String> {
        let audio: Vec<f32> = chunk.iter().map(|&s| s as f32 / 32768.0).collect();
        self.online.insert_audio_chunk(&audio);
        let committed = self.online.process_iter(self.asr.as_ref())?;
        let text = committed.trim().to_string();

        // measured before this text joins, as Python did
        let length: usize = self.segments.iter().map(|s| s.chars().count()).sum();
        let endpoint = text.ends_with(['.', '!', '?']) && length > ENDPOINT_LENGTH;

        if !text.is_empty() {
            self.segments.push(text);
        }

        let text = self.segments.join(" ");

        if text.is_empty() {
            return Ok(None);
        }

        Ok(Some(Update { text, endpoint }))
    }

    fn reset(&mut self) -> Option<String> {
        let tail = self.online.finish();
        self.segments.clear();
        self.online.init();
        Some(format!("{} ", tail.trim()))
    }
}

#[cfg(test)]
mod tests {
    use std::os::unix::net::UnixListener;
    use std::sync::atomic::AtomicUsize;

    use serde_json::{Value, json};

    use super::*;
    use crate::transcribe::BackendKind;

    fn read_request(stream: &mut UnixStream) -> std::io::Result<(Value, Vec<u8>)> {
        let mut len_buf = [0u8; 4];
        read_exact_retry(stream, &mut len_buf)?;
        let header_len = u32::from_le_bytes(len_buf) as usize;
        let mut header_bytes = vec![0u8; header_len];
        read_exact_retry(stream, &mut header_bytes)?;
        let header: Value = serde_json::from_slice(&header_bytes)
            .map_err(|e| std::io::Error::new(ErrorKind::InvalidData, e))?;
        let audio_bytes = header["audio_bytes"].as_u64().unwrap_or(0) as usize;
        let mut payload = vec![0u8; audio_bytes];
        if audio_bytes > 0 {
            read_exact_retry(stream, &mut payload)?;
        }
        Ok((header, payload))
    }

    fn write_response(stream: &mut UnixStream, body: &Value) -> std::io::Result<()> {
        let bytes = serde_json::to_vec(body).unwrap();
        stream.write_all(&(bytes.len() as u32).to_le_bytes())?;
        stream.write_all(&bytes)?;
        stream.flush()
    }

    #[test]
    fn remote_whisper_round_trip_reconnect_and_online_processor() {
        let dir =
            std::env::temp_dir().join(format!("frigate-stream-whisper-rpc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("enrichment.sock");

        let listener = UnixListener::bind(&sock).unwrap();
        let seen_requests = Arc::new(Mutex::new(Vec::<(Value, usize)>::new()));
        let seen_bg = seen_requests.clone();
        let accepted = Arc::new(AtomicUsize::new(0));
        let accepted_bg = accepted.clone();

        let server_thread = std::thread::spawn(move || {
            // Connection 1: answer request 1, then drop immediately on request 2
            // to simulate frigate-detector restarting mid-flight.
            let (mut conn1, _) = listener.accept().unwrap();
            accepted_bg.fetch_add(1, Ordering::Relaxed);
            let (h1, p1) = read_request(&mut conn1).unwrap();
            seen_bg.lock().unwrap().push((h1, p1.len()));
            write_response(
                &mut conn1,
                &json!({
                    "ok": true,
                    "language": "en",
                    "device": "CUDA",
                    "model_size": "small",
                    "segments": [{
                        "end": 1.0,
                        "no_speech_prob": 0.05,
                        "words": [
                            [0.0, 0.5, " Hello"],
                            [0.5, 1.0, " world"]
                        ]
                    }]
                }),
            )
            .unwrap();

            // Read request 2 header/payload and close without responding so
            // client gets UnexpectedEof and reconnects automatically.
            let _ = read_request(&mut conn1);
            drop(conn1);

            // Connection 2: answer retried request 2 and request 3.
            let (mut conn2, _) = listener.accept().unwrap();
            accepted_bg.fetch_add(1, Ordering::Relaxed);
            let (h2, p2) = read_request(&mut conn2).unwrap();
            seen_bg.lock().unwrap().push((h2, p2.len()));
            write_response(
                &mut conn2,
                &json!({
                    "ok": true,
                    "language": "en",
                    "device": "CUDA",
                    "model_size": "small",
                    "segments": [{
                        "end": 1.5,
                        "no_speech_prob": 0.04,
                        "words": [
                            [0.0, 0.5, " Hello"],
                            [0.5, 1.0, " world"],
                            [1.0, 1.5, " today"]
                        ]
                    }]
                }),
            )
            .unwrap();
        });

        let config = TranscriptionConfig {
            backend: BackendKind::Whisper,
            language: "en".into(),
            device: "GPU".into(),
            model_dir: PathBuf::from("/config/model_cache"),
            enrichment_socket: Some(sock.clone()),
            genai: None,
        };
        // Does not require an ONNX Runtime Environment when enrichment_socket is set.
        let backend = backend(&config, None).unwrap();
        let mut transcriber = backend.transcriber("front", 0.0).unwrap();

        let chunk = vec![16384i16; 4];
        // Chunk 1: words buffered in HypothesisBuffer, nothing committed yet.
        assert_eq!(transcriber.accept(&chunk).unwrap(), None);

        // Chunk 2: first attempt hits dropped connection -> reconnects and retries once;
        // "Hello world" agrees with chunk 1 and commits, while "today" stays buffered.
        let update = transcriber.accept(&chunk).unwrap().unwrap();
        assert_eq!(
            update,
            Update {
                text: "Hello world".to_string(),
                endpoint: false,
            }
        );

        // Reset flushes uncommitted tail ("today").
        assert_eq!(transcriber.reset().as_deref(), Some("today "));

        server_thread.join().unwrap();
        assert_eq!(accepted.load(Ordering::Relaxed), 2);

        let recorded = seen_requests.lock().unwrap();
        assert_eq!(recorded.len(), 2);
        assert_eq!(recorded[0].0["op"], "whisper_transcribe_segments");
        assert_eq!(recorded[0].0["device"], "GPU");
        assert_eq!(recorded[0].0["model_size"], "auto");
        assert_eq!(recorded[0].0["language"], "en");
        assert_eq!(recorded[0].0["model_dir"], "/config/model_cache");
        assert_eq!(recorded[0].0["prompt"], "");
        assert_eq!(recorded[0].0["audio_bytes"], 16);
        assert_eq!(recorded[0].1, 16);
        // Second call accumulated 8 f32 samples (32 bytes).
        assert_eq!(recorded[1].0["audio_bytes"], 32);
        assert_eq!(recorded[1].1, 32);

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn remote_whisper_waits_for_socket_to_appear() {
        let dir = std::env::temp_dir().join(format!(
            "frigate-stream-whisper-wait-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("delayed.sock");
        let sock_bg = sock.clone();

        let binder = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(120));
            let listener = UnixListener::bind(&sock_bg).unwrap();
            let _ = listener.accept();
        });

        let remote = RemoteWhisper::connect(
            sock.clone(),
            "CPU".into(),
            "auto".into(),
            PathBuf::from("/tmp"),
            Duration::from_secs(3),
            Duration::from_secs(5),
        );
        assert!(remote.is_ok());
        binder.join().unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
