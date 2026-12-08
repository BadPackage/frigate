//! Live transcription of the cameras' audio, in place of Frigate's Python
//! audio transcription process.
//!
//! A camera transcribes while it runs with audio detection on and its live
//! transcription flag set, as Python's `AudioTranscriber.listening()` had it.
//! The audio thread hands the 0.975 s chunks detection uses to the camera's
//! transcription thread through a bounded queue and never waits on it: when
//! the queue is full the oldest chunk is dropped and the transcriber is told
//! about the gap. The text goes to the main process on
//! `<camera>/audio/transcription`, which the dispatcher sends to MQTT and the
//! web UI.
//!
//! The backend (models, sessions or an HTTP client) is loaded on a
//! transcription thread the first time a camera needs it and shared by every
//! camera; each camera has its own transcriber.

pub mod download;
pub mod fbank;
pub mod genai;
pub mod whisper;
pub mod zipformer;

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use ort::environment::Environment;
use serde::Deserialize;

use crate::classify::CHUNK_SAMPLES;
use crate::hub::lock;
use crate::model::Runtime;
use crate::{debug, error, info, warning};

/// Live transcription settings shared by every camera, from Frigate's
/// `audio_transcription` config, resolved by Python (see stream_server.py).
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct TranscriptionConfig {
    pub backend: BackendKind,
    /// A language code such as "en", or "auto".
    #[serde(default = "auto")]
    pub language: String,
    /// "CPU" or "GPU" (GPU = CUDA where the ORT library offers it, else CPU).
    #[serde(default = "cpu")]
    pub device: String,
    /// Frigate's model cache, /config/model_cache; models are downloaded under it.
    pub model_dir: PathBuf,
    /// Enrichment Unix socket path on `frigate-detector` for remote Whisper RPC.
    #[serde(default)]
    pub enrichment_socket: Option<PathBuf>,
    /// Set when backend is Genai.
    #[serde(default)]
    pub genai: Option<GenAiConfig>,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BackendKind {
    Zipformer,
    Whisper,
    Genai,
}

/// The GenAI provider with the transcribe role.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct GenAiConfig {
    /// "openai" | "azure_openai" | "gemini" | "llamacpp"
    pub provider: String,
    #[serde(default)]
    pub base_url: Option<String>,
    /// Already resolved from env vars by Python. Never log it.
    #[serde(default)]
    pub api_key: Option<String>,
    pub model: String,
    /// Seconds per request.
    #[serde(default = "default_timeout")]
    pub timeout: f64,
    #[serde(default)]
    pub provider_options: serde_json::Value,
}

fn auto() -> String {
    "auto".into()
}

fn cpu() -> String {
    "CPU".into()
}

fn default_timeout() -> f64 {
    120.0
}

/// What a transcriber has to publish after a chunk.
#[derive(Clone, Debug, PartialEq)]
pub struct Update {
    pub text: String,
    pub endpoint: bool,
}

/// One camera's live transcriber. Fed 0.975 s chunks (15600 samples) of
/// 16 kHz mono s16le, in order, on one thread.
pub trait Transcriber: Send {
    /// Takes the next chunk. Some(update) = publish update.text on
    /// `<camera>/audio/transcription`; the runner then calls `reset` when
    /// update.endpoint is true.
    fn accept(&mut self, chunk: &[i16]) -> Result<Option<Update>, String>;
    /// Chunks were dropped right before the next one (the queue overflowed).
    /// May return an update to publish (GenAI closes its utterance).
    fn gap(&mut self) -> Option<Update> {
        None
    }
    /// Called after an endpoint. Some(text) = publish it (Whisper publishes
    /// its final output + " " here, as Python's reset did).
    fn reset(&mut self) -> Option<String>;
}

/// A loaded backend, shared by every camera (models/sessions/HTTP agent live here).
pub trait Backend: Send + Sync {
    /// A new transcriber for a camera. `min_volume` is the camera's
    /// audio.min_volume (GenAI's silence gate).
    fn transcriber(&self, camera: &str, min_volume: f64) -> Result<Box<dyn Transcriber>, String>;
}

/// Loads the configured backend.
pub fn load_backend(
    config: &TranscriptionConfig,
    env: Option<&Environment>,
) -> Result<Arc<dyn Backend>, String> {
    match config.backend {
        BackendKind::Zipformer => zipformer::backend(config, env),
        BackendKind::Whisper => whisper::backend(config, env),
        BackendKind::Genai => genai::backend(config, env),
    }
}

/// Sends a camera's text to the main process.
pub type Publish = Arc<dyn Fn(&str, &str) + Send + Sync>;

/// Makes a backend from the config, [`load_backend`] outside of tests.
pub type Loader = Box<
    dyn Fn(&TranscriptionConfig, Option<&Environment>) -> Result<Arc<dyn Backend>, String>
        + Send
        + Sync,
>;

/// About 30 s of chunks, as Python bounded its queue, so a slow or hung
/// backend can't grow it without limit.
pub const QUEUE_CHUNKS: usize = (30.0 / 0.975) as usize;
/// A backed up queue drops a chunk per cycle, so the warning is limited.
const DROP_WARNING_INTERVAL: Duration = Duration::from_secs(10);
/// A backend or transcriber that failed to load is tried again after this.
const RETRY_INTERVAL: Duration = Duration::from_secs(60);
/// How long a transcription thread waits for work before it looks again.
const POLL: Duration = Duration::from_millis(500);

/// What every camera's transcription shares: the settings, the backend once
/// loaded and the way to the main process.
pub struct Transcription {
    runtime: Arc<Runtime>,
    publish: Publish,
    load: Loader,
    settings: Mutex<Settings>,
    /// Whether there are settings, read by the audio threads without waiting
    /// on a lock.
    configured: AtomicBool,
    /// Held while a backend loads, which may take minutes when it downloads,
    /// so only transcription threads ever take it.
    loaded: Mutex<Loaded>,
}

struct Settings {
    config: Option<TranscriptionConfig>,
    /// Bumped when the config changes, so transcribers of the old one are
    /// replaced.
    generation: u64,
}

#[derive(Default)]
struct Loaded {
    generation: u64,
    backend: Option<Arc<dyn Backend>>,
    failed_at: Option<Instant>,
}

impl Transcription {
    pub fn new(
        runtime: Arc<Runtime>,
        publish: Publish,
        config: Option<TranscriptionConfig>,
    ) -> Self {
        Self::with_loader(runtime, publish, config, Box::new(load_backend))
    }

    pub fn with_loader(
        runtime: Arc<Runtime>,
        publish: Publish,
        config: Option<TranscriptionConfig>,
        load: Loader,
    ) -> Self {
        Self {
            runtime,
            publish,
            load,
            configured: AtomicBool::new(config.is_some()),
            settings: Mutex::new(Settings {
                config,
                generation: 0,
            }),
            loaded: Mutex::new(Loaded::default()),
        }
    }

    /// Replaces the settings. Cameras that transcribe move to the new
    /// backend, loaded the next time one needs it.
    pub fn set_config(&self, config: Option<TranscriptionConfig>) {
        let mut settings = lock(&self.settings);

        if settings.config == config {
            return;
        }

        settings.config = config;
        settings.generation += 1;
        self.configured
            .store(settings.config.is_some(), Ordering::Relaxed);
    }

    fn configured(&self) -> bool {
        self.configured.load(Ordering::Relaxed)
    }

    fn generation(&self) -> u64 {
        lock(&self.settings).generation
    }

    fn publish(&self, camera: &str, text: &str) {
        (self.publish)(camera, text);
    }

    /// The backend of the current settings, loading it the first time and
    /// at most once a minute after a failure.
    fn backend(&self) -> Option<(Arc<dyn Backend>, u64)> {
        let (config, generation) = {
            let settings = lock(&self.settings);
            (settings.config.clone(), settings.generation)
        };
        let config = config?;
        let mut loaded = lock(&self.loaded);

        if loaded.generation != generation {
            *loaded = Loaded {
                generation,
                ..Loaded::default()
            };
        }

        if let Some(backend) = &loaded.backend {
            return Some((backend.clone(), generation));
        }

        if loaded
            .failed_at
            .is_some_and(|at| at.elapsed() < RETRY_INTERVAL)
        {
            return None;
        }

        // GenAI and remote Whisper run outside this process; local models need
        // ONNX Runtime.
        let needs_ort = match config.backend {
            BackendKind::Genai => false,
            BackendKind::Whisper => config.enrichment_socket.is_none(),
            BackendKind::Zipformer => true,
        };
        let env = if needs_ort {
            self.runtime
                .environment()
                .inspect_err(|e| debug!("Live transcription has no ONNX Runtime: {e}"))
                .ok()
        } else {
            None
        };

        info!(
            "Loading the {:?} live transcription backend",
            config.backend
        );

        match (self.load)(&config, env) {
            Ok(backend) => {
                info!("Live transcription is ready");
                loaded.backend = Some(backend.clone());
                Some((backend, generation))
            }
            Err(e) => {
                error!("Live transcription is unavailable, retrying in a minute: {e}");
                loaded.failed_at = Some(Instant::now());
                None
            }
        }
    }
}

/// The queue between a camera's audio thread and its transcription thread.
struct Queue {
    state: Mutex<QueueState>,
    changed: Condvar,
}

#[derive(Default)]
struct QueueState {
    chunks: VecDeque<Vec<i16>>,
    /// Chunks were dropped before the first one queued.
    gap: bool,
    /// The camera transcribes.
    active: bool,
    /// The audio thread is gone.
    closed: bool,
    /// A transcriber takes the chunks; until then an overflow is no news.
    running: bool,
    min_volume: f64,
}

enum Next {
    Closed,
    Off,
    Idle {
        min_volume: f64,
    },
    Chunk {
        chunk: Vec<i16>,
        gap: bool,
        min_volume: f64,
    },
}

impl Queue {
    fn state(&self) -> MutexGuard<'_, QueueState> {
        lock(&self.state)
    }

    /// Waits up to `timeout` for a chunk or a change.
    fn next(&self, timeout: Duration) -> Next {
        let mut state = self.state();

        if !state.closed && (!state.active || state.chunks.is_empty()) {
            state = self
                .changed
                .wait_timeout(state, timeout)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }

        if state.closed {
            return Next::Closed;
        }

        if !state.active {
            return Next::Off;
        }

        let min_volume = state.min_volume;

        match state.chunks.pop_front() {
            Some(chunk) => Next::Chunk {
                chunk,
                gap: std::mem::take(&mut state.gap),
                min_volume,
            },
            None => Next::Idle { min_volume },
        }
    }

    fn clear(&self) {
        let mut state = self.state();
        state.chunks.clear();
        state.gap = false;
    }

    fn set_running(&self, running: bool) {
        self.state().running = running;
    }
}

/// The audio thread's end of a camera's transcription.
pub struct Feeder {
    camera: String,
    transcription: Arc<Transcription>,
    queue: Arc<Queue>,
    /// What the queue was last told, so it's only locked on a change.
    active: bool,
    min_volume: f64,
    started: bool,
    last_warning: Option<Instant>,
}

impl Feeder {
    pub fn new(camera: &str, transcription: Arc<Transcription>) -> Self {
        Self {
            camera: camera.to_string(),
            transcription,
            queue: Arc::new(Queue {
                state: Mutex::new(QueueState::default()),
                changed: Condvar::new(),
            }),
            active: false,
            min_volume: 0.0,
            started: false,
            last_warning: None,
        }
    }

    /// Whether the camera transcribes: `wanted` is audio detection on and
    /// the camera's live transcription flag, and transcription has to be
    /// configured too. `min_volume` is the camera's audio.min_volume.
    pub fn set(&mut self, wanted: bool, min_volume: f64) {
        let active = wanted && self.transcription.configured();

        if active == self.active && min_volume == self.min_volume {
            return;
        }

        self.active = active;
        self.min_volume = min_volume;

        if active && !self.started {
            self.start();
        }

        let active = self.active;
        let mut state = self.queue.state();
        state.active = active;
        state.min_volume = min_volume;

        if !active {
            state.chunks.clear();
            state.gap = false;
        }

        drop(state);
        self.queue.changed.notify_all();
    }

    pub fn active(&self) -> bool {
        self.active
    }

    /// Queues a chunk for the transcriber, dropping the oldest when the
    /// queue is full. Never waits on the transcription thread.
    pub fn push(&mut self, chunk: &[i16]) {
        if !self.active || !self.started {
            return;
        }

        debug_assert_eq!(chunk.len(), CHUNK_SAMPLES);
        let mut state = self.queue.state();
        let mut dropped = false;

        while state.chunks.len() >= QUEUE_CHUNKS {
            state.chunks.pop_front();
            // the next chunk isn't contiguous with what the transcriber has
            state.gap = true;
            dropped = state.running;
        }

        state.chunks.push_back(chunk.to_vec());
        drop(state);
        self.queue.changed.notify_one();

        if dropped
            && self
                .last_warning
                .is_none_or(|at| at.elapsed() >= DROP_WARNING_INTERVAL)
        {
            self.last_warning = Some(Instant::now());
            warning!(
                "Audio transcription queue for {} is full, dropping audio. The \
                 transcriber is not keeping up with the 0.975s chunk rate",
                self.camera
            );
        }
    }

    fn start(&mut self) {
        let worker = Worker {
            camera: self.camera.clone(),
            transcription: self.transcription.clone(),
            queue: self.queue.clone(),
            started: false,
            current: None,
            retry_at: None,
            failing: false,
        };

        // never joined: a transcriber may be in the middle of a request or a
        // download, which the audio thread must not wait for. The thread
        // ends once it sees the queue closed.
        match std::thread::Builder::new()
            .name(format!("transcribe:{}", self.camera))
            .spawn(move || worker.run())
        {
            Ok(_) => self.started = true,
            Err(e) => {
                // tried again on the next change
                self.active = false;
                warning!("{}: can't start live transcription: {e}", self.camera);
            }
        }
    }
}

impl Drop for Feeder {
    fn drop(&mut self) {
        let mut state = self.queue.state();
        state.closed = true;
        state.chunks.clear();
        drop(state);
        self.queue.changed.notify_all();
    }
}

struct Current {
    transcriber: Box<dyn Transcriber>,
    generation: u64,
    min_volume: f64,
}

/// A camera's transcription thread.
struct Worker {
    camera: String,
    transcription: Arc<Transcription>,
    queue: Arc<Queue>,
    /// "" was published for the start of transcription.
    started: bool,
    current: Option<Current>,
    /// When a transcriber that failed to load is tried again.
    retry_at: Option<Instant>,
    /// Set once a failed chunk is logged, so it isn't logged every chunk.
    failing: bool,
}

impl Worker {
    fn run(mut self) {
        loop {
            match self.queue.next(POLL) {
                Next::Closed => {
                    self.stop();
                    return;
                }
                Next::Off => self.stop(),
                Next::Idle { min_volume } => {
                    self.start();
                    self.transcriber(min_volume);
                }
                Next::Chunk {
                    chunk,
                    gap,
                    min_volume,
                } => {
                    self.start();

                    // without a transcriber the chunk is dropped
                    if self.transcriber(min_volume).is_some() {
                        self.process(&chunk, gap);
                    }
                }
            }
        }
    }

    fn start(&mut self) {
        if !self.started {
            self.started = true;
            info!("Live transcription started for {}", self.camera);
            // start with an empty transcription
            self.transcription.publish(&self.camera, "");
        }
    }

    /// Drops the transcriber and clears the text once transcription stops.
    fn stop(&mut self) {
        if self.started {
            self.started = false;
            self.current = None;
            self.retry_at = None;
            self.queue.set_running(false);
            info!("Live transcription stopped for {}", self.camera);
            self.transcription.publish(&self.camera, "");
        }
    }

    /// The camera's transcriber, made from the current backend.
    fn transcriber(&mut self, min_volume: f64) -> Option<&mut Box<dyn Transcriber>> {
        let generation = self.transcription.generation();

        if self
            .current
            .as_ref()
            .is_some_and(|c| c.generation != generation || c.min_volume != min_volume)
        {
            debug!("{}: the transcription settings changed", self.camera);
            self.current = None;
            self.retry_at = None;
            self.queue.set_running(false);
        }

        if self.current.is_none() {
            if self.retry_at.is_some_and(|at| Instant::now() < at) {
                return None;
            }

            let (backend, generation) = self.transcription.backend()?;

            match backend.transcriber(&self.camera, min_volume) {
                Ok(transcriber) => {
                    self.current = Some(Current {
                        transcriber,
                        generation,
                        min_volume,
                    });
                    self.retry_at = None;
                    // what queued up while the backend loaded is stale, and
                    // the new transcriber has nothing it could be a gap in
                    self.queue.clear();
                    self.queue.set_running(true);
                }
                Err(e) => {
                    error!(
                        "{}: live transcription is unavailable, retrying in a minute: {e}",
                        self.camera
                    );
                    self.retry_at = Some(Instant::now() + RETRY_INTERVAL);
                    return None;
                }
            }
        }

        self.current.as_mut().map(|c| &mut c.transcriber)
    }

    fn process(&mut self, chunk: &[i16], gap: bool) {
        if gap && let Some(update) = self.current_mut().gap() {
            self.publish(update);
        }

        match self.current_mut().accept(chunk) {
            Ok(Some(update)) => {
                self.failing = false;
                self.publish(update);
            }
            Ok(None) => self.failing = false,
            Err(e) => {
                if !self.failing {
                    error!("{}: live transcription failed: {e}", self.camera);
                    self.failing = true;
                }
            }
        }
    }

    fn current_mut(&mut self) -> &mut Box<dyn Transcriber> {
        &mut self.current.as_mut().expect("a transcriber").transcriber
    }

    /// Publishes an update, and what the transcriber has after an endpoint.
    fn publish(&mut self, update: Update) {
        debug!(
            "{} transcribed '{}', endpoint: {}",
            self.camera, update.text, update.endpoint
        );
        self.transcription.publish(&self.camera, &update.text);

        if update.endpoint
            && let Some(text) = self.current_mut().reset()
        {
            self.transcription.publish(&self.camera, &text);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::{Receiver, Sender, channel};

    use super::*;

    #[derive(Debug, PartialEq)]
    enum Event {
        Accept(i16),
        Gap,
        Reset,
    }

    struct Fake {
        events: Arc<Mutex<Vec<Event>>>,
        /// Chunks whose first sample is in here make accept wait for a
        /// message on `release`.
        hold: Vec<i16>,
        entered: Sender<()>,
        release: Arc<Mutex<Receiver<()>>>,
        /// Text per chunk value, with whether it ends an utterance.
        updates: Vec<(i16, &'static str, bool)>,
        reset_text: Option<&'static str>,
    }

    impl Transcriber for Fake {
        fn accept(&mut self, chunk: &[i16]) -> Result<Option<Update>, String> {
            let value = chunk[0];
            lock(&self.events).push(Event::Accept(value));

            if self.hold.contains(&value) {
                self.entered.send(()).unwrap();
                lock(&self.release).recv().unwrap();
            }

            Ok(self
                .updates
                .iter()
                .find(|(v, _, _)| *v == value)
                .map(|(_, text, endpoint)| Update {
                    text: text.to_string(),
                    endpoint: *endpoint,
                }))
        }

        fn gap(&mut self) -> Option<Update> {
            lock(&self.events).push(Event::Gap);
            None
        }

        fn reset(&mut self) -> Option<String> {
            lock(&self.events).push(Event::Reset);
            self.reset_text.map(str::to_string)
        }
    }

    struct FakeBackend {
        make: Mutex<Option<Fake>>,
    }

    impl Backend for FakeBackend {
        fn transcriber(
            &self,
            _camera: &str,
            _min_volume: f64,
        ) -> Result<Box<dyn Transcriber>, String> {
            let fake = lock(&self.make).take().ok_or("one transcriber only")?;
            Ok(Box::new(fake))
        }
    }

    struct Harness {
        feeder: Feeder,
        events: Arc<Mutex<Vec<Event>>>,
        published: Arc<Mutex<Vec<String>>>,
        entered: Receiver<()>,
        release: Sender<()>,
    }

    fn harness(
        hold: Vec<i16>,
        updates: Vec<(i16, &'static str, bool)>,
        reset_text: Option<&'static str>,
    ) -> Harness {
        let events = Arc::new(Mutex::new(Vec::new()));
        let published = Arc::new(Mutex::new(Vec::new()));
        let (entered_tx, entered) = channel();
        let (release, release_rx) = channel();
        let fake = Fake {
            events: events.clone(),
            hold,
            entered: entered_tx,
            release: Arc::new(Mutex::new(release_rx)),
            updates,
            reset_text,
        };
        let backend: Arc<dyn Backend> = Arc::new(FakeBackend {
            make: Mutex::new(Some(fake)),
        });
        let log = published.clone();
        let publish: Publish = Arc::new(move |camera: &str, text: &str| {
            assert_eq!(camera, "front");
            lock(&log).push(text.to_string());
        });
        let config = TranscriptionConfig {
            backend: BackendKind::Zipformer,
            language: auto(),
            device: cpu(),
            model_dir: PathBuf::from("/nowhere"),
            enrichment_socket: None,
            genai: None,
        };
        let transcription = Arc::new(Transcription::with_loader(
            Arc::new(Runtime::new(None)),
            publish,
            Some(config),
            Box::new(move |_, _| Ok(backend.clone())),
        ));

        Harness {
            feeder: Feeder::new("front", transcription),
            events,
            published,
            entered,
            release,
        }
    }

    fn chunk(value: i16) -> Vec<i16> {
        vec![value; CHUNK_SAMPLES]
    }

    /// Waits for a condition the transcription thread brings about.
    fn eventually(what: &str, check: impl Fn() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(5);

        while !check() {
            assert!(Instant::now() < deadline, "timed out waiting for {what}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// Waits until the transcriber exists, so chunks aren't flushed as
    /// stale by its creation.
    fn wait_running(h: &Harness) {
        eventually("the transcriber", || h.feeder.queue.state().running);
    }

    #[test]
    fn the_queue_holds_thirty_seconds() {
        assert_eq!(QUEUE_CHUNKS, 30);
    }

    #[test]
    fn a_full_queue_drops_the_oldest_chunk_and_reports_a_gap() {
        let mut h = harness(vec![0], Vec::new(), None);
        h.feeder.set(true, 500.0);
        wait_running(&h);

        h.feeder.push(&chunk(0));
        h.entered
            .recv_timeout(Duration::from_secs(5))
            .expect("the first chunk");

        // the transcriber is busy with chunk 0; 1 is dropped for 31
        for value in 1..=31 {
            h.feeder.push(&chunk(value));
        }

        h.release.send(()).unwrap();
        eventually("every chunk", || lock(&h.events).len() == 32);

        let mut expected = vec![Event::Accept(0), Event::Gap];
        expected.extend((2..=31).map(Event::Accept));
        assert_eq!(*lock(&h.events), expected);
    }

    #[test]
    fn an_endpoint_resets_the_transcriber_and_publishes_what_it_returns() {
        let mut h = harness(
            Vec::new(),
            vec![(1, "hello", false), (2, "hello there", true)],
            Some("hello there. "),
        );
        h.feeder.set(true, 500.0);
        wait_running(&h);

        for value in 1..=3 {
            h.feeder.push(&chunk(value));
        }

        eventually("the chunks", || lock(&h.events).len() == 4);
        assert_eq!(
            *lock(&h.events),
            vec![
                Event::Accept(1),
                Event::Accept(2),
                Event::Reset,
                Event::Accept(3)
            ]
        );
        assert_eq!(
            *lock(&h.published),
            vec!["", "hello", "hello there", "hello there. "]
        );
    }

    #[test]
    fn starting_and_stopping_publish_empty_text() {
        let mut h = harness(Vec::new(), vec![(1, "hi", false)], None);

        // audio detection or the flag off: nothing starts
        h.feeder.set(false, 500.0);
        h.feeder.push(&chunk(1));
        assert!(!h.feeder.active());
        assert!(lock(&h.published).is_empty());

        h.feeder.set(true, 500.0);
        wait_running(&h);
        h.feeder.push(&chunk(1));
        eventually("the text", || lock(&h.published).len() == 2);

        h.feeder.set(false, 500.0);
        eventually("the stop", || lock(&h.published).len() == 3);
        assert_eq!(*lock(&h.published), vec!["", "hi", ""]);

        // the transcriber was dropped; the fake backend makes only one, so
        // a restart has none and publishes nothing but the start
        h.feeder.set(true, 500.0);
        eventually("the restart", || lock(&h.published).len() == 4);

        // the camera stopping ends transcription too
        let Harness {
            feeder, published, ..
        } = h;
        drop(feeder);
        eventually("the end", || lock(&published).len() == 5);
        assert_eq!(*lock(&published), vec!["", "hi", "", "", ""]);
    }

    #[test]
    fn nothing_transcribes_without_settings() {
        let mut h = harness(Vec::new(), Vec::new(), None);
        h.feeder.transcription.set_config(None);
        h.feeder.set(true, 500.0);

        assert!(!h.feeder.active());
        std::thread::sleep(Duration::from_millis(50));
        assert!(lock(&h.published).is_empty());
    }

    #[test]
    fn settings_carry_the_contracts_defaults() {
        let config: TranscriptionConfig = serde_json::from_str(
            r#"{"backend": "genai", "model_dir": "/config/model_cache",
                "genai": {"provider": "openai", "model": "whisper-1"}}"#,
        )
        .unwrap();

        assert_eq!(config.backend, BackendKind::Genai);
        assert_eq!(config.language, "auto");
        assert_eq!(config.device, "CPU");
        assert_eq!(config.enrichment_socket, None);
        let genai = config.genai.unwrap();
        assert_eq!(genai.timeout, 120.0);
        assert_eq!(genai.api_key, None);
    }
}
