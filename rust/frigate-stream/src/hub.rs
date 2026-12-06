//! Streams by name, each fed by one source connection and fanned out to every
//! consumer: detection, recording, audio and live viewers.
//!
//! A stream connects to its source when it gets its first consumer and drops
//! the connection a little after its last consumer leaves.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use tokio::runtime::Handle;
use tokio::sync::{broadcast, watch};
use tokio::task::JoinHandle;

use crate::config::Hwaccel;
use crate::media::{Frame, Kind, Tracks};
use crate::{debug, source};

/// How long a source stays connected after its last consumer leaves, so a
/// viewer switching pages doesn't make it reconnect.
const LINGER: Duration = Duration::from_secs(5);

/// Frames a consumer can fall behind before it loses some.
const CHANNEL_FRAMES: usize = 1024;

/// A GOP longer than this is not kept for new consumers, who wait for the
/// next key frame instead.
const MAX_GOP_BYTES: usize = 32 << 20;

/// Settings the sources of every stream share.
pub struct Context {
    pub runtime: Handle,
    pub ffmpeg_path: String,
    pub ffmpeg_hardware: Hwaccel,
    /// Port of this server's RTSP listener, which ffmpeg sources publish to.
    pub rtsp_port: Option<u16>,
    /// Credentials of the RTSP server, for ffmpeg reading other streams.
    pub rtsp_auth: Option<(String, String)>,
    pub retry_interval: Duration,
    /// Sources waiting for their ffmpeg child to publish, by path.
    pub publishers: Mutex<HashMap<String, tokio::sync::mpsc::Sender<crate::rtsp::Publish>>>,
    next_session: AtomicU64,
    next_consumer: AtomicU64,
}

impl Context {
    pub fn new(
        runtime: Handle,
        ffmpeg_path: String,
        ffmpeg_hardware: Hwaccel,
        rtsp_port: Option<u16>,
        rtsp_auth: Option<(String, String)>,
        retry_interval: Duration,
    ) -> Self {
        Self {
            runtime,
            ffmpeg_path,
            ffmpeg_hardware,
            rtsp_port,
            rtsp_auth,
            retry_interval,
            publishers: Mutex::new(HashMap::new()),
            next_session: AtomicU64::new(1),
            next_consumer: AtomicU64::new(1),
        }
    }

    pub fn new_session(&self) -> u64 {
        self.next_session.fetch_add(1, Ordering::Relaxed)
    }
}

pub struct Hub {
    pub ctx: Arc<Context>,
    streams: Mutex<BTreeMap<String, Arc<Stream>>>,
}

impl Hub {
    pub fn new(ctx: Arc<Context>) -> Self {
        Self {
            ctx,
            streams: Mutex::new(BTreeMap::new()),
        }
    }

    pub fn get(&self, name: &str) -> Option<Arc<Stream>> {
        lock(&self.streams).get(name).cloned()
    }

    pub fn list(&self) -> Vec<Arc<Stream>> {
        lock(&self.streams).values().cloned().collect()
    }

    /// A stream viewers may watch: not one of Frigate's internal streams.
    pub fn get_public(&self, name: &str) -> Option<Arc<Stream>> {
        if is_internal(name) {
            return None;
        }

        self.get(name)
    }

    pub fn list_public(&self) -> Vec<Arc<Stream>> {
        self.list()
            .into_iter()
            .filter(|s| !is_internal(&s.name))
            .collect()
    }

    /// Adds a stream or changes its sources, which reconnects it.
    pub fn set(&self, name: &str, sources: Vec<String>) -> Arc<Stream> {
        let mut streams = lock(&self.streams);

        if let Some(stream) = streams.get(name) {
            stream.set_sources(sources);
            return stream.clone();
        }

        let stream = Arc::new(Stream::new(name, sources, self.ctx.clone()));
        streams.insert(name.to_string(), stream.clone());
        stream
    }

    /// Removes a stream. Its consumers are told it closed.
    pub fn remove(&self, name: &str) -> bool {
        let removed = lock(&self.streams).remove(name);

        match removed {
            Some(stream) => {
                stream.close();
                true
            }
            None => false,
        }
    }
}

/// What the stream's consumers and the API see of its source.
#[derive(Default)]
pub struct SourceStatus {
    pub online: bool,
    /// The source the stream is connected to or trying.
    pub url: String,
    /// When the source connected again after its first connection, over
    /// the last hour.
    pub reconnects: VecDeque<Instant>,
    connected_before: bool,
    /// Times a source connected, ever.
    connections: u64,
    pub last_error: Option<String>,
}

impl SourceStatus {
    fn prune_reconnects(&mut self) {
        while self
            .reconnects
            .front()
            .is_some_and(|t| t.elapsed() > Duration::from_secs(3600))
        {
            self.reconnects.pop_front();
        }
    }

    /// Reconnects over the last hour.
    pub fn reconnects_last_hour(&mut self) -> usize {
        self.prune_reconnects();
        self.reconnects.len()
    }
}

struct State {
    sources: Vec<String>,
    tracks: Option<Arc<Tracks>>,
    /// Frames since the last video key frame, for consumers that join.
    gop: Vec<Arc<Frame>>,
    gop_bytes: usize,
    consumers: BTreeMap<u64, String>,
    producer: Option<JoinHandle<()>>,
    stopper: Option<JoinHandle<()>>,
    status: SourceStatus,
}

pub struct Stream {
    pub name: String,
    ctx: Arc<Context>,
    state: Mutex<State>,
    tx: broadcast::Sender<Arc<Frame>>,
    closed: watch::Sender<bool>,
    /// Bytes of media received, for bitrate.
    pub bytes: AtomicU64,
}

impl Stream {
    fn new(name: &str, sources: Vec<String>, ctx: Arc<Context>) -> Self {
        Self {
            name: name.to_string(),
            ctx,
            state: Mutex::new(State {
                sources,
                tracks: None,
                gop: Vec::new(),
                gop_bytes: 0,
                consumers: BTreeMap::new(),
                producer: None,
                stopper: None,
                status: SourceStatus::default(),
            }),
            tx: broadcast::channel(CHANNEL_FRAMES).0,
            closed: watch::channel(false).0,
            bytes: AtomicU64::new(0),
        }
    }

    pub fn ctx(&self) -> &Arc<Context> {
        &self.ctx
    }

    pub fn sources(&self) -> Vec<String> {
        lock(&self.state).sources.clone()
    }

    pub fn tracks(&self) -> Option<Arc<Tracks>> {
        lock(&self.state).tracks.clone()
    }

    pub fn consumers(&self) -> Vec<String> {
        lock(&self.state).consumers.values().cloned().collect()
    }

    pub fn with_status<T>(&self, f: impl FnOnce(&mut SourceStatus) -> T) -> T {
        f(&mut lock(&self.state).status)
    }

    fn set_sources(self: &Arc<Self>, sources: Vec<String>) {
        let mut state = lock(&self.state);

        if state.sources == sources {
            return;
        }

        state.sources = sources;

        // reconnect to the new source
        if let Some(producer) = state.producer.take() {
            producer.abort();
            Self::reset(&mut state);
            state.producer = Some(self.spawn_producer());
        }
    }

    /// Drops the source connection and makes a new one, for a source that
    /// sends something its consumers can't use.
    pub fn reconnect(self: &Arc<Self>) {
        let mut state = lock(&self.state);

        if let Some(producer) = state.producer.take() {
            producer.abort();
            Self::reset(&mut state);
            state.producer = Some(self.spawn_producer());
        }
    }

    fn close(&self) {
        let mut state = lock(&self.state);

        if let Some(producer) = state.producer.take() {
            producer.abort();
        }

        Self::reset(&mut state);
        self.closed.send_replace(true);
    }

    fn reset(state: &mut State) {
        state.tracks = None;
        state.gop.clear();
        state.gop_bytes = 0;
        state.status.online = false;
    }

    fn spawn_producer(self: &Arc<Self>) -> JoinHandle<()> {
        let stream = self.clone();
        self.ctx.runtime.spawn(source::run(stream))
    }

    /// Joins the stream as a consumer, which connects its source if this is
    /// the first. `label` describes the consumer in the API.
    pub fn subscribe(self: &Arc<Self>, label: &str) -> Subscription {
        let id = self.ctx.next_consumer.fetch_add(1, Ordering::Relaxed);
        let mut state = lock(&self.state);

        state.consumers.insert(id, label.to_string());

        if let Some(stopper) = state.stopper.take() {
            stopper.abort();
        }

        if state.producer.is_none() && !*self.closed.borrow() {
            debug!("Connecting {} for {label}", self.name);
            state.producer = Some(self.spawn_producer());
        }

        Subscription {
            backlog: state.gop.iter().cloned().collect(),
            rx: self.tx.subscribe(),
            closed: self.closed.subscribe(),
            guard: ConsumerGuard {
                stream: self.clone(),
                id,
            },
            max_delay: None,
        }
    }

    fn unsubscribe(self: &Arc<Self>, id: u64) {
        let mut state = lock(&self.state);
        state.consumers.remove(&id);

        if !state.consumers.is_empty() || state.producer.is_none() {
            return;
        }

        let stream = self.clone();
        state.stopper = Some(self.ctx.runtime.spawn(async move {
            tokio::time::sleep(LINGER).await;
            let mut state = lock(&stream.state);

            if state.consumers.is_empty() {
                debug!("Disconnecting {}, which has no consumers", stream.name);

                if let Some(producer) = state.producer.take() {
                    producer.abort();
                }

                Stream::reset(&mut state);
            }

            state.stopper = None;
        }));
    }

    /// How many times a source connected, to tell a source that never
    /// connected from one that ran and ended.
    pub fn connections(&self) -> u64 {
        lock(&self.state).status.connections
    }

    /// Called by the source when it connected and knows its tracks.
    pub fn connected(&self, url: &str, tracks: Arc<Tracks>) {
        let mut state = lock(&self.state);
        state.tracks = Some(tracks);
        state.gop.clear();
        state.gop_bytes = 0;
        state.status.online = true;
        state.status.url = url.to_string();
        state.status.last_error = None;
        if state.status.connected_before {
            state.status.reconnects.push_back(Instant::now());
        }

        state.status.connected_before = true;
        state.status.connections += 1;
        state.status.prune_reconnects();
    }

    /// Called by the source when its connection failed or ended.
    pub fn disconnected(&self, url: &str, error: Option<String>) {
        let mut state = lock(&self.state);
        state.status.online = false;
        state.status.url = url.to_string();
        state.status.last_error = error;
        state.gop.clear();
        state.gop_bytes = 0;
    }

    /// Hands a frame from the source to every consumer.
    pub fn publish(&self, frame: Frame) {
        self.bytes
            .fetch_add(frame.data.len() as u64, Ordering::Relaxed);
        let frame = Arc::new(frame);
        let mut state = lock(&self.state);

        if !Arc::ptr_eq(
            state.tracks.as_ref().unwrap_or(&frame.tracks),
            &frame.tracks,
        ) {
            state.tracks = Some(frame.tracks.clone());
        }

        // Audio only streams keep no backlog: a consumer can start anywhere.
        // Otherwise the backlog starts at a key frame, and a GOP too long to
        // keep leaves it empty until the next one.
        if frame.tracks.video.is_some() {
            if frame.kind == Kind::Video && frame.key {
                state.gop.clear();
                state.gop_bytes = 0;
                state.gop.push(frame.clone());
                state.gop_bytes = frame.data.len();
            } else if !state.gop.is_empty() {
                if state.gop_bytes + frame.data.len() <= MAX_GOP_BYTES {
                    state.gop_bytes += frame.data.len();
                    state.gop.push(frame.clone());
                } else {
                    state.gop.clear();
                    state.gop_bytes = 0;
                }
            }
        }

        // only fails when nobody listens
        let _ = self.tx.send(frame);
    }
}

pub enum RecvError {
    /// The consumer fell behind and frames were dropped. A video consumer
    /// should wait for the next key frame.
    Lagged(u64),
    /// The stream was removed.
    Closed,
}

pub struct Subscription {
    backlog: VecDeque<Arc<Frame>>,
    rx: broadcast::Receiver<Arc<Frame>>,
    closed: watch::Receiver<bool>,
    guard: ConsumerGuard,
    /// For viewers: how long a frame may wait for them before they are told
    /// they lag, so a slow link drops to the next key frame instead of
    /// building up delay.
    max_delay: Option<f64>,
}

impl Subscription {
    pub fn stream(&self) -> &Arc<Stream> {
        &self.guard.stream
    }

    /// Makes this a live viewer's subscription: frames that waited longer
    /// than `max_delay` for it come back as lagging. The key frames it
    /// starts with are older by design and always delivered.
    pub fn live(mut self, max_delay: Duration) -> Self {
        self.max_delay = Some(max_delay.as_secs_f64());
        self
    }

    pub async fn recv(&mut self) -> Result<Arc<Frame>, RecvError> {
        if let Some(frame) = self.backlog.pop_front() {
            return Ok(frame);
        }

        if *self.closed.borrow() {
            return Err(RecvError::Closed);
        }

        tokio::select! {
            result = self.rx.recv() => match result {
                Ok(frame) if self
                    .max_delay
                    .is_some_and(|max| crate::media::unix_now() - frame.wall > max) =>
                {
                    Err(RecvError::Lagged(1))
                }
                Ok(frame) => Ok(frame),
                Err(broadcast::error::RecvError::Lagged(n)) => Err(RecvError::Lagged(n)),
                Err(broadcast::error::RecvError::Closed) => Err(RecvError::Closed),
            },
            _ = self.closed.wait_for(|closed| *closed) => Err(RecvError::Closed),
        }
    }

    /// Waits for the source to connect and returns its tracks. The frame
    /// that showed them is kept for the next `recv`.
    pub async fn wait_tracks(&mut self, timeout: Duration) -> Option<Arc<Tracks>> {
        if let Some(frame) = self.backlog.front() {
            return Some(frame.tracks.clone());
        }

        loop {
            match tokio::time::timeout(timeout, self.recv()).await {
                Ok(Ok(frame)) => {
                    let tracks = frame.tracks.clone();
                    self.backlog.push_front(frame);
                    return Some(tracks);
                }
                Ok(Err(RecvError::Lagged(_))) => continue,
                _ => return None,
            }
        }
    }

    /// Waits up to `timeout` for a frame, from a thread outside the runtime.
    pub fn recv_blocking(&mut self, timeout: Duration) -> Option<Result<Arc<Frame>, RecvError>> {
        let runtime = self.guard.stream.ctx.runtime.clone();
        // the timer is made inside the runtime: these are plain threads
        runtime
            .block_on(async { tokio::time::timeout(timeout, self.recv()).await })
            .ok()
    }
}

struct ConsumerGuard {
    stream: Arc<Stream>,
    id: u64,
}

impl Drop for ConsumerGuard {
    fn drop(&mut self) {
        self.stream.unsubscribe(self.id);
    }
}

/// How far a live viewer may fall behind the camera before it skips ahead.
pub const VIEWER_MAX_DELAY: Duration = Duration::from_secs(2);

/// Streams Frigate makes for camera inputs that aren't restreams. Their
/// sources hold the camera's credentials, so they are neither listed nor
/// served to viewers, and the API can't change them.
pub const INTERNAL_PREFIX: &str = "_frigate_";

pub fn is_internal(name: &str) -> bool {
    name.starts_with(INTERNAL_PREFIX)
}

/// Locks a mutex, ignoring poisoning: the data is plain bookkeeping that
/// stays consistent when a holder panics.
pub fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}
