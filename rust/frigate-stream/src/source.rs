//! Connects a stream to its sources and publishes what they send.
//!
//! `rtsp://` sources are read here with retina. Everything else runs in an
//! ffmpeg child that publishes RTSP back to this server, as go2rtc's
//! `ffmpeg:` and `exec:` sources do.

mod timing;

use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime};

use futures::StreamExt;
use retina::client::{
    Credentials, InitialTimestampPolicy, PlayOptions, ReceiverReportPolicy, Session,
    SessionOptions, SetupOptions, TeardownPolicy, Transport,
};
use retina::codec::{CodecItem, FrameFormat, ParametersRef};

use crate::convert::AudioConversion;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::sync::mpsc;
use url::Url;

use crate::config::Hwaccel;
use crate::hub::{Context, Stream, lock};
use crate::media::{Codec, Frame, Kind, Track, Tracks};
use crate::rtsp::{PUBLISH_PREFIX, Publish};
use crate::timeline::PtsSanitizer;
use crate::{debug, info, warning};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(20);
const UDP_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const READ_TIMEOUT: Duration = Duration::from_secs(10);

/// Reconnects a source whose video stalls while its audio keeps flowing.
struct VideoWatch {
    last: Instant,
}

impl VideoWatch {
    fn new() -> Self {
        Self {
            last: Instant::now(),
        }
    }

    fn saw(&mut self, kind: Kind, has_video: bool, limit: Duration) -> Result<(), String> {
        if kind == Kind::Video {
            self.last = Instant::now();
        } else if has_video && self.last.elapsed() > limit {
            return Err(format!("no video in {} seconds", limit.as_secs()));
        }

        Ok(())
    }
}

/// Tracks absolute deadlines for receiving usable media so RTCP traffic or
/// incomplete startup packets cannot keep a stalled RTSP session alive.
struct MediaWatch {
    has_video: bool,
    connected: bool,
    connect_timeout: Duration,
    read_timeout: Duration,
    connect_deadline: Instant,
    last_media: Instant,
    last_video: Instant,
}

impl MediaWatch {
    fn new(
        has_video: bool,
        connect_timeout: Duration,
        read_timeout: Duration,
        now: Instant,
    ) -> Self {
        Self {
            has_video,
            connected: false,
            connect_timeout,
            read_timeout,
            connect_deadline: now + connect_timeout,
            last_media: now,
            last_video: now,
        }
    }

    fn next_wait(&self, now: Instant) -> Result<Duration, String> {
        if !self.connected {
            return self
                .connect_deadline
                .checked_duration_since(now)
                .filter(|d| !d.is_zero())
                .ok_or_else(|| format!("no data in {} seconds", self.connect_timeout.as_secs()));
        }

        let deadline = if self.has_video {
            self.last_video + self.read_timeout
        } else {
            self.last_media + self.read_timeout
        };

        deadline
            .checked_duration_since(now)
            .filter(|d| !d.is_zero())
            .ok_or_else(|| self.timeout_error(now))
    }

    fn on_timeout(&self, now: Instant) -> String {
        self.timeout_error(now)
    }

    fn timeout_error(&self, now: Instant) -> String {
        if !self.connected {
            format!("no data in {} seconds", self.connect_timeout.as_secs())
        } else if self.has_video
            && now.saturating_duration_since(self.last_media) < self.read_timeout
        {
            format!("no video in {} seconds", self.read_timeout.as_secs())
        } else {
            format!("no data in {} seconds", self.read_timeout.as_secs())
        }
    }

    fn saw_media(&mut self, kind: Kind, now: Instant) -> Result<(), String> {
        self.last_media = now;
        if kind == Kind::Video {
            self.last_video = now;
        } else if self.connected
            && self.has_video
            && now.saturating_duration_since(self.last_video) >= self.read_timeout
        {
            return Err(format!(
                "no video in {} seconds",
                self.read_timeout.as_secs()
            ));
        }
        Ok(())
    }

    fn mark_connected(&mut self, now: Instant) {
        self.connected = true;
        self.last_media = now;
        self.last_video = now;
    }
}

/// The source of the Birdseye restream, which the outputs publish into.
pub const BIRDSEYE_SOURCE: &str = "birdseye:";

#[derive(Debug, PartialEq)]
pub enum Source {
    Rtsp {
        url: String,
        transport: Option<RtspTransport>,
    },
    Ffmpeg(FfmpegSource),
    /// A command that publishes RTSP to `{output}`.
    Exec(String),
    Birdseye,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RtspTransport {
    Tcp,
    Udp,
}

#[derive(Debug, Default, PartialEq)]
pub struct FfmpegSource {
    pub input: String,
    /// None copies the video.
    pub video: Option<String>,
    /// None copies the audio.
    pub audio: Option<String>,
    pub drop_video: bool,
    pub drop_audio: bool,
    pub hardware: Option<Option<String>>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub transport: Option<RtspTransport>,
    pub raw: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeAudio {
    Copy,
    Drop,
    Convert(Codec),
}

impl FfmpegSource {
    /// The RTSP URL and audio handling when the server can read this source
    /// itself: the video is copied, and the audio copied, dropped or turned
    /// into AAC or Opus. ffmpeg would only relay it, and a relay that
    /// re-encodes the audio builds up delay when the camera's audio clock
    /// drifts (see [`crate::convert`]).
    pub fn native(&self) -> Option<(&str, NativeAudio)> {
        let copies_video = self.video.is_none() && !self.drop_video;
        let plain = self.hardware.is_none()
            && self.width.is_none()
            && self.height.is_none()
            && self.raw.is_empty();

        if !self.input.starts_with("rtsp://") || !copies_video || !plain {
            return None;
        }

        let audio = match (self.drop_audio, self.audio.as_deref()) {
            (true, _) => NativeAudio::Drop,
            (false, None) => NativeAudio::Copy,
            (false, Some("aac")) => NativeAudio::Convert(Codec::Aac),
            (false, Some("opus")) => NativeAudio::Convert(Codec::Opus),
            _ => return None,
        };

        Some((&self.input, audio))
    }
}

/// go2rtc's source syntax: the source, then `#key=value` options.
pub fn parse(source: &str) -> Source {
    if let Some(command) = source.strip_prefix("exec:") {
        return Source::Exec(command.to_string());
    }

    if source == BIRDSEYE_SOURCE {
        return Source::Birdseye;
    }

    let (target, options) = match source.split_once('#') {
        Some((target, options)) => (target, options),
        None => (source, ""),
    };
    let options: Vec<(&str, &str)> = options
        .split('#')
        .filter(|o| !o.is_empty())
        .map(|o| o.split_once('=').unwrap_or((o, "")))
        .collect();

    if let Some(input) = target.strip_prefix("ffmpeg:") {
        let mut ffmpeg = FfmpegSource {
            input: input.to_string(),
            ..Default::default()
        };
        let mut video_set = false;
        let mut audio_set = false;

        for (key, value) in options {
            match key {
                "video" => {
                    video_set = true;
                    ffmpeg.video = (value != "copy").then(|| value.to_string());
                }
                "audio" if !audio_set => {
                    audio_set = true;
                    ffmpeg.audio = (value != "copy").then(|| value.to_string());
                }
                "hardware" => {
                    ffmpeg.hardware = Some((!value.is_empty()).then(|| value.to_string()))
                }
                "width" => ffmpeg.width = value.parse().ok(),
                "height" => ffmpeg.height = value.parse().ok(),
                "transport" => {
                    ffmpeg.transport = match value {
                        "udp" => Some(RtspTransport::Udp),
                        "tcp" => Some(RtspTransport::Tcp),
                        _ => None,
                    };
                }
                // go2rtc splits a raw value on spaces: #raw=-vf transpose=1
                "raw" => ffmpeg.raw.extend(split_command(value)),
                _ => {}
            }
        }

        // naming only one kind leaves the other out, as in go2rtc
        ffmpeg.drop_video = audio_set && !video_set;
        ffmpeg.drop_audio = video_set && !audio_set;
        return Source::Ffmpeg(ffmpeg);
    }

    if target.starts_with("rtsp://") {
        let transport = match options.iter().find(|(k, _)| *k == "transport") {
            Some((_, "udp")) => Some(RtspTransport::Udp),
            Some((_, "tcp")) => Some(RtspTransport::Tcp),
            _ => None,
        };
        return Source::Rtsp {
            url: target.to_string(),
            transport,
        };
    }

    Source::Ffmpeg(FfmpegSource {
        input: target.replacen("rtspx://", "rtsps://", 1),
        ..Default::default()
    })
}

/// Text with the password of every URL in it hidden, for logs: a source,
/// an ffmpeg command line or ffmpeg's own error output.
pub fn masked(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;

    while let Some(scheme_end) = rest.find("://") {
        let (head, tail) = rest.split_at(scheme_end + 3);
        out.push_str(head);

        // the URL ends at whitespace or a quote; a password may hold '/',
        // '?' or '#', so the user info runs to the URL's last '@'
        let url_end = tail
            .find(|c: char| c.is_whitespace() || matches!(c, '\'' | '"'))
            .unwrap_or(tail.len());
        let url = &tail[..url_end];

        match url.rfind('@') {
            Some(at) => {
                let user = url[..at].split(':').next().unwrap_or_default();
                out.push_str(user);
                out.push_str(":*");
                out.push_str(&url[at..]);
            }
            None => out.push_str(url),
        }

        rest = &tail[url_end..];
    }

    out.push_str(rest);
    out
}

/// A native session that fails within this long of starting counts toward
/// falling back to ffmpeg: some cameras connect fine and then send what the
/// RTSP client rejects, such as timestamps that run backward.
const NATIVE_SHORT_SESSION: Duration = Duration::from_secs(30);
const NATIVE_SHORT_FAILURES: u32 = 3;

/// A session the camera fell behind in is replaced at most this often, so a
/// camera whose reports drift on their own can't keep interrupting it.
const BEHIND_COOLDOWN: Duration = Duration::from_secs(60);

/// Nor is it replaced while the camera sees motion, unless the delay is already
/// severe enough that waiting for quiet would leave live view and detection stale.
const BEHIND_MOTION_HOLD: Duration = Duration::from_secs(10);
const SEVERE_BEHIND_SECS: f64 = 1.5;

/// If an unspecified-transport RTSP source repeatedly queues video over TCP
/// within this window, try UDP so the camera's TCP send queue cannot hold old
/// frames behind live. Falls back to TCP immediately if UDP does not deliver.
const TCP_BEHIND_UDP_WINDOW: Duration = Duration::from_secs(1800);
const TCP_BEHIND_UDP_COUNT: usize = 2;

const AUDIO_CONVERSION_QUEUE: usize = 64;

#[derive(Debug, PartialEq)]
enum SourceEnd {
    Ended,
    /// The camera queued video behind its own sender reports; replace the
    /// connection immediately without waiting `retry_interval` or failing over
    /// to another source.
    Behind(f64),
    /// An automatically promoted UDP attempt did not work; retry on TCP at once.
    UdpFallback(String),
}

fn choose_transport(
    explicit: Option<RtspTransport>,
    source: &str,
    prefer_udp: &std::collections::HashSet<String>,
    udp_failed: &std::collections::HashSet<String>,
) -> (RtspTransport, bool) {
    match explicit {
        Some(t) => (t, false),
        None if prefer_udp.contains(source) && !udp_failed.contains(source) => {
            (RtspTransport::Udp, true)
        }
        None => (RtspTransport::Tcp, false),
    }
}

fn record_tcp_behind(
    source: &str,
    explicit: Option<RtspTransport>,
    transport: RtspTransport,
    behind_events: &mut std::collections::HashMap<String, Vec<Instant>>,
    prefer_udp: &mut std::collections::HashSet<String>,
    udp_failed: &std::collections::HashSet<String>,
) -> bool {
    if explicit.is_some() || transport != RtspTransport::Tcp || udp_failed.contains(source) {
        return false;
    }
    let now = Instant::now();
    let events = behind_events.entry(source.to_string()).or_default();
    events.retain(|at| now.duration_since(*at) <= TCP_BEHIND_UDP_WINDOW);
    events.push(now);
    if events.len() >= TCP_BEHIND_UDP_COUNT {
        events.clear();
        prefer_udp.insert(source.to_string());
        return true;
    }
    false
}

fn maybe_udp_fallback(
    auto_udp: bool,
    source: &str,
    connected: bool,
    elapsed: Duration,
    result: &mut Result<SourceEnd, String>,
    prefer_udp: &mut std::collections::HashSet<String>,
    udp_failed: &mut std::collections::HashSet<String>,
) -> bool {
    if !auto_udp || (connected && elapsed >= NATIVE_SHORT_SESSION) {
        return false;
    }

    let reason = match result {
        Err(e) => e.clone(),
        Ok(SourceEnd::Ended) if !connected => "stream closed before sending media".to_string(),
        Ok(SourceEnd::Ended) => "stream closed shortly after connecting".to_string(),
        Ok(SourceEnd::Behind(_) | SourceEnd::UdpFallback(_)) => return false,
    };

    prefer_udp.remove(source);
    udp_failed.insert(source.to_string());
    *result = Ok(SourceEnd::UdpFallback(reason));
    true
}

pub async fn run(stream: Arc<Stream>) {
    let mut ffmpeg_only = std::collections::HashSet::new();
    let mut short_failures = std::collections::HashMap::<String, u32>::new();
    let mut behind_events = std::collections::HashMap::<String, Vec<Instant>>::new();
    let mut prefer_udp = std::collections::HashSet::<String>::new();
    let mut udp_failed = std::collections::HashSet::<String>::new();
    let mut behind_at = None;

    loop {
        for source in stream.sources() {
            let shown = masked(&source);

            loop {
                debug!("Connecting {} to {shown}", stream.name);

                let (result, explicit_transport, used_transport) = match parse(&source) {
                    Source::Rtsp { url, transport } => {
                        let (chosen, auto_udp) =
                            choose_transport(transport, &source, &prefer_udp, &udp_failed);
                        let before = stream.connections();
                        let started = Instant::now();
                        let mut res = read_rtsp(
                            &stream,
                            &url,
                            chosen,
                            auto_udp,
                            NativeAudio::Copy,
                            &mut behind_at,
                        )
                        .await;
                        maybe_udp_fallback(
                            auto_udp,
                            &source,
                            stream.connections() > before,
                            started.elapsed(),
                            &mut res,
                            &mut prefer_udp,
                            &mut udp_failed,
                        );
                        (res, transport, chosen)
                    }
                    Source::Ffmpeg(ffmpeg) => {
                        let explicit = ffmpeg.transport;
                        let (chosen, auto_udp) =
                            choose_transport(explicit, &source, &prefer_udp, &udp_failed);
                        let native = ffmpeg.native().filter(|_| !ffmpeg_only.contains(&source));
                        let mut result = Err(String::new());
                        // a native session that ran and then ended is retried
                        // natively; one that never connected falls back now
                        let mut fall_back = native.is_none();

                        if let Some((url, audio)) = native {
                            let before = stream.connections();
                            let started = Instant::now();
                            result =
                                read_rtsp(&stream, url, chosen, auto_udp, audio, &mut behind_at)
                                    .await;

                            if !maybe_udp_fallback(
                                auto_udp,
                                &source,
                                stream.connections() > before,
                                started.elapsed(),
                                &mut result,
                                &mut prefer_udp,
                                &mut udp_failed,
                            ) {
                                let failures = short_failures.entry(source.clone()).or_default();

                                if result.is_err() && started.elapsed() < NATIVE_SHORT_SESSION {
                                    *failures += 1;
                                } else {
                                    *failures = 0;
                                }

                                if let Err(e) = &result
                                    && (stream.connections() == before
                                        || *failures >= NATIVE_SHORT_FAILURES)
                                {
                                    debug!(
                                        "{}: reading {shown} directly failed ({}); trying ffmpeg",
                                        stream.name,
                                        masked(e)
                                    );
                                    fall_back = true;
                                }
                            }
                        }

                        if fall_back {
                            let before = stream.connections();
                            let ctx = stream.ctx().clone();
                            result = match ffmpeg_command(&ctx, &ffmpeg) {
                                Ok(args) => {
                                    read_child(&stream, args).await.map(|()| SourceEnd::Ended)
                                }
                                Err(e) => Err(e),
                            };

                            if native.is_some() && stream.connections() > before {
                                short_failures.remove(&source);
                                info!("{}: {shown} works only through ffmpeg", stream.name);
                                ffmpeg_only.insert(source.clone());
                            }
                        }

                        (result, explicit, chosen)
                    }
                    Source::Exec(command) => (
                        read_child(&stream, split_command(&command))
                            .await
                            .map(|()| SourceEnd::Ended),
                        None,
                        RtspTransport::Tcp,
                    ),
                    Source::Birdseye => {
                        // the outputs encode Birdseye into this stream while this
                        // runs, which is while it has consumers
                        let _demand = crate::output::birdseye::RestreamDemand::join();
                        std::future::pending::<()>().await;
                        (Ok(SourceEnd::Ended), None, RtspTransport::Tcp)
                    }
                };

                match result {
                    Ok(SourceEnd::Behind(behind)) => {
                        let reason = format!(
                            "the camera sent video {behind:.1} s later than when it connected"
                        );
                        if record_tcp_behind(
                            &source,
                            explicit_transport,
                            used_transport,
                            &mut behind_events,
                            &mut prefer_udp,
                            &udp_failed,
                        ) {
                            warning!(
                                "{}: {shown}: {reason}; switching to UDP to avoid TCP queueing",
                                stream.name
                            );
                        } else {
                            warning!("{}: {shown}: {reason}; reconnecting", stream.name);
                        }
                        stream.disconnected(&shown, Some(reason));
                        continue;
                    }
                    Ok(SourceEnd::UdpFallback(reason)) => {
                        let reason = masked(&reason);
                        info!(
                            "{}: {shown} did not work over UDP ({reason}); returning to TCP",
                            stream.name
                        );
                        stream.disconnected(&shown, Some(reason));
                        continue;
                    }
                    Ok(SourceEnd::Ended) => {
                        info!("{}: {shown} ended its stream", stream.name);
                        stream.disconnected(&shown, None);
                        break;
                    }
                    Err(e) => {
                        let e = masked(&e);
                        warning!("{}: {shown} failed: {e}", stream.name);
                        stream.disconnected(&shown, Some(e));
                        break;
                    }
                }
            }
        }

        tokio::time::sleep(stream.ctx().retry_interval).await;
    }
}

struct AudioWork {
    tracks: Arc<Tracks>,
    pts: i64,
    wall: f64,
    data: Vec<u8>,
}

struct AudioConverter {
    tx: std::sync::mpsc::SyncSender<AudioWork>,
    cancelled: Arc<AtomicBool>,
}

impl AudioConverter {
    fn try_send(&self, work: AudioWork) -> Result<(), std::sync::mpsc::TrySendError<AudioWork>> {
        self.tx.try_send(work)
    }
}

impl Drop for AudioConverter {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
    }
}

fn spawn_audio_converter(stream: Arc<Stream>, mut conversion: AudioConversion) -> AudioConverter {
    let (tx, rx) = std::sync::mpsc::sync_channel::<AudioWork>(AUDIO_CONVERSION_QUEUE);
    let cancelled = Arc::new(AtomicBool::new(false));
    let worker_cancelled = cancelled.clone();
    let name = format!("audio-{}", stream.name);
    let _ = std::thread::Builder::new().name(name).spawn(move || {
        while let Ok(work) = rx.recv() {
            if worker_cancelled.load(Ordering::Acquire) {
                break;
            }
            match conversion.convert(work.pts, &work.data) {
                Ok(converted) => {
                    for (pts, packet) in converted {
                        if worker_cancelled.load(Ordering::Acquire) {
                            return;
                        }
                        if !stream.publish_session(Frame {
                            tracks: work.tracks.clone(),
                            kind: Kind::Audio,
                            pts,
                            cts: 0,
                            key: true,
                            data: packet.into(),
                            wall: work.wall,
                        }) {
                            return;
                        }
                    }
                }
                Err(e) => {
                    debug!("{}: skipped unconvertible audio: {e}", stream.name);
                }
            }
        }
    });
    AudioConverter { tx, cancelled }
}

async fn read_rtsp(
    stream: &Arc<Stream>,
    source: &str,
    transport: RtspTransport,
    auto_udp: bool,
    audio_mode: NativeAudio,
    behind_at: &mut Option<Instant>,
) -> Result<SourceEnd, String> {
    let shown = masked(source);
    let mut url = Url::parse(source).map_err(|e| format!("invalid URL: {e}"))?;
    let creds = (!url.username().is_empty()).then(|| Credentials {
        username: decode(url.username()),
        password: decode(url.password().unwrap_or_default()),
    });
    let _ = url.set_username("");
    let _ = url.set_password(None);

    let connect_timeout = if auto_udp {
        UDP_CONNECT_TIMEOUT
    } else {
        CONNECT_TIMEOUT
    };
    let options = SessionOptions::default()
        .creds(creds)
        .user_agent("Frigate".into())
        .receiver_reports(ReceiverReportPolicy::Always)
        .teardown(TeardownPolicy::Auto);
    let mut session = tokio::time::timeout(connect_timeout, Session::describe(url, options))
        .await
        .map_err(|_| "timed out connecting".to_string())?
        .map_err(|e| e.to_string())?;

    let supported = |media: &str, encoding: &str| Codec::from_encoding(media, encoding);
    let video = session
        .streams()
        .iter()
        .position(|s| supported(s.media(), s.encoding_name()).is_some_and(Codec::is_video));
    let audio = session
        .streams()
        .iter()
        .position(|s| s.media() == "audio" && supported(s.media(), s.encoding_name()).is_some())
        .filter(|_| audio_mode != NativeAudio::Drop);

    if video.is_none() && audio.is_none() {
        let found: Vec<String> = session
            .streams()
            .iter()
            .map(|s| format!("{}/{}", s.media(), s.encoding_name()))
            .collect();
        return Err(format!(
            "no H.264, H.265, AAC, Opus or G.711 media (found {}); use an ffmpeg: source to transcode it",
            found.join(", ")
        ));
    }

    let transport = match transport {
        RtspTransport::Tcp => Transport::Tcp(Default::default()),
        RtspTransport::Udp => Transport::Udp(Default::default()),
    };

    for index in video.iter().chain(audio.iter()) {
        tokio::time::timeout(
            connect_timeout,
            session.setup(
                *index,
                SetupOptions::default()
                    .transport(transport.clone())
                    .frame_format(FrameFormat::MP4),
            ),
        )
        .await
        .map_err(|_| "timed out setting up stream".to_string())?
        .map_err(|e| e.to_string())?;
    }

    let playing = tokio::time::timeout(
        connect_timeout,
        session.play(PlayOptions::default().initial_timestamp(InitialTimestampPolicy::Permissive)),
    )
    .await
    .map_err(|_| "timed out starting stream".to_string())?
    .map_err(|e| e.to_string())?;
    let mut demuxed = playing.demuxed().map_err(|e| e.to_string())?;
    let session_id = stream.ctx().new_session();
    let mut tracks: Option<Arc<Tracks>> = None;
    let mut audio_converter: Option<AudioConverter> = None;
    let mut converted_audio_track: Option<Track> = None;
    let mut audio_dropped = false;
    let mut video_pts: Option<PtsSanitizer> = None;
    let mut audio_pts: Option<PtsSanitizer> = None;
    let mut media_watch = MediaWatch::new(
        video.is_some(),
        connect_timeout,
        READ_TIMEOUT,
        Instant::now(),
    );
    let mut timing = timing::Timing::default();

    loop {
        let wait = media_watch.next_wait(Instant::now())?;
        let item = match tokio::time::timeout(wait, demuxed.next()).await {
            Err(_) => return Err(media_watch.on_timeout(Instant::now())),
            Ok(None) => return Ok(SourceEnd::Ended),
            Ok(Some(Err(e))) => return Err(e.to_string()),
            Ok(Some(Ok(item))) => item,
        };

        let ready = Instant::now();
        let (kind, ts, start, end, key, new_parameters, data) = match item {
            CodecItem::VideoFrame(frame) => {
                let ts = frame.timestamp();
                let key = frame.is_random_access_point();
                let new_parameters = frame.has_new_parameters();
                (
                    Kind::Video,
                    ts,
                    frame.start_ctx().received(),
                    *frame.end_ctx(),
                    key,
                    new_parameters,
                    frame.into_data(),
                )
            }
            CodecItem::AudioFrame(frame) => {
                let ts = frame.timestamp();
                (
                    Kind::Audio,
                    ts,
                    frame.ctx().received(),
                    *frame.ctx(),
                    true,
                    false,
                    frame.data().to_vec(),
                )
            }
            CodecItem::Rtcp(packet) if Some(packet.stream_id()) == video => {
                if let Some(ts) = packet.rtp_timestamp()
                    && let Some(sr) = packet
                        .pkts()
                        .next()
                        .and_then(|p| p.as_sender_report().ok().flatten())
                {
                    timing.report(
                        packet.ctx().received(),
                        ts.elapsed_secs(),
                        sr.ntp_timestamp().0,
                    );
                    if let Some(behind) = timing.behind()
                        && behind_at.is_none_or(|at| at.elapsed() >= BEHIND_COOLDOWN)
                        && (behind >= SEVERE_BEHIND_SECS
                            || !stream.moved_within(BEHIND_MOTION_HOLD))
                    {
                        *behind_at = Some(Instant::now());
                        return Ok(SourceEnd::Behind(behind));
                    }
                }
                continue;
            }
            _ => continue,
        };

        media_watch.saw_media(kind, ready)?;

        if tracks.is_none() || new_parameters {
            let streams = demuxed.streams();
            let track = |index: Option<usize>| -> Option<Option<Track>> {
                let Some(index) = index else {
                    return Some(None);
                };
                let s = &streams[index];
                let codec = Codec::from_encoding(s.media(), s.encoding_name())?;
                let mut track = Track {
                    codec,
                    clock_rate: s.clock_rate_hz(),
                    channels: s.channels().map(|c| c.get()).unwrap_or(1),
                    video: None,
                    audio: None,
                };

                match s.parameters() {
                    Some(ParametersRef::Video(v)) => track.video = Some(v.clone()),
                    Some(ParametersRef::Audio(a)) => {
                        track.channels = a.channels().get();
                        track.audio = Some(a.clone());
                    }
                    // video parameters come with the first key frame
                    _ if codec.is_video() => return None,
                    _ => {}
                }

                Some(Some(track))
            };

            let (Some(video), Some(mut audio)) = (track(video), track(audio)) else {
                continue;
            };

            if let (NativeAudio::Convert(target), Some(source_track)) = (audio_mode, &audio)
                && audio_converter.is_none()
                && !audio_dropped
            {
                let source_track_clone = source_track.clone();
                let created = tokio::task::spawn_blocking(move || {
                    AudioConversion::new(&source_track_clone, target)
                })
                .await
                .map_err(|e| e.to_string())
                .and_then(|res| res);
                match created {
                    Ok(converted) => {
                        converted_audio_track = Some(converted.track.clone());
                        audio_converter = Some(spawn_audio_converter(stream.clone(), converted));
                    }
                    Err(e) => {
                        warning!(
                            "{}: can't convert {} audio to {}, leaving it out: {e}",
                            stream.name,
                            source_track.codec.name(),
                            target.name()
                        );
                        audio_dropped = true;
                    }
                }
            }

            if audio_dropped {
                audio = None;
            } else if let Some(track) = &converted_audio_track {
                audio = Some(track.clone());
            }

            let first = tracks.is_none();
            let new = Arc::new(Tracks {
                session: session_id,
                video,
                audio,
            });

            if first {
                info!(
                    "{}: connected to {shown} ({})",
                    stream.name,
                    new.medias().join("; ")
                );
                stream.connected(&shown, new.clone());
                media_watch.mark_connected(Instant::now());
            }

            tracks = Some(new);
        }

        let tracks = tracks.clone().expect("set above");

        if kind == Kind::Audio && audio_dropped {
            continue;
        }

        // Retina stamps packets as it parses them. Include depacketization
        // and conversion in frame age without counting network assembly time.
        let wall = SystemTime::from(end.received_wall())
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64();
        let clock_rate = ts.clock_rate().get();
        let sanitizer = match kind {
            Kind::Video => video_pts.get_or_insert_with(|| PtsSanitizer::reordering(clock_rate)),
            Kind::Audio => audio_pts.get_or_insert_with(|| PtsSanitizer::new(clock_rate)),
        };
        let (pts, cts) = sanitizer.sanitize_reordered(ts.elapsed(), end.received());
        if kind == Kind::Video {
            timing.video(
                start,
                end.received(),
                ready,
                ts.elapsed_secs(),
                (pts + cts) as f64 / f64::from(clock_rate),
            );
        }

        if kind == Kind::Audio
            && let Some(converter) = &audio_converter
        {
            if let Err(std::sync::mpsc::TrySendError::Full(_)) = converter.try_send(AudioWork {
                tracks,
                pts,
                wall,
                data,
            }) {
                debug!(
                    "{}: audio conversion fell behind; dropping audio frame",
                    stream.name
                );
            }
        } else {
            stream.publish(Frame {
                tracks,
                kind,
                pts,
                cts,
                key,
                data: data.into(),
                wall,
            });
        }
        if let Some(snapshot) = timing.published(session_id, ready, Instant::now()) {
            stream.with_status(|status| status.ingest = Some(snapshot));
        }
    }
}

fn decode(text: &str) -> String {
    url::form_urlencoded::parse(format!("x={}", text.replace('+', "%2B")).as_bytes())
        .next()
        .map(|(_, v)| v.into_owned())
        .unwrap_or_default()
}

pub fn ffmpeg_command(ctx: &Context, source: &FfmpegSource) -> Result<Vec<String>, String> {
    let mut input = source.input.clone();

    // a bare name is another stream of this server
    if !input.contains("://") && !input.starts_with('/') {
        let port = ctx
            .rtsp_port
            .ok_or("the RTSP server is off, so ffmpeg can't read other streams")?;
        input = format!("rtsp://127.0.0.1:{port}/{input}");

        if let Some((user, password)) = &ctx.rtsp_auth {
            input = input.replacen("rtsp://", &format!("rtsp://{user}:{password}@"), 1);
        }
    }

    let hardware = match &source.hardware {
        None => Hwaccel::None,
        Some(None) => ctx.ffmpeg_hardware,
        Some(Some(name)) => match name.as_str() {
            "cuda" | "nvenc" => Hwaccel::Cuda,
            "vaapi" => Hwaccel::Vaapi,
            _ => Hwaccel::None,
        },
    };
    let encoding = source.video.is_some() && !source.drop_video;

    let mut args: Vec<String> = [
        "-hide_banner",
        "-loglevel",
        "error",
        "-fflags",
        "nobuffer",
        "-flags",
        "low_delay",
    ]
    .map(String::from)
    .to_vec();

    if encoding {
        match hardware {
            Hwaccel::Cuda => args
                .extend(["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"].map(String::from)),
            Hwaccel::Vaapi => args.extend(
                [
                    "-hwaccel",
                    "vaapi",
                    "-hwaccel_device",
                    "/dev/dri/renderD128",
                    "-hwaccel_output_format",
                    "vaapi",
                ]
                .map(String::from),
            ),
            Hwaccel::None => {}
        }
    }

    if input.starts_with("rtsp") {
        let rtsp_transport = match source.transport {
            Some(RtspTransport::Udp) => "udp",
            _ => "tcp",
        };
        args.extend(["-rtsp_transport", rtsp_transport, "-timeout", "5000000"].map(String::from));
    } else if input.starts_with('/') {
        // a file plays in real time, looped
        args.extend(["-re", "-stream_loop", "-1"].map(String::from));
    }

    args.extend(["-i".to_string(), input]);

    if source.drop_video {
        args.push("-vn".into());
    } else if let Some(codec) = &source.video {
        let scale = match (source.width, source.height) {
            (None, None) => None,
            (w, h) => Some((
                w.map(|w| w.to_string()).unwrap_or("-2".into()),
                h.map(|h| h.to_string()).unwrap_or("-2".into()),
            )),
        };

        if let Some((w, h)) = &scale {
            let filter = match hardware {
                Hwaccel::Cuda => format!("scale_cuda={w}:{h}"),
                Hwaccel::Vaapi => format!("scale_vaapi=w={w}:h={h}"),
                Hwaccel::None => format!("scale={w}:{h}"),
            };
            args.extend(["-vf".to_string(), filter]);
        }

        let encoder: &[&str] = match (codec.as_str(), hardware) {
            ("h264", Hwaccel::Cuda) => &[
                "-c:v",
                "h264_nvenc",
                "-preset:v",
                "p2",
                "-tune:v",
                "ll",
                "-profile:v",
                "high",
            ],
            ("h264", Hwaccel::Vaapi) => &["-c:v", "h264_vaapi", "-profile:v", "high"],
            ("h264", Hwaccel::None) => &[
                "-c:v",
                "libx264",
                "-preset:v",
                "superfast",
                "-tune:v",
                "zerolatency",
                "-profile:v",
                "high",
                "-pix_fmt:v",
                "yuv420p",
            ],
            ("h265", Hwaccel::Cuda) => &["-c:v", "hevc_nvenc", "-preset:v", "p2", "-tune:v", "ll"],
            ("h265", Hwaccel::Vaapi) => &["-c:v", "hevc_vaapi"],
            ("h265", Hwaccel::None) => &[
                "-c:v",
                "libx265",
                "-preset:v",
                "superfast",
                "-tune:v",
                "zerolatency",
                "-pix_fmt:v",
                "yuv420p",
            ],
            (other, _) => return Err(format!("ffmpeg sources can't encode video as {other}")),
        };
        args.extend(encoder.iter().map(|s| s.to_string()));
        args.extend(["-g", "50", "-bf", "0"].map(String::from));
    } else {
        args.extend(["-c:v", "copy"].map(String::from));
    }

    if source.drop_audio {
        args.push("-an".into());
    } else {
        let encoder: &[&str] = match source.audio.as_deref() {
            None => &["-c:a", "copy"],
            Some("aac") => &["-c:a", "aac", "-b:a", "96k"],
            Some("opus") => &[
                "-c:a",
                "libopus",
                "-application:a",
                "lowdelay",
                "-b:a",
                "48k",
                "-ar:a",
                "48000",
                "-ac:a",
                "2",
            ],
            Some("pcma") => &["-c:a", "pcm_alaw", "-ar:a", "8000", "-ac:a", "1"],
            Some("pcmu") => &["-c:a", "pcm_mulaw", "-ar:a", "8000", "-ac:a", "1"],
            Some(other) => return Err(format!("ffmpeg sources can't encode audio as {other}")),
        };
        let has_audio_filter = source
            .raw
            .iter()
            .any(|a| matches!(a.as_str(), "-af" | "-filter:a" | "-filter_complex"));
        if source.audio.is_some() && !has_audio_filter {
            args.extend(["-af", "aresample=async=1"].map(String::from));
        }
        args.extend(encoder.iter().map(|s| s.to_string()));
    }

    // Cap muxer interleaving wait at 100 ms (0 means unlimited in FFmpeg, and
    // the 10 s default buffers video when a camera's audio clock drifts).
    args.extend(["-max_interleave_delta", "100000"].map(String::from));
    args.extend(source.raw.iter().cloned());
    args.extend(["-f", "rtsp", "-rtsp_transport", "tcp", "{output}"].map(String::from));
    args.insert(0, ctx.ffmpeg_path.clone());
    Ok(args)
}

pub fn split_command(command: &str) -> Vec<String> {
    let mut args = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    let mut has_arg = false;

    for c in command.chars() {
        match (quote, c) {
            (Some(q), c) if c == q => quote = None,
            (Some(_), c) => current.push(c),
            (None, '"' | '\'') => {
                quote = Some(c);
                has_arg = true;
            }
            (None, c) if c.is_whitespace() => {
                if has_arg || !current.is_empty() {
                    args.push(std::mem::take(&mut current));
                    has_arg = false;
                }
            }
            (None, c) => current.push(c),
        }
    }

    if has_arg || !current.is_empty() {
        args.push(current);
    }

    args
}

struct PublishPath<'a> {
    ctx: &'a Context,
    path: String,
}

impl Drop for PublishPath<'_> {
    fn drop(&mut self) {
        lock(&self.ctx.publishers).remove(&self.path);
    }
}

async fn read_child(stream: &Arc<Stream>, mut args: Vec<String>) -> Result<(), String> {
    let ctx = stream.ctx().clone();
    let port = ctx
        .rtsp_port
        .ok_or("the RTSP server is off, so ffmpeg sources can't publish")?;
    let path = format!("{PUBLISH_PREFIX}{:032x}", rand::random::<u128>());
    let output = format!("rtsp://127.0.0.1:{port}/{path}");

    if !args.iter().any(|a| a.contains("{output}")) {
        return Err("the command has no {output} to publish to".into());
    }

    for arg in &mut args {
        *arg = arg.replace("{output}", &output);
    }

    let (tx, mut rx) = mpsc::channel(256);
    lock(&ctx.publishers).insert(path.clone(), tx);
    let _registered = PublishPath {
        ctx: &ctx,
        path: path.clone(),
    };

    let mut child = tokio::process::Command::new(&args[0])
        .args(&args[1..])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| format!("can't start {}: {e}", args[0]))?;

    let stderr = child.stderr.take().expect("piped");
    let name = stream.name.clone();
    let last_lines = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let lines_out = last_lines.clone();
    let logger = tokio::spawn(async move {
        let mut lines = BufReader::new(stderr).lines();

        while let Ok(Some(line)) = lines.next_line().await {
            // ffmpeg names the input, credentials and all, in its errors
            let line = masked(&line);
            debug!("{name} ffmpeg: {line}");
            let mut last = lock(&lines_out);
            last.push(line);

            if last.len() > 5 {
                last.remove(0);
            }
        }
    });

    let shown = masked(&args.join(" "));
    let mut timeout = CONNECT_TIMEOUT;
    let mut video_watch = VideoWatch::new();
    let result = loop {
        tokio::select! {
            status = child.wait() => {
                // let the logger catch the last lines
                let _ = tokio::time::timeout(Duration::from_millis(200), logger).await;
                let last = lock(&last_lines).join(" | ");
                break Err(match status {
                    Ok(status) if last.is_empty() => format!("ffmpeg exited ({status})"),
                    Ok(status) => format!("ffmpeg exited ({status}): {last}"),
                    Err(e) => e.to_string(),
                });
            }
            message = tokio::time::timeout(timeout, rx.recv()) => match message {
                Err(_) => break Err(format!("no data in {} seconds", timeout.as_secs())),
                Ok(None) => break Ok(()),
                Ok(Some(Publish::Tracks(tracks))) => {
                    if timeout == CONNECT_TIMEOUT {
                        info!("{}: connected to ffmpeg ({})", stream.name, tracks.medias().join("; "));
                        stream.connected(&shown, tracks);
                        timeout = READ_TIMEOUT;
                    }
                }
                Ok(Some(Publish::Frame(frame))) => {
                    if let Err(e) = video_watch.saw(frame.kind, frame.tracks.video.is_some(), timeout) {
                        break Err(e);
                    }
                    stream.publish(frame);
                }
            }
        }
    };

    let _ = child.start_kill();
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_alone_does_not_keep_a_video_stream_up() {
        let limit = Duration::from_millis(20);
        let mut watch = VideoWatch::new();
        assert!(watch.saw(Kind::Audio, true, limit).is_ok());

        watch.last -= limit * 2;
        assert!(watch.saw(Kind::Audio, false, limit).is_ok());
        assert!(watch.saw(Kind::Audio, true, limit).is_err());
        assert!(watch.saw(Kind::Video, true, limit).is_ok());
        assert!(watch.saw(Kind::Audio, true, limit).is_ok());
    }

    #[test]
    fn media_watch_enforces_absolute_startup_deadline_even_with_rtcp() {
        let t0 = Instant::now();
        let mut watch = MediaWatch::new(true, Duration::from_secs(5), Duration::from_secs(10), t0);

        // Simulated RTCP traffic never resets the startup deadline.
        assert_eq!(
            watch.next_wait(t0 + Duration::from_secs(2)).unwrap(),
            Duration::from_secs(3)
        );
        assert_eq!(
            watch.next_wait(t0 + Duration::from_secs(4)).unwrap(),
            Duration::from_secs(1)
        );
        // Even audio arriving before video parameters establish tracks does not
        // extend the startup deadline.
        assert!(
            watch
                .saw_media(Kind::Audio, t0 + Duration::from_secs(4))
                .is_ok()
        );
        assert_eq!(
            watch.next_wait(t0 + Duration::from_secs(4)).unwrap(),
            Duration::from_secs(1)
        );
        assert_eq!(
            watch.next_wait(t0 + Duration::from_secs(5)).unwrap_err(),
            "no data in 5 seconds"
        );
    }

    #[test]
    fn media_watch_times_out_when_connected_video_stalls_under_rtcp_or_audio() {
        let t0 = Instant::now();
        let mut watch = MediaWatch::new(true, Duration::from_secs(5), Duration::from_secs(10), t0);
        let t_conn = t0 + Duration::from_secs(1);
        watch.mark_connected(t_conn);

        // RTCP packets do not advance last_video, so remaining wait shrinks.
        assert_eq!(
            watch.next_wait(t_conn + Duration::from_secs(6)).unwrap(),
            Duration::from_secs(4)
        );
        assert_eq!(
            watch
                .next_wait(t_conn + Duration::from_secs(10))
                .unwrap_err(),
            "no data in 10 seconds"
        );

        // Audio without video reports a video stall.
        let t_video = t_conn + Duration::from_secs(12);
        watch.saw_media(Kind::Video, t_video).unwrap();
        watch
            .saw_media(Kind::Audio, t_video + Duration::from_secs(9))
            .unwrap();
        assert_eq!(
            watch
                .saw_media(Kind::Audio, t_video + Duration::from_secs(10))
                .unwrap_err(),
            "no video in 10 seconds"
        );
    }

    #[test]
    fn media_watch_tracks_audio_only_streams_without_rtcp_resets() {
        let t0 = Instant::now();
        let mut watch = MediaWatch::new(false, Duration::from_secs(5), Duration::from_secs(10), t0);
        let t_conn = t0 + Duration::from_secs(1);
        watch.mark_connected(t_conn);

        watch
            .saw_media(Kind::Audio, t_conn + Duration::from_secs(4))
            .unwrap();
        assert_eq!(
            watch.next_wait(t_conn + Duration::from_secs(10)).unwrap(),
            Duration::from_secs(4)
        );
        assert_eq!(
            watch
                .next_wait(t_conn + Duration::from_secs(14))
                .unwrap_err(),
            "no data in 10 seconds"
        );
    }

    #[test]
    fn rtsp_sources_are_read_natively() {
        assert_eq!(
            parse("rtsp://cam/stream#transport=udp"),
            Source::Rtsp {
                url: "rtsp://cam/stream".into(),
                transport: Some(RtspTransport::Udp),
            }
        );
        assert_eq!(
            parse("rtsp://cam/stream"),
            Source::Rtsp {
                url: "rtsp://cam/stream".into(),
                transport: None,
            }
        );
        let Source::Ffmpeg(ffmpeg) =
            parse("ffmpeg:rtsp://cam/h265Preview_01_main#video=copy#audio=aac#transport=udp")
        else {
            panic!("not ffmpeg");
        };
        assert_eq!(ffmpeg.transport, Some(RtspTransport::Udp));
        assert_eq!(
            ffmpeg.native(),
            Some((
                "rtsp://cam/h265Preview_01_main",
                NativeAudio::Convert(Codec::Aac)
            ))
        );
    }

    #[test]
    fn repeated_tcp_behind_promotes_to_udp_unless_pinned_or_failed() {
        let mut behind_events = std::collections::HashMap::new();
        let mut prefer_udp = std::collections::HashSet::new();
        let mut udp_failed = std::collections::HashSet::new();
        let src = "ffmpeg:rtsp://cam/main#video=copy#audio=aac";

        // Explicit TCP never promotes.
        assert!(!record_tcp_behind(
            src,
            Some(RtspTransport::Tcp),
            RtspTransport::Tcp,
            &mut behind_events,
            &mut prefer_udp,
            &udp_failed,
        ));
        assert_eq!(
            choose_transport(Some(RtspTransport::Tcp), src, &prefer_udp, &udp_failed),
            (RtspTransport::Tcp, false)
        );

        // First behind keeps TCP; second promotes to auto-UDP.
        assert!(!record_tcp_behind(
            src,
            None,
            RtspTransport::Tcp,
            &mut behind_events,
            &mut prefer_udp,
            &udp_failed,
        ));
        assert_eq!(
            choose_transport(None, src, &prefer_udp, &udp_failed),
            (RtspTransport::Tcp, false)
        );
        assert!(record_tcp_behind(
            src,
            None,
            RtspTransport::Tcp,
            &mut behind_events,
            &mut prefer_udp,
            &udp_failed,
        ));
        assert_eq!(
            choose_transport(None, src, &prefer_udp, &udp_failed),
            (RtspTransport::Udp, true)
        );

        // Once UDP fails, stays on TCP.
        udp_failed.insert(src.to_string());
        assert_eq!(
            choose_transport(None, src, &prefer_udp, &udp_failed),
            (RtspTransport::Tcp, false)
        );
    }

    #[test]
    fn premature_clean_udp_disconnect_falls_back_to_tcp() {
        let src = "rtsp://cam/main";

        // Clean disconnect before usable media arrives falls back to TCP.
        let mut prefer_udp = std::collections::HashSet::from([src.to_string()]);
        let mut udp_failed = std::collections::HashSet::new();
        let mut result = Ok(SourceEnd::Ended);
        assert!(maybe_udp_fallback(
            true,
            src,
            false,
            Duration::from_secs(1),
            &mut result,
            &mut prefer_udp,
            &mut udp_failed,
        ));
        assert!(matches!(result, Ok(SourceEnd::UdpFallback(_))));
        assert!(!prefer_udp.contains(src));
        assert!(udp_failed.contains(src));
        assert_eq!(
            choose_transport(None, src, &prefer_udp, &udp_failed),
            (RtspTransport::Tcp, false)
        );

        // Clean disconnect shortly after connecting also falls back to TCP.
        let mut prefer_udp = std::collections::HashSet::from([src.to_string()]);
        let mut udp_failed = std::collections::HashSet::new();
        let mut result = Ok(SourceEnd::Ended);
        assert!(maybe_udp_fallback(
            true,
            src,
            true,
            Duration::from_secs(5),
            &mut result,
            &mut prefer_udp,
            &mut udp_failed,
        ));
        assert!(matches!(result, Ok(SourceEnd::UdpFallback(_))));
        assert!(udp_failed.contains(src));

        // Clean disconnect after a long, stable UDP session keeps UDP.
        let mut prefer_udp = std::collections::HashSet::from([src.to_string()]);
        let mut udp_failed = std::collections::HashSet::new();
        let mut result = Ok(SourceEnd::Ended);
        assert!(!maybe_udp_fallback(
            true,
            src,
            true,
            NATIVE_SHORT_SESSION,
            &mut result,
            &mut prefer_udp,
            &mut udp_failed,
        ));
        assert_eq!(result, Ok(SourceEnd::Ended));
        assert!(prefer_udp.contains(src));
        assert!(!udp_failed.contains(src));
    }

    #[test]
    fn other_sources_go_through_ffmpeg() {
        let Source::Ffmpeg(ffmpeg) = parse("rtspx://cam/stream") else {
            panic!("not ffmpeg");
        };
        assert_eq!(ffmpeg.input, "rtsps://cam/stream");
        assert_eq!(ffmpeg.video, None);
        assert!(!ffmpeg.drop_audio);
    }

    #[test]
    fn ffmpeg_options_follow_go2rtc() {
        let Source::Ffmpeg(ffmpeg) =
            parse("ffmpeg:front#video=h264#height=480#hardware#raw=-b:v#raw=500k")
        else {
            panic!("not ffmpeg");
        };

        assert_eq!(ffmpeg.input, "front");
        assert_eq!(ffmpeg.video.as_deref(), Some("h264"));
        assert_eq!(ffmpeg.height, Some(480));
        assert_eq!(ffmpeg.hardware, Some(None));
        assert_eq!(ffmpeg.raw, vec!["-b:v", "500k"]);
        assert!(ffmpeg.drop_audio);
    }

    #[test]
    fn raw_values_split_on_spaces() {
        let Source::Ffmpeg(ffmpeg) = parse("ffmpeg:front#video=h264#raw=-vf transpose=1") else {
            panic!("not ffmpeg");
        };

        assert_eq!(ffmpeg.raw, vec!["-vf", "transpose=1"]);
    }

    #[test]
    fn passwords_are_hidden() {
        assert_eq!(
            masked("rtsp://admin:secret@10.0.0.2:554/h264"),
            "rtsp://admin:*@10.0.0.2:554/h264"
        );
        assert_eq!(masked("rtsp://10.0.0.2/x"), "rtsp://10.0.0.2/x");
    }

    #[test]
    fn masks_every_url_in_ffmpeg_output() {
        let line = "Error opening input file rtsp://admin:pa/ss#1@10.0.0.2:554/main. \
                    -i 'rtsp://u:p@cam/sub' and http://cam/snap.jpg";

        assert_eq!(
            masked(line),
            "Error opening input file rtsp://admin:*@10.0.0.2:554/main. \
             -i 'rtsp://u:*@cam/sub' and http://cam/snap.jpg"
        );
    }

    #[test]
    fn exec_commands_split_like_a_shell() {
        assert_eq!(
            split_command(r#"ffmpeg -i "/tmp/a b" -f rtsp {output}"#),
            vec!["ffmpeg", "-i", "/tmp/a b", "-f", "rtsp", "{output}"]
        );
    }

    fn test_ctx() -> Context {
        Context::new(
            tokio::runtime::Handle::current(),
            "ffmpeg".into(),
            Hwaccel::None,
            Some(8554),
            None,
            Duration::from_secs(1),
        )
    }

    #[tokio::test]
    async fn ffmpeg_command_caps_interleave_delta_and_resamples_encoded_audio() {
        let ctx = test_ctx();
        let Source::Ffmpeg(source) =
            parse("ffmpeg:rtsp://cam:554/h265Preview_01_main#video=copy#audio=aac")
        else {
            panic!("not ffmpeg");
        };

        let args = ffmpeg_command(&ctx, &source).unwrap();
        let input_pos = args.iter().position(|a| a == "-i").unwrap();
        let interleave_pos = args
            .iter()
            .position(|a| a == "-max_interleave_delta")
            .unwrap();
        let output_pos = args.iter().position(|a| a == "{output}").unwrap();

        assert!(interleave_pos > input_pos && interleave_pos < output_pos);
        assert_eq!(args[interleave_pos + 1], "100000");

        let af_pos = args.iter().position(|a| a == "-af").unwrap();
        assert_eq!(args[af_pos + 1], "aresample=async=1");
    }

    #[tokio::test]
    async fn ffmpeg_command_omits_audio_filter_for_copy_drop_or_raw_filter() {
        let ctx = test_ctx();

        for spec in [
            "ffmpeg:rtsp://cam/main#video=copy#audio=copy",
            "ffmpeg:rtsp://cam/main#video=h264",
            "rtsps://cam/main",
        ] {
            let Source::Ffmpeg(source) = parse(spec) else {
                panic!("not ffmpeg: {spec}");
            };
            let args = ffmpeg_command(&ctx, &source).unwrap();

            assert!(
                !args.iter().any(|a| a == "-af"),
                "unexpected -af for {spec}: {args:?}"
            );
            assert!(
                args.windows(2)
                    .any(|w| w == ["-max_interleave_delta", "100000"]),
                "missing -max_interleave_delta for {spec}: {args:?}"
            );
        }

        let Source::Ffmpeg(source) =
            parse("ffmpeg:rtsp://cam/main#video=copy#audio=aac#raw=-af volume=2.0")
        else {
            panic!("not ffmpeg");
        };
        let args = ffmpeg_command(&ctx, &source).unwrap();
        let af_flags: Vec<_> = args.iter().filter(|a| a.as_str() == "-af").collect();
        assert_eq!(af_flags.len(), 1);
        let af_pos = args.iter().position(|a| a == "-af").unwrap();
        assert_eq!(args[af_pos + 1], "volume=2.0");
    }
}
