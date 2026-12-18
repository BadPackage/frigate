//! WebRTC live view through str0m, on one UDP port shared by every viewer.
//!
//! Incoming datagrams are routed to their peer by the ICE username in STUN
//! requests, then by the address the peer's checks came from. Video goes out
//! as the camera sends it (H.264, or H.265 for browsers that offer it); G.711
//! and Opus audio go out as they are, AAC is transcoded to Opus.
//!
//! A viewer starts on the stream's latest key frame, so the frames since it
//! arrive at once. Sent with their own timestamps they would tell the
//! browser to play that much behind live, and browsers drain such a delay
//! only slowly, so they are given timestamps at the live edge instead (see
//! [`LiveClock`]). Audio that old is dropped: lip sync would hold the video
//! back to it.
//!
//! The same replay answers a viewer that lost the picture: a key frame
//! request (PLI or FIR) after packets the retransmissions couldn't save, or
//! a viewer that fell behind and dropped frames. The camera can't be asked
//! for a key frame, and waiting for its next one freezes the picture for up
//! to a GOP, long enough on many cameras to trip the player's stall check.

use std::collections::{HashMap, VecDeque};
use std::net::{IpAddr, SocketAddr};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::extract::ws::{Message, WebSocket};
use serde_json::{Value, json};
use str0m::change::SdpOffer;
use str0m::format::Codec as RtcCodec;
use str0m::media::{Frequency, MediaTime, Mid, Pt};
use str0m::net::{Protocol, Receive};
use str0m::{Candidate, Event, IceConnectionState, IceCreds, Input, Output, Rtc, RtcConfig};
use tokio::net::UdpSocket;
use tokio::sync::mpsc;

use crate::convert::AudioConversion;
use crate::hub::{RecvError, Stream, Subscription, VIEWER_MAX_DELAY, lock};
use crate::media::{Codec, Frame, Kind, to_annex_b, unix_now};
use crate::timeline::Timeline;
use crate::{debug, info, warning};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

const HOST_LOOKUP_TIMEOUT: Duration = Duration::from_secs(2);

/// Video frames that waited longer than this, in seconds, since they arrived
/// from the camera are behind live: the key frame backlog a viewer starts
/// with, or a burst after the camera's connection stalled.
const BEHIND_LIVE: f64 = 0.1;

/// Audio that waited longer than this, in seconds, is dropped. It is looser
/// than video's limit so ordinary network jitter doesn't cut sound out.
const STALE_AUDIO: f64 = 0.25;

/// Video frames behind live go out this far apart, in 90 kHz ticks (1 ms).
const CATCH_UP_STEP: i64 = 90;

/// Least time between two replays from the latest key frame. Browsers repeat
/// a key frame request until one arrives, and on a link too slow for the
/// stream every replay lags again; in between a viewer waits for the
/// camera's next key frame.
const REPLAY_INTERVAL: Duration = Duration::from_secs(1);

/// Places video frames on the timeline the browser plays to.
///
/// A frame that arrived from the camera `age` seconds ago is moved forward by
/// all but [`BEHIND_LIVE`] of that age, so a burst of old frames is decoded
/// at once and shown at the live edge instead of setting the browser's
/// playout that far behind. The shift shrinks to nothing as frames come on
/// time, which keep their own timestamps, and the result always moves
/// forward.
#[derive(Default)]
struct LiveClock {
    last: Option<i64>,
}

impl LiveClock {
    fn place(&mut self, pts: i64, age: f64, clock_rate: u32) -> i64 {
        let mut time = pts;

        if age > BEHIND_LIVE {
            time += ((age - BEHIND_LIVE) * f64::from(clock_rate)) as i64;
        }

        if let Some(last) = self.last {
            time = time.max(last + CATCH_UP_STEP);
        }

        self.last = Some(time);
        time
    }
}

struct Routes {
    by_ufrag: HashMap<String, mpsc::Sender<(SocketAddr, Vec<u8>)>>,
    by_addr: HashMap<SocketAddr, mpsc::Sender<(SocketAddr, Vec<u8>)>>,
}

pub struct WebRtc {
    socket: Arc<UdpSocket>,
    local: SocketAddr,
    candidates: Vec<SocketAddr>,
    offer_viewer_host: bool,
    routes: Mutex<Routes>,
}

impl WebRtc {
    pub async fn start(
        listen: &str,
        extra: &[String],
        stun_server: &str,
    ) -> Result<Arc<Self>, String> {
        static CRYPTO: std::sync::Once = std::sync::Once::new();
        CRYPTO.call_once(|| str0m::crypto::from_feature_flags().install_process_default());

        let bind = crate::config::bind_address(listen);
        let socket = UdpSocket::bind(&bind)
            .await
            .map_err(|e| format!("can't listen for WebRTC on {listen}: {e}"))?;
        let local = socket.local_addr().map_err(|e| e.to_string())?;
        let port = local.port();
        let mut candidates: Vec<SocketAddr> = Vec::new();

        for candidate in extra {
            if let Some(stun_port) = candidate.strip_prefix("stun:") {
                if stun_server.is_empty() {
                    warning!("Ignoring WebRTC candidate {candidate}: no STUN server is set");
                    continue;
                }

                let port: u16 = stun_port.parse().unwrap_or(port);
                match public_address(stun_server).await {
                    Ok(ip) => candidates.push(SocketAddr::new(ip, port)),
                    Err(e) => warning!("Can't find the public address with STUN: {e}"),
                }
            } else if let Ok(addr) = candidate.parse::<SocketAddr>() {
                candidates.push(addr);
            } else if let Some((host, p)) = candidate.rsplit_once(':') {
                let p: u16 = p.parse().unwrap_or(port);
                match tokio::net::lookup_host((host, p)).await {
                    Ok(addrs) => candidates.extend(addrs.filter(|a| a.is_ipv4())),
                    Err(e) => warning!("Can't resolve WebRTC candidate {candidate}: {e}"),
                }
            } else {
                warning!(
                    "Ignoring WebRTC candidate {candidate}, which isn't host:port or stun:port"
                );
            }
        }

        for ip in interface_addresses() {
            let addr = SocketAddr::new(ip, port);

            if !candidates.contains(&addr) {
                candidates.push(addr);
            }
        }

        info!(
            "WebRTC on {local}, offering {}",
            candidates
                .iter()
                .map(|c| c.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        );

        let this = Arc::new(Self {
            socket: Arc::new(socket),
            local,
            candidates,
            offer_viewer_host: extra.is_empty(),
            routes: Mutex::new(Routes {
                by_ufrag: HashMap::new(),
                by_addr: HashMap::new(),
            }),
        });
        tokio::spawn(this.clone().receive());
        Ok(this)
    }

    async fn receive(self: Arc<Self>) {
        let mut buf = vec![0u8; 2048];

        loop {
            let (n, source) = match self.socket.recv_from(&mut buf).await {
                Ok(received) => received,
                Err(e) => {
                    debug!("WebRTC receive failed: {e}");
                    continue;
                }
            };
            // a socket on [::] sees IPv4 viewers as ::ffff:a.b.c.d, which
            // matches none of the IPv4 candidates
            let source = SocketAddr::new(source.ip().to_canonical(), source.port());
            let data = buf[..n].to_vec();
            let peer = {
                let mut routes = lock(&self.routes);
                let by_ufrag =
                    stun_username(&data).and_then(|ufrag| routes.by_ufrag.get(&ufrag).cloned());

                match by_ufrag {
                    Some(peer) => {
                        routes.by_addr.insert(source, peer.clone());
                        Some(peer)
                    }
                    None => routes.by_addr.get(&source).cloned(),
                }
            };

            if let Some(peer) = peer
                && peer.try_send((source, data)).is_err()
                && peer.is_closed()
            {
                lock(&self.routes).by_addr.remove(&source);
            }
        }
    }

    /// `viewer_host` is the host name the viewer reached Frigate at. Behind a
    /// reverse proxy or Docker's port publishing the server's own addresses
    /// aren't reachable, but that host usually forwards the WebRTC port too.
    async fn start_peer(
        self: &Arc<Self>,
        stream: Arc<Stream>,
        offer: &str,
        viewer_host: Option<&str>,
        probe: bool,
    ) -> Result<(String, mpsc::Sender<String>), String> {
        let mids = offer_mids(offer);
        let offer = SdpOffer::from_sdp_string(offer).map_err(|e| format!("invalid offer: {e}"))?;

        // A connectivity probe only needs ICE. Opening a camera here would
        // make page-wide availability depend on one source producing frames.
        let mut sub = (!probe).then(|| stream.subscribe("webrtc").live(VIEWER_MAX_DELAY));
        let tracks = match &mut sub {
            Some(sub) => Some(
                sub.wait_tracks(Duration::from_secs(15))
                    .await
                    .ok_or("stream is offline")?,
            ),
            None => None,
        };
        let video_track = tracks.as_ref().and_then(|t| t.video.as_ref());
        let audio_track = tracks.as_ref().and_then(|t| t.audio.as_ref());

        let ufrag = format!("{:016x}", rand::random::<u64>());
        let creds = IceCreds {
            ufrag: ufrag.clone(),
            pass: format!("{:032x}", rand::random::<u128>()),
        };
        let mut rtc = RtcConfig::new()
            .set_local_ice_credentials(creds)
            .set_ice_lite(true)
            .clear_codecs()
            .enable_h264(true)
            .enable_h265(true)
            .enable_opus(true, false)
            .enable_pcma(true, false)
            .enable_pcmu(true, false)
            .build(Instant::now());

        let mut candidates = self.candidates.clone();

        if self.offer_viewer_host
            && let Some(host) = viewer_host
            && let Some(addr) = resolve_viewer_host(host, self.local.port()).await
            && !candidates.contains(&addr)
        {
            candidates.insert(0, addr);
        }

        for addr in &candidates {
            if let Ok(candidate) = Candidate::host(*addr, "udp") {
                rtc.add_local_candidate(candidate);
            }
        }

        let answer = rtc
            .sdp_api()
            .accept_offer(offer)
            .map_err(|e| format!("can't answer the offer: {e}"))?;

        let mut video = None;
        let mut audio = None;

        for mid in mids {
            let Some(writer) = rtc.writer(mid) else {
                continue;
            };
            let params: Vec<_> = writer.payload_params().cloned().collect();

            for param in params {
                let spec = param.spec();
                let pt = param.pt();

                if let Some(track) = video_track
                    && video.is_none()
                {
                    let wanted = match track.codec {
                        Codec::H264 => RtcCodec::H264,
                        _ => RtcCodec::H265,
                    };

                    if spec.codec == wanted && spec.format.packetization_mode.unwrap_or(1) == 1 {
                        video = Some((mid, pt));
                    }
                }

                if let Some(track) = audio_track
                    && audio.is_none()
                {
                    let ok = match track.codec {
                        Codec::Pcma => spec.codec == RtcCodec::PCMA,
                        Codec::Pcmu => spec.codec == RtcCodec::PCMU,
                        Codec::Opus | Codec::Aac => spec.codec == RtcCodec::Opus,
                        _ => false,
                    };

                    if ok {
                        audio = Some((mid, pt, spec.codec));
                    }
                }
            }
        }

        if let Some(tracks) = &tracks
            && video.is_none()
            && tracks.video.is_some()
            && audio.is_none()
        {
            return Err(format!(
                "codecs not matched: the browser can't play {}",
                tracks.medias().join(", ")
            ));
        }

        let (packets_tx, packets_rx) = mpsc::channel(512);
        lock(&self.routes)
            .by_ufrag
            .insert(ufrag.clone(), packets_tx);
        let (candidates_tx, candidates_rx) = mpsc::channel(32);
        let server = self.clone();

        let negotiated = [
            video.and(video_track).map(|t| t.codec),
            audio.and(audio_track).map(|t| t.codec),
        ];
        let mut peer = Peer {
            rtc,
            video,
            audio,
            negotiated,
            stream: stream.clone(),
            sub,
            socket: self.socket.clone(),
            local: self.local,
            local_candidate: candidates.first().copied().unwrap_or(self.local),
            timelines: HashMap::new(),
            video_clock: LiveClock::default(),
            need_key: true,
            replayed_at: None,
            last_audio: None,
            transcoder: None,
            pending_audio: VecDeque::new(),
        };

        tokio::spawn(async move {
            info!("WebRTC viewer of {} connecting", peer.stream.name);

            if let Err(e) = peer.run(packets_rx, candidates_rx).await {
                debug!("WebRTC viewer of {} left: {e}", peer.stream.name);
            }

            let mut routes = lock(&server.routes);
            routes.by_ufrag.remove(&ufrag);
            routes.by_addr.retain(|_, tx| !tx.is_closed());
        });

        Ok((answer.to_sdp_string(), candidates_tx))
    }

    /// WHEP style: answers an offer that already carries its candidates.
    pub async fn answer(
        self: &Arc<Self>,
        stream: Arc<Stream>,
        offer: &str,
        viewer_host: Option<&str>,
    ) -> Result<String, String> {
        self.start_peer(stream, offer, viewer_host, false)
            .await
            .map(|(answer, _)| answer)
    }

    /// go2rtc's WebSocket signaling: an offer, then trickled candidates.
    pub async fn serve_websocket(
        self: &Arc<Self>,
        stream: Arc<Stream>,
        mut socket: WebSocket,
        offer: &str,
        viewer_host: Option<&str>,
        probe: bool,
    ) -> Result<(), String> {
        let reply = |kind: &str, value: String| {
            Message::Text(json!({ "type": kind, "value": value }).to_string().into())
        };

        let (answer, candidates) = match self.start_peer(stream, offer, viewer_host, probe).await {
            Ok(started) => started,
            Err(e) => {
                let _ = socket.send(reply("error", e)).await;
                return Ok(());
            }
        };

        socket
            .send(reply("webrtc/answer", answer))
            .await
            .map_err(|e| e.to_string())?;

        loop {
            let message = tokio::select! {
                message = socket.recv() => message,
                _ = candidates.closed() => break,
            };
            let Some(Ok(message)) = message else {
                break;
            };
            let Message::Text(text) = message else {
                continue;
            };
            let Ok(value) = serde_json::from_str::<Value>(&text) else {
                continue;
            };

            if value["type"] == "webrtc/candidate"
                && let Some(candidate) = value["value"].as_str()
                && candidates.send(candidate.to_string()).await.is_err()
            {
                break;
            }
        }

        Ok(())
    }
}

fn offer_mids(offer: &str) -> Vec<Mid> {
    offer
        .lines()
        .filter_map(|line| line.trim().strip_prefix("a=mid:"))
        .map(Mid::from)
        .collect()
}

struct Peer {
    rtc: Rtc,
    video: Option<(Mid, Pt)>,
    audio: Option<(Mid, Pt, RtcCodec)>,
    /// Source codecs the answer was made for: [video, audio]
    negotiated: [Option<Codec>; 2],
    stream: Arc<Stream>,
    sub: Option<Subscription>,
    socket: Arc<UdpSocket>,
    local: SocketAddr,
    /// The candidate checks are taken to arrive at: the socket listens on
    /// every address, so the real one isn't known.
    local_candidate: SocketAddr,
    timelines: HashMap<Kind, Timeline>,
    video_clock: LiveClock,
    need_key: bool,
    replayed_at: Option<Instant>,
    /// The last audio time sent: a replay starts over from the key frame,
    /// and audio already sent since it must not go out again, behind.
    last_audio: Option<i64>,
    transcoder: Option<(u64, AudioConversion)>,
    /// Opus packets made from one AAC frame, written one per poll: str0m
    /// takes a single write between polls.
    pending_audio: VecDeque<(MediaTime, Vec<u8>)>,
}

impl Peer {
    async fn run(
        &mut self,
        mut packets: mpsc::Receiver<(SocketAddr, Vec<u8>)>,
        mut candidates: mpsc::Receiver<String>,
    ) -> Result<(), String> {
        let started = Instant::now();
        let mut connected = false;
        // a closed channel is ready at once, every time: without this a
        // peer whose signaling ended (a WHEP answer, a closed WebSocket)
        // would spin
        let mut signaling = true;

        loop {
            // str0m sends what was written only once its clock passes the
            // write, and frames arriving every 20 ms would keep the timer
            // below from ever firing
            self.rtc
                .handle_input(Input::Timeout(Instant::now()))
                .map_err(|e| e.to_string())?;

            let deadline = loop {
                match self.rtc.poll_output().map_err(|e| e.to_string())? {
                    Output::Timeout(at) => break at,
                    Output::Transmit(t) => {
                        let destination = socket_destination(self.local, t.destination);
                        let _ = self.socket.send_to(&t.contents, destination).await;
                    }
                    Output::Event(event) => match event {
                        Event::Connected => {
                            if self.sub.is_none() {
                                continue;
                            }
                            connected = true;
                            // start from the latest key frame, not from what
                            // queued up while ICE and DTLS ran
                            self.replay();
                            info!("WebRTC viewer of {} connected", self.stream.name);
                        }
                        Event::KeyframeRequest(request)
                            if connected
                                && self.video.is_some_and(|(mid, _)| mid == request.mid) =>
                        {
                            debug!(
                                "WebRTC viewer of {} asked for a key frame",
                                self.stream.name
                            );
                            if !self.replayed_recently() {
                                self.replay();
                            }
                        }
                        Event::IceConnectionStateChange(IceConnectionState::Disconnected) => {
                            return Ok(());
                        }
                        _ => {}
                    },
                }
            };

            if !self.rtc.is_alive() {
                return Ok(());
            }

            if !connected && started.elapsed() > CONNECT_TIMEOUT {
                return Err("timed out connecting".into());
            }

            if let Some((time, packet)) = self.pending_audio.pop_front() {
                self.write_audio(time, packet)?;
                continue;
            }

            let sleep = deadline.saturating_duration_since(Instant::now());

            tokio::select! {
                packet = packets.recv() => {
                    let Some((source, data)) = packet else { return Ok(()) };
                    let Ok(contents) = data.as_slice().try_into() else { continue };
                    let input = Input::Receive(
                        Instant::now(),
                        Receive {
                            proto: Protocol::Udp,
                            source,
                            destination: if source.is_ipv4() == self.local_candidate.is_ipv4() {
                                self.local_candidate
                            } else {
                                self.local
                            },
                            contents,
                        },
                    );
                    self.rtc.handle_input(input).map_err(|e| e.to_string())?;
                }
                candidate = candidates.recv(), if signaling => match candidate {
                    Some(candidate) => {
                        if let Ok(candidate) = Candidate::from_sdp_string(&candidate) {
                            self.rtc.add_remote_candidate(candidate);
                        }
                    }
                    None if self.sub.is_none() => return Ok(()),
                    None => signaling = false,
                },
                frame = async { self.sub.as_mut().expect("connected viewer").recv().await }, if connected => match frame {
                    Ok(frame) => self.write(&frame)?,
                    Err(RecvError::Lagged(_)) if self.replayed_recently() => self.need_key = true,
                    Err(RecvError::Lagged(_)) => self.replay(),
                    Err(RecvError::Closed) => return Ok(()),
                },
                _ = tokio::time::sleep(sleep) => {
                    self.rtc
                        .handle_input(Input::Timeout(Instant::now()))
                        .map_err(|e| e.to_string())?;
                }
            }
        }
    }

    fn replay(&mut self) {
        self.sub = Some(self.stream.subscribe("webrtc").live(VIEWER_MAX_DELAY));
        self.need_key = true;
        self.replayed_at = Some(Instant::now());
    }

    fn replayed_recently(&self) -> bool {
        self.replayed_at
            .is_some_and(|at| at.elapsed() < REPLAY_INTERVAL)
    }

    fn write(&mut self, frame: &Frame) -> Result<(), String> {
        let track = frame.track();
        let negotiated = self.negotiated[usize::from(frame.kind == Kind::Audio)];

        if let Some(codec) = negotiated
            && codec != track.codec
        {
            return Err(format!(
                "the source changed codec from {} to {}",
                codec.name(),
                track.codec.name()
            ));
        }

        if frame.kind == Kind::Video {
            if self.need_key && !frame.key {
                return Ok(());
            }
            self.need_key = false;
        } else if (self.need_key && self.video.is_some()) || unix_now() - frame.wall > STALE_AUDIO {
            return Ok(());
        }

        let timeline_pts = self
            .timelines
            .entry(frame.kind)
            .or_insert_with(|| Timeline::new(track.clock_rate))
            .map(frame);
        let time = timeline_pts.max(0) as u64;

        if frame.kind == Kind::Audio {
            if self.last_audio.is_some_and(|last| timeline_pts <= last) {
                return Ok(());
            }
            self.last_audio = Some(timeline_pts);
        }
        let now = Instant::now();

        match (frame.kind, track.codec) {
            (Kind::Video, _) => {
                let Some((mid, pt)) = self.video else {
                    return Ok(());
                };
                let time =
                    self.video_clock
                        .place(timeline_pts, unix_now() - frame.wall, track.clock_rate);
                let time = time.max(0) as u64;
                let params = if frame.key {
                    track.parameter_sets()
                } else {
                    Vec::new()
                };
                let data = to_annex_b(&params, &frame.data);

                if let Some(writer) = self.rtc.writer(mid) {
                    writer
                        .write(pt, now, MediaTime::new(time, Frequency::NINETY_KHZ), data)
                        .map_err(|e| e.to_string())?;
                }
            }
            (Kind::Audio, Codec::Aac) => {
                if self.audio.is_none() {
                    return Ok(());
                }

                let stale = self
                    .transcoder
                    .as_ref()
                    .is_none_or(|(session, _)| *session != frame.tracks.session);
                if stale {
                    match AudioConversion::new(track, Codec::Opus) {
                        Ok(conversion) => {
                            self.transcoder = Some((frame.tracks.session, conversion));
                        }
                        Err(e) => {
                            warning!("Can't transcode {} audio for WebRTC: {e}", self.stream.name);
                            self.audio = None;
                            return Ok(());
                        }
                    }
                }

                let (_, transcoder) = self.transcoder.as_mut().expect("set above");
                let packets = match transcode_aac_to_opus(transcoder, timeline_pts, &frame.data) {
                    Ok(packets) => packets,
                    Err(e) => {
                        debug!("Skipped undecodable audio: {e}");
                        return Ok(());
                    }
                };

                self.pending_audio.extend(packets);
            }
            (Kind::Audio, codec) => {
                let Some((mid, pt, _)) = self.audio else {
                    return Ok(());
                };
                let rate = if codec == Codec::Opus {
                    Frequency::FORTY_EIGHT_KHZ
                } else {
                    Frequency::EIGHT_KHZ
                };

                if let Some(writer) = self.rtc.writer(mid) {
                    writer
                        .write(pt, now, MediaTime::new(time, rate), frame.data.to_vec())
                        .map_err(|e| e.to_string())?;
                }
            }
        }

        Ok(())
    }

    fn write_audio(&mut self, time: MediaTime, packet: Vec<u8>) -> Result<(), String> {
        let Some((mid, pt, _)) = self.audio else {
            return Ok(());
        };

        if let Some(writer) = self.rtc.writer(mid) {
            writer
                .write(pt, Instant::now(), time, packet)
                .map_err(|e| e.to_string())?;
        }

        Ok(())
    }
}

fn transcode_aac_to_opus(
    transcoder: &mut AudioConversion,
    pts: i64,
    data: &[u8],
) -> Result<Vec<(MediaTime, Vec<u8>)>, String> {
    let packets = transcoder.convert(pts, data)?;
    Ok(packets
        .into_iter()
        .map(|(pts, packet)| {
            (
                MediaTime::new(pts.max(0) as u64, Frequency::FORTY_EIGHT_KHZ),
                packet,
            )
        })
        .collect())
}

/// Where to send a packet from a socket bound to `local`: an IPv6 socket
/// reaches IPv4 viewers through their mapped address.
fn socket_destination(local: SocketAddr, destination: SocketAddr) -> SocketAddr {
    match (local, destination) {
        (SocketAddr::V6(_), SocketAddr::V4(v4)) => {
            SocketAddr::new(IpAddr::V6(v4.ip().to_ipv6_mapped()), v4.port())
        }
        _ => destination,
    }
}

/// The local ufrag of a STUN binding request: USERNAME is "ours:theirs".
fn stun_username(data: &[u8]) -> Option<String> {
    if data.len() < 20 || data[0] >> 6 != 0 || data[4..8] != [0x21, 0x12, 0xa4, 0x42] {
        return None;
    }

    let mut at = 20;

    while at + 4 <= data.len() {
        let kind = u16::from_be_bytes([data[at], data[at + 1]]);
        let len = u16::from_be_bytes([data[at + 2], data[at + 3]]) as usize;
        let value = data.get(at + 4..at + 4 + len)?;

        if kind == 0x0006 {
            let username = std::str::from_utf8(value).ok()?;
            return username.split(':').next().map(str::to_string);
        }

        at += 4 + len.div_ceil(4) * 4;
    }

    None
}

/// The host name a request reached Frigate at, without its port: an outer
/// proxy's X-Forwarded-Host (nginx passes the browser's Host there when no
/// proxy set one), else Host.
pub fn viewer_host(headers: &axum::http::HeaderMap) -> Option<String> {
    let value = headers
        .get("x-forwarded-host")
        .or_else(|| headers.get(axum::http::header::HOST))?
        .to_str()
        .ok()?;
    let host = value.split(',').next()?.trim();

    let host = if let Some(rest) = host.strip_prefix('[') {
        rest.split(']').next()?
    } else if host.matches(':').count() == 1 {
        host.split(':').next()?
    } else {
        host
    };

    (!host.is_empty()).then(|| host.to_string())
}

async fn resolve_viewer_host(host: &str, port: u16) -> Option<SocketAddr> {
    let ip = match host.parse::<IpAddr>() {
        Ok(ip) => ip,
        Err(_) => {
            let lookup = tokio::net::lookup_host((host, port));
            let addrs = match tokio::time::timeout(HOST_LOOKUP_TIMEOUT, lookup).await {
                Ok(Ok(addrs)) => addrs.collect::<Vec<_>>(),
                Ok(Err(e)) => {
                    debug!("Can't resolve the viewer's host {host}: {e}");
                    return None;
                }
                Err(_) => {
                    debug!("Resolving the viewer's host {host} timed out");
                    return None;
                }
            };
            addrs.iter().find(|a| a.is_ipv4()).or(addrs.first())?.ip()
        }
    };

    (!ip.is_loopback() && !ip.is_unspecified()).then(|| SocketAddr::new(ip, port))
}

fn interface_addresses() -> Vec<IpAddr> {
    let mut out = Vec::new();

    // SAFETY: getifaddrs allocates a list freed with freeifaddrs; each entry
    // is read only while the list lives
    unsafe {
        let mut list: *mut libc::ifaddrs = std::ptr::null_mut();

        if libc::getifaddrs(&mut list) != 0 {
            return out;
        }

        let mut entry = list;

        while !entry.is_null() {
            let addr = (*entry).ifa_addr;

            if !addr.is_null() && (*addr).sa_family as i32 == libc::AF_INET {
                let v4 = &*(addr as *const libc::sockaddr_in);
                let ip = std::net::Ipv4Addr::from(u32::from_be(v4.sin_addr.s_addr));

                if !ip.is_loopback() {
                    out.push(IpAddr::V4(ip));
                }
            }

            entry = (*entry).ifa_next;
        }

        libc::freeifaddrs(list);
    }

    out
}

async fn public_address(server: &str) -> Result<IpAddr, String> {
    let socket = UdpSocket::bind("0.0.0.0:0")
        .await
        .map_err(|e| e.to_string())?;
    let mut request = vec![0x00, 0x01, 0x00, 0x00, 0x21, 0x12, 0xa4, 0x42];
    let transaction: [u8; 12] = rand::random();
    request.extend_from_slice(&transaction);
    socket
        .send_to(&request, server)
        .await
        .map_err(|e| e.to_string())?;

    let mut buf = [0u8; 512];
    let n = tokio::time::timeout(Duration::from_secs(3), socket.recv(&mut buf))
        .await
        .map_err(|_| "no answer".to_string())?
        .map_err(|e| e.to_string())?;
    let data = &buf[..n];
    let mut at = 20;

    while at + 4 <= data.len() {
        let kind = u16::from_be_bytes([data[at], data[at + 1]]);
        let len = u16::from_be_bytes([data[at + 2], data[at + 3]]) as usize;
        let value = data.get(at + 4..at + 4 + len).ok_or("truncated answer")?;

        // XOR-MAPPED-ADDRESS, IPv4
        if kind == 0x0020 && len >= 8 && value[1] == 1 {
            let ip = [
                value[4] ^ 0x21,
                value[5] ^ 0x12,
                value[6] ^ 0xa4,
                value[7] ^ 0x42,
            ];
            return Ok(IpAddr::from(ip));
        }

        at += 4 + len.div_ceil(4) * 4;
    }

    Err("the answer has no address".into())
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU16;

    use retina::codec::{Depacketizer, ParametersRef};

    use super::*;
    use crate::media::Track;

    fn headers(pairs: &[(&'static str, &str)]) -> axum::http::HeaderMap {
        let mut map = axum::http::HeaderMap::new();

        for (name, value) in pairs {
            map.insert(*name, value.parse().unwrap());
        }

        map
    }

    #[tokio::test]
    async fn connectivity_probe_answers_without_camera_frames() {
        use crate::config::Hwaccel;
        use crate::hub::{Context, Hub};
        use str0m::media::{Direction, MediaKind};

        let server = WebRtc::start("127.0.0.1:0", &[], "").await.unwrap();
        let hub = Hub::new(Arc::new(Context::new(
            tokio::runtime::Handle::current(),
            "ffmpeg".into(),
            Hwaccel::None,
            None,
            None,
            Duration::from_secs(2),
        )));
        hub.set("offline", vec![]);
        let stream = hub.get("offline").unwrap();
        let mut rtc = RtcConfig::new().build(Instant::now());
        let mut change = rtc.sdp_api();
        change.add_media(MediaKind::Video, Direction::RecvOnly, None, None, None);
        let (offer, pending) = change.apply().unwrap();
        let (answer, candidates) = tokio::time::timeout(
            Duration::from_secs(1),
            server.start_peer(stream, &offer.to_sdp_string(), None, true),
        )
        .await
        .expect("probe waited for camera tracks")
        .unwrap();
        rtc.sdp_api()
            .accept_answer(
                pending,
                str0m::change::SdpAnswer::from_sdp_string(&answer).unwrap(),
            )
            .unwrap();
        drop(candidates);
        tokio::time::timeout(Duration::from_secs(1), async {
            while !lock(&server.routes).by_ufrag.is_empty() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("probe outlived signaling");
    }

    #[test]
    fn the_viewer_host_comes_from_the_forwarded_host_then_host() {
        let forwarded = headers(&[
            ("x-forwarded-host", "surveillance.example.com, proxy.lan"),
            ("host", "frigate:8971"),
        ]);
        assert_eq!(
            viewer_host(&forwarded).as_deref(),
            Some("surveillance.example.com")
        );
        assert_eq!(
            viewer_host(&headers(&[("host", "192.168.1.10:8971")])).as_deref(),
            Some("192.168.1.10")
        );
        assert_eq!(
            viewer_host(&headers(&[("host", "[fd00::5]:8971")])).as_deref(),
            Some("fd00::5")
        );
        assert_eq!(viewer_host(&headers(&[])), None);
    }

    #[tokio::test]
    async fn the_viewer_host_is_offered_on_the_webrtc_port() {
        assert_eq!(
            resolve_viewer_host("192.168.1.10", 8555).await,
            Some("192.168.1.10:8555".parse().unwrap())
        );
        assert_eq!(resolve_viewer_host("127.0.0.1", 8555).await, None);
        assert_eq!(resolve_viewer_host("localhost", 8555).await, None);
        assert_eq!(
            resolve_viewer_host("no-such-host.invalid", 8555).await,
            None
        );
    }

    #[test]
    fn a_key_frame_backlog_is_placed_at_the_live_edge() {
        let mut clock = LiveClock::default();
        let backlog: Vec<i64> = (0..50)
            .map(|i| clock.place(i * 3600, 2.0 - f64::from(i as u32) * 0.04, 90_000))
            .collect();

        assert_eq!(backlog[0], 171_000);
        assert!(backlog.windows(2).all(|w| w[1] > w[0]));
        assert!(backlog[47] - backlog[0] == 47 * CATCH_UP_STEP);

        let live: Vec<i64> = (50..60)
            .map(|i| clock.place(i * 3600, 0.01, 90_000))
            .collect();
        assert!(live[0] > *backlog.last().unwrap());
        assert!(live.windows(2).all(|w| w[1] - w[0] == 3600));
    }

    #[test]
    fn frames_on_time_keep_their_timestamps() {
        let mut clock = LiveClock::default();

        for i in 0..100 {
            let jitter = f64::from((i % 5) as u32) * 0.02;
            assert_eq!(clock.place(i * 3000, jitter, 90_000), i * 3000);
        }
    }

    #[test]
    fn stun_requests_name_the_local_ufrag() {
        let mut packet = vec![0x00, 0x01, 0x00, 0x0c, 0x21, 0x12, 0xa4, 0x42];
        packet.extend_from_slice(&[0; 12]);
        packet.extend_from_slice(&[0x00, 0x06, 0x00, 0x09]);
        packet.extend_from_slice(b"abcd:wxyz\0\0\0");

        assert_eq!(stun_username(&packet).as_deref(), Some("abcd"));
        assert_eq!(stun_username(&[0x80, 0x60, 0, 0]), None);
    }

    #[test]
    fn aac_to_opus_transcoding_stays_anchored_across_gaps_and_skew() {
        let depacketizer =
            Depacketizer::new("audio", "pcma", 8000, NonZeroU16::new(1), None).unwrap();
        let Some(ParametersRef::Audio(params)) = depacketizer.parameters() else {
            panic!("no parameters");
        };
        let pcma = Track {
            codec: Codec::Pcma,
            clock_rate: 8000,
            channels: 1,
            video: None,
            audio: Some(params.clone()),
        };
        let mut aac_maker = AudioConversion::new(&pcma, Codec::Aac).unwrap();
        let mut aac_packets = Vec::new();
        for i in 0..160i64 {
            aac_packets.extend(aac_maker.convert(i * 160, &[0xd5; 160]).unwrap());
        }
        assert!(aac_packets.len() >= 20);

        let Ok(mut transcoder) = AudioConversion::new(&aac_maker.track, Codec::Opus) else {
            return;
        };

        let mut emitted = Vec::new();
        let mut last_in_48k = 0i64;
        for (idx, (_, data)) in aac_packets.iter().enumerate() {
            let gap = if idx >= 10 { 8000 } else { 0 };
            let in_pts_8k = idx as i64 * 1034 + gap;
            last_in_48k = in_pts_8k * 6;
            for (time, _) in transcode_aac_to_opus(&mut transcoder, in_pts_8k, data).unwrap() {
                emitted.push(time.numer() as i64);
            }
        }

        assert!(emitted.len() > 20, "emitted {} packets", emitted.len());
        assert!(
            emitted.windows(2).all(|w| w[1] > w[0]),
            "Opus MediaTime was not strictly monotonic"
        );
        let final_pts = *emitted.last().unwrap();
        let drift_48k = (last_in_48k - final_pts).abs();
        assert!(
            drift_48k < 48_000 / 2,
            "WebRTC AAC->Opus drifted by {drift_48k} ticks at 48 kHz"
        );
    }
}
