//! The RTSP restream on port 8554.
//!
//! Players (Home Assistant, VLC, ffmpeg) PLAY a stream by name over TCP, as
//! with go2rtc, which never supported UDP here either. ffmpeg children that
//! feed sources the server can't read itself ANNOUNCE and RECORD to a secret
//! path, and what they send is depacketized like a camera's RTP.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::num::{NonZeroU16, NonZeroU32};
use std::sync::Arc;
use std::time::{Duration, Instant};

use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64;
use bytes::Bytes;
use retina::codec::{CodecItem, Depacketizer, FrameFormat, ParametersRef};
use retina::rtp::PacketMeta;
use retina::testutil::DepacketizeBuf;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::tcp::OwnedReadHalf;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;

use crate::hub::{Hub, RecvError, Subscription, VIEWER_MAX_DELAY, lock};
use crate::media::{Codec, Frame, Kind, Track, Tracks, nal_units, unix_now};
use crate::timeline::{PtsSanitizer, Timeline};
use crate::{debug, info, warning};

/// Path prefix ffmpeg children publish to, followed by their token.
pub const PUBLISH_PREFIX: &str = "__publish_";

/// RTP payload bytes per packet. Interleaved TCP could carry more, but some
/// players size their buffers for network MTUs.
const MAX_PAYLOAD: usize = 1400;

const MAX_LINE: usize = 8192;
const MAX_LINES: usize = 100;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const DESCRIBE_TIMEOUT: Duration = Duration::from_secs(15);

pub enum Publish {
    Tracks(Arc<Tracks>),
    Frame(Frame),
}

#[derive(Clone)]
pub struct Auth {
    pub username: String,
    pub password: String,
}

pub async fn serve(listener: TcpListener, hub: Arc<Hub>, auth: Option<Auth>) {
    loop {
        let (socket, peer) = match listener.accept().await {
            Ok(accepted) => accepted,
            Err(e) => {
                warning!("RTSP accept failed: {e}");
                tokio::time::sleep(Duration::from_millis(100)).await;
                continue;
            }
        };

        let _ = socket.set_nodelay(true);
        let hub = hub.clone();
        let auth = auth.clone();
        tokio::spawn(async move {
            if let Err(e) = Connection::new(hub, auth, peer).run(socket).await {
                debug!("RTSP connection from {peer} ended: {e}");
            }
        });
    }
}

type Reply = (Vec<(&'static str, String)>, Vec<u8>);

struct Request {
    method: String,
    uri: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Request {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

enum Incoming {
    Request(Request),
    Data(u8, Bytes),
}

struct AbortOnDrop<T>(tokio::task::JoinHandle<T>);

impl<T> Drop for AbortOnDrop<T> {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Reads requests and interleaved packets until the connection closes. It
/// runs as its own task, so a half read message is never dropped while the
/// connection writes media.
async fn read_incoming(read: OwnedReadHalf, tx: mpsc::Sender<Incoming>) -> Result<(), String> {
    let mut reader = BufReader::with_capacity(64 << 10, read);

    loop {
        let first = {
            let buf = reader.fill_buf().await.map_err(|e| e.to_string())?;

            if buf.is_empty() {
                return Ok(());
            }

            buf[0]
        };

        let incoming = if first == b'$' {
            let mut header = [0u8; 4];
            reader
                .read_exact(&mut header)
                .await
                .map_err(|e| e.to_string())?;
            let len = u16::from_be_bytes([header[2], header[3]]) as usize;
            let mut data = vec![0u8; len];
            reader
                .read_exact(&mut data)
                .await
                .map_err(|e| e.to_string())?;
            Incoming::Data(header[1], data.into())
        } else {
            match tokio::time::timeout(REQUEST_TIMEOUT, read_request(&mut reader)).await {
                Err(_) => return Err("request not finished in time".into()),
                Ok(Err(e)) => return Err(e),
                Ok(Ok(None)) => return Ok(()),
                Ok(Ok(Some(request))) => Incoming::Request(request),
            }
        };

        if tx.send(incoming).await.is_err() {
            return Ok(());
        }
    }
}

/// One request, None when the connection closed. Lines are capped as read.
async fn read_request(reader: &mut BufReader<OwnedReadHalf>) -> Result<Option<Request>, String> {
    let mut line = String::new();
    let mut lines = Vec::new();

    loop {
        line.clear();
        let n = (&mut *reader)
            .take(MAX_LINE as u64 + 1)
            .read_line(&mut line)
            .await
            .map_err(|e| e.to_string())?;

        if n == 0 {
            return Ok(None);
        }

        if line.len() > MAX_LINE || lines.len() > MAX_LINES {
            return Err("request too large".into());
        }

        let trimmed = line.trim_end();

        if trimmed.is_empty() {
            if lines.is_empty() {
                // stray line break between messages
                continue;
            }
            break;
        }

        lines.push(trimmed.to_string());
    }

    let mut parts = lines[0].split_whitespace();
    let method = parts.next().unwrap_or_default().to_string();
    let uri = parts.next().unwrap_or_default().to_string();
    let headers: Vec<(String, String)> = lines[1..]
        .iter()
        .filter_map(|l| l.split_once(':'))
        .map(|(n, v)| (n.trim().to_string(), v.trim().to_string()))
        .collect();
    let len = headers
        .iter()
        .find(|(n, _)| n.eq_ignore_ascii_case("content-length"))
        .and_then(|(_, v)| v.parse::<usize>().ok())
        .unwrap_or(0);

    if len > 1 << 20 {
        return Err("request body too large".into());
    }

    let mut body = vec![0u8; len];
    reader
        .read_exact(&mut body)
        .await
        .map_err(|e| e.to_string())?;
    Ok(Some(Request {
        method,
        uri,
        headers,
        body,
    }))
}

struct Play {
    sub: Subscription,
    tracks: Arc<Tracks>,
    channels: HashMap<Kind, u8>,
    writers: HashMap<Kind, RtpWriter>,
    timelines: HashMap<Kind, Timeline>,
    playing: bool,
    need_key: bool,
}

struct Record {
    medias: Vec<SdpMedia>,
    channels: HashMap<u8, usize>,
    inputs: Vec<Option<RtpInput>>,
    tx: mpsc::Sender<Publish>,
    session: u64,
    tracks: Option<Arc<Tracks>>,
    video_pts: Option<PtsSanitizer>,
    audio_pts: Option<PtsSanitizer>,
}

struct Connection {
    hub: Arc<Hub>,
    auth: Option<Auth>,
    peer: SocketAddr,
    session_id: String,
    play: Option<Play>,
    record: Option<Record>,
}

impl Connection {
    fn new(hub: Arc<Hub>, auth: Option<Auth>, peer: SocketAddr) -> Self {
        Self {
            hub,
            auth,
            peer,
            session_id: format!("{:016x}", rand::random::<u64>()),
            play: None,
            record: None,
        }
    }

    async fn run(mut self, socket: TcpStream) -> Result<(), String> {
        let (read, mut write) = socket.into_split();
        let (tx, mut rx) = mpsc::channel(256);
        let _reader = AbortOnDrop(tokio::spawn(read_incoming(read, tx)));

        loop {
            let playing = self.play.as_ref().is_some_and(|p| p.playing);

            tokio::select! {
                incoming = rx.recv() => {
                    let Some(incoming) = incoming else { return Ok(()) };

                    match incoming {
                        Incoming::Request(request) => {
                            let response = self.handle(request).await;
                            write.write_all(&response).await.map_err(|e| e.to_string())?;
                        }
                        Incoming::Data(channel, data) => self.received(channel, data).await?,
                    }
                }
                result = recv_frame(&mut self.play), if playing => {
                    let Some(frame) = result? else { continue };
                    let play = self.play.as_mut().expect("playing without a session");
                    let packets = play.packetize(&frame);

                    if !packets.is_empty() {
                        write.write_all(&packets).await.map_err(|e| e.to_string())?;
                    }
                }
            }
        }
    }

    fn authorized(&self, request: &Request) -> bool {
        let Some(auth) = &self.auth else {
            return true;
        };

        let expected = BASE64.encode(format!("{}:{}", auth.username, auth.password));
        request
            .header("Authorization")
            .and_then(|v| v.strip_prefix("Basic "))
            .is_some_and(|v| v.trim() == expected)
    }

    async fn handle(&mut self, request: Request) -> Vec<u8> {
        let cseq = request.header("CSeq").unwrap_or("0").to_string();
        let path = stream_path(&request.uri);
        let publishing = path.starts_with(PUBLISH_PREFIX);

        if request.method == "OPTIONS" {
            return response(
                &cseq,
                "200 OK",
                &[(
                    "Public",
                    "OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN, GET_PARAMETER, ANNOUNCE, RECORD",
                )],
                b"",
            );
        }

        // ffmpeg children publish from this host to a path nobody else knows
        // a listener on [::] sees IPv4 peers as ::ffff:a.b.c.d
        if publishing && !self.peer.ip().to_canonical().is_loopback() {
            return response(&cseq, "403 Forbidden", &[], b"");
        }

        if !publishing && !self.authorized(&request) {
            return response(
                &cseq,
                "401 Unauthorized",
                &[("WWW-Authenticate", "Basic realm=\"frigate\"")],
                b"",
            );
        }

        let result = match request.method.as_str() {
            "DESCRIBE" => self.describe(&path, &request).await,
            "ANNOUNCE" => self.announce(&path, &request),
            "SETUP" => self.setup(&request),
            "PLAY" => self.start_playing(),
            "RECORD" => {
                if self.record.is_some() {
                    Ok((Vec::new(), Vec::new()))
                } else {
                    Err("455 Method Not Valid in This State".to_string())
                }
            }
            "GET_PARAMETER" | "SET_PARAMETER" => Ok((Vec::new(), Vec::new())),
            "TEARDOWN" => {
                self.play = None;
                self.record = None;
                Ok((Vec::new(), Vec::new()))
            }
            _ => Err("501 Not Implemented".to_string()),
        };

        match result {
            Ok((headers, body)) => {
                let mut headers: Vec<(&str, &str)> =
                    headers.iter().map(|(n, v)| (*n, v.as_str())).collect();
                let session = format!("{};timeout=60", self.session_id);

                if matches!(request.method.as_str(), "SETUP" | "PLAY" | "RECORD") {
                    headers.push(("Session", &session));
                }

                response(&cseq, "200 OK", &headers, &body)
            }
            Err(status) => response(&cseq, &status, &[], b""),
        }
    }

    async fn describe(&mut self, path: &str, request: &Request) -> Result<Reply, String> {
        let Some(stream) = self.hub.get_public(path) else {
            return Err("404 Not Found".into());
        };

        let mut sub = stream
            .subscribe(&format!("rtsp {}", self.peer))
            .live(VIEWER_MAX_DELAY);
        let Some(tracks) = sub.wait_tracks(DESCRIBE_TIMEOUT).await else {
            return Err("404 Not Found".into());
        };

        let sdp = describe_sdp(&tracks);
        self.play = Some(Play {
            sub,
            tracks,
            channels: HashMap::new(),
            writers: HashMap::new(),
            timelines: HashMap::new(),
            playing: false,
            need_key: true,
        });

        Ok((
            vec![
                ("Content-Type", "application/sdp".into()),
                (
                    "Content-Base",
                    format!("{}/", request.uri.trim_end_matches('/')),
                ),
            ],
            sdp.into_bytes(),
        ))
    }

    fn announce(&mut self, path: &str, request: &Request) -> Result<Reply, String> {
        let Some(tx) = lock(&self.hub.ctx.publishers).get(path).cloned() else {
            return Err("404 Not Found".into());
        };

        let medias = parse_sdp(&String::from_utf8_lossy(&request.body));

        if medias.is_empty() {
            return Err("415 Unsupported Media Type".into());
        }

        self.record = Some(Record {
            inputs: medias.iter().map(|_| None).collect(),
            medias,
            channels: HashMap::new(),
            tx,
            session: self.hub.ctx.new_session(),
            tracks: None,
            video_pts: None,
            audio_pts: None,
        });
        Ok((Vec::new(), Vec::new()))
    }

    fn setup(&mut self, request: &Request) -> Result<Reply, String> {
        let transport = request.header("Transport").unwrap_or_default();

        if !transport.contains("TCP") {
            return Err("461 Unsupported Transport".into());
        }

        let channel = transport
            .split(';')
            .find_map(|p| p.trim().strip_prefix("interleaved="))
            .and_then(|v| v.split('-').next())
            .and_then(|v| v.parse::<u8>().ok());

        if let Some(record) = &mut self.record {
            let index = record
                .medias
                .iter()
                .position(|m| {
                    m.control
                        .as_ref()
                        .is_some_and(|c| request.uri.ends_with(c.as_str()))
                })
                .unwrap_or(record.channels.len());

            if index >= record.medias.len() {
                return Err("404 Not Found".into());
            }

            let channel = channel.unwrap_or(index as u8 * 2);
            record.channels.insert(channel, index);
            record.inputs[index] = RtpInput::new(&record.medias[index], index);

            return Ok((
                vec![(
                    "Transport",
                    format!(
                        "RTP/AVP/TCP;unicast;interleaved={}-{};mode=record",
                        channel,
                        channel + 1
                    ),
                )],
                Vec::new(),
            ));
        }

        let Some(play) = &mut self.play else {
            return Err("455 Method Not Valid in This State".into());
        };

        // a client may SETUP the stream's URL directly without DESCRIBE's
        // track URLs when there is one track
        let kind = match track_id(&request.uri) {
            Some(0) => Kind::Video,
            Some(1) => Kind::Audio,
            _ if play.tracks.video.is_some() => Kind::Video,
            _ => Kind::Audio,
        };

        if play.tracks.get(kind).is_none() {
            return Err("404 Not Found".into());
        }

        let channel = channel.unwrap_or(play.channels.len() as u8 * 2);
        play.channels.insert(kind, channel);
        let track = play.tracks.get(kind).expect("checked above");
        play.writers
            .insert(kind, RtpWriter::new(channel, payload_type(track)));

        Ok((
            vec![(
                "Transport",
                format!(
                    "RTP/AVP/TCP;unicast;interleaved={}-{}",
                    channel,
                    channel + 1
                ),
            )],
            Vec::new(),
        ))
    }

    fn start_playing(&mut self) -> Result<Reply, String> {
        let Some(play) = &mut self.play else {
            return Err("455 Method Not Valid in This State".into());
        };

        if play.channels.is_empty() {
            return Err("455 Method Not Valid in This State".into());
        }

        play.playing = true;
        info!("Restreaming {} to {}", play.sub.stream().name, self.peer);
        Ok((vec![("Range", "npt=0.000-".into())], Vec::new()))
    }

    /// An interleaved packet: RTCP from players, which is ignored, or media
    /// from a publisher.
    async fn received(&mut self, channel: u8, data: Bytes) -> Result<(), String> {
        let Some(record) = &mut self.record else {
            return Ok(());
        };

        let Some(&index) = record.channels.get(&channel) else {
            return Ok(());
        };

        let Some(input) = record.inputs[index].as_mut() else {
            return Ok(());
        };

        for item in input.push(&data) {
            record.publish(index, item).await?;
        }

        Ok(())
    }
}

async fn recv_frame(play: &mut Option<Play>) -> Result<Option<Arc<Frame>>, String> {
    let Some(play) = play else {
        return std::future::pending().await;
    };

    match play.sub.recv().await {
        Ok(frame) => Ok(Some(frame)),
        Err(RecvError::Lagged(n)) => {
            debug!("RTSP player fell {n} frames behind");
            play.need_key = true;
            Ok(None)
        }
        Err(RecvError::Closed) => Err("stream removed".into()),
    }
}

impl Play {
    fn packetize(&mut self, frame: &Frame) -> Vec<u8> {
        let Some(writer) = self.writers.get_mut(&frame.kind) else {
            return Vec::new();
        };

        // the SDP the player got describes these codecs, so a source that
        // reconnected with others can't continue here
        let same_codec = |kind| {
            frame.tracks.get(kind).map(|t| t.codec) == self.tracks.get(kind).map(|t| t.codec)
        };

        if !same_codec(Kind::Video) || !same_codec(Kind::Audio) {
            return Vec::new();
        }

        if frame.kind == Kind::Video {
            if self.need_key && !frame.key {
                return Vec::new();
            }

            self.need_key = false;
        } else if self.need_key && self.tracks.video.is_some() {
            return Vec::new();
        }

        let track = frame.track();
        let pts = self
            .timelines
            .entry(frame.kind)
            .or_insert_with(|| Timeline::new(track.clock_rate))
            .map(frame);
        let timestamp = writer.base.wrapping_add(pts as u32);
        let mut out = Vec::with_capacity(frame.data.len() + 64);

        match track.codec {
            Codec::H264 => {
                let params = if frame.key {
                    track.parameter_sets()
                } else {
                    Vec::new()
                };
                let nals: Vec<&[u8]> = params
                    .iter()
                    .map(|p| &p[..])
                    .chain(nal_units(&frame.data))
                    .collect();

                for (i, nal) in nals.iter().enumerate() {
                    packetize_h264(writer, &mut out, timestamp, nal, i == nals.len() - 1);
                }
            }
            Codec::H265 => {
                let params = if frame.key {
                    track.parameter_sets()
                } else {
                    Vec::new()
                };
                let nals: Vec<&[u8]> = params
                    .iter()
                    .map(|p| &p[..])
                    .chain(nal_units(&frame.data))
                    .collect();

                for (i, nal) in nals.iter().enumerate() {
                    packetize_h265(writer, &mut out, timestamp, nal, i == nals.len() - 1);
                }
            }
            Codec::Aac => {
                let len = frame.data.len();
                let header = [0x00, 0x10, (len >> 5) as u8, ((len & 0x1f) << 3) as u8];
                writer.write(&mut out, true, timestamp, &[&header, &frame.data]);
            }
            Codec::Opus | Codec::Pcma | Codec::Pcmu => {
                writer.write(&mut out, true, timestamp, &[&frame.data]);
            }
        }

        out
    }
}

impl Record {
    async fn publish(&mut self, index: usize, item: CodecItem) -> Result<(), String> {
        let _ = index;
        let (kind, raw_pts, clock_rate, key, new_parameters, data) = match item {
            CodecItem::VideoFrame(frame) => {
                let ts = frame.timestamp();
                let key = frame.is_random_access_point();
                let new_parameters = frame.has_new_parameters();
                (
                    Kind::Video,
                    ts.elapsed(),
                    ts.clock_rate().get(),
                    key,
                    new_parameters,
                    frame.into_data(),
                )
            }
            CodecItem::AudioFrame(frame) => {
                let ts = frame.timestamp();
                (
                    Kind::Audio,
                    ts.elapsed(),
                    ts.clock_rate().get(),
                    true,
                    false,
                    frame.data().to_vec(),
                )
            }
            _ => return Ok(()),
        };

        if self.tracks.is_none() || new_parameters {
            match self.build_tracks() {
                Some(tracks) => {
                    self.tracks = Some(tracks.clone());
                    self.tx
                        .send(Publish::Tracks(tracks))
                        .await
                        .map_err(|_| "source closed".to_string())?;
                }
                // video parameters arrive with the first key frame
                None => return Ok(()),
            }
        }

        let tracks = self.tracks.clone().expect("built above");

        if tracks.get(kind).is_none() {
            return Ok(());
        }

        let sanitizer = match kind {
            Kind::Video => self
                .video_pts
                .get_or_insert_with(|| PtsSanitizer::reordering(clock_rate)),
            Kind::Audio => self
                .audio_pts
                .get_or_insert_with(|| PtsSanitizer::new(clock_rate)),
        };
        let (pts, cts) = sanitizer.sanitize_reordered(raw_pts, Instant::now());

        self.tx
            .send(Publish::Frame(Frame {
                tracks,
                kind,
                pts,
                cts,
                key,
                data: data.into(),
                wall: unix_now(),
            }))
            .await
            .map_err(|_| "source closed".to_string())
    }

    fn build_tracks(&self) -> Option<Arc<Tracks>> {
        let mut tracks = Tracks {
            session: self.session,
            video: None,
            audio: None,
        };

        for input in self.inputs.iter().flatten() {
            let track = input.track()?;
            let slot = if track.codec.is_video() {
                &mut tracks.video
            } else {
                &mut tracks.audio
            };

            if slot.is_none() {
                *slot = Some(track);
            }
        }

        Some(Arc::new(tracks))
    }
}

struct RtpInput {
    codec: Codec,
    clock_rate: u32,
    stream_id: usize,
    depacketizer: Depacketizer,
    buf: DepacketizeBuf,
    start: Option<u32>,
    last: Option<i64>,
}

impl RtpInput {
    fn new(media: &SdpMedia, stream_id: usize) -> Option<Self> {
        let codec = Codec::from_encoding(&media.media, &media.encoding)?;
        let mut depacketizer = Depacketizer::new(
            &media.media,
            &media.encoding.to_ascii_lowercase(),
            media.clock_rate,
            media.channels.and_then(NonZeroU16::new),
            media.fmtp.as_deref(),
        )
        .map_err(|e| warning!("Can't read published {}: {e}", media.encoding))
        .ok()?;
        depacketizer.set_frame_format(FrameFormat::MP4);

        Some(Self {
            codec,
            clock_rate: media.clock_rate,
            stream_id,
            depacketizer,
            buf: DepacketizeBuf::new(256 << 10),
            start: None,
            last: None,
        })
    }

    fn track(&self) -> Option<Track> {
        let mut track = Track {
            codec: self.codec,
            clock_rate: self.clock_rate,
            channels: 1,
            video: None,
            audio: None,
        };

        match self.depacketizer.parameters() {
            Some(ParametersRef::Video(video)) => track.video = Some(video.clone()),
            Some(ParametersRef::Audio(audio)) => {
                track.channels = audio.channels().get();
                track.audio = Some(audio.clone());
            }
            _ if self.codec.is_video() => return None,
            _ => {}
        }

        Some(track)
    }

    fn push(&mut self, packet: &[u8]) -> Vec<CodecItem> {
        let Some(rtp) = parse_rtp(packet) else {
            return Vec::new();
        };

        let start = *self.start.get_or_insert(rtp.timestamp);
        // extend the 32-bit timestamp, which wraps every 13 hours at 90 kHz
        let extended = match self.last {
            None => rtp.timestamp as i64,
            Some(last) => {
                let delta = rtp.timestamp.wrapping_sub(last as u32) as i32 as i64;
                last + delta
            }
        };
        self.last = Some(extended);

        let Some(timestamp) = NonZeroU32::new(self.clock_rate)
            .and_then(|rate| retina::Timestamp::new(extended, rate, start))
        else {
            return Vec::new();
        };

        let meta = PacketMeta {
            ctx: retina::PacketContext::dummy(),
            stream_id: self.stream_id,
            timestamp,
            sequence_number: rtp.sequence,
            ssrc: rtp.ssrc,
            mark: rtp.marker,
            loss: 0,
        };

        if let Err(e) = self.buf.push(&mut self.depacketizer, meta, rtp.payload) {
            debug!("Dropped a published packet: {e}");
            return Vec::new();
        }

        let mut items = Vec::new();

        while let Some(item) = self.depacketizer.pull() {
            match item {
                Ok(item) => items.push(item),
                Err(e) => debug!("Dropped a published frame: {e:?}"),
            }
        }

        items
    }
}

struct Rtp<'a> {
    marker: bool,
    sequence: u16,
    timestamp: u32,
    ssrc: u32,
    payload: &'a [u8],
}

fn parse_rtp(packet: &[u8]) -> Option<Rtp<'_>> {
    if packet.len() < 12 || packet[0] >> 6 != 2 {
        return None;
    }

    let csrcs = (packet[0] & 0x0f) as usize;
    let mut start = 12 + 4 * csrcs;
    let mut end = packet.len();

    if packet[0] & 0x10 != 0 {
        let header = packet.get(start..start + 4)?;
        start += 4 + 4 * u16::from_be_bytes([header[2], header[3]]) as usize;
    }

    if packet[0] & 0x20 != 0 {
        end = end.checked_sub(*packet.last()? as usize)?;
    }

    Some(Rtp {
        marker: packet[1] & 0x80 != 0,
        sequence: u16::from_be_bytes([packet[2], packet[3]]),
        timestamp: u32::from_be_bytes([packet[4], packet[5], packet[6], packet[7]]),
        ssrc: u32::from_be_bytes([packet[8], packet[9], packet[10], packet[11]]),
        payload: packet.get(start..end)?,
    })
}

struct RtpWriter {
    channel: u8,
    payload_type: u8,
    ssrc: u32,
    sequence: u16,
    /// Random start, as RFC 3550 asks.
    base: u32,
}

impl RtpWriter {
    fn new(channel: u8, payload_type: u8) -> Self {
        Self {
            channel,
            payload_type,
            ssrc: rand::random(),
            sequence: rand::random(),
            base: rand::random(),
        }
    }

    fn write(&mut self, out: &mut Vec<u8>, marker: bool, timestamp: u32, parts: &[&[u8]]) {
        let len = 12 + parts.iter().map(|p| p.len()).sum::<usize>();
        out.push(b'$');
        out.push(self.channel);
        out.extend_from_slice(&(len as u16).to_be_bytes());
        out.push(0x80);
        out.push(self.payload_type | if marker { 0x80 } else { 0 });
        out.extend_from_slice(&self.sequence.to_be_bytes());
        out.extend_from_slice(&timestamp.to_be_bytes());
        out.extend_from_slice(&self.ssrc.to_be_bytes());

        for part in parts {
            out.extend_from_slice(part);
        }

        self.sequence = self.sequence.wrapping_add(1);
    }
}

/// RFC 6184: a NAL unit alone, or in FU-A fragments when too large.
fn packetize_h264(
    writer: &mut RtpWriter,
    out: &mut Vec<u8>,
    timestamp: u32,
    nal: &[u8],
    last: bool,
) {
    if nal.is_empty() {
        return;
    }

    if nal.len() <= MAX_PAYLOAD {
        writer.write(out, last, timestamp, &[nal]);
        return;
    }

    let indicator = (nal[0] & 0xe0) | 28;
    let nal_type = nal[0] & 0x1f;
    let chunks: Vec<&[u8]> = nal[1..].chunks(MAX_PAYLOAD - 2).collect();

    for (i, chunk) in chunks.iter().enumerate() {
        let start = if i == 0 { 0x80 } else { 0 };
        let end = if i == chunks.len() - 1 { 0x40 } else { 0 };
        let header = [indicator, start | end | nal_type];
        writer.write(out, last && end != 0, timestamp, &[&header, chunk]);
    }
}

/// RFC 7798: a NAL unit alone, or in fragmentation units when too large.
fn packetize_h265(
    writer: &mut RtpWriter,
    out: &mut Vec<u8>,
    timestamp: u32,
    nal: &[u8],
    last: bool,
) {
    if nal.len() < 2 {
        return;
    }

    if nal.len() <= MAX_PAYLOAD {
        writer.write(out, last, timestamp, &[nal]);
        return;
    }

    let nal_type = (nal[0] >> 1) & 0x3f;
    let payload_header = [(nal[0] & 0x81) | (49 << 1), nal[1]];
    let chunks: Vec<&[u8]> = nal[2..].chunks(MAX_PAYLOAD - 3).collect();

    for (i, chunk) in chunks.iter().enumerate() {
        let start = if i == 0 { 0x80 } else { 0 };
        let end = if i == chunks.len() - 1 { 0x40 } else { 0 };
        let header = [payload_header[0], payload_header[1], start | end | nal_type];
        writer.write(out, last && end != 0, timestamp, &[&header, chunk]);
    }
}

fn payload_type(track: &Track) -> u8 {
    match track.codec {
        Codec::Pcmu if track.clock_rate == 8000 && track.channels == 1 => 0,
        Codec::Pcma if track.clock_rate == 8000 && track.channels == 1 => 8,
        Codec::H264 | Codec::H265 => 96,
        _ => 97,
    }
}

fn hex(data: &[u8]) -> String {
    data.iter().map(|b| format!("{b:02x}")).collect()
}

/// The SDP DESCRIBE answers with: video as track 0 and audio as track 1.
pub fn describe_sdp(tracks: &Tracks) -> String {
    let mut sdp = String::from(
        "v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\ns=Frigate\r\nc=IN IP4 0.0.0.0\r\nt=0 0\r\na=control:*\r\n",
    );

    for (id, track) in [(0, &tracks.video), (1, &tracks.audio)] {
        let Some(track) = track else { continue };
        let pt = payload_type(track);
        let kind = if track.codec.is_video() {
            "video"
        } else {
            "audio"
        };
        sdp += &format!("m={kind} 0 RTP/AVP {pt}\r\n");

        match track.codec {
            Codec::H264 => {
                let sets = track.parameter_sets();
                sdp += &format!("a=rtpmap:{pt} H264/90000\r\n");

                if let [sps, pps] = &sets[..] {
                    let profile = sps.get(1..4).map(hex).unwrap_or_default();
                    sdp += &format!(
                        "a=fmtp:{pt} packetization-mode=1;profile-level-id={profile};sprop-parameter-sets={},{}\r\n",
                        BASE64.encode(sps),
                        BASE64.encode(pps)
                    );
                }
            }
            Codec::H265 => {
                let sets = track.parameter_sets();
                sdp += &format!("a=rtpmap:{pt} H265/90000\r\n");

                if let [vps, sps, pps] = &sets[..] {
                    sdp += &format!(
                        "a=fmtp:{pt} sprop-vps={};sprop-sps={};sprop-pps={}\r\n",
                        BASE64.encode(vps),
                        BASE64.encode(sps),
                        BASE64.encode(pps)
                    );
                }
            }
            Codec::Aac => {
                let config = track
                    .audio
                    .as_ref()
                    .map(|a| hex(a.extra_data()))
                    .unwrap_or_default();
                sdp += &format!(
                    "a=rtpmap:{pt} MPEG4-GENERIC/{}/{}\r\na=fmtp:{pt} streamtype=5;profile-level-id=1;mode=AAC-hbr;sizelength=13;indexlength=3;indexdeltalength=3;config={config}\r\n",
                    track.clock_rate, track.channels
                );
            }
            Codec::Opus => {
                sdp += &format!("a=rtpmap:{pt} opus/48000/2\r\n");
            }
            Codec::Pcma | Codec::Pcmu => {
                let name = if track.codec == Codec::Pcma {
                    "PCMA"
                } else {
                    "PCMU"
                };
                let channels = if track.channels > 1 {
                    format!("/{}", track.channels)
                } else {
                    String::new()
                };
                sdp += &format!("a=rtpmap:{pt} {name}/{}{channels}\r\n", track.clock_rate);
            }
        }

        sdp += &format!("a=control:trackID={id}\r\n");
    }

    sdp
}

#[derive(Clone, Debug, PartialEq)]
pub struct SdpMedia {
    pub media: String,
    pub payload_type: u8,
    pub encoding: String,
    pub clock_rate: u32,
    pub channels: Option<u16>,
    pub fmtp: Option<String>,
    pub control: Option<String>,
}

/// The media sections of an SDP, with the attributes of each one's first
/// payload type.
pub fn parse_sdp(sdp: &str) -> Vec<SdpMedia> {
    let mut medias: Vec<SdpMedia> = Vec::new();

    for line in sdp.lines().map(str::trim) {
        if let Some(m) = line.strip_prefix("m=") {
            let mut parts = m.split_whitespace();
            let media = parts.next().unwrap_or_default().to_string();
            let payload_type = parts.nth(2).and_then(|p| p.parse().ok()).unwrap_or(0);
            // the static payload types that need no rtpmap
            let (encoding, clock_rate) = match payload_type {
                0 => ("PCMU", 8000),
                8 => ("PCMA", 8000),
                _ => ("", 90000),
            };
            medias.push(SdpMedia {
                media,
                payload_type,
                encoding: encoding.to_string(),
                clock_rate,
                channels: None,
                fmtp: None,
                control: None,
            });
            continue;
        }

        let Some(media) = medias.last_mut() else {
            continue;
        };
        let pt_prefix = |attr: &str| format!("a={attr}:{} ", media.payload_type);

        if let Some(map) = line.strip_prefix(&pt_prefix("rtpmap")) {
            let mut parts = map.trim().split('/');
            media.encoding = parts.next().unwrap_or_default().to_string();
            media.clock_rate = parts.next().and_then(|c| c.parse().ok()).unwrap_or(90000);
            media.channels = parts.next().and_then(|c| c.parse().ok());
        } else if let Some(fmtp) = line.strip_prefix(&pt_prefix("fmtp")) {
            media.fmtp = Some(fmtp.trim().to_string());
        } else if let Some(control) = line.strip_prefix("a=control:") {
            media.control = Some(control.to_string());
        }
    }

    medias
}

/// The stream name of a request URI: its path without the track suffix.
pub fn stream_path(uri: &str) -> String {
    let path = match url::Url::parse(uri) {
        Ok(url) => url.path().to_string(),
        Err(_) => uri.split('?').next().unwrap_or_default().to_string(),
    };

    let path = path.trim_matches('/');
    let path = match path.rsplit_once('/') {
        Some((name, last)) if last.starts_with("trackID=") || last.starts_with("streamid=") => name,
        _ => path,
    };

    percent_decode(path)
}

fn track_id(uri: &str) -> Option<u32> {
    uri.rsplit_once("trackID=")
        .and_then(|(_, id)| id.trim_end_matches('/').parse().ok())
}

fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] == b'%'
            && let Some(byte) = text
                .get(i + 1..i + 3)
                .and_then(|h| u8::from_str_radix(h, 16).ok())
        {
            out.push(byte);
            i += 3;
            continue;
        }

        out.push(bytes[i]);
        i += 1;
    }

    String::from_utf8_lossy(&out).into_owned()
}

fn response(cseq: &str, status: &str, headers: &[(&str, &str)], body: &[u8]) -> Vec<u8> {
    let mut out = format!("RTSP/1.0 {status}\r\nCSeq: {cseq}\r\nServer: Frigate\r\n");

    for (name, value) in headers {
        out += &format!("{name}: {value}\r\n");
    }

    if !body.is_empty() {
        out += &format!("Content-Length: {}\r\n", body.len());
    }

    out += "\r\n";
    let mut out = out.into_bytes();
    out.extend_from_slice(body);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn connected() -> (TcpStream, OwnedReadHalf) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap())
            .await
            .unwrap();
        let (server, _) = listener.accept().await.unwrap();
        (client, server.into_split().0)
    }

    #[tokio::test]
    async fn an_endless_request_line_is_refused() {
        let (mut client, read) = connected().await;
        let (tx, _rx) = mpsc::channel(1);
        let reader = tokio::spawn(read_incoming(read, tx));
        let chunk = vec![b'A'; 4096];

        for _ in 0..1024 {
            if client.write_all(&chunk).await.is_err() {
                break;
            }
        }

        let result = tokio::time::timeout(Duration::from_secs(5), reader)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(result, Err("request too large".to_string()));
    }

    #[tokio::test]
    async fn requests_are_still_read_whole() {
        let (mut client, read) = connected().await;
        let (tx, mut rx) = mpsc::channel(1);
        tokio::spawn(read_incoming(read, tx));
        client
            .write_all(
                b"\r\nOPTIONS rtsp://h/x RTSP/1.0\r\nCSeq: 2\r\nContent-Length: 3\r\n\r\nabc",
            )
            .await
            .unwrap();

        let Some(Incoming::Request(request)) = rx.recv().await else {
            panic!("no request");
        };
        assert_eq!(request.method, "OPTIONS");
        assert_eq!(request.header("cseq"), Some("2"));
        assert_eq!(request.body, b"abc");
    }

    #[test]
    fn track_urls_name_their_stream() {
        assert_eq!(
            stream_path("rtsp://127.0.0.1:8554/front_door"),
            "front_door"
        );
        assert_eq!(
            stream_path("rtsp://host:8554/front%20door/trackID=1"),
            "front door"
        );
        assert_eq!(stream_path("rtsp://host/back?video&audio"), "back");
        assert_eq!(track_id("rtsp://host/back/trackID=1"), Some(1));
    }

    #[test]
    fn announced_sdp_is_read_per_media() {
        let sdp = "v=0\r\nm=video 0 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\na=fmtp:96 packetization-mode=1\r\na=control:streamid=0\r\nm=audio 0 RTP/AVP 8\r\na=control:streamid=1\r\n";
        let medias = parse_sdp(sdp);

        assert_eq!(medias.len(), 2);
        assert_eq!(medias[0].encoding, "H264");
        assert_eq!(medias[0].fmtp.as_deref(), Some("packetization-mode=1"));
        assert_eq!(medias[1].encoding, "PCMA");
        assert_eq!(medias[1].clock_rate, 8000);
        assert_eq!(medias[1].control.as_deref(), Some("streamid=1"));
    }

    #[test]
    fn large_h264_nal_units_are_fragmented() {
        let mut writer = RtpWriter::new(0, 96);
        let mut out = Vec::new();
        let nal: Vec<u8> = std::iter::once(0x65)
            .chain(std::iter::repeat_n(7, 3000))
            .collect();

        packetize_h264(&mut writer, &mut out, 0, &nal, true);

        let mut packets = Vec::new();
        let mut rest = &out[..];

        while !rest.is_empty() {
            let len = u16::from_be_bytes([rest[2], rest[3]]) as usize;
            packets.push(&rest[4..4 + len]);
            rest = &rest[4 + len..];
        }

        assert_eq!(packets.len(), 3);
        assert_eq!(packets[0][12..14], [0x7c, 0x85]);
        assert_eq!(packets[1][13], 0x05);
        assert_eq!(packets[2][13], 0x45);
        assert_eq!(packets[0][1] & 0x80, 0);
        assert_eq!(packets[2][1] & 0x80, 0x80);
        let payload: usize = packets.iter().map(|p| p.len() - 14).sum();
        assert_eq!(payload, 3000);
    }

    #[test]
    fn rtp_headers_with_extensions_and_padding_are_skipped() {
        let mut packet = vec![0xb0, 96, 0, 1, 0, 0, 0, 10, 0, 0, 0, 1];
        packet.extend_from_slice(&[0xbe, 0xde, 0, 1, 1, 2, 3, 4]);
        packet.extend_from_slice(&[9, 9, 0, 2]);

        let rtp = parse_rtp(&packet).unwrap();

        assert_eq!(rtp.payload, &[9, 9]);
        assert_eq!(rtp.timestamp, 10);
    }
}
