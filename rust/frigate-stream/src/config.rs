//! What the Python supervisor tells the stream server.
//!
//! The first line on stdin is a [`Config`]. Later lines are [`Command`]s that
//! change cameras and streams while the server runs.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::de::Error as _;
use serde::{Deserialize, Deserializer};

use crate::transcribe::TranscriptionConfig;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// go2rtc compatible HTTP API, proxied by the HTTP server. Only
    /// Frigate and the HTTP server talk to it, so it listens on loopback by
    /// default.
    #[serde(default = "default_api_listen")]
    pub api_listen: String,
    #[serde(default)]
    pub rtsp: RtspConfig,
    #[serde(default)]
    pub webrtc: WebrtcConfig,
    #[serde(default = "default_ffmpeg_path")]
    pub ffmpeg_path: String,
    /// Hardware the `#hardware` option of ffmpeg sources encodes with.
    #[serde(default)]
    pub ffmpeg_hardware: Hwaccel,
    #[serde(default = "default_shm_dir")]
    pub shm_dir: PathBuf,
    #[serde(default = "default_cache_dir")]
    pub cache_dir: PathBuf,
    #[serde(default)]
    pub stats_path: Option<PathBuf>,
    /// Names this run in the stats, so Frigate can tell them from the
    /// stats of a run that has since ended.
    #[serde(default)]
    pub session: Option<String>,
    #[serde(default)]
    pub debug: bool,
    #[serde(default = "default_retry_interval")]
    pub retry_interval: f64,
    #[serde(default)]
    pub streams: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub cameras: BTreeMap<String, CameraConfig>,
    #[serde(default)]
    pub ipc: IpcConfig,
    #[serde(default)]
    pub audio: AudioModelConfig,
    #[serde(default)]
    pub transcription: Option<TranscriptionConfig>,
    /// JSMpeg, preview frames and movies, and Birdseye.
    #[serde(default)]
    pub output: OutputConfig,
}

/// The outputs drawn from the detect frames, applied whole whenever any of
/// it changes.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct OutputConfig {
    /// Where hourly preview movies go (`clips/previews/<camera>`) and where
    /// preview frames wait across a restart.
    #[serde(default = "default_clips_dir")]
    pub clips_dir: PathBuf,
    #[serde(default)]
    pub birdseye: BirdseyeConfig,
    #[serde(default)]
    pub cameras: BTreeMap<String, CameraOutput>,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct BirdseyeConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub restream: bool,
    /// The canvas, already fitted to a supported aspect ratio.
    #[serde(default)]
    pub width: u32,
    #[serde(default)]
    pub height: u32,
    /// The MPEG-1 quantizer for JSMpeg viewers.
    #[serde(default = "default_quality")]
    pub quality: i32,
    #[serde(default)]
    pub inactivity_threshold: f64,
    #[serde(default)]
    pub scaling_factor: f64,
    #[serde(default)]
    pub max_cameras: Option<usize>,
    #[serde(default)]
    pub idle_heartbeat_fps: f64,
    /// A PNG drawn on the empty canvas.
    #[serde(default)]
    pub logo: Option<PathBuf>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CameraOutput {
    /// Enabled right now (a runtime toggle), not only in the config.
    pub enabled: bool,
    /// The detect size, which the frame slots hold.
    pub width: u32,
    pub height: u32,
    /// The JSMpeg picture and its MPEG-1 quantizer.
    pub live_width: u32,
    pub live_height: u32,
    pub live_quality: i32,
    /// Preview frames are written while recording is on.
    pub record: bool,
    pub preview_webp_quality: u32,
    pub preview_bit_rate: i64,
    #[serde(default)]
    pub preview_qmax: Option<i32>,
    /// Frames an object may stand still and still count as active.
    pub stationary_threshold: i64,
    pub birdseye: bool,
    #[serde(default)]
    pub birdseye_modes: Vec<BirdseyeMode>,
    #[serde(default)]
    pub birdseye_order: i64,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BirdseyeMode {
    Continuous,
    Motion,
    AllObjects,
    Alerts,
    Detections,
}

fn default_clips_dir() -> PathBuf {
    PathBuf::from("/media/frigate/clips")
}

fn default_quality() -> i32 {
    8
}

fn default_subscriptions() -> String {
    "ipc:///tmp/cache/proxy_sub".into()
}

/// Frigate's ZeroMQ sockets, which audio detection reports to as the Python
/// audio process did.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IpcConfig {
    /// The main process's REP socket, which takes `[topic, payload]` JSON
    /// requests (InterProcessRequestor).
    #[serde(default = "default_requests")]
    pub requests: String,
    /// The detection proxy's publisher side (DetectionPublisher).
    #[serde(default = "default_detections")]
    pub detections: String,
    /// The detection proxy's subscriber side, which the outputs read the
    /// tracked objects and review updates from.
    #[serde(default = "default_subscriptions")]
    pub subscriptions: String,
}

impl Default for IpcConfig {
    fn default() -> Self {
        Self {
            requests: default_requests(),
            detections: default_detections(),
            subscriptions: default_subscriptions(),
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AudioModelConfig {
    #[serde(default = "default_audio_model")]
    pub model: PathBuf,
    #[serde(default = "default_audio_labelmap")]
    pub labelmap: PathBuf,
    /// The ONNX Runtime library, loaded once a camera detects audio.
    #[serde(default)]
    pub onnxruntime: Option<PathBuf>,
}

impl Default for AudioModelConfig {
    fn default() -> Self {
        Self {
            model: default_audio_model(),
            labelmap: default_audio_labelmap(),
            onnxruntime: None,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RtspConfig {
    /// Address of the RTSP restream, empty to turn it off.
    #[serde(default = "default_rtsp_listen")]
    pub listen: String,
    #[serde(default)]
    pub username: Option<String>,
    #[serde(default)]
    pub password: Option<String>,
}

impl Default for RtspConfig {
    fn default() -> Self {
        Self {
            listen: default_rtsp_listen(),
            username: None,
            password: None,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WebrtcConfig {
    /// UDP and TCP address WebRTC media flows through, empty to turn it off.
    #[serde(default = "default_webrtc_listen")]
    pub listen: String,
    /// Extra ICE candidates as host:port, or stun:port to look up the public
    /// address with STUN.
    #[serde(default)]
    pub candidates: Vec<String>,
    /// STUN server for stun: candidates, as host:port. There is none by
    /// default, so the server doesn't reach the internet on its own.
    #[serde(default)]
    pub stun_server: String,
}

impl Default for WebrtcConfig {
    fn default() -> Self {
        Self {
            listen: default_webrtc_listen(),
            candidates: Vec::new(),
            stun_server: String::new(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Hwaccel {
    #[default]
    None,
    Cuda,
    Vaapi,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    Detect,
    Record,
    RecordSub,
    Audio,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CameraConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    pub inputs: Vec<CameraInput>,
    pub detect: DetectConfig,
    #[serde(default)]
    pub record: RecordConfig,
    /// Audio detection, applied without restarting the camera when only it
    /// changes. The camera's audio isn't read when this is missing or off.
    #[serde(default)]
    pub audio: Option<AudioConfig>,
    /// Live transcription, which runs while audio detection is on. Applied
    /// without restarting the camera too.
    #[serde(default)]
    pub transcription: bool,
}

impl CameraConfig {
    pub fn same_except_audio(&self, other: &Self) -> bool {
        self.enabled == other.enabled
            && self.inputs == other.inputs
            && self.detect == other.detect
            && self.record == other.record
    }

    pub fn stream_for(&self, role: Role) -> Option<&str> {
        self.inputs
            .iter()
            .find(|input| input.roles.contains(&role))
            .map(|input| input.stream.as_str())
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CameraInput {
    pub stream: String,
    pub roles: Vec<Role>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct DetectConfig {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub slots: usize,
    #[serde(default)]
    pub hwaccel: Hwaccel,
    /// The render node VAAPI decodes on, or the CUDA device index.
    #[serde(default)]
    pub device: Option<String>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct AudioConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_min_volume")]
    pub min_volume: f64,
    #[serde(default)]
    pub listen: Vec<String>,
    #[serde(default)]
    pub thresholds: BTreeMap<String, f64>,
    #[serde(default, deserialize_with = "index_keys")]
    pub labelmap: BTreeMap<usize, String>,
    #[serde(default = "default_audio_threads")]
    pub threads: usize,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum RecordAudio {
    #[default]
    None,
    Copy,
    Aac,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct RecordOutput {
    #[serde(default = "default_segment_time")]
    pub segment_time: u32,
    #[serde(default)]
    pub audio: RecordAudio,
}

impl Default for RecordOutput {
    fn default() -> Self {
        Self {
            segment_time: default_segment_time(),
            audio: RecordAudio::None,
        }
    }
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct RecordConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub main: RecordOutput,
    #[serde(default)]
    pub sub: Option<RecordOutput>,
}

/// Changes the supervisor sends after the config, one JSON object per line.
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "command", rename_all = "snake_case", deny_unknown_fields)]
pub enum Command {
    Camera { name: String, config: CameraConfig },
    RemoveCamera { name: String },
    Stream { name: String, sources: Vec<String> },
    RemoveStream { name: String },
    Reconnect { name: String },
    SetDebug { enabled: bool },
    Transcription { config: Option<TranscriptionConfig> },
    Output { config: OutputConfig },
}

impl Config {
    pub fn from_json(json: &str) -> Result<Self, String> {
        serde_json::from_str(json).map_err(|e| format!("invalid config: {e}"))
    }

    pub fn rtsp_port(&self) -> Option<u16> {
        listen_port(&self.rtsp.listen)
    }
}

pub fn listen_port(listen: &str) -> Option<u16> {
    listen.rsplit_once(':')?.1.parse().ok()
}

/// A listen address that `TcpListener::bind` takes: ":8554" means every
/// interface, as in go2rtc.
pub fn bind_address(listen: &str) -> String {
    if listen.starts_with(':') {
        format!("[::]{listen}")
    } else {
        listen.to_string()
    }
}

/// Socket send buffer for viewer connections. On a link slower than the
/// stream, video waits in the sender's buffer, which the kernel otherwise
/// grows to megabytes: seconds of delay before the server sees a slow viewer
/// and skips it ahead. 256 KiB (the kernel doubles it) still carries tens of
/// megabits over a 100 ms round trip.
const VIEWER_SEND_BUFFER: u32 = 256 << 10;

pub async fn listen(listen: &str) -> std::io::Result<tokio::net::TcpListener> {
    let address = tokio::net::lookup_host(bind_address(listen))
        .await?
        .next()
        .ok_or_else(|| std::io::Error::other("the address resolves to nothing"))?;
    let socket = if address.is_ipv4() {
        tokio::net::TcpSocket::new_v4()?
    } else {
        tokio::net::TcpSocket::new_v6()?
    };

    socket.set_reuseaddr(true)?;
    // accepted connections inherit it
    socket.set_send_buffer_size(VIEWER_SEND_BUFFER)?;
    socket.bind(address)?;
    socket.listen(1024)
}

fn default_api_listen() -> String {
    "127.0.0.1:1984".into()
}

fn default_rtsp_listen() -> String {
    ":8554".into()
}

fn default_webrtc_listen() -> String {
    ":8555".into()
}

fn default_ffmpeg_path() -> String {
    let ver = std::env::var("DEFAULT_FFMPEG_VERSION")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "9.1".to_string());
    let bundled = format!("/usr/lib/ffmpeg/{ver}/bin/ffmpeg");
    if std::path::Path::new(&bundled).exists() {
        bundled
    } else {
        "ffmpeg".into()
    }
}

fn default_shm_dir() -> PathBuf {
    PathBuf::from("/dev/shm")
}

fn default_cache_dir() -> PathBuf {
    PathBuf::from("/tmp/cache")
}

fn default_retry_interval() -> f64 {
    10.0
}

fn default_segment_time() -> u32 {
    10
}

fn default_true() -> bool {
    true
}

fn default_requests() -> String {
    "ipc:///tmp/cache/comms".into()
}

fn default_detections() -> String {
    "ipc:///tmp/cache/proxy_pub".into()
}

fn default_audio_model() -> PathBuf {
    PathBuf::from("/cpu_audio_model.onnx")
}

fn default_audio_labelmap() -> PathBuf {
    PathBuf::from("/audio-labelmap.txt")
}

fn default_min_volume() -> f64 {
    500.0
}

/// JSON object keys are strings, and serde can't read them as numbers inside
/// the buffered, tagged [`Command`], so the indices are parsed here.
fn index_keys<'de, D: Deserializer<'de>>(d: D) -> Result<BTreeMap<usize, String>, D::Error> {
    BTreeMap::<String, String>::deserialize(d)?
        .into_iter()
        .map(|(index, label)| match index.parse() {
            Ok(index) => Ok((index, label)),
            Err(_) => Err(D::Error::custom(format!(
                "labelmap index {index:?} isn't a number"
            ))),
        })
        .collect()
}

fn default_audio_threads() -> usize {
    2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_minimal_config_gets_go2rtcs_defaults() {
        let config = Config::from_json("{}").unwrap();

        assert_eq!(config.api_listen, "127.0.0.1:1984");
        assert_eq!(config.rtsp_port(), Some(8554));
        assert_eq!(config.webrtc.listen, ":8555");
    }

    #[test]
    fn commands_are_tagged() {
        let command: Command =
            serde_json::from_str(r#"{"command": "remove_camera", "name": "front"}"#).unwrap();

        assert!(matches!(command, Command::RemoveCamera { name } if name == "front"));
    }

    #[test]
    fn only_audio_changes_keep_the_camera_running() {
        let camera = |audio: &str| -> CameraConfig {
            serde_json::from_str(&format!(
                r#"{{"inputs": [{{"stream": "s", "roles": ["detect", "audio"]}}],
                    "detect": {{"width": 640, "height": 360, "fps": 5, "slots": 2}}
                    {audio}}}"#
            ))
            .unwrap()
        };
        let off = camera("");
        let on = camera(r#", "audio": {"enabled": true, "listen": ["bark"]}"#);

        assert!(off.same_except_audio(&on));
        assert_ne!(off, on);
        assert_eq!(on.audio.as_ref().unwrap().min_volume, 500.0);

        let mut transcribing = on.clone();
        transcribing.transcription = true;
        assert!(transcribing.same_except_audio(&on));

        let mut disabled = on.clone();
        disabled.enabled = false;
        assert!(!disabled.same_except_audio(&on));
    }

    #[test]
    fn a_camera_command_carries_labelmap_indices_as_keys() {
        let command: Command = serde_json::from_str(
            r#"{"command": "camera", "name": "front", "config": {
                "inputs": [{"stream": "s", "roles": ["audio"]}],
                "detect": {"width": 640, "height": 360, "fps": 5, "slots": 2},
                "audio": {"enabled": true, "labelmap": {"69": "dogs"}}}}"#,
        )
        .unwrap();
        let Command::Camera { config, .. } = command else {
            panic!("not a camera command");
        };

        let labelmap = &config.audio.unwrap().labelmap;
        assert_eq!(labelmap, &BTreeMap::from([(69, "dogs".to_string())]));

        let bad = r#"{"inputs": [], "detect": {"width": 1, "height": 1, "fps": 1, "slots": 1},
            "audio": {"labelmap": {"dog": "dogs"}}}"#;
        assert!(serde_json::from_str::<CameraConfig>(bad).is_err());
    }

    #[test]
    fn transcription_settings_come_with_the_config_and_as_a_command() {
        let config = Config::from_json(
            r#"{"transcription": {"backend": "zipformer", "model_dir": "/config/model_cache",
                "language": "en", "device": "GPU"}}"#,
        )
        .unwrap();
        let transcription = config.transcription.unwrap();
        assert_eq!(transcription.language, "en");
        assert_eq!(transcription.device, "GPU");
        assert!(Config::from_json("{}").unwrap().transcription.is_none());

        let command: Command = serde_json::from_str(
            r#"{"command": "transcription", "config": {"backend": "genai",
                "model_dir": "/m", "genai": {"provider": "gemini", "model": "m",
                "provider_options": {"a": 1}}}}"#,
        )
        .unwrap();
        let Command::Transcription {
            config: Some(config),
        } = command
        else {
            panic!("not a transcription command");
        };
        assert_eq!(config.genai.unwrap().provider_options["a"], 1);

        let command: Command =
            serde_json::from_str(r#"{"command": "transcription", "config": null}"#).unwrap();
        assert!(matches!(command, Command::Transcription { config: None }));
    }

    #[test]
    fn an_empty_port_means_every_interface() {
        assert_eq!(bind_address(":8554"), "[::]:8554");
        assert_eq!(bind_address("127.0.0.1:1984"), "127.0.0.1:1984");
    }
}
