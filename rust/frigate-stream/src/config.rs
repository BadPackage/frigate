//! What the Python supervisor tells the stream server.
//!
//! The first line on stdin is a [`Config`]. Later lines are [`Command`]s that
//! change cameras and streams while the server runs.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::Deserialize;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// go2rtc compatible HTTP API, proxied by nginx. Only Frigate and nginx
    /// talk to it, so it listens on loopback by default.
    #[serde(default = "default_api_listen")]
    pub api_listen: String,
    #[serde(default)]
    pub rtsp: RtspConfig,
    #[serde(default)]
    pub webrtc: WebrtcConfig,
    /// ffmpeg for the sources the server can't read itself.
    #[serde(default = "default_ffmpeg_path")]
    pub ffmpeg_path: String,
    /// Hardware the `#hardware` option of ffmpeg sources encodes with.
    #[serde(default)]
    pub ffmpeg_hardware: Hwaccel,
    /// Directory holding the shared memory segments, /dev/shm on Linux.
    #[serde(default = "default_shm_dir")]
    pub shm_dir: PathBuf,
    /// Where recording segments and the frame sockets go.
    #[serde(default = "default_cache_dir")]
    pub cache_dir: PathBuf,
    /// File the server rewrites with its stats every second.
    #[serde(default)]
    pub stats_path: Option<PathBuf>,
    /// Log debug lines.
    #[serde(default)]
    pub debug: bool,
    /// Seconds to wait before reconnecting a source.
    #[serde(default = "default_retry_interval")]
    pub retry_interval: f64,
    /// Restreams by name, each with its sources in order of preference.
    #[serde(default)]
    pub streams: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub cameras: BTreeMap<String, CameraConfig>,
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
    /// STUN server for stun: candidates.
    #[serde(default = "default_stun_server")]
    pub stun_server: String,
}

impl Default for WebrtcConfig {
    fn default() -> Self {
        Self {
            listen: default_webrtc_listen(),
            candidates: Vec::new(),
            stun_server: default_stun_server(),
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
}

impl CameraConfig {
    /// The stream that serves a role, if any input has it.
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
    /// Name of the stream in the server that carries this input.
    pub stream: String,
    pub roles: Vec<Role>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct DetectConfig {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    /// Number of frame slots Frigate created in shared memory.
    pub slots: usize,
    #[serde(default)]
    pub hwaccel: Hwaccel,
    /// The render node VAAPI decodes on, or the CUDA device index.
    #[serde(default)]
    pub device: Option<String>,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum RecordAudio {
    /// Video only.
    #[default]
    None,
    /// Audio as the camera sends it, when MP4 can carry it.
    Copy,
    /// Audio as AAC, encoded here unless the camera sends AAC already.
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
    /// Set when the sub stream is recorded too.
    #[serde(default)]
    pub sub: Option<RecordOutput>,
}

/// Changes the supervisor sends after the config, one JSON object per line.
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "command", rename_all = "snake_case", deny_unknown_fields)]
pub enum Command {
    /// Adds a camera or replaces its config.
    Camera {
        name: String,
        config: CameraConfig,
    },
    RemoveCamera {
        name: String,
    },
    /// Adds a restream or replaces its sources.
    Stream {
        name: String,
        sources: Vec<String>,
    },
    RemoveStream {
        name: String,
    },
    /// Connects a stream's source again.
    Reconnect {
        name: String,
    },
    SetDebug {
        enabled: bool,
    },
}

impl Config {
    pub fn from_json(json: &str) -> Result<Self, String> {
        serde_json::from_str(json).map_err(|e| format!("invalid config: {e}"))
    }

    pub fn rtsp_port(&self) -> Option<u16> {
        listen_port(&self.rtsp.listen)
    }
}

/// The port of a listen address such as ":8554" or "0.0.0.0:8554".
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

/// Listens on a listen address such as ":8554", with the viewer send buffer.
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

fn default_stun_server() -> String {
    "stun.l.google.com:19302".into()
}

fn default_ffmpeg_path() -> String {
    "ffmpeg".into()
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
    fn an_empty_port_means_every_interface() {
        assert_eq!(bind_address(":8554"), "[::]:8554");
        assert_eq!(bind_address("127.0.0.1:1984"), "127.0.0.1:1984");
    }
}
