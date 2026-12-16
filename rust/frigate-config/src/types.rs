//! Full Frigate NVR configuration structs (`FrigateConfig`, `CameraConfig`,
//! and all nested sections) with Serde + `schemars` JSON Schema derivation,
//! `{FRIGATE_*}` variable substitution, and validation.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use regex::Regex;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const REDACTED_CREDENTIAL_SENTINEL: &str = "**********";

fn default_true() -> bool {
    true
}

fn default_db_path() -> String {
    "/config/frigate.db".to_string()
}

fn default_mqtt_port() -> u16 {
    1883
}

fn default_topic_prefix() -> String {
    "frigate".to_string()
}

fn default_client_id() -> String {
    "frigate".to_string()
}

fn default_stats_interval() -> u64 {
    60
}

fn default_cookie_name() -> String {
    "frigate_token".to_string()
}

fn default_session_length() -> i64 {
    86400
}

fn default_refresh_time() -> i64 {
    1800
}

fn default_hash_iterations() -> u32 {
    600_000
}

fn default_proxy_role() -> String {
    "viewer".to_string()
}

fn default_separator() -> String {
    ",".to_string()
}

fn default_internal_listen() -> ListenAddress {
    ListenAddress::Port(5000)
}

fn default_external_listen() -> ListenAddress {
    ListenAddress::Port(8971)
}

fn default_ffmpeg_path() -> String {
    "default".to_string()
}

fn default_detect_fps() -> u32 {
    5
}

fn default_retain_days() -> f64 {
    10.0
}

fn default_pre_capture() -> f64 {
    5.0
}

fn default_post_capture() -> f64 {
    5.0
}

fn default_retain_mode() -> String {
    "motion".to_string()
}

fn default_expire_interval() -> u64 {
    60
}

fn default_motion_threshold() -> i64 {
    30
}

fn default_motion_contour_area() -> i64 {
    10
}

fn default_snapshot_quality() -> u8 {
    60
}

fn default_alert_cutoff() -> f64 {
    40.0
}

fn default_detection_cutoff() -> f64 {
    30.0
}

fn default_alert_labels() -> Vec<String> {
    vec!["person".to_string(), "car".to_string()]
}

fn default_track_labels() -> Vec<String> {
    vec!["person".to_string()]
}

fn default_birdseye_width() -> u32 {
    1280
}

fn default_birdseye_height() -> u32 {
    720
}

fn default_birdseye_quality() -> u8 {
    8
}

fn default_birdseye_modes() -> Vec<String> {
    vec!["all_objects".to_string()]
}

fn default_log_level() -> String {
    "info".to_string()
}

fn default_onvif_port() -> u16 {
    8000
}

fn default_notification_ttl() -> String {
    "immediate".to_string()
}

fn default_audio_listen() -> Vec<String> {
    ["bark", "fire_alarm", "speech", "yell"]
        .map(String::from)
        .to_vec()
}

fn default_person_track() -> Vec<String> {
    vec!["person".to_string()]
}

fn default_camera_type() -> String {
    "generic".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct DatabaseConfig {
    /// Path to the SQLite database file.
    #[serde(default = "default_db_path")]
    pub path: String,
}

impl Default for DatabaseConfig {
    fn default() -> Self {
        Self {
            path: default_db_path(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct MqttConfig {
    /// Enable MQTT integration.
    #[serde(default)]
    pub enabled: bool,
    /// MQTT broker hostname or IP address.
    #[serde(default)]
    pub host: String,
    /// MQTT broker port.
    #[serde(default = "default_mqtt_port")]
    #[schemars(range(min = 1, max = 65535))]
    pub port: u16,
    /// Prefix for all MQTT topics published by Frigate.
    #[serde(default = "default_topic_prefix")]
    pub topic_prefix: String,
    /// Client ID used when connecting to the MQTT broker.
    #[serde(default = "default_client_id")]
    pub client_id: String,
    /// Interval in seconds between stats MQTT publishes.
    #[serde(default = "default_stats_interval")]
    pub stats_interval: u64,
    /// Optional MQTT username.
    #[serde(default)]
    pub user: Option<String>,
    /// Optional MQTT password.
    #[serde(default)]
    pub password: Option<String>,
    /// Path to TLS CA certificate bundle.
    #[serde(default)]
    pub tls_ca_certs: Option<String>,
    /// Path to TLS client certificate.
    #[serde(default)]
    pub tls_client_cert: Option<String>,
    /// Path to TLS client private key.
    #[serde(default)]
    pub tls_client_key: Option<String>,
    /// Disable TLS certificate verification.
    #[serde(default)]
    pub tls_insecure: bool,
    /// MQTT QoS level (0, 1, or 2).
    #[serde(default)]
    #[schemars(range(min = 0, max = 2))]
    pub qos: u8,
}

impl Default for MqttConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            host: String::new(),
            port: default_mqtt_port(),
            topic_prefix: default_topic_prefix(),
            client_id: default_client_id(),
            stats_interval: default_stats_interval(),
            user: None,
            password: None,
            tls_ca_certs: None,
            tls_client_cert: None,
            tls_client_key: None,
            tls_insecure: false,
            qos: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct AuthConfig {
    /// Enable native Frigate authentication.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Reset the admin password on next startup.
    #[serde(default)]
    pub reset_admin_password: bool,
    /// Cookie name used to store the session JWT.
    #[serde(default = "default_cookie_name")]
    pub cookie_name: String,
    /// Require HTTPS for the session cookie.
    #[serde(default)]
    pub cookie_secure: bool,
    /// Session length in seconds.
    #[serde(default = "default_session_length")]
    #[schemars(range(min = 60))]
    pub session_length: i64,
    /// Refresh window in seconds before session expiration.
    #[serde(default = "default_refresh_time")]
    #[schemars(range(min = 30))]
    pub refresh_time: i64,
    /// Rate limit expression for login and password changes (e.g. "1/second;5/minute").
    #[serde(default)]
    pub failed_login_rate_limit: Option<String>,
    /// List of trusted proxy IPs or CIDRs for X-Forwarded-For extraction.
    #[serde(default)]
    pub trusted_proxies: Vec<String>,
    /// PBKDF2-HMAC-SHA256 iteration count for password hashing.
    #[serde(default = "default_hash_iterations")]
    pub hash_iterations: u32,
    /// Custom role definitions mapping role name to allowed cameras.
    #[serde(default)]
    pub roles: HashMap<String, Vec<String>>,
}

impl Default for AuthConfig {
    fn default() -> Self {
        let mut roles = HashMap::new();
        roles.insert("admin".to_string(), Vec::new());
        roles.insert("viewer".to_string(), Vec::new());
        Self {
            enabled: true,
            reset_admin_password: false,
            cookie_name: default_cookie_name(),
            cookie_secure: false,
            session_length: default_session_length(),
            refresh_time: default_refresh_time(),
            failed_login_rate_limit: None,
            trusted_proxies: Vec::new(),
            hash_iterations: default_hash_iterations(),
            roles,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ProxyHeaderMapConfig {
    /// Upstream header carrying the authenticated username.
    #[serde(default)]
    pub user: Option<String>,
    /// Upstream header carrying the user's role or groups.
    #[serde(default)]
    pub role: Option<String>,
    /// Mapping from Frigate role name to accepted upstream role header values.
    #[serde(default)]
    pub role_map: HashMap<String, Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ProxyConfig {
    /// Header mapping configuration for reverse proxy authentication.
    #[serde(default)]
    pub header_map: ProxyHeaderMapConfig,
    /// Optional shared secret required in X-Proxy-Secret.
    #[serde(default)]
    pub auth_secret: Option<String>,
    /// Default role assigned when no role header matches.
    #[serde(default = "default_proxy_role")]
    pub default_role: String,
    /// Separator used when multiple roles are sent in one header.
    #[serde(default = "default_separator")]
    pub separator: String,
}

impl Default for ProxyConfig {
    fn default() -> Self {
        Self {
            header_map: ProxyHeaderMapConfig::default(),
            auth_secret: None,
            default_role: default_proxy_role(),
            separator: default_separator(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct TlsConfig {
    /// Enable TLS on the external HTTPS listener.
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl Default for TlsConfig {
    fn default() -> Self {
        Self { enabled: true }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct Ipv6Config {
    /// Enable IPv6 listeners.
    #[serde(default)]
    pub enabled: bool,
}

/// A listen setting accepting either a bare port (`5000`) or a `host:port` /
/// `*:port` / `[IPv6]:port` string.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum ListenAddress {
    Port(u16),
    Address(String),
}

impl ListenAddress {
    /// Parse and normalize this listen address, returning `(normalized, port)`.
    pub fn parse_normalized(&self) -> Result<(ListenAddress, u16), String> {
        match self {
            ListenAddress::Port(p) => {
                if *p == 0 {
                    return Err("invalid listen port: 0".to_string());
                }
                Ok((ListenAddress::Port(*p), *p))
            }
            ListenAddress::Address(s) => parse_listen_address(s),
        }
    }

    /// Return the resolved TCP port number (or fallback if unparseable).
    pub fn port(&self) -> Option<u16> {
        self.parse_normalized().ok().map(|(_, p)| p)
    }

    /// Return the IPv4/specific bind addresses (and optional IPv6 wildcard).
    pub fn bind_addresses(&self, ipv6_enabled: bool) -> Result<(Vec<String>, u16), String> {
        let (norm, port) = self.parse_normalized()?;
        let mut addrs = match &norm {
            ListenAddress::Port(_) => vec![format!("0.0.0.0:{port}")],
            ListenAddress::Address(s) if s.starts_with("*:") => vec![format!("0.0.0.0:{port}")],
            ListenAddress::Address(s) => vec![s.clone()],
        };
        if ipv6_enabled && let Some(v6) = ipv6_listen_address(&norm, port) {
            addrs.push(v6);
        }
        Ok((addrs, port))
    }
}

impl std::fmt::Display for ListenAddress {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ListenAddress::Port(p) => write!(f, "{p}"),
            ListenAddress::Address(s) => f.write_str(s),
        }
    }
}

/// Validate a `networking.listen` string value (`"5000"`, `"127.0.0.1:5000"`,
/// `"*:5000"`, `"[::1]:5000"`) and return `(normalized, port)`.
pub fn parse_listen_address(raw: &str) -> Result<(ListenAddress, u16), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("invalid listen address: empty".to_string());
    }

    let (host, port_text, has_sep) = match trimmed.rsplit_once(':') {
        Some((h, p)) => (h, p, true),
        None => ("", trimmed, false),
    };

    if port_text.is_empty() || port_text.len() > 5 || !port_text.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(format!("invalid listen port: '{raw}'"));
    }
    let port: u16 = port_text
        .parse()
        .map_err(|_| format!("invalid listen port: '{raw}'"))?;
    if port == 0 {
        return Err(format!("invalid listen port: '{raw}'"));
    }

    if !has_sep {
        return Ok((ListenAddress::Port(port), port));
    }

    if host.starts_with('[') && host.ends_with(']') {
        let inner = &host[1..host.len() - 1];
        if inner.contains('%') {
            return Err(format!("listen address must not have a scope ID: '{raw}'"));
        }
        let addr: std::net::Ipv6Addr = inner
            .parse()
            .map_err(|_| format!("invalid IPv6 listen address: '{raw}'"))?;
        return Ok((ListenAddress::Address(format!("[{addr}]:{port}")), port));
    }

    if host == "*" {
        return Ok((ListenAddress::Address(format!("*:{port}")), port));
    }

    let hostname_re = Regex::new(
        r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*$",
    )
    .expect("valid hostname regex");
    if !hostname_re.is_match(host) {
        return Err(format!("invalid listen address: '{raw}'"));
    }

    Ok((ListenAddress::Address(format!("{host}:{port}")), port))
}

/// Return the IPv6 wildcard address (`[::]:<port>`) only when the listen value
/// is a wildcard (bare port, `*:port`, or `0.0.0.0:port`). Specific host binds
/// are never widened to `[::]`.
pub fn ipv6_listen_address(value: &ListenAddress, port: u16) -> Option<String> {
    match value {
        ListenAddress::Port(_) => Some(format!("[::]:{port}")),
        ListenAddress::Address(s) if s.starts_with("*:") || s.starts_with("0.0.0.0:") => {
            Some(format!("[::]:{port}"))
        }
        _ => None,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ListenConfig {
    /// Internal unauthenticated HTTP port or host:port (default 5000).
    #[serde(default = "default_internal_listen")]
    pub internal: ListenAddress,
    /// External authenticated HTTP/HTTPS port or host:port (default 8971).
    #[serde(default = "default_external_listen")]
    pub external: ListenAddress,
}

impl Default for ListenConfig {
    fn default() -> Self {
        Self {
            internal: default_internal_listen(),
            external: default_external_listen(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct NetworkingConfig {
    /// IPv6 listener settings.
    #[serde(default)]
    pub ipv6: Ipv6Config,
    /// Internal and external HTTP listen ports.
    #[serde(default)]
    pub listen: ListenConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct LoggerConfig {
    /// Default log level across Frigate services.
    #[serde(default = "default_log_level")]
    pub default: String,
    /// Per-module log level overrides.
    #[serde(default)]
    pub logs: BTreeMap<String, String>,
}

impl Default for LoggerConfig {
    fn default() -> Self {
        Self {
            default: default_log_level(),
            logs: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct TelemetryStatsConfig {
    /// Collect AMD GPU telemetry stats.
    #[serde(default = "default_true")]
    pub amd_gpu_stats: bool,
    /// Collect Intel GPU telemetry stats.
    #[serde(default = "default_true")]
    pub intel_gpu_stats: bool,
    /// Collect per-camera network bandwidth stats.
    #[serde(default)]
    pub network_bandwidth: bool,
}

impl Default for TelemetryStatsConfig {
    fn default() -> Self {
        Self {
            amd_gpu_stats: true,
            intel_gpu_stats: true,
            network_bandwidth: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct TelemetryConfig {
    /// Periodically check GitHub for newer Frigate releases.
    #[serde(default = "default_true")]
    pub version_check: bool,
    /// Hardware and network stats telemetry options.
    #[serde(default)]
    pub stats: TelemetryStatsConfig,
}

impl Default for TelemetryConfig {
    fn default() -> Self {
        Self {
            version_check: true,
            stats: TelemetryStatsConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct NotificationsConfig {
    /// Enable WebPush notifications.
    #[serde(default)]
    pub enabled: bool,
    /// Contact email embedded in VAPID JWT subject.
    #[serde(default)]
    pub email: Option<String>,
    /// Minimum cooldown in seconds between notifications.
    #[serde(default)]
    #[schemars(range(min = 0.0))]
    pub cooldown: f64,
    /// Notification time-to-live preset (none, 1m, 5m, 15m, 30m, 1h, 6h, 12h, 24h).
    #[serde(default = "default_notification_ttl")]
    pub ttl: String,
    /// Internal marker for config-enabled state.
    #[serde(default)]
    pub enabled_in_config: Option<bool>,
}

impl Default for NotificationsConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            email: None,
            cooldown: 0.0,
            ttl: default_notification_ttl(),
            enabled_in_config: None,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct UiConfig {
    /// Timezone used for UI date and time formatting (IANA name).
    #[serde(default)]
    pub timezone: Option<String>,
    /// Time display format ("browser", "12hour", or "24hour").
    #[serde(default)]
    pub time_format: Option<String>,
    /// Unit system ("metric" or "imperial").
    #[serde(default)]
    pub unit_system: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct BirdseyeConfig {
    /// Enable Birdseye composite view.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Restream Birdseye over RTSP/WebRTC/MSE.
    #[serde(default)]
    pub restream: bool,
    /// Birdseye output width in pixels.
    #[serde(default = "default_birdseye_width")]
    pub width: u32,
    /// Birdseye output height in pixels.
    #[serde(default = "default_birdseye_height")]
    pub height: u32,
    /// JPEG encoding quality (1-31, lower is better).
    #[serde(default = "default_birdseye_quality")]
    #[schemars(range(min = 1, max = 31))]
    pub quality: u8,
    /// Display modes for Birdseye (continuous, motion, all_objects, alerts, detections).
    #[serde(default = "default_birdseye_modes")]
    pub modes: Vec<String>,
    /// Camera display order in Birdseye.
    #[serde(default)]
    pub order: i32,
    /// Extra unknown fields preserved for forward compatibility.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl Default for BirdseyeConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            restream: false,
            width: default_birdseye_width(),
            height: default_birdseye_height(),
            quality: default_birdseye_quality(),
            modes: default_birdseye_modes(),
            order: 0,
            extra: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct RecordDaysConfig {
    /// Number of days to retain recordings.
    #[serde(default)]
    #[schemars(range(min = 0.0))]
    pub days: f64,
}

impl Default for RecordDaysConfig {
    fn default() -> Self {
        Self { days: 0.0 }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct RecordRetainConfig {
    /// Days to retain event recordings.
    #[serde(default = "default_retain_days")]
    #[schemars(range(min = 0.0))]
    pub days: f64,
    /// Retention mode ("all", "motion", "active_objects").
    #[serde(default = "default_retain_mode")]
    pub mode: String,
}

impl Default for RecordRetainConfig {
    fn default() -> Self {
        Self {
            days: default_retain_days(),
            mode: default_retain_mode(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct RecordTierConfig {
    /// Seconds of video to retain before event start.
    #[serde(default = "default_pre_capture")]
    #[schemars(range(min = 0.0))]
    pub pre_capture: f64,
    /// Seconds of video to retain after event end.
    #[serde(default = "default_post_capture")]
    #[schemars(range(min = 0.0))]
    pub post_capture: f64,
    /// Retention policy for this review tier.
    #[serde(default)]
    pub retain: RecordRetainConfig,
}

impl Default for RecordTierConfig {
    fn default() -> Self {
        Self {
            pre_capture: default_pre_capture(),
            post_capture: default_post_capture(),
            retain: RecordRetainConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct RecordSubConfig {
    /// Enable sub-stream recording.
    #[serde(default)]
    pub enabled: bool,
    /// Continuous sub-stream retention.
    #[serde(default)]
    pub continuous: RecordDaysConfig,
    /// Motion sub-stream retention.
    #[serde(default)]
    pub motion: RecordDaysConfig,
    /// Alert sub-stream retention.
    #[serde(default)]
    pub alerts: RecordRetainConfig,
    /// Detection sub-stream retention.
    #[serde(default)]
    pub detections: RecordRetainConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct RecordConfig {
    /// Enable recording for all cameras; can be overridden per-camera.
    #[serde(default)]
    pub enabled: bool,
    /// Interval in minutes between recording cleanup runs.
    #[serde(default = "default_expire_interval")]
    pub expire_interval: u64,
    /// Continuous recording retention.
    #[serde(default)]
    pub continuous: RecordDaysConfig,
    /// Motion recording retention.
    #[serde(default)]
    pub motion: RecordDaysConfig,
    /// Alert recording retention and pre/post capture.
    #[serde(default)]
    pub alerts: RecordTierConfig,
    /// Detection recording retention and pre/post capture.
    #[serde(default)]
    pub detections: RecordTierConfig,
    /// Optional sub-stream recording settings.
    #[serde(default)]
    pub sub: RecordSubConfig,
    /// Extra unknown fields preserved.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl Default for RecordConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            expire_interval: default_expire_interval(),
            continuous: RecordDaysConfig::default(),
            motion: RecordDaysConfig::default(),
            alerts: RecordTierConfig::default(),
            detections: RecordTierConfig::default(),
            sub: RecordSubConfig::default(),
            extra: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct SnapshotsRetainConfig {
    /// Default retention days for snapshots.
    #[serde(default = "default_retain_days")]
    #[schemars(range(min = 0.0))]
    pub default: f64,
    /// Per-object retention day overrides.
    #[serde(default)]
    pub objects: HashMap<String, f64>,
}

impl Default for SnapshotsRetainConfig {
    fn default() -> Self {
        Self {
            default: default_retain_days(),
            objects: HashMap::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct SnapshotsConfig {
    /// Enable snapshots for tracked objects.
    #[serde(default)]
    pub enabled: bool,
    /// Save a clean copy of the snapshot without bounding boxes or timestamps.
    #[serde(default = "default_true")]
    pub clean_copy: bool,
    /// Draw timestamp overlay on snapshots.
    #[serde(default)]
    pub timestamp: bool,
    /// Draw bounding box overlay on snapshots.
    #[serde(default = "default_true")]
    pub bounding_box: bool,
    /// Crop snapshots to the detected object.
    #[serde(default)]
    pub crop: bool,
    /// Optional target height for saved snapshots.
    #[serde(default)]
    pub height: Option<u32>,
    /// JPEG encoding quality (0-100).
    #[serde(default = "default_snapshot_quality")]
    #[schemars(range(min = 0, max = 100))]
    pub quality: u8,
    /// Zones required to save a snapshot.
    #[serde(default)]
    pub required_zones: Vec<String>,
    /// Snapshot retention policy.
    #[serde(default)]
    pub retain: SnapshotsRetainConfig,
}

impl Default for SnapshotsConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            clean_copy: true,
            timestamp: false,
            bounding_box: true,
            crop: false,
            height: None,
            quality: default_snapshot_quality(),
            required_zones: Vec::new(),
            retain: SnapshotsRetainConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct StationaryConfig {
    /// Frame interval for re-checking stationary objects.
    #[serde(default)]
    pub interval: Option<u32>,
    /// Frames before an object is considered stationary.
    #[serde(default)]
    pub threshold: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct DetectConfig {
    /// Enable object detection.
    #[serde(default)]
    pub enabled: bool,
    /// Detection frame width in pixels.
    #[serde(default)]
    pub width: Option<u32>,
    /// Detection frame height in pixels.
    #[serde(default)]
    pub height: Option<u32>,
    /// Target frames per second for object detection.
    #[serde(default = "default_detect_fps")]
    #[schemars(range(min = 1))]
    pub fps: u32,
    /// Stationary object tracking parameters.
    #[serde(default)]
    pub stationary: StationaryConfig,
    /// Optional scene name selecting a model entry.
    #[serde(default)]
    pub scene: Option<String>,
    /// Extra unknown fields preserved.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl Default for DetectConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            width: None,
            height: None,
            fps: default_detect_fps(),
            stationary: StationaryConfig::default(),
            scene: None,
            extra: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct MaskConfig {
    /// Optional friendly display name for this mask.
    #[serde(default)]
    pub friendly_name: Option<String>,
    /// Enable this mask.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Polygon coordinates as comma-separated normalized or pixel points.
    #[serde(default)]
    pub coordinates: Value,
}

impl Default for MaskConfig {
    fn default() -> Self {
        Self {
            friendly_name: None,
            enabled: true,
            coordinates: Value::String(String::new()),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct MotionConfig {
    /// Enable motion detection.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Pixel brightness delta threshold (1-255).
    #[serde(default = "default_motion_threshold")]
    #[schemars(range(min = 1, max = 255))]
    pub threshold: i64,
    /// Minimum contour area for a motion box.
    #[serde(default = "default_motion_contour_area")]
    pub contour_area: i64,
    /// Improve contrast before motion comparison.
    #[serde(default = "default_true")]
    pub improve_contrast: bool,
    /// Named motion masks.
    #[serde(default)]
    pub mask: BTreeMap<String, MaskConfig>,
    /// Extra fields preserved.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl Default for MotionConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            threshold: default_motion_threshold(),
            contour_area: default_motion_contour_area(),
            improve_contrast: true,
            mask: BTreeMap::new(),
            extra: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ObjectGenAiConfig {
    /// Enable GenAI object descriptions.
    #[serde(default)]
    pub enabled: bool,
    /// Custom prompt for object descriptions.
    #[serde(default)]
    pub prompt: Option<String>,
    /// Object labels eligible for GenAI descriptions.
    #[serde(default)]
    pub objects: Vec<String>,
    /// Extra fields preserved.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ObjectFilterConfig {
    /// Minimum bounding box area in pixels.
    #[serde(default)]
    pub min_area: Option<f64>,
    /// Maximum bounding box area in pixels.
    #[serde(default)]
    pub max_area: Option<f64>,
    /// Minimum detection confidence score (0-1).
    #[serde(default)]
    #[schemars(range(min = 0.0, max = 1.0))]
    pub min_score: Option<f64>,
    /// Median score threshold required to confirm object (0-1).
    #[serde(default)]
    #[schemars(range(min = 0.0, max = 1.0))]
    pub threshold: Option<f64>,
    /// Per-label object masks.
    #[serde(default)]
    pub mask: BTreeMap<String, MaskConfig>,
    /// Extra fields preserved.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ObjectsConfig {
    /// Object labels to track.
    #[serde(default = "default_track_labels")]
    pub track: Vec<String>,
    /// Per-label detection filters.
    #[serde(default)]
    pub filters: BTreeMap<String, ObjectFilterConfig>,
    /// Global object masks.
    #[serde(default)]
    pub mask: BTreeMap<String, MaskConfig>,
    /// GenAI object description settings.
    #[serde(default)]
    pub genai: ObjectGenAiConfig,
}

impl Default for ObjectsConfig {
    fn default() -> Self {
        Self {
            track: default_track_labels(),
            filters: BTreeMap::new(),
            mask: BTreeMap::new(),
            genai: ObjectGenAiConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ReviewTierConfig {
    /// Enable this review tier.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Object labels triggering this review tier.
    #[serde(default)]
    pub labels: Option<Vec<String>>,
    /// Required zones for this review tier.
    #[serde(default)]
    pub required_zones: Vec<String>,
    /// Seconds of inactivity before closing a review segment.
    #[serde(default = "default_detection_cutoff")]
    pub cutoff_time: f64,
}

impl Default for ReviewTierConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            labels: None,
            required_zones: Vec::new(),
            cutoff_time: default_detection_cutoff(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ReviewGenAiConfig {
    /// Enable GenAI review descriptions.
    #[serde(default)]
    pub enabled: bool,
    /// Generate descriptions for alerts.
    #[serde(default = "default_true")]
    pub alerts: bool,
    /// Generate descriptions for detections.
    #[serde(default)]
    pub detections: bool,
    /// Extra fields preserved.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ReviewConfig {
    /// Alert review tier settings.
    #[serde(default = "default_alerts_review_tier")]
    pub alerts: ReviewTierConfig,
    /// Detection review tier settings.
    #[serde(default)]
    pub detections: ReviewTierConfig,
    /// GenAI review description settings.
    #[serde(default)]
    pub genai: ReviewGenAiConfig,
}

fn default_alerts_review_tier() -> ReviewTierConfig {
    ReviewTierConfig {
        enabled: true,
        labels: Some(default_alert_labels()),
        required_zones: Vec::new(),
        cutoff_time: default_alert_cutoff(),
    }
}

impl Default for ReviewConfig {
    fn default() -> Self {
        Self {
            alerts: default_alerts_review_tier(),
            detections: ReviewTierConfig::default(),
            genai: ReviewGenAiConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct AudioConfig {
    /// Enable audio event detection.
    #[serde(default)]
    pub enabled: bool,
    /// Audio event labels to listen for.
    #[serde(default = "default_audio_listen")]
    pub listen: Vec<String>,
    /// Minimum RMS volume threshold.
    #[serde(default)]
    pub min_volume: Option<i64>,
    /// Audio labelmap overrides.
    #[serde(default)]
    #[schemars(with = "BTreeMap<String, String>")]
    pub labelmap: BTreeMap<i32, String>,
    /// Extra fields preserved.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct AudioTranscriptionConfig {
    /// Enable audio transcription.
    #[serde(default)]
    pub enabled: bool,
    /// Enable live speech transcription.
    #[serde(default)]
    pub live_enabled: bool,
    /// Transcription language code (e.g. "auto", "en").
    #[serde(default)]
    pub language: Option<String>,
    /// Extra fields preserved.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct CameraInputConfig {
    /// Stream URL or file path.
    #[serde(default)]
    pub path: String,
    /// Assigned input roles (detect, record, audio).
    #[serde(default)]
    pub roles: Vec<String>,
    /// Optional input ffmpeg args.
    #[serde(default)]
    pub input_args: Option<Value>,
    /// Optional hwaccel args.
    #[serde(default)]
    pub hwaccel_args: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct FfmpegConfig {
    /// Path to the FFmpeg binary directory or version alias ("default", "9.1").
    #[serde(default = "default_ffmpeg_path")]
    pub path: String,
    /// Hardware acceleration preset or args.
    #[serde(default)]
    pub hwaccel_args: Option<Value>,
    /// Input ffmpeg preset or args.
    #[serde(default)]
    pub input_args: Option<Value>,
    /// Output ffmpeg args by role.
    #[serde(default)]
    pub output_args: BTreeMap<String, Value>,
    /// Global ffmpeg args.
    #[serde(default)]
    pub global_args: Option<Value>,
    /// Camera stream inputs.
    #[serde(default)]
    pub inputs: Vec<CameraInputConfig>,
    /// Retry interval in seconds on stream errors.
    #[serde(default)]
    pub retry_interval: Option<f64>,
}

impl Default for FfmpegConfig {
    fn default() -> Self {
        Self {
            path: default_ffmpeg_path(),
            hwaccel_args: None,
            input_args: None,
            output_args: BTreeMap::new(),
            global_args: None,
            inputs: Vec::new(),
            retry_interval: None,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct LiveConfig {
    /// Mapping of stream display name to restream source name.
    #[serde(default)]
    pub streams: BTreeMap<String, String>,
    /// Live view height in pixels.
    #[serde(default)]
    pub height: Option<u32>,
    /// Live view JPEG quality.
    #[serde(default)]
    pub quality: Option<u8>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct AutotrackingConfig {
    /// Enable PTZ autotracking.
    #[serde(default)]
    pub enabled: bool,
    /// Calibrate autotracker movement parameters on startup.
    #[serde(default)]
    pub calibrate_on_startup: bool,
    /// Return to this preset after tracking ends.
    #[serde(default)]
    pub return_preset: Option<String>,
    /// Required zones to trigger autotracking.
    #[serde(default)]
    pub required_zones: Vec<String>,
    /// Tracked labels for autotracking.
    #[serde(default = "default_person_track")]
    pub track: Vec<String>,
    /// Zooming mode ("disabled", "absolute", "relative").
    #[serde(default)]
    pub zooming: Option<String>,
    /// Extra fields preserved.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct OnvifConfig {
    /// Camera ONVIF hostname or IP.
    #[serde(default)]
    pub host: String,
    /// Camera ONVIF port.
    #[serde(default = "default_onvif_port")]
    pub port: u16,
    /// ONVIF username.
    #[serde(default)]
    pub user: Option<String>,
    /// ONVIF password.
    #[serde(default)]
    pub password: Option<String>,
    /// Use HTTPS without verifying TLS certificates.
    #[serde(default)]
    pub tls_insecure: bool,
    /// Ignore camera clock mismatch via GetSystemDateAndTime.
    #[serde(default)]
    pub ignore_time_mismatch: bool,
    /// Optional ONVIF profile token or name override.
    #[serde(default)]
    pub profile: Option<String>,
    /// PTZ autotracking configuration.
    #[serde(default)]
    pub autotracking: AutotrackingConfig,
}

impl Default for OnvifConfig {
    fn default() -> Self {
        Self {
            host: String::new(),
            port: default_onvif_port(),
            user: None,
            password: None,
            tls_insecure: false,
            ignore_time_mismatch: false,
            profile: None,
            autotracking: AutotrackingConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ZoneConfig {
    /// Optional friendly display name.
    #[serde(default)]
    pub friendly_name: Option<String>,
    /// Enable this zone.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Polygon coordinates.
    #[serde(default)]
    pub coordinates: Value,
    /// Object labels restricted to this zone.
    #[serde(default)]
    pub objects: Vec<String>,
    /// Inertia frames before confirming entry.
    #[serde(default)]
    pub inertia: Option<u32>,
    /// Loitering time in seconds.
    #[serde(default)]
    pub loitering_time: Option<f64>,
    /// Extra fields preserved.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl Default for ZoneConfig {
    fn default() -> Self {
        Self {
            friendly_name: None,
            enabled: true,
            coordinates: Value::String(String::new()),
            objects: Vec::new(),
            inertia: None,
            loitering_time: None,
            extra: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct SemanticTriggerConfig {
    /// Optional friendly display name.
    #[serde(default)]
    pub friendly_name: Option<String>,
    /// Enable trigger.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Trigger type ("description" or "thumbnail").
    #[serde(default, rename = "type")]
    pub trigger_type: String,
    /// Trigger description text or event id.
    #[serde(default)]
    pub data: String,
    /// Similarity threshold (0-1).
    #[serde(default)]
    #[schemars(range(min = 0.0, max = 1.0))]
    pub threshold: f64,
    /// Actions executed on trigger ("notification", "sub_label").
    #[serde(default)]
    pub actions: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct SemanticSearchConfig {
    /// Enable semantic search embeddings.
    #[serde(default)]
    pub enabled: bool,
    /// Embedding model name.
    #[serde(default)]
    pub model: Option<String>,
    /// Model size ("small" or "large").
    #[serde(default)]
    pub model_size: Option<String>,
    /// Reindex all events on next startup.
    #[serde(default)]
    pub reindex: bool,
    /// Semantic search triggers.
    #[serde(default)]
    pub triggers: BTreeMap<String, SemanticTriggerConfig>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct FaceRecognitionConfig {
    /// Enable face recognition.
    #[serde(default)]
    pub enabled: bool,
    /// Model size ("small" or "large").
    #[serde(default)]
    pub model_size: Option<String>,
    /// Extra fields preserved.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct LprConfig {
    /// Enable license plate recognition.
    #[serde(default)]
    pub enabled: bool,
    /// Extra fields preserved.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ClassificationConfig {
    /// Custom classification model definitions.
    #[serde(default)]
    pub custom: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct GenAiProviderConfig {
    /// Provider name ("openai", "azure_openai", "gemini", "ollama", "llamacpp").
    #[serde(default)]
    pub provider: String,
    /// API key or token.
    #[serde(default)]
    pub api_key: Option<String>,
    /// Custom base URL for the provider.
    #[serde(default)]
    pub base_url: Option<String>,
    /// Model identifier.
    #[serde(default)]
    pub model: String,
    /// Assigned roles ("descriptions", "chat", "embeddings", "transcribe").
    #[serde(default)]
    pub roles: Vec<String>,
    /// Provider-specific options.
    #[serde(default)]
    pub provider_options: BTreeMap<String, Value>,
    /// Runtime inference options forwarded in API requests.
    #[serde(default)]
    pub runtime_options: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ModelEntryConfig {
    /// Scene identifier (e.g. "default").
    #[serde(default)]
    pub scene: Option<String>,
    /// Model file path or built-in preset name.
    #[serde(default)]
    pub path: Option<String>,
    /// Path to a labelmap file mapping numeric classes to string labels.
    #[serde(default)]
    pub labelmap_path: Option<String>,
    /// Target inference devices (e.g. ["onnx:0"], ["onnx:CPU"]).
    #[serde(default)]
    pub devices: Vec<String>,
    /// Model type (e.g. "ssd", "yolox", "yolo-generic", "rfdetr", "yolonas", "dfine").
    #[serde(default)]
    pub model_type: Option<String>,
    /// Model input width in pixels.
    #[serde(default)]
    pub width: Option<u32>,
    /// Model input height in pixels.
    #[serde(default)]
    pub height: Option<u32>,
    /// Tensor layout expected by the model ("nhwc", "nchw", "hwnc", "hwcn").
    #[serde(default)]
    pub input_tensor: Option<String>,
    /// Pixel format expected by the model ("rgb", "bgr", "yuv").
    #[serde(default)]
    pub input_pixel_format: Option<String>,
    /// Data type expected by the model ("int", "float", "float_denorm").
    #[serde(default)]
    pub input_dtype: Option<String>,
    /// Labelmap overrides merged on top of the model labelmap.
    #[serde(default)]
    #[schemars(with = "BTreeMap<String, String>")]
    pub labelmap: BTreeMap<i32, String>,
    /// Mapping from object labels to attribute labels.
    #[serde(default)]
    pub attributes_map: BTreeMap<String, Vec<String>>,
    /// Extra fields preserved.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct RestreamConfig {
    /// Named restream sources.
    #[serde(default)]
    pub streams: BTreeMap<String, Value>,
    /// WebRTC listener and candidate settings.
    #[serde(default)]
    pub webrtc: Option<Value>,
    /// RTSP listener settings.
    #[serde(default)]
    pub rtsp: Option<Value>,
    /// Extra restream settings.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ProfileDefinitionConfig {
    /// Human-readable display name for the profile.
    #[serde(default)]
    pub friendly_name: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct CameraProfileConfig {
    /// Override camera enabled state when profile is active.
    #[serde(default)]
    pub enabled: Option<bool>,
    #[serde(default)]
    pub audio: Option<Value>,
    #[serde(default)]
    pub birdseye: Option<Value>,
    #[serde(default)]
    pub detect: Option<Value>,
    #[serde(default)]
    pub face_recognition: Option<Value>,
    #[serde(default)]
    pub lpr: Option<Value>,
    #[serde(default)]
    pub motion: Option<Value>,
    #[serde(default)]
    pub notifications: Option<Value>,
    #[serde(default)]
    pub objects: Option<Value>,
    #[serde(default)]
    pub record: Option<Value>,
    #[serde(default)]
    pub review: Option<Value>,
    #[serde(default)]
    pub snapshots: Option<Value>,
    #[serde(default)]
    pub zones: Option<BTreeMap<String, ZoneConfig>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CameraConfig {
    /// Enable this camera.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Optional friendly display name for the camera.
    #[serde(default)]
    pub friendly_name: Option<String>,
    /// Camera type ("generic" or "lpr").
    #[serde(default = "default_camera_type", rename = "type")]
    pub camera_type: String,
    /// Stream inputs and ffmpeg settings.
    #[serde(default)]
    pub ffmpeg: FfmpegConfig,
    /// Object detection settings for this camera.
    #[serde(default)]
    pub detect: DetectConfig,
    /// Recording settings for this camera.
    #[serde(default)]
    pub record: RecordConfig,
    /// Snapshot settings for this camera.
    #[serde(default)]
    pub snapshots: SnapshotsConfig,
    /// Motion detection settings for this camera.
    #[serde(default)]
    pub motion: MotionConfig,
    /// Object tracking and filtering settings for this camera.
    #[serde(default)]
    pub objects: ObjectsConfig,
    /// Review segment settings for this camera.
    #[serde(default)]
    pub review: ReviewConfig,
    /// Audio event detection settings for this camera.
    #[serde(default)]
    pub audio: AudioConfig,
    /// Audio transcription settings for this camera.
    #[serde(default)]
    pub audio_transcription: AudioTranscriptionConfig,
    /// Live stream view settings for this camera.
    #[serde(default)]
    pub live: LiveConfig,
    /// Birdseye settings for this camera.
    #[serde(default)]
    pub birdseye: BirdseyeConfig,
    /// ONVIF PTZ settings for this camera.
    #[serde(default)]
    pub onvif: OnvifConfig,
    /// WebPush notification settings for this camera.
    #[serde(default)]
    pub notifications: NotificationsConfig,
    /// Semantic search trigger settings for this camera.
    #[serde(default)]
    pub semantic_search: SemanticSearchConfig,
    /// Face recognition settings for this camera.
    #[serde(default)]
    pub face_recognition: FaceRecognitionConfig,
    /// License plate recognition settings for this camera.
    #[serde(default)]
    pub lpr: LprConfig,
    /// Named zones on this camera.
    #[serde(default)]
    pub zones: BTreeMap<String, ZoneConfig>,
    /// Per-camera profile overrides.
    #[serde(default)]
    pub profiles: BTreeMap<String, CameraProfileConfig>,
    /// Camera UI settings.
    #[serde(default)]
    pub ui: BTreeMap<String, Value>,
    /// Camera MQTT settings.
    #[serde(default)]
    pub mqtt: BTreeMap<String, Value>,
    /// Extra fields preserved.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl Default for CameraConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            friendly_name: None,
            camera_type: default_camera_type(),
            ffmpeg: FfmpegConfig::default(),
            detect: DetectConfig::default(),
            record: RecordConfig::default(),
            snapshots: SnapshotsConfig::default(),
            motion: MotionConfig::default(),
            objects: ObjectsConfig::default(),
            review: ReviewConfig::default(),
            audio: AudioConfig::default(),
            audio_transcription: AudioTranscriptionConfig::default(),
            live: LiveConfig::default(),
            birdseye: BirdseyeConfig::default(),
            onvif: OnvifConfig::default(),
            notifications: NotificationsConfig::default(),
            semantic_search: SemanticSearchConfig::default(),
            face_recognition: FaceRecognitionConfig::default(),
            lpr: LprConfig::default(),
            zones: BTreeMap::new(),
            profiles: BTreeMap::new(),
            ui: BTreeMap::new(),
            mqtt: BTreeMap::new(),
            extra: BTreeMap::new(),
        }
    }
}

/// Top-level Frigate NVR configuration model.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct FrigateConfig {
    /// Config schema version string (e.g. "0.19-0").
    #[serde(default)]
    pub version: Option<String>,
    /// Enable safe mode (disables destructive cleanup on boot).
    #[serde(default)]
    pub safe_mode: bool,
    /// Optional external Web UI base URL.
    #[serde(default)]
    pub webui_url: Option<String>,
    /// Environment variables to inject into Frigate processes.
    #[serde(default)]
    pub environment_vars: BTreeMap<String, String>,
    /// SQLite database settings.
    #[serde(default)]
    pub database: DatabaseConfig,
    /// MQTT broker settings.
    #[serde(default)]
    pub mqtt: MqttConfig,
    /// Authentication and role settings.
    #[serde(default)]
    pub auth: AuthConfig,
    /// Reverse proxy authentication settings.
    #[serde(default)]
    pub proxy: ProxyConfig,
    /// TLS certificate settings for the external port.
    #[serde(default)]
    pub tls: TlsConfig,
    /// Networking and listen port settings.
    #[serde(default)]
    pub networking: NetworkingConfig,
    /// Logging verbosity settings.
    #[serde(default)]
    pub logger: LoggerConfig,
    /// Telemetry and hardware stats settings.
    #[serde(default)]
    pub telemetry: TelemetryConfig,
    /// WebPush notification settings.
    #[serde(default)]
    pub notifications: NotificationsConfig,
    /// Web UI display preferences.
    #[serde(default)]
    pub ui: UiConfig,
    /// Global Birdseye settings.
    #[serde(default)]
    pub birdseye: BirdseyeConfig,
    /// Global FFmpeg settings.
    #[serde(default)]
    pub ffmpeg: FfmpegConfig,
    /// Global object detection defaults.
    #[serde(default)]
    pub detect: DetectConfig,
    /// Global recording retention defaults.
    #[serde(default)]
    pub record: RecordConfig,
    /// Global snapshot defaults.
    #[serde(default)]
    pub snapshots: SnapshotsConfig,
    /// Global motion detection defaults.
    #[serde(default)]
    pub motion: MotionConfig,
    /// Global object tracking defaults.
    #[serde(default)]
    pub objects: ObjectsConfig,
    /// Global review segment defaults.
    #[serde(default)]
    pub review: ReviewConfig,
    /// Global audio detection defaults.
    #[serde(default)]
    pub audio: AudioConfig,
    /// Global audio transcription defaults.
    #[serde(default)]
    pub audio_transcription: AudioTranscriptionConfig,
    /// Semantic search configuration.
    #[serde(default)]
    pub semantic_search: SemanticSearchConfig,
    /// Face recognition configuration.
    #[serde(default)]
    pub face_recognition: FaceRecognitionConfig,
    /// License plate recognition configuration.
    #[serde(default)]
    pub lpr: LprConfig,
    /// Custom classification models.
    #[serde(default)]
    pub classification: ClassificationConfig,
    /// GenAI provider configurations keyed by provider instance name.
    #[serde(default)]
    pub genai: BTreeMap<String, GenAiProviderConfig>,
    /// Object detection model definitions.
    #[serde(default)]
    pub models: Vec<ModelEntryConfig>,
    /// Built-in restream configuration.
    #[serde(default, alias = "go2rtc")]
    pub restream: RestreamConfig,
    /// Named profile definitions.
    #[serde(default)]
    pub profiles: BTreeMap<String, ProfileDefinitionConfig>,
    /// Per-camera configurations keyed by camera name.
    #[serde(default)]
    pub cameras: BTreeMap<String, CameraConfig>,
    /// Currently active profile name (runtime state).
    #[serde(default)]
    pub active_profile: Option<String>,
    /// Extra top-level keys preserved for forward compatibility.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// Collect `FRIGATE_*` secrets from environment variables and `/run/secrets/FRIGATE_*`.
pub fn load_frigate_vars() -> HashMap<String, String> {
    let mut vars = HashMap::new();
    if let Ok(rd) = std::fs::read_dir("/run/secrets") {
        for entry in rd.flatten() {
            if let Some(name) = entry.file_name().to_str()
                && name.starts_with("FRIGATE_")
                && let Ok(val) = std::fs::read_to_string(entry.path())
            {
                vars.insert(name.to_string(), val.trim().to_string());
            }
        }
    }
    for (k, v) in std::env::vars() {
        if k.starts_with("FRIGATE_") {
            vars.insert(k, v);
        }
    }
    vars
}

/// Replace `{FRIGATE_*}` placeholders inside string values.
pub fn substitute_frigate_vars(text: &str, vars: &HashMap<String, String>) -> String {
    let re = Regex::new(r"\{(FRIGATE_[A-Za-z0-9_]+)\}").expect("valid frigate var regex");
    re.replace_all(text, |caps: &regex::Captures<'_>| {
        let key = &caps[1];
        vars.get(key)
            .cloned()
            .unwrap_or_else(|| caps[0].to_string())
    })
    .into_owned()
}

fn substitute_value_vars(val: &mut Value, vars: &HashMap<String, String>) {
    match val {
        Value::String(s) => {
            if s.contains("{FRIGATE_") {
                *s = substitute_frigate_vars(s, vars);
            }
        }
        Value::Array(arr) => {
            for item in arr {
                substitute_value_vars(item, vars);
            }
        }
        Value::Object(map) => {
            for v in map.values_mut() {
                substitute_value_vars(v, vars);
            }
        }
        _ => {}
    }
}

const CAMERA_INHERITED_SECTIONS: &[&str] = &[
    "audio",
    "audio_transcription",
    "birdseye",
    "face_recognition",
    "lpr",
    "record",
    "snapshots",
    "live",
    "objects",
    "review",
    "motion",
    "notifications",
    "detect",
    "ffmpeg",
    "timestamp_style",
];

fn camera_allowed_fields(section: &str) -> Option<&'static [&'static str]> {
    match section {
        "face_recognition" => Some(&["enabled", "min_area"]),
        "lpr" => Some(&["enabled", "expire_time", "min_area", "enhancement"]),
        "audio_transcription" => Some(&["enabled", "live_enabled"]),
        "live" => Some(&["streams", "height", "quality"]),
        _ => None,
    }
}

fn fill_from_global(
    camera: &mut serde_json::Map<String, Value>,
    global: &serde_json::Map<String, Value>,
) {
    for (k, gv) in global {
        match camera.get_mut(k) {
            None => {
                camera.insert(k.clone(), gv.clone());
            }
            Some(Value::Object(cv)) => {
                if let Value::Object(gm) = gv {
                    fill_from_global(cv, gm);
                }
            }
            Some(_) => {}
        }
    }
}

/// Python's `FrigateConfig` post-validation: every camera inherits the global
/// sections it doesn't set itself.
pub fn merge_global_into_cameras(val: &mut Value) {
    let Some(root) = val.as_object_mut() else {
        return;
    };
    let mut global = serde_json::Map::new();
    for section in CAMERA_INHERITED_SECTIONS {
        let Some(Value::Object(sec)) = root.get(*section) else {
            continue;
        };
        let sec = match camera_allowed_fields(section) {
            Some(allowed) => sec
                .iter()
                .filter(|(k, _)| allowed.contains(&k.as_str()))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            None => sec.clone(),
        };
        global.insert((*section).to_string(), Value::Object(sec));
    }
    if global.is_empty() {
        return;
    }
    let Some(Value::Object(cameras)) = root.get_mut("cameras") else {
        return;
    };
    for cam in cameras.values_mut() {
        if cam.is_null() {
            *cam = Value::Object(serde_json::Map::new());
        }
        if let Value::Object(cam) = cam {
            fill_from_global(cam, &global);
        }
    }
}

impl FrigateConfig {
    /// Parse raw YAML text into a validated `FrigateConfig`.
    pub fn parse_yaml(raw_yaml: &str) -> Result<Self, String> {
        let trimmed = raw_yaml.trim();
        let mut val: Value = if trimmed.is_empty() {
            Value::Object(serde_json::Map::new())
        } else {
            serde_saphyr::from_str(trimmed).map_err(|e| format!("YAML parse error: {e}"))?
        };
        if val.is_null() {
            val = Value::Object(serde_json::Map::new());
        }
        let vars = load_frigate_vars();
        substitute_value_vars(&mut val, &vars);
        merge_global_into_cameras(&mut val);

        let mut cfg: FrigateConfig =
            serde_json::from_value(val).map_err(|e| format!("Config validation error: {e}"))?;
        cfg.normalize_and_validate()?;
        Ok(cfg)
    }

    /// Parse a config file from disk (`config.yml` / `config.yaml` / `config.json`).
    pub fn parse_file(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed reading {}: {e}", path.display()))?;
        Self::parse_yaml(&raw)
    }

    /// Ensure default roles (`admin`, `viewer`) and validate cross-field invariants.
    pub fn normalize_and_validate(&mut self) -> Result<(), String> {
        self.auth.roles.entry("admin".to_string()).or_default();
        self.auth.roles.entry("viewer".to_string()).or_default();

        let (norm_internal, internal_port) = self.networking.listen.internal.parse_normalized()?;
        let (norm_external, external_port) = self.networking.listen.external.parse_normalized()?;
        self.networking.listen.internal = norm_internal;
        self.networking.listen.external = norm_external;

        if internal_port == external_port {
            return Err(format!(
                "networking.listen.internal and networking.listen.external cannot share port {internal_port}"
            ));
        }

        let cookie_re = Regex::new(r"^[a-z_]+$").expect("valid cookie regex");
        if !cookie_re.is_match(&self.auth.cookie_name) {
            return Err(format!(
                "auth.cookie_name '{}' must match ^[a-z_]+$",
                self.auth.cookie_name
            ));
        }
        if self.auth.session_length < 60 {
            return Err("auth.session_length must be >= 60".to_string());
        }
        if self.auth.refresh_time < 30 {
            return Err("auth.refresh_time must be >= 30".to_string());
        }

        for (role_name, cams) in &self.auth.roles {
            if role_name == "admin" || role_name == "viewer" {
                continue;
            }
            if cams.is_empty() {
                return Err(format!(
                    "Custom auth role '{role_name}' must specify at least one camera"
                ));
            }
        }

        for cam_name in self.cameras.keys() {
            if cam_name.is_empty()
                || cam_name.contains('/')
                || cam_name.contains('\\')
                || cam_name.contains("..")
            {
                return Err(format!("Invalid camera name '{cam_name}'"));
            }
        }

        Ok(())
    }
}

/// Locate the active Frigate config file (`CONFIG_FILE` env var or `/config/config.{yml,yaml,json}`).
pub fn find_config_file(config_dir: &Path) -> PathBuf {
    if let Ok(p) = std::env::var("CONFIG_FILE")
        && !p.trim().is_empty()
    {
        return PathBuf::from(p);
    }
    for name in ["config.yaml", "config.yml", "config.json"] {
        let candidate = config_dir.join(name);
        if candidate.exists() {
            return candidate;
        }
    }
    config_dir.join("config.yml")
}

impl Default for ReviewGenAiConfig {
    fn default() -> Self {
        serde_json::from_value(serde_json::json!({})).expect("ReviewGenAiConfig field defaults")
    }
}

impl Default for AudioConfig {
    fn default() -> Self {
        serde_json::from_value(serde_json::json!({})).expect("AudioConfig field defaults")
    }
}

impl Default for AutotrackingConfig {
    fn default() -> Self {
        serde_json::from_value(serde_json::json!({})).expect("AutotrackingConfig field defaults")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cameras_inherit_global_sections_they_do_not_set() {
        let yaml = r#"
auth:
  cookie_name: frigate_token
record:
  enabled: true
detect:
  enabled: true
objects:
  track: [person, car]
lpr:
  enabled: true
  known_plates: {}
live:
  quality: 4
cameras:
  front:
    ffmpeg:
      inputs:
        - path: rtsp://x/y
          roles: [detect]
  back:
    record:
      enabled: false
    ffmpeg:
      inputs:
        - path: rtsp://x/z
          roles: [detect]
"#;
        let cfg = FrigateConfig::parse_yaml(yaml).unwrap();
        let front = &cfg.cameras["front"];
        assert!(front.record.enabled);
        assert!(front.detect.enabled);
        assert_eq!(front.objects.track, vec!["person", "car"]);
        assert!(front.lpr.enabled);
        assert!(!cfg.cameras["back"].record.enabled);
        assert!(cfg.auth.enabled);
    }

    #[test]
    fn defaults_match_python() {
        let cfg = FrigateConfig::parse_yaml("cameras: {}").unwrap();
        assert!(cfg.auth.enabled);
        assert!(!cfg.detect.enabled);
        assert_eq!(cfg.snapshots.quality, 60);
        assert_eq!(cfg.notifications.ttl, "immediate");
        assert_eq!(
            cfg.audio.listen,
            vec!["bark", "fire_alarm", "speech", "yell"]
        );
        assert!(cfg.review.genai.alerts);
    }
}
