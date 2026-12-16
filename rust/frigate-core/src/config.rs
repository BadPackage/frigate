//! Control-plane configuration pushed from Python (until Step 1.5 moves config
//! parsing into `frigate-config`).

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

fn default_ws_bind() -> String {
    "127.0.0.1:5002".to_string()
}

fn default_api_bind() -> String {
    "127.0.0.1:5003".to_string()
}

fn default_stream_api_url() -> String {
    "http://127.0.0.1:1984".to_string()
}

fn default_embeddings_endpoint() -> String {
    "ipc:///tmp/cache/embeddings".to_string()
}

fn default_config_dir() -> PathBuf {
    PathBuf::from("/config")
}

fn default_base_dir() -> PathBuf {
    PathBuf::from("/media/frigate")
}

fn default_export_dir() -> PathBuf {
    PathBuf::from("/media/frigate/exports")
}

fn default_trigger_dir() -> PathBuf {
    PathBuf::from("/media/frigate/clips/triggers")
}

fn default_face_dir() -> PathBuf {
    PathBuf::from("/media/frigate/clips/faces")
}

fn default_model_cache_dir() -> PathBuf {
    PathBuf::from("/config/model_cache")
}

fn default_install_dir() -> PathBuf {
    PathBuf::from("/opt/frigate")
}

fn default_log_dir() -> PathBuf {
    PathBuf::from("/dev/shm/logs")
}

fn default_ffmpeg_path() -> String {
    frigate_config::resolve_ffmpeg_path("default", "ffmpeg")
}

fn default_ffprobe_path() -> String {
    frigate_config::resolve_ffmpeg_path("default", "ffprobe")
}

fn default_internal_port() -> u16 {
    5000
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

fn default_snapshot_quality() -> u8 {
    70
}

fn default_core_comms() -> String {
    "ipc:///tmp/cache/core_comms".to_string()
}

fn default_proxy_pub() -> String {
    "ipc:///tmp/cache/proxy_pub".to_string()
}

fn default_proxy_sub() -> String {
    "ipc:///tmp/cache/proxy_sub".to_string()
}

fn default_runtime_state_path() -> PathBuf {
    PathBuf::from("/config/.runtime_state.json")
}

fn default_vapid_pem_path() -> PathBuf {
    PathBuf::from("/config/notifications.pem")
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

fn default_separator() -> String {
    ",".to_string()
}

fn default_true() -> bool {
    true
}

fn default_stats_interval() -> u64 {
    60
}

fn default_expire_interval() -> u64 {
    60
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

fn default_alert_cutoff() -> f64 {
    40.0
}

fn default_detection_cutoff() -> f64 {
    30.0
}

fn default_alert_labels() -> Vec<String> {
    vec!["person".to_string(), "car".to_string()]
}

fn default_detect_fps() -> u32 {
    5
}

fn default_stationary_threshold() -> u32 {
    50
}

fn default_db_path() -> PathBuf {
    PathBuf::from("/config/frigate.db")
}

fn default_clips_dir() -> PathBuf {
    PathBuf::from("/media/frigate/clips")
}

fn default_thumb_dir() -> PathBuf {
    PathBuf::from("/media/frigate/clips/thumbs")
}

fn default_record_dir() -> PathBuf {
    PathBuf::from("/media/frigate/recordings")
}

fn default_cache_dir() -> PathBuf {
    PathBuf::from("/tmp/cache")
}

fn default_version() -> String {
    "0.19.0".to_string()
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CoreIpcConfig {
    #[serde(default = "default_core_comms")]
    pub core_comms: String,
    #[serde(default = "default_proxy_pub")]
    pub proxy_pub: String,
    #[serde(default = "default_proxy_sub")]
    pub proxy_sub: String,
}

impl Default for CoreIpcConfig {
    fn default() -> Self {
        Self {
            core_comms: default_core_comms(),
            proxy_pub: default_proxy_pub(),
            proxy_sub: default_proxy_sub(),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct MqttConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub host: String,
    #[serde(default = "default_mqtt_port")]
    pub port: u16,
    #[serde(default = "default_topic_prefix")]
    pub topic_prefix: String,
    #[serde(default = "default_client_id")]
    pub client_id: String,
    #[serde(default)]
    pub user: Option<String>,
    #[serde(default)]
    pub password: Option<String>,
    #[serde(default)]
    pub tls_ca_certs: Option<PathBuf>,
    #[serde(default)]
    pub tls_client_cert: Option<PathBuf>,
    #[serde(default)]
    pub tls_client_key: Option<PathBuf>,
    #[serde(default)]
    pub tls_insecure: bool,
    #[serde(default)]
    pub qos: u8,
    #[serde(default = "default_stats_interval")]
    pub stats_interval: u64,
}

impl Default for MqttConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            host: String::new(),
            port: default_mqtt_port(),
            topic_prefix: default_topic_prefix(),
            client_id: default_client_id(),
            user: None,
            password: None,
            tls_ca_certs: None,
            tls_client_cert: None,
            tls_client_key: None,
            tls_insecure: false,
            qos: 0,
            stats_interval: default_stats_interval(),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AuthConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub reset_admin_password: bool,
    #[serde(default)]
    pub admin_first_time_login: bool,
    #[serde(default = "default_cookie_name")]
    pub cookie_name: String,
    #[serde(default)]
    pub cookie_secure: bool,
    #[serde(default = "default_session_length")]
    pub session_length: i64,
    #[serde(default = "default_refresh_time")]
    pub refresh_time: i64,
    #[serde(default)]
    pub failed_login_rate_limit: Option<String>,
    #[serde(default)]
    pub trusted_proxies: Vec<String>,
    #[serde(default = "default_hash_iterations")]
    pub hash_iterations: u32,
    /// Mapping of role name -> list of allowed cameras (empty list means unrestricted).
    #[serde(default)]
    pub roles: HashMap<String, Vec<String>>,
    #[serde(default = "default_separator")]
    pub proxy_separator: String,
}

impl Default for AuthConfig {
    fn default() -> Self {
        let mut roles = HashMap::new();
        roles.insert("admin".to_string(), Vec::new());
        roles.insert("viewer".to_string(), Vec::new());
        Self {
            enabled: false,
            reset_admin_password: false,
            admin_first_time_login: false,
            cookie_name: default_cookie_name(),
            cookie_secure: false,
            session_length: default_session_length(),
            refresh_time: default_refresh_time(),
            failed_login_rate_limit: None,
            trusted_proxies: Vec::new(),
            hash_iterations: default_hash_iterations(),
            roles,
            proxy_separator: default_separator(),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ProxyConfig {
    #[serde(default)]
    pub auth_secret: Option<String>,
    #[serde(default = "default_proxy_role")]
    pub default_role: String,
    #[serde(default = "default_separator")]
    pub separator: String,
    #[serde(default)]
    pub header_map_user: Option<String>,
    #[serde(default)]
    pub header_map_role: Option<String>,
    #[serde(default)]
    pub header_map_role_map: HashMap<String, Vec<String>>,
}

impl Default for ProxyConfig {
    fn default() -> Self {
        Self {
            auth_secret: None,
            default_role: default_proxy_role(),
            separator: default_separator(),
            header_map_user: None,
            header_map_role: None,
            header_map_role_map: HashMap::new(),
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct CameraInputCoreConfig {
    #[serde(default)]
    pub path: String,
    #[serde(default)]
    pub roles: Vec<String>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct CustomClassificationCoreConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub classification_type: String,
    #[serde(default)]
    pub objects: Vec<String>,
    #[serde(default)]
    pub threshold: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PushSubscription {
    pub endpoint: String,
    pub keys: PushSubscriptionKeys,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PushSubscriptionKeys {
    pub p256dh: String,
    pub auth: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct UserPushInfo {
    pub role: String,
    #[serde(default)]
    pub tokens: Vec<PushSubscription>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct NotificationsConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub enabled_in_config: bool,
    #[serde(default)]
    pub email: Option<String>,
    #[serde(default)]
    pub cooldown: f64,
    #[serde(default)]
    pub ttl_seconds: u32,
    #[serde(default = "default_vapid_pem_path")]
    pub vapid_pem_path: PathBuf,
    #[serde(default)]
    pub users: HashMap<String, UserPushInfo>,
}

impl Default for NotificationsConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            enabled_in_config: false,
            email: None,
            cooldown: 0.0,
            ttl_seconds: 0,
            vapid_pem_path: default_vapid_pem_path(),
            users: HashMap::new(),
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ToggleConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub enabled_in_config: bool,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct TriggerNotificationConfig {
    #[serde(default)]
    pub friendly_name: Option<String>,
    #[serde(default)]
    pub actions: Vec<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SnapshotsRetainConfig {
    #[serde(default = "default_retain_days")]
    pub default: f64,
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

impl SnapshotsRetainConfig {
    pub fn days_for_label(&self, label: &str) -> f64 {
        self.objects.get(label).copied().unwrap_or(self.default)
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RecordRetainTier {
    #[serde(default = "default_retain_days")]
    pub days: f64,
    #[serde(default = "default_retain_mode")]
    pub mode: String,
    #[serde(default = "default_pre_capture")]
    pub pre_capture: f64,
    #[serde(default = "default_post_capture")]
    pub post_capture: f64,
}

impl Default for RecordRetainTier {
    fn default() -> Self {
        Self {
            days: default_retain_days(),
            mode: default_retain_mode(),
            pre_capture: default_pre_capture(),
            post_capture: default_post_capture(),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RecordSubRetentionConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub continuous_days: f64,
    #[serde(default)]
    pub motion_days: f64,
    #[serde(default)]
    pub alerts: RecordRetainTier,
    #[serde(default)]
    pub detections: RecordRetainTier,
}

impl Default for RecordSubRetentionConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            continuous_days: 0.0,
            motion_days: 0.0,
            alerts: RecordRetainTier {
                days: 0.0,
                ..Default::default()
            },
            detections: RecordRetainTier {
                days: 0.0,
                ..Default::default()
            },
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RecordRetentionConfig {
    #[serde(default)]
    pub continuous_days: f64,
    #[serde(default)]
    pub motion_days: f64,
    #[serde(default)]
    pub alerts: RecordRetainTier,
    #[serde(default)]
    pub detections: RecordRetainTier,
    #[serde(default)]
    pub sub: RecordSubRetentionConfig,
    #[serde(default = "default_expire_interval")]
    pub expire_interval: u64,
}

impl Default for RecordRetentionConfig {
    fn default() -> Self {
        Self {
            continuous_days: 0.0,
            motion_days: 0.0,
            alerts: RecordRetainTier::default(),
            detections: RecordRetainTier::default(),
            sub: RecordSubRetentionConfig::default(),
            expire_interval: default_expire_interval(),
        }
    }
}

impl RecordRetentionConfig {
    pub fn effective_alert_days(&self) -> f64 {
        if self.sub.enabled {
            self.alerts.days.max(self.sub.alerts.days)
        } else {
            self.alerts.days
        }
    }

    pub fn effective_detection_days(&self) -> f64 {
        if self.sub.enabled {
            self.detections.days.max(self.sub.detections.days)
        } else {
            self.detections.days
        }
    }

    pub fn event_pre_capture(&self) -> f64 {
        self.alerts.pre_capture.max(self.detections.pre_capture)
    }

    pub fn event_post_capture(&self) -> f64 {
        self.alerts.post_capture.max(self.detections.post_capture)
    }

    pub fn pre_capture_for(&self, severity: &str) -> f64 {
        if severity == "alert" {
            self.alerts.pre_capture
        } else {
            self.detections.pre_capture
        }
    }

    pub fn post_capture_for(&self, severity: &str) -> f64 {
        if severity == "alert" {
            self.alerts.post_capture
        } else {
            self.detections.post_capture
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ReviewTierConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub labels: Option<Vec<String>>,
    #[serde(default)]
    pub required_zones: Vec<String>,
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

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ReviewCameraConfig {
    #[serde(default = "default_review_alerts_tier")]
    pub alerts: ReviewTierConfig,
    #[serde(default)]
    pub detections: ReviewTierConfig,
}

fn default_review_alerts_tier() -> ReviewTierConfig {
    ReviewTierConfig {
        enabled: true,
        labels: Some(default_alert_labels()),
        required_zones: Vec::new(),
        cutoff_time: default_alert_cutoff(),
    }
}

impl Default for ReviewCameraConfig {
    fn default() -> Self {
        Self {
            alerts: default_review_alerts_tier(),
            detections: ReviewTierConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DetectCameraConfig {
    #[serde(default)]
    pub width: Option<u32>,
    #[serde(default)]
    pub height: Option<u32>,
    #[serde(default = "default_detect_fps")]
    pub fps: u32,
    #[serde(default = "default_stationary_threshold")]
    pub stationary_threshold: u32,
}

impl Default for DetectCameraConfig {
    fn default() -> Self {
        Self {
            width: None,
            height: None,
            fps: default_detect_fps(),
            stationary_threshold: default_stationary_threshold(),
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct DetectorInfoConfig {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub index: usize,
    #[serde(default)]
    pub detector_type: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TelemetryConfig {
    #[serde(default = "default_true")]
    pub version_check: bool,
    #[serde(default = "default_true")]
    pub amd_gpu_stats: bool,
    #[serde(default)]
    pub network_bandwidth: bool,
    #[serde(default)]
    pub gpu_demanded: bool,
}

impl Default for TelemetryConfig {
    fn default() -> Self {
        Self {
            version_check: true,
            amd_gpu_stats: true,
            network_bandwidth: false,
            gpu_demanded: false,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CameraCoreConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_true")]
    pub enabled_in_config: bool,
    #[serde(default)]
    pub friendly_name: Option<String>,
    #[serde(default = "default_true")]
    pub detect_enabled: bool,
    #[serde(default)]
    pub record: ToggleConfig,
    #[serde(default)]
    pub snapshots_enabled: bool,
    #[serde(default)]
    pub audio: ToggleConfig,
    #[serde(default)]
    pub audio_transcription: ToggleConfig,
    #[serde(default = "default_true")]
    pub motion_enabled: bool,
    #[serde(default)]
    pub motion_improve_contrast: bool,
    #[serde(default)]
    pub motion_threshold: i64,
    #[serde(default)]
    pub motion_contour_area: i64,
    #[serde(default)]
    pub ptz_autotracker: ToggleConfig,
    #[serde(default)]
    pub birdseye_enabled: bool,
    #[serde(default)]
    pub birdseye_mode: String,
    #[serde(default)]
    pub review_alerts: ToggleConfig,
    #[serde(default)]
    pub review_detections: ToggleConfig,
    #[serde(default)]
    pub object_descriptions: ToggleConfig,
    #[serde(default)]
    pub review_descriptions: ToggleConfig,
    #[serde(default)]
    pub notifications: ToggleConfig,
    #[serde(default)]
    pub notifications_cooldown: f64,
    #[serde(default)]
    pub motion_masks: BTreeMap<String, ToggleConfig>,
    #[serde(default)]
    pub object_masks: BTreeMap<String, ToggleConfig>,
    #[serde(default)]
    pub zones: BTreeMap<String, ToggleConfig>,
    #[serde(default)]
    pub triggers: BTreeMap<String, TriggerNotificationConfig>,
    #[serde(default)]
    pub detect: DetectCameraConfig,
    #[serde(default)]
    pub record_retention: RecordRetentionConfig,
    #[serde(default)]
    pub review: ReviewCameraConfig,
    #[serde(default)]
    pub snapshots_retain: SnapshotsRetainConfig,
    #[serde(default)]
    pub model_hash: Option<String>,
    #[serde(default)]
    pub model_type: Option<String>,
    #[serde(default)]
    pub detector_type: Option<String>,
    #[serde(default)]
    pub live_streams: BTreeMap<String, String>,
    #[serde(default)]
    pub ffmpeg_inputs: Vec<CameraInputCoreConfig>,
    #[serde(default)]
    pub snapshots_bounding_box: bool,
    #[serde(default)]
    pub snapshots_crop: bool,
    #[serde(default)]
    pub snapshots_timestamp: bool,
    #[serde(default = "default_snapshot_quality")]
    pub snapshots_quality: u8,
    #[serde(default)]
    pub snapshots_height: Option<u32>,
    #[serde(default)]
    pub review_genai_enabled: bool,
    #[serde(default)]
    pub object_genai_enabled: bool,
}

impl Default for CameraCoreConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            enabled_in_config: true,
            friendly_name: None,
            detect_enabled: true,
            record: ToggleConfig::default(),
            snapshots_enabled: false,
            audio: ToggleConfig::default(),
            audio_transcription: ToggleConfig::default(),
            motion_enabled: true,
            motion_improve_contrast: false,
            motion_threshold: 30,
            motion_contour_area: 10,
            ptz_autotracker: ToggleConfig::default(),
            birdseye_enabled: false,
            birdseye_mode: "objects".to_string(),
            review_alerts: ToggleConfig::default(),
            review_detections: ToggleConfig::default(),
            object_descriptions: ToggleConfig::default(),
            review_descriptions: ToggleConfig::default(),
            notifications: ToggleConfig::default(),
            notifications_cooldown: 0.0,
            motion_masks: BTreeMap::new(),
            object_masks: BTreeMap::new(),
            zones: BTreeMap::new(),
            triggers: BTreeMap::new(),
            detect: DetectCameraConfig::default(),
            record_retention: RecordRetentionConfig::default(),
            review: ReviewCameraConfig::default(),
            snapshots_retain: SnapshotsRetainConfig::default(),
            model_hash: None,
            model_type: None,
            detector_type: None,
            live_streams: BTreeMap::new(),
            ffmpeg_inputs: Vec::new(),
            snapshots_bounding_box: true,
            snapshots_crop: false,
            snapshots_timestamp: false,
            snapshots_quality: default_snapshot_quality(),
            snapshots_height: None,
            review_genai_enabled: false,
            object_genai_enabled: false,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CoreConfig {
    #[serde(default = "default_ws_bind")]
    pub ws_bind: String,
    #[serde(default = "default_api_bind")]
    pub api_bind: String,
    #[serde(default)]
    pub python_api_url: Option<String>,
    #[serde(default = "default_stream_api_url")]
    pub stream_api_url: String,
    #[serde(default = "default_embeddings_endpoint")]
    pub embeddings_endpoint: String,
    #[serde(default)]
    pub mqtt: MqttConfig,
    #[serde(default)]
    pub auth: AuthConfig,
    #[serde(default)]
    pub proxy: ProxyConfig,
    #[serde(default)]
    pub notifications: NotificationsConfig,
    #[serde(default)]
    pub cameras: BTreeMap<String, CameraCoreConfig>,
    #[serde(default)]
    pub active_profile: Option<String>,
    #[serde(default = "default_runtime_state_path")]
    pub runtime_state_path: PathBuf,
    #[serde(default)]
    pub ipc: CoreIpcConfig,
    #[serde(default = "default_config_dir")]
    pub config_dir: PathBuf,
    #[serde(default = "default_base_dir")]
    pub base_dir: PathBuf,
    #[serde(default = "default_db_path")]
    pub database_path: PathBuf,
    #[serde(default = "default_clips_dir")]
    pub clips_dir: PathBuf,
    #[serde(default = "default_thumb_dir")]
    pub thumb_dir: PathBuf,
    #[serde(default = "default_record_dir")]
    pub record_dir: PathBuf,
    #[serde(default = "default_export_dir")]
    pub export_dir: PathBuf,
    #[serde(default = "default_trigger_dir")]
    pub trigger_dir: PathBuf,
    #[serde(default = "default_face_dir")]
    pub face_dir: PathBuf,
    #[serde(default = "default_model_cache_dir")]
    pub model_cache_dir: PathBuf,
    #[serde(default = "default_install_dir")]
    pub install_dir: PathBuf,
    #[serde(default = "default_log_dir")]
    pub log_dir: PathBuf,
    #[serde(default = "default_cache_dir")]
    pub cache_dir: PathBuf,
    #[serde(default = "default_ffmpeg_path")]
    pub ffmpeg_path: String,
    #[serde(default = "default_ffprobe_path")]
    pub ffprobe_path: String,
    #[serde(default)]
    pub safe_mode: bool,
    #[serde(default = "default_version")]
    pub version: String,
    #[serde(default = "default_internal_port")]
    pub internal_port: u16,
    #[serde(default)]
    pub ui_timezone: Option<String>,
    #[serde(default)]
    pub record_retention: RecordRetentionConfig,
    #[serde(default)]
    pub snapshots_retain: SnapshotsRetainConfig,
    #[serde(default)]
    pub all_attributes: Vec<String>,
    #[serde(default)]
    pub custom_attribute_models: Vec<String>,
    #[serde(default)]
    pub custom_classifications: BTreeMap<String, CustomClassificationCoreConfig>,
    #[serde(default)]
    pub detectors: Vec<DetectorInfoConfig>,
    #[serde(default)]
    pub telemetry: TelemetryConfig,
    #[serde(default)]
    pub birdseye_enabled: bool,
    #[serde(default)]
    pub birdseye_restream: bool,
    #[serde(default)]
    pub semantic_search_enabled: bool,
    #[serde(default)]
    pub face_recognition_enabled: bool,
    #[serde(default)]
    pub lpr_enabled: bool,
    #[serde(default)]
    pub lpr_dedicated: bool,
    #[serde(default)]
    pub audio_transcription_enabled: bool,
    #[serde(default)]
    pub audio_labelmap: BTreeMap<i32, String>,
    #[serde(default)]
    pub restream_streams: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub full_config_json: Option<serde_json::Value>,
    #[serde(default)]
    pub config_schema_json: Option<serde_json::Value>,
    #[serde(default)]
    pub profiles_info_json: Option<serde_json::Value>,
}

impl Default for CoreConfig {
    fn default() -> Self {
        Self {
            ws_bind: default_ws_bind(),
            api_bind: default_api_bind(),
            python_api_url: None,
            stream_api_url: default_stream_api_url(),
            embeddings_endpoint: default_embeddings_endpoint(),
            mqtt: MqttConfig::default(),
            auth: AuthConfig::default(),
            proxy: ProxyConfig::default(),
            notifications: NotificationsConfig::default(),
            cameras: BTreeMap::new(),
            active_profile: None,
            runtime_state_path: default_runtime_state_path(),
            ipc: CoreIpcConfig::default(),
            config_dir: default_config_dir(),
            base_dir: default_base_dir(),
            database_path: default_db_path(),
            clips_dir: default_clips_dir(),
            thumb_dir: default_thumb_dir(),
            record_dir: default_record_dir(),
            export_dir: default_export_dir(),
            trigger_dir: default_trigger_dir(),
            face_dir: default_face_dir(),
            model_cache_dir: default_model_cache_dir(),
            install_dir: default_install_dir(),
            log_dir: default_log_dir(),
            cache_dir: default_cache_dir(),
            ffmpeg_path: default_ffmpeg_path(),
            ffprobe_path: default_ffprobe_path(),
            safe_mode: false,
            version: default_version(),
            internal_port: default_internal_port(),
            ui_timezone: None,
            record_retention: RecordRetentionConfig::default(),
            snapshots_retain: SnapshotsRetainConfig::default(),
            all_attributes: Vec::new(),
            custom_attribute_models: Vec::new(),
            custom_classifications: BTreeMap::new(),
            detectors: Vec::new(),
            telemetry: TelemetryConfig::default(),
            birdseye_enabled: false,
            birdseye_restream: false,
            semantic_search_enabled: false,
            face_recognition_enabled: false,
            lpr_enabled: false,
            lpr_dedicated: false,
            audio_transcription_enabled: false,
            audio_labelmap: BTreeMap::new(),
            restream_streams: BTreeMap::new(),
            full_config_json: None,
            config_schema_json: None,
            profiles_info_json: None,
        }
    }
}

impl CoreConfig {
    /// True if notifications are enabled globally or on any enabled camera.
    pub fn notifications_enabled_in_config(&self) -> bool {
        if self.notifications.enabled_in_config {
            return true;
        }
        self.cameras
            .values()
            .any(|c| c.enabled_in_config && c.notifications.enabled_in_config)
    }

    pub fn all_zone_names(&self) -> Vec<String> {
        let mut names = Vec::new();
        for cam in self.cameras.values() {
            for z in cam.zones.keys() {
                if !names.contains(z) {
                    names.push(z.clone());
                }
            }
        }
        names
    }
}
