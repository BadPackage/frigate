//! Control-plane configuration pushed from Python (until Step 1.5 moves config
//! parsing into `frigate-config`).

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

fn default_ws_bind() -> String {
    "127.0.0.1:5002".to_string()
}

fn default_core_comms() -> String {
    "ipc:///tmp/cache/core_comms".to_string()
}

fn default_python_comms() -> String {
    "ipc:///tmp/cache/comms".to_string()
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

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CoreIpcConfig {
    #[serde(default = "default_core_comms")]
    pub core_comms: String,
    #[serde(default = "default_python_comms")]
    pub python_comms: String,
    #[serde(default = "default_proxy_pub")]
    pub proxy_pub: String,
    #[serde(default = "default_proxy_sub")]
    pub proxy_sub: String,
}

impl Default for CoreIpcConfig {
    fn default() -> Self {
        Self {
            core_comms: default_core_comms(),
            python_comms: default_python_comms(),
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
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AuthConfig {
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
            roles,
            proxy_separator: default_separator(),
        }
    }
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
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CoreConfig {
    #[serde(default = "default_ws_bind")]
    pub ws_bind: String,
    #[serde(default)]
    pub mqtt: MqttConfig,
    #[serde(default)]
    pub auth: AuthConfig,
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
}

impl Default for CoreConfig {
    fn default() -> Self {
        Self {
            ws_bind: default_ws_bind(),
            mqtt: MqttConfig::default(),
            auth: AuthConfig::default(),
            notifications: NotificationsConfig::default(),
            cameras: BTreeMap::new(),
            active_profile: None,
            runtime_state_path: default_runtime_state_path(),
            ipc: CoreIpcConfig::default(),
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
