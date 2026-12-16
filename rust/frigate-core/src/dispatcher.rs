//! Control-plane Dispatcher owning MQTT, WebSocket, WebPush, RuntimeStatePersistence,
//! cached runtime snapshots, and command routing.

use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

use base64::Engine as _;
use serde_json::{Map, Value, json};

use crate::config::CoreConfig;
use crate::mqtt::MqttHandle;
use crate::runtime_state::RuntimeStatePersistence;
use crate::webpush::WebPushHandle;
use crate::ws::WsHub;

pub const CAMERA_SET_COMMANDS: &[&str] = &[
    "audio",
    "audio_transcription",
    "detect",
    "enabled",
    "improve_contrast",
    "ptz_autotracker",
    "motion",
    "motion_contour_area",
    "motion_threshold",
    "notifications",
    "recordings",
    "snapshots",
    "birdseye",
    "birdseye_modes",
    "review_alerts",
    "review_detections",
    "object_descriptions",
    "review_descriptions",
];

pub const SUB_COMMAND_TOPICS: &[&str] = &["motion_mask", "object_mask", "zone"];
pub const GLOBAL_SET_COMMANDS: &[&str] = &["notifications", "profile"];
pub const BARE_COMMANDS: &[&str] = &["onConnect", "restart"];

pub type PythonForwarder = Arc<dyn Fn(&str, Value) + Send + Sync>;
pub type PtzCommandHandler = Arc<dyn Fn(String, String) + Send + Sync>;
pub type ProfileCommandHandler = Arc<dyn Fn(Option<String>) + Send + Sync>;
pub type ExpirePushTokenHandler = Arc<dyn Fn(String, String) + Send + Sync>;

#[derive(Default)]
pub struct CachedSnapshots {
    pub camera_activity: Map<String, Value>,
    pub audio_detections: Map<String, Value>,
    pub model_state: Map<String, Value>,
    pub job_state: Map<String, Value>,
    pub embeddings_reindex: Map<String, Value>,
    pub birdseye_layout: Map<String, Value>,
    pub notices: Vec<Value>,
    pub audio_transcription_state: String,
}

pub struct CoreDispatcher {
    pub config: Arc<RwLock<CoreConfig>>,
    pub ws: Arc<WsHub>,
    pub mqtt: RwLock<Option<MqttHandle>>,
    pub webpush: RwLock<Option<Arc<WebPushHandle>>>,
    pub runtime_state: RwLock<RuntimeStatePersistence>,
    pub snapshots: RwLock<CachedSnapshots>,
    python_forwarder: RwLock<Option<PythonForwarder>>,
    ptz_handler: RwLock<Option<PtzCommandHandler>>,
    profile_handler: RwLock<Option<ProfileCommandHandler>>,
    expire_push_handler: RwLock<Option<ExpirePushTokenHandler>>,
}

impl CoreDispatcher {
    pub fn new(config: Arc<RwLock<CoreConfig>>) -> Arc<Self> {
        let rt_path = config.read().unwrap().runtime_state_path.clone();
        let ws = WsHub::new(config.clone());
        let snaps = CachedSnapshots {
            audio_transcription_state: "idle".to_string(),
            ..Default::default()
        };

        Arc::new(Self {
            config,
            ws,
            mqtt: RwLock::new(None),
            webpush: RwLock::new(None),
            runtime_state: RwLock::new(RuntimeStatePersistence::new(rt_path)),
            snapshots: RwLock::new(snaps),
            python_forwarder: RwLock::new(None),
            ptz_handler: RwLock::new(None),
            profile_handler: RwLock::new(None),
            expire_push_handler: RwLock::new(None),
        })
    }

    pub fn set_python_forwarder(&self, cb: PythonForwarder) {
        *self.python_forwarder.write().unwrap() = Some(cb);
    }

    pub fn set_ptz_handler(&self, cb: PtzCommandHandler) {
        *self.ptz_handler.write().unwrap() = Some(cb);
    }

    pub fn set_profile_handler(&self, cb: ProfileCommandHandler) {
        *self.profile_handler.write().unwrap() = Some(cb);
    }

    pub fn set_expire_push_handler(&self, cb: ExpirePushTokenHandler) {
        *self.expire_push_handler.write().unwrap() = Some(cb);
    }

    pub fn start_transports(self: &Arc<Self>) {
        // Wire WS inbound -> dispatcher
        let disp_ws = self.clone();
        self.ws.set_inbound(Arc::new(move |topic, payload| {
            disp_ws.receive_inbound(&topic, payload);
        }));

        // Wire WebPush
        let disp_wp_pub = self.clone();
        let disp_wp_exp = self.clone();
        let wp = WebPushHandle::spawn(
            self.config.clone(),
            Arc::new(move |topic, payload, retain| {
                disp_wp_pub.publish(&topic, payload, retain, false, false);
            }),
            Arc::new(move |user, endpoint| {
                let handler = disp_wp_exp.expire_push_handler.read().unwrap().clone();
                if let Some(cb) = handler {
                    cb(user, endpoint);
                } else {
                    disp_wp_exp.forward_to_python(
                        "core_expire_push_token",
                        json!({"user": user, "endpoint": endpoint}),
                    );
                }
            }),
        );
        *self.webpush.write().unwrap() = Some(wp);

        // Wire MQTT
        let cfg_cmd = self.config.clone();
        let disp_msg = self.clone();
        let disp_sub = self.clone();
        let mqtt = MqttHandle::spawn(
            self.config.clone(),
            Arc::new(move |topic| {
                let cfg = cfg_cmd.read().unwrap();
                is_command_topic(topic, &cfg)
            }),
            Arc::new(move |topic, payload| {
                disp_msg.receive_inbound(&topic, Value::String(payload));
            }),
            Arc::new(move || {
                disp_sub.publish_runtime_snapshot(true);
            }),
        );
        *self.mqtt.write().unwrap() = Some(mqtt);
    }

    pub async fn shutdown(&self) {
        let handle = self.mqtt.read().unwrap().clone();
        if let Some(m) = handle {
            m.shutdown().await;
        }
    }

    pub fn update_config(&self, new_cfg: CoreConfig) {
        let rt_path = new_cfg.runtime_state_path.clone();
        *self.config.write().unwrap() = new_cfg;
        *self.runtime_state.write().unwrap() = RuntimeStatePersistence::new(rt_path);
    }

    fn forward_to_python(&self, topic: &str, payload: Value) {
        let fwd = self.python_forwarder.read().unwrap().clone();
        if let Some(cb) = fwd {
            cb(topic, payload);
        }
    }

    fn cache_snapshot_from_publish(&self, topic: &str, payload: &Value) {
        let parse_val = || -> Option<Value> {
            match payload {
                Value::String(s) => serde_json::from_str::<Value>(s).ok(),
                other => Some(other.clone()),
            }
        };

        match topic {
            "model_state" => {
                if let Some(Value::Object(m)) = parse_val() {
                    self.snapshots.write().unwrap().model_state = m;
                }
            }
            "job_state" => {
                if let Some(Value::Object(m)) = parse_val() {
                    self.snapshots.write().unwrap().job_state = m;
                }
            }
            "embeddings_reindex_progress" => {
                if let Some(Value::Object(m)) = parse_val() {
                    self.snapshots.write().unwrap().embeddings_reindex = m;
                }
            }
            "birdseye_layout" => {
                if let Some(Value::Object(m)) = parse_val() {
                    self.snapshots.write().unwrap().birdseye_layout = m;
                }
            }
            "notices" => {
                if let Some(Value::Array(a)) = parse_val() {
                    self.snapshots.write().unwrap().notices = a;
                }
            }
            "audio_detections" => {
                if let Some(Value::Object(m)) = parse_val() {
                    self.snapshots.write().unwrap().audio_detections = m;
                }
            }
            "audio_transcription_state" => {
                if let Some(s) = payload.as_str() {
                    self.snapshots.write().unwrap().audio_transcription_state = s.to_string();
                }
            }
            "profile/state" => {
                if let Some(s) = payload.as_str() {
                    self.config.write().unwrap().active_profile = if s.is_empty() || s == "none" {
                        None
                    } else {
                        Some(s.to_string())
                    };
                }
            }
            _ => {}
        }
    }

    /// Publish to WebSocket, MQTT (unless `local_only`), and WebPush.
    pub fn publish(
        &self,
        topic: &str,
        payload: Value,
        retain: bool,
        binary: bool,
        local_only: bool,
    ) {
        if !binary {
            self.cache_snapshot_from_publish(topic, &payload);
        }

        // 1. WebSocket (skips raw binary payloads like JPEG snapshots, matching Python ws.py)
        if !binary {
            self.ws.publish(topic, &payload);
        }

        // 2. MQTT
        if !local_only && let Some(mqtt) = self.mqtt.read().unwrap().clone() {
            let bytes = if binary {
                payload
                    .as_str()
                    .and_then(|s| base64::engine::general_purpose::STANDARD.decode(s).ok())
                    .unwrap_or_default()
            } else {
                match &payload {
                    Value::String(s) => s.as_bytes().to_vec(),
                    Value::Null => Vec::new(),
                    other => other.to_string().into_bytes(),
                }
            };
            mqtt.publish(topic, bytes, retain);
        }

        // 3. WebPush
        if !binary && let Some(wp) = self.webpush.read().unwrap().clone() {
            wp.handle_topic(topic, &payload);
        }
    }

    pub fn build_camera_activity_snapshot(&self) -> (Value, Value) {
        let cfg = self.config.read().unwrap();
        let snaps = self.snapshots.read().unwrap();
        let wp = self.webpush.read().unwrap().clone();

        let mut camera_status = Map::new();
        for (cam_name, cam_cfg) in &cfg.cameras {
            let mut entry = snaps
                .camera_activity
                .get(cam_name)
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();

            let suspended = wp
                .as_ref()
                .map(|w| w.suspended_until(cam_name))
                .unwrap_or(0);

            entry.insert(
                "config".to_string(),
                json!({
                    "detect": cam_cfg.detect_enabled,
                    "enabled": cam_cfg.enabled,
                    "snapshots": cam_cfg.snapshots_enabled,
                    "record": cam_cfg.record.enabled,
                    "audio": cam_cfg.audio.enabled,
                    "audio_transcription": cam_cfg.audio_transcription.enabled,
                    "notifications": cam_cfg.notifications.enabled,
                    "notifications_suspended": suspended,
                    "autotracking": cam_cfg.ptz_autotracker.enabled,
                    "alerts": cam_cfg.review_alerts.enabled,
                    "detections": cam_cfg.review_detections.enabled,
                    "object_descriptions": cam_cfg.object_descriptions.enabled,
                    "review_descriptions": cam_cfg.review_descriptions.enabled,
                }),
            );
            camera_status.insert(cam_name.clone(), Value::Object(entry));
        }

        let audio_det = Value::Object(snaps.audio_detections.clone());
        (Value::Object(camera_status), audio_det)
    }

    pub fn publish_runtime_snapshot(&self, mqtt_only: bool) {
        let (camera_status, audio_det) = self.build_camera_activity_snapshot();
        let (model_state, reindex, birdseye, notices, profile) = {
            let snaps = self.snapshots.read().unwrap();
            let cfg = self.config.read().unwrap();
            (
                Value::Object(snaps.model_state.clone()).to_string(),
                Value::Object(snaps.embeddings_reindex.clone()).to_string(),
                Value::Object(snaps.birdseye_layout.clone()).to_string(),
                Value::Array(snaps.notices.clone()).to_string(),
                cfg.active_profile
                    .clone()
                    .unwrap_or_else(|| "none".to_string()),
            )
        };

        let send = |topic: &str, val: String, retain: bool, local_only: bool| {
            if mqtt_only {
                if !local_only && let Some(mqtt) = self.mqtt.read().unwrap().clone() {
                    mqtt.publish(topic, val.into_bytes(), retain);
                }
            } else {
                self.publish(topic, Value::String(val), retain, false, local_only);
            }
        };

        send("camera_activity", camera_status.to_string(), false, false);
        send("model_state", model_state, false, false);
        send("embeddings_reindex_progress", reindex, false, false);
        send("birdseye_layout", birdseye, false, false);
        send("notices", notices, false, true);
        send("audio_detections", audio_det.to_string(), false, false);
        send("profile/state", profile, true, false);
    }

    /// Handle an inbound command from MQTT or WebSocket.
    pub fn receive_inbound(&self, topic: &str, payload: Value) {
        match topic {
            "onConnect" => {
                self.publish_runtime_snapshot(false);
                return;
            }
            "modelState" => {
                let s =
                    Value::Object(self.snapshots.read().unwrap().model_state.clone()).to_string();
                self.publish("model_state", Value::String(s), false, false, false);
                return;
            }
            "jobState" => {
                let s = Value::Object(self.snapshots.read().unwrap().job_state.clone()).to_string();
                self.publish("job_state", Value::String(s), false, false, false);
                return;
            }
            "audioTranscriptionState" => {
                let s = self
                    .snapshots
                    .read()
                    .unwrap()
                    .audio_transcription_state
                    .clone();
                self.publish(
                    "audio_transcription_state",
                    Value::String(s),
                    false,
                    false,
                    false,
                );
                return;
            }
            "embeddingsReindexProgress" => {
                let s = Value::Object(self.snapshots.read().unwrap().embeddings_reindex.clone())
                    .to_string();
                self.publish(
                    "embeddings_reindex_progress",
                    Value::String(s),
                    false,
                    false,
                    false,
                );
                return;
            }
            "birdseyeLayout" => {
                let s = Value::Object(self.snapshots.read().unwrap().birdseye_layout.clone())
                    .to_string();
                self.publish("birdseye_layout", Value::String(s), false, false, false);
                return;
            }
            "notification_test" => {
                self.publish(
                    "notification_test",
                    Value::String("Test notification".to_string()),
                    false,
                    false,
                    false,
                );
                return;
            }
            _ => {}
        }

        // Handle `<camera>/notifications/suspend` directly in Rust WebPush
        let parts: Vec<&str> = topic.split('/').collect();
        if parts.len() == 3 && parts[1] == "notifications" && parts[2] == "suspend" {
            let cam = parts[0];
            let minutes = payload
                .as_i64()
                .or_else(|| payload.as_str().and_then(|s| s.trim().parse::<i64>().ok()))
                .unwrap_or(0);
            let enabled = self
                .config
                .read()
                .unwrap()
                .cameras
                .get(cam)
                .is_some_and(|c| c.notifications.enabled);
            if enabled && let Some(wp) = self.webpush.read().unwrap().clone() {
                let state_str = if minutes != 0 {
                    wp.suspend_notifications(cam, minutes).to_string()
                } else {
                    wp.unsuspend_notifications(cam);
                    "0".to_string()
                };
                self.publish(
                    &format!("{cam}/notifications/suspended"),
                    Value::String(state_str),
                    true,
                    false,
                    false,
                );
            }
            return;
        }

        // Handle `<camera>/ptz` via native ONVIF handler when configured
        if parts.len() == 2
            && parts[1] == "ptz"
            && let Some(cmd) = payload.as_str()
            && let Some(cb) = self.ptz_handler.read().unwrap().clone()
        {
            cb(parts[0].to_string(), cmd.to_string());
            return;
        }

        // Handle `profile/set` via native ProfileManager handler when configured
        if topic == "profile/set"
            && let Some(cb) = self.profile_handler.read().unwrap().clone()
        {
            let name = payload
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("none"))
                .map(String::from);
            cb(name);
            return;
        }

        // Handle `notifications/set` directly in standalone mode
        if topic == "notifications/set"
            && self.python_forwarder.read().unwrap().is_none()
            && let Some(val_str) = payload.as_str()
        {
            let on = val_str.eq_ignore_ascii_case("ON");
            self.config.write().unwrap().notifications.enabled = on;
            let state = if on { "ON" } else { "OFF" };
            self.publish(
                "notifications/state",
                Value::String(state.to_string()),
                true,
                false,
                false,
            );
            return;
        }

        // Handle `restart` in standalone mode (SIGTERM so s6 cleanly restarts the service)
        if topic == "restart" && self.python_forwarder.read().unwrap().is_none() {
            crate::info!("Received restart command; sending SIGTERM to self");
            #[cfg(unix)]
            unsafe {
                libc::kill(libc::getpid(), libc::SIGTERM);
            }
            return;
        }

        // Persist tracked camera toggles and apply them to live CoreConfig
        if parts.len() == 3
            && parts[2] == "set"
            && CAMERA_SET_COMMANDS.contains(&parts[1])
            && let Some(val_str) = payload.as_str()
        {
            let cam_name = parts[0];
            let cmd = parts[1];
            let on = val_str.eq_ignore_ascii_case("ON");
            if crate::runtime_state::is_tracked_topic(cmd) {
                self.runtime_state.read().unwrap().set(cam_name, cmd, on);
            }
            if self.python_forwarder.read().unwrap().is_none() {
                if let Some(cam) = self.config.write().unwrap().cameras.get_mut(cam_name) {
                    match cmd {
                        "detect" => cam.detect_enabled = on,
                        "enabled" => cam.enabled = on,
                        "snapshots" => cam.snapshots_enabled = on,
                        "recordings" => cam.record.enabled = on,
                        "audio" => cam.audio.enabled = on,
                        "audio_transcription" => cam.audio_transcription.enabled = on,
                        "notifications" => cam.notifications.enabled = on,
                        "ptz_autotracker" => cam.ptz_autotracker.enabled = on,
                        "review_alerts" => cam.review_alerts.enabled = on,
                        "review_detections" => cam.review_detections.enabled = on,
                        "object_descriptions" => cam.object_descriptions.enabled = on,
                        "review_descriptions" => cam.review_descriptions.enabled = on,
                        _ => {}
                    }
                }
                let state = if on { "ON" } else { "OFF" };
                self.publish(
                    &format!("{cam_name}/{cmd}/state"),
                    Value::String(state.to_string()),
                    true,
                    false,
                    false,
                );
                return;
            }
        }

        self.forward_to_python(
            "core_inbound_command",
            json!({
                "topic": topic,
                "payload": payload,
            }),
        );
    }

    pub fn suspended_map(&self) -> BTreeMap<String, u64> {
        let cfg = self.config.read().unwrap();
        let wp = self.webpush.read().unwrap().clone();
        let mut map = BTreeMap::new();
        if let Some(w) = wp {
            for cam in cfg.cameras.keys() {
                let until = w.suspended_until(cam);
                if until > 0 {
                    map.insert(cam.clone(), until);
                }
            }
        }
        map
    }
}

/// Exact port of `Dispatcher.is_command_topic` + `MqttClient._is_supported_command_topic`.
pub fn is_command_topic(topic: &str, cfg: &CoreConfig) -> bool {
    if BARE_COMMANDS.contains(&topic) {
        return true;
    }

    let parts: Vec<&str> = topic.split('/').collect();
    match parts.as_slice() {
        [cam, "ptz"] => cfg.cameras.contains_key(*cam),
        [global_cmd, "set"] => {
            if *global_cmd == "notifications" {
                cfg.notifications_enabled_in_config()
            } else {
                GLOBAL_SET_COMMANDS.contains(global_cmd)
            }
        }
        [cam, cmd, "set"] => cfg.cameras.contains_key(*cam) && CAMERA_SET_COMMANDS.contains(cmd),
        [cam, "notifications", "suspend"] => cfg.cameras.contains_key(*cam),
        [cam, sub_cmd, _name, "set"] => {
            cfg.cameras.contains_key(*cam) && SUB_COMMAND_TOPICS.contains(sub_cmd)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::CameraCoreConfig;

    #[test]
    fn command_topic_matching_prevents_echo_loops() {
        let mut cfg = CoreConfig::default();
        cfg.cameras
            .insert("front".to_string(), CameraCoreConfig::default());
        cfg.notifications.enabled_in_config = true;

        assert!(is_command_topic("onConnect", &cfg));
        assert!(is_command_topic("restart", &cfg));
        assert!(is_command_topic("front/ptz", &cfg));
        assert!(is_command_topic("front/detect/set", &cfg));
        assert!(is_command_topic("front/zone/yard/set", &cfg));
        assert!(is_command_topic("front/motion_mask/tree/set", &cfg));
        assert!(is_command_topic("front/notifications/suspend", &cfg));
        assert!(is_command_topic("notifications/set", &cfg));
        assert!(is_command_topic("profile/set", &cfg));

        // Outbound topics MUST NOT be matched as commands (prevents MQTT echo loops)
        assert!(!is_command_topic("front/detect/state", &cfg));
        assert!(!is_command_topic("front/motion", &cfg));
        assert!(!is_command_topic("events", &cfg));
        assert!(!is_command_topic("stats", &cfg));
        assert!(!is_command_topic("unknown_cam/detect/set", &cfg));
        assert!(!is_command_topic("front/zone/set", &cfg));

        // notifications/set disabled when notifications_enabled_in_config is false
        cfg.notifications.enabled_in_config = false;
        assert!(!is_command_topic("notifications/set", &cfg));
    }
}
