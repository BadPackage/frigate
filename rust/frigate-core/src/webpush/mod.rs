//! Web Push notification worker, cooldowns, suspension timers, and topic handlers
//! (port of `frigate/comms/webpush.py`).

pub mod crypto;
pub mod validate;

use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::config::{CoreConfig, PushSubscription};
use crate::ws::classifier::ws_has_camera_access;
use crypto::{VapidKey, encrypt_aes128gcm};
use validate::validate_push_endpoint;

pub type PublishCallback = Arc<dyn Fn(String, Value, bool) + Send + Sync>;
pub type ExpiredSubCallback = Arc<dyn Fn(String, String) + Send + Sync>;

#[derive(Debug, Clone)]
struct PushJob {
    user: String,
    sub: PushSubscription,
    payload: Vec<u8>,
    ttl: u32,
    email: String,
}

#[derive(Default)]
struct CooldownState {
    global_last: Option<Instant>,
    camera_last: HashMap<String, Instant>,
    /// Unix timestamp (seconds) until which notifications are suspended per camera (0 = active).
    suspended_until: HashMap<String, u64>,
}

pub struct WebPushHandle {
    config: Arc<RwLock<CoreConfig>>,
    state: Arc<Mutex<CooldownState>>,
    tx: mpsc::UnboundedSender<PushJob>,
}

impl WebPushHandle {
    pub fn spawn(
        config: Arc<RwLock<CoreConfig>>,
        publish_cb: PublishCallback,
        expired_cb: ExpiredSubCallback,
    ) -> Arc<Self> {
        let (tx, rx) = mpsc::unbounded_channel();
        let state = Arc::new(Mutex::new(CooldownState::default()));
        let vapid: Arc<Mutex<Option<VapidKey>>> = Arc::new(Mutex::new(None));

        let handle = Arc::new(Self {
            config: config.clone(),
            state: state.clone(),
            tx,
        });

        // Blocking HTTP sender worker (ureq, no redirects, 10s timeout)
        let vapid_worker = vapid.clone();
        let cfg_worker = config.clone();
        std::thread::Builder::new()
            .name("webpush_sender".to_string())
            .spawn(move || run_sender_loop(rx, cfg_worker, vapid_worker, expired_cb))
            .expect("spawn webpush_sender");

        // 1s suspension expiry ticker
        let state_ticker = state.clone();
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(1));
            loop {
                interval.tick().await;
                let now = unix_now_secs();
                let mut expired = Vec::new();
                {
                    let mut st = state_ticker.lock().unwrap();
                    for (cam, until) in st.suspended_until.iter_mut() {
                        if *until > 0 && now > *until {
                            *until = 0;
                            expired.push(cam.clone());
                        }
                    }
                }
                for cam in expired {
                    publish_cb(
                        format!("{cam}/notifications/suspended"),
                        Value::String("0".to_string()),
                        true,
                    );
                }
            }
        });

        handle
    }

    pub fn suspend_notifications(&self, camera: &str, minutes: i64) -> u64 {
        let until = unix_now_secs().saturating_add((minutes.max(0) as u64) * 60);
        self.state
            .lock()
            .unwrap()
            .suspended_until
            .insert(camera.to_string(), until);
        until
    }

    pub fn unsuspend_notifications(&self, camera: &str) {
        self.state
            .lock()
            .unwrap()
            .suspended_until
            .insert(camera.to_string(), 0);
    }

    pub fn suspended_until(&self, camera: &str) -> u64 {
        self.state
            .lock()
            .unwrap()
            .suspended_until
            .get(camera)
            .copied()
            .unwrap_or(0)
    }

    pub fn is_camera_suspended(&self, camera: &str) -> bool {
        let until = self.suspended_until(camera);
        until > 0 && unix_now_secs() <= until
    }

    /// Handle an outbound topic broadcast (`reviews`, `triggers`, `camera_monitoring`, `notification_test`).
    pub fn handle_topic(&self, topic: &str, payload: &Value) {
        match topic {
            "reviews" => self.handle_review(payload),
            "triggers" => self.handle_trigger(payload),
            "camera_monitoring" => self.handle_camera_monitoring(payload),
            "notification_test" => self.handle_test(),
            _ => {}
        }
    }

    fn parse_json_payload(payload: &Value) -> Option<Value> {
        match payload {
            Value::String(s) => serde_json::from_str(s).ok(),
            Value::Object(_) => Some(payload.clone()),
            _ => None,
        }
    }

    fn check_cooldown(&self, camera: &str, global_cd: f64, cam_cd: f64) -> bool {
        let now = Instant::now();
        let mut st = self.state.lock().unwrap();
        if global_cd > 0.0
            && st
                .global_last
                .is_some_and(|t| now.duration_since(t).as_secs_f64() < global_cd)
        {
            return false;
        }
        if cam_cd > 0.0
            && st
                .camera_last
                .get(camera)
                .is_some_and(|t| now.duration_since(*t).as_secs_f64() < cam_cd)
        {
            return false;
        }
        st.global_last = Some(now);
        st.camera_last.insert(camera.to_string(), now);
        true
    }

    fn enqueue_for_camera(&self, camera: Option<&str>, body: Value, ttl: u32) {
        let cfg = self.config.read().unwrap().clone();
        let Some(email) = cfg.notifications.email.clone().filter(|e| !e.is_empty()) else {
            return;
        };
        let Ok(bytes) = serde_json::to_vec(&body) else {
            return;
        };

        for (user, info) in &cfg.notifications.users {
            if let Some(cam) = camera
                && !ws_has_camera_access(Some(&info.role), cam, &cfg)
            {
                continue;
            }
            for sub in &info.tokens {
                if validate_push_endpoint(&sub.endpoint).is_err() {
                    continue;
                }
                let _ = self.tx.send(PushJob {
                    user: user.clone(),
                    sub: sub.clone(),
                    payload: bytes.clone(),
                    ttl,
                    email: email.clone(),
                });
            }
        }
    }

    fn handle_review(&self, payload: &Value) {
        let Some(data) = Self::parse_json_payload(payload) else {
            return;
        };
        let Some(after) = data.get("after") else {
            return;
        };
        let Some(camera) = after.get("camera").and_then(Value::as_str) else {
            return;
        };
        if after.get("severity").and_then(Value::as_str) != Some("alert") {
            return;
        }

        let cfg = self.config.read().unwrap().clone();
        let Some(cam_cfg) = cfg.cameras.get(camera) else {
            return;
        };
        if !cam_cfg.notifications.enabled || self.is_camera_suspended(camera) {
            return;
        }

        let msg_type = data.get("type").and_then(Value::as_str).unwrap_or("");
        if msg_type == "update" {
            // Skip pure no-op updates if objects/zones did not change
            let before_objs = data
                .get("before")
                .and_then(|b| b.get("data"))
                .and_then(|d| d.get("objects"));
            let after_objs = after.get("data").and_then(|d| d.get("objects"));
            let before_zones = data
                .get("before")
                .and_then(|b| b.get("data"))
                .and_then(|d| d.get("zones"));
            let after_zones = after.get("data").and_then(|d| d.get("zones"));
            if before_objs == after_objs && before_zones == after_zones {
                return;
            }
        }

        if msg_type == "new"
            && !self.check_cooldown(
                camera,
                cfg.notifications.cooldown,
                cam_cfg.notifications_cooldown,
            )
        {
            return;
        }

        let review_id = after.get("id").and_then(Value::as_str).unwrap_or("");
        let ended = msg_type == "end" || after.get("end_time").is_some_and(|v| !v.is_null());
        let direct_url = if ended {
            format!("/review?id={review_id}")
        } else {
            format!("/#{camera}")
        };
        let ttl = if ended {
            3600
        } else {
            cfg.notifications.ttl_seconds
        };

        let friendly = cam_cfg.friendly_name.as_deref().unwrap_or(camera);
        let mut title = format!("Alert on {friendly}");
        let mut message = String::new();

        if msg_type == "genai"
            && let Some(meta) = after.get("data").and_then(|d| d.get("metadata"))
        {
            let threat = meta
                .get("potential_threat_level")
                .and_then(Value::as_i64)
                .unwrap_or(0);
            let prefix = match threat {
                1 => "Needs Review: ",
                2 => "Security Concern: ",
                _ => "",
            };
            if let Some(t) = meta.get("title").and_then(Value::as_str) {
                title = format!("{prefix}{t}");
            }
            if let Some(s) = meta.get("shortSummary").and_then(Value::as_str) {
                message = s.to_string();
            }
        }

        if message.is_empty() {
            let objs: Vec<String> = after
                .get("data")
                .and_then(|d| d.get("objects"))
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(|s| s.replace("-verified", ""))
                        .collect()
                })
                .unwrap_or_default();
            message = if objs.is_empty() {
                format!("Activity detected on {friendly}")
            } else {
                format!("{} detected on {friendly}", objs.join(", "))
            };
        }

        let thumb = after
            .get("thumb_path")
            .and_then(Value::as_str)
            .unwrap_or("");
        let body = json!({
            "title": title,
            "message": message,
            "direct_url": direct_url,
            "image": thumb,
            "id": review_id,
            "type": "alert",
        });

        self.enqueue_for_camera(Some(camera), body, ttl);
    }

    fn handle_trigger(&self, payload: &Value) {
        let Some(data) = Self::parse_json_payload(payload) else {
            return;
        };
        let Some(camera) = data.get("camera").and_then(Value::as_str) else {
            return;
        };
        let Some(trigger_name) = data.get("name").and_then(Value::as_str) else {
            return;
        };
        let event_id = data.get("event_id").and_then(Value::as_str).unwrap_or("");

        let cfg = self.config.read().unwrap().clone();
        let Some(cam_cfg) = cfg.cameras.get(camera) else {
            return;
        };
        if !cam_cfg.notifications.enabled || self.is_camera_suspended(camera) {
            return;
        }
        let Some(trig_cfg) = cam_cfg.triggers.get(trigger_name) else {
            return;
        };
        if !trig_cfg.actions.iter().any(|a| a == "notification") {
            return;
        }
        if !self.check_cooldown(
            camera,
            cfg.notifications.cooldown,
            cam_cfg.notifications_cooldown,
        ) {
            return;
        }

        let display_name = trig_cfg.friendly_name.as_deref().unwrap_or(trigger_name);
        let cam_display = cam_cfg.friendly_name.as_deref().unwrap_or(camera);
        let body = json!({
            "title": format!("{display_name} triggered on {cam_display}"),
            "message": format!("Semantic trigger {display_name} matched on {cam_display}"),
            "direct_url": format!("/explore?event_id={event_id}"),
            "image": format!("api/events/{event_id}/thumbnail.webp"),
            "id": event_id,
            "type": "alert",
        });
        self.enqueue_for_camera(Some(camera), body, 0);
    }

    fn handle_camera_monitoring(&self, payload: &Value) {
        let Some(data) = Self::parse_json_payload(payload) else {
            return;
        };
        let Some(camera) = data.get("camera").and_then(Value::as_str) else {
            return;
        };
        let cfg = self.config.read().unwrap().clone();
        let Some(cam_cfg) = cfg.cameras.get(camera) else {
            return;
        };
        if !cam_cfg.notifications.enabled || self.is_camera_suspended(camera) {
            return;
        }
        let cam_display = cam_cfg.friendly_name.as_deref().unwrap_or(camera);
        let raw_msg = data
            .get("message")
            .or_else(|| data.get("reason"))
            .and_then(Value::as_str)
            .unwrap_or("Monitoring alert");
        let message: String = raw_msg.chars().take(200).collect();

        let body = json!({
            "title": format!("{cam_display}: Monitoring Alert"),
            "message": message,
            "direct_url": format!("/#{camera}"),
            "image": "",
            "id": data.get("id").and_then(Value::as_str).unwrap_or(""),
            "type": "alert",
        });
        self.enqueue_for_camera(Some(camera), body, 0);
    }

    fn handle_test(&self) {
        let cfg = self.config.read().unwrap().clone();
        if !cfg.notifications_enabled_in_config() {
            return;
        }
        let body = json!({
            "title": "Test Notification",
            "message": "This is a test notification from Frigate.",
            "direct_url": "/",
            "image": "",
            "id": "",
            "type": "test",
        });
        self.enqueue_for_camera(None, body, 0);
    }
}

fn run_sender_loop(
    mut rx: mpsc::UnboundedReceiver<PushJob>,
    config: Arc<RwLock<CoreConfig>>,
    vapid_slot: Arc<Mutex<Option<VapidKey>>>,
    expired_cb: ExpiredSubCallback,
) {
    let agent = ureq::Agent::config_builder()
        .max_redirects(0)
        .timeout_global(Some(Duration::from_secs(10)))
        .http_status_as_error(false)
        .build()
        .new_agent();

    while let Some(job) = rx.blocking_recv() {
        let Ok(url) = validate_push_endpoint(&job.sub.endpoint) else {
            continue;
        };
        let audience = format!("{}://{}", url.scheme(), url.host_str().unwrap_or(""));

        let auth_hdr = {
            let mut guard = vapid_slot.lock().unwrap();
            if guard.is_none() {
                let pem_path = config.read().unwrap().notifications.vapid_pem_path.clone();
                match VapidKey::load_or_generate(&pem_path) {
                    Ok(k) => *guard = Some(k),
                    Err(e) => {
                        warning!("WebPush VAPID key error: {e}");
                        continue;
                    }
                }
            }
            guard
                .as_ref()
                .unwrap()
                .authorization_header(&audience, &job.email)
        };

        let encrypted =
            match encrypt_aes128gcm(&job.sub.keys.p256dh, &job.sub.keys.auth, &job.payload) {
                Ok(b) => b,
                Err(e) => {
                    debug!("WebPush encryption failed for {}: {e}", job.user);
                    continue;
                }
            };

        let resp = agent
            .post(&job.sub.endpoint)
            .header("Content-Encoding", "aes128gcm")
            .header("Content-Type", "application/octet-stream")
            .header("TTL", &job.ttl.to_string())
            .header("Urgency", "high")
            .header("Authorization", &auth_hdr)
            .send(&encrypted);

        match resp {
            Ok(r) => {
                let status = r.status().as_u16();
                if status == 404 || status == 410 {
                    debug!("WebPush subscription expired ({status}) for {}", job.user);
                    expired_cb(job.user, job.sub.endpoint);
                } else if status >= 400 {
                    warning!("WebPush endpoint returned HTTP {status} for {}", job.user);
                }
            }
            Err(e) => {
                warning!("WebPush send failed for {}: {e}", job.user);
            }
        }
    }
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
