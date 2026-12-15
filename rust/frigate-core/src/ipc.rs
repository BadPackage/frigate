//! ZMQ REP control/publish server (`ipc:///tmp/cache/core_comms`) and outbound
//! ZMQ REQ forwarder to Python (`ipc:///tmp/cache/comms`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use serde_json::{Value, json};

use crate::config::CoreConfig;
use crate::dispatcher::CoreDispatcher;

pub struct PythonCommsClient {
    ctx: zmq::Context,
    endpoint: String,
    socket: Mutex<Option<zmq::Socket>>,
}

impl PythonCommsClient {
    pub fn new(endpoint: String) -> Arc<Self> {
        Arc::new(Self {
            ctx: zmq::Context::new(),
            endpoint,
            socket: Mutex::new(None),
        })
    }

    fn connect_req(&self) -> Result<zmq::Socket, String> {
        let sock = self
            .ctx
            .socket(zmq::REQ)
            .map_err(|e| format!("python comms REQ socket: {e}"))?;
        let _ = sock.set_linger(0);
        let _ = sock.set_rcvtimeo(5000);
        let _ = sock.set_sndtimeo(5000);
        sock.connect(&self.endpoint)
            .map_err(|e| format!("python comms connect {}: {e}", self.endpoint))?;
        Ok(sock)
    }

    pub fn send(&self, topic: &str, payload: Value) {
        let Ok(body) = serde_json::to_string(&json!([topic, payload])) else {
            return;
        };
        let mut guard = self.socket.lock().unwrap();
        if guard.is_none() {
            match self.connect_req() {
                Ok(s) => *guard = Some(s),
                Err(e) => {
                    warning!("{e}");
                    return;
                }
            }
        }
        let ok = if let Some(sock) = guard.as_ref() {
            sock.send(&body, 0).is_ok() && sock.recv_bytes(0).is_ok()
        } else {
            false
        };
        if !ok {
            // Reset broken REQ socket state machine
            *guard = None;
        }
    }
}

pub struct CoreIpcServer {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl CoreIpcServer {
    pub fn start(endpoint: String, dispatcher: Arc<CoreDispatcher>) -> Result<Self, String> {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = stop.clone();

        // Bind eagerly before returning so callers can connect immediately.
        let ctx = zmq::Context::new();
        let rep = ctx
            .socket(zmq::REP)
            .map_err(|e| format!("core_comms REP socket failed: {e}"))?;
        let _ = rep.set_linger(0);
        let _ = rep.set_rcvtimeo(250);
        rep.bind(&endpoint)
            .map_err(|e| format!("core_comms bind {endpoint} failed: {e}"))?;

        info!("Core ZMQ IPC listening on {endpoint}");

        let thread = thread::Builder::new()
            .name("core_ipc_rep".to_string())
            .spawn(move || {
                let _ctx = ctx;
                while !stop_flag.load(Ordering::Acquire) {
                    let raw = match rep.recv_string(0) {
                        Ok(Ok(s)) => s,
                        Ok(Err(_)) => {
                            let _ = rep.send("[]", 0);
                            continue;
                        }
                        Err(zmq::Error::EAGAIN) => continue,
                        Err(_) => break,
                    };

                    let reply = handle_request(&raw, &dispatcher);
                    let reply_str =
                        serde_json::to_string(&reply).unwrap_or_else(|_| "[]".to_string());
                    let _ = rep.send(&reply_str, 0);
                }
            })
            .map_err(|e| format!("failed spawning core_ipc_rep: {e}"))?;

        Ok(Self {
            stop,
            thread: Some(thread),
        })
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

impl Drop for CoreIpcServer {
    fn drop(&mut self) {
        self.stop();
    }
}

fn handle_request(raw: &str, disp: &CoreDispatcher) -> Value {
    let Ok(parsed) = serde_json::from_str::<Value>(raw) else {
        return json!({"ok": false, "error": "invalid json"});
    };
    let Some(arr) = parsed.as_array() else {
        return json!({"ok": false, "error": "expected [op, payload]"});
    };
    if arr.len() < 2 {
        return json!({"ok": false, "error": "missing payload"});
    }
    let Some(op) = arr[0].as_str() else {
        return json!({"ok": false, "error": "op must be string"});
    };
    let data = &arr[1];

    match op {
        "ping" => json!({"ok": true}),
        "configure" => match serde_json::from_value::<CoreConfig>(data.clone()) {
            Ok(cfg) => {
                disp.update_config(cfg);
                json!({"ok": true})
            }
            Err(e) => json!({"ok": false, "error": format!("invalid CoreConfig: {e}")}),
        },
        "publish" => {
            if let Some(obj) = data.as_object()
                && let Some(topic) = obj.get("topic").and_then(Value::as_str)
            {
                let payload = obj.get("payload").cloned().unwrap_or(Value::Null);
                let retain = obj.get("retain").and_then(Value::as_bool).unwrap_or(false);
                let binary = obj.get("binary").and_then(Value::as_bool).unwrap_or(false);
                let local_only = obj
                    .get("local_only")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                disp.publish(topic, payload, retain, binary, local_only);
            }
            json!({"ok": true})
        }
        "publish_batch" => {
            if let Some(items) = data.as_array() {
                for item in items {
                    if let Some(obj) = item.as_object()
                        && let Some(topic) = obj.get("topic").and_then(Value::as_str)
                    {
                        let payload = obj.get("payload").cloned().unwrap_or(Value::Null);
                        let retain = obj.get("retain").and_then(Value::as_bool).unwrap_or(false);
                        let binary = obj.get("binary").and_then(Value::as_bool).unwrap_or(false);
                        let local_only = obj
                            .get("local_only")
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        disp.publish(topic, payload, retain, binary, local_only);
                    }
                }
            }
            json!({"ok": true})
        }
        "update_snapshot" => {
            if let Some(kind) = data.get("kind").and_then(Value::as_str)
                && let Some(val) = data.get("data")
            {
                let mut snaps = disp.snapshots.write().unwrap();
                match kind {
                    "camera_activity" => {
                        if let Some(m) = val.as_object() {
                            snaps.camera_activity = m.clone();
                        }
                    }
                    "audio_detections" => {
                        if let Some(m) = val.as_object() {
                            snaps.audio_detections = m.clone();
                        }
                    }
                    "model_state" => {
                        if let Some(m) = val.as_object() {
                            snaps.model_state = m.clone();
                        }
                    }
                    "job_state" => {
                        if let Some(m) = val.as_object() {
                            snaps.job_state = m.clone();
                        }
                    }
                    "embeddings_reindex" => {
                        if let Some(m) = val.as_object() {
                            snaps.embeddings_reindex = m.clone();
                        }
                    }
                    "birdseye_layout" => {
                        if let Some(m) = val.as_object() {
                            snaps.birdseye_layout = m.clone();
                        }
                    }
                    "notices" => {
                        if let Some(a) = val.as_array() {
                            snaps.notices = a.clone();
                        }
                    }
                    "audio_transcription_state" => {
                        if let Some(s) = val.as_str() {
                            snaps.audio_transcription_state = s.to_string();
                        }
                    }
                    "active_profile" => {
                        disp.config.write().unwrap().active_profile =
                            val.as_str().map(ToString::to_string);
                    }
                    _ => {}
                }
            }
            json!({"ok": true})
        }
        "publish_runtime_snapshot" => {
            disp.publish_runtime_snapshot(false);
            json!({"ok": true})
        }
        "runtime_state_load" => {
            let data = disp.runtime_state.read().unwrap().load();
            json!({"ok": true, "cameras": data})
        }
        "runtime_state_set" => {
            if let (Some(cam), Some(topic), Some(val)) = (
                data.get("camera").and_then(Value::as_str),
                data.get("topic").and_then(Value::as_str),
                data.get("value").and_then(Value::as_bool),
            ) {
                disp.runtime_state.read().unwrap().set(cam, topic, val);
            }
            json!({"ok": true})
        }
        "runtime_state_clear_all" => {
            disp.runtime_state.read().unwrap().clear_all();
            json!({"ok": true})
        }
        "runtime_state_clear_camera" => {
            if let Some(cam) = data.get("camera").and_then(Value::as_str) {
                disp.runtime_state.read().unwrap().clear_camera(cam);
            }
            json!({"ok": true})
        }
        "runtime_state_clear_yaml_keys" => {
            if let Some(keys) = data.get("keys").and_then(Value::as_array) {
                let list: Vec<String> = keys
                    .iter()
                    .filter_map(Value::as_str)
                    .map(ToString::to_string)
                    .collect();
                disp.runtime_state
                    .read()
                    .unwrap()
                    .clear_for_yaml_keys(&list);
            }
            json!({"ok": true})
        }
        "webpush_suspend" => {
            let until = if let (Some(cam), Some(mins), Some(wp)) = (
                data.get("camera").and_then(Value::as_str),
                data.get("minutes").and_then(Value::as_i64),
                disp.webpush.read().unwrap().clone(),
            ) {
                wp.suspend_notifications(cam, mins)
            } else {
                0
            };
            json!({"ok": true, "suspended_until": until})
        }
        "webpush_unsuspend" => {
            if let (Some(cam), Some(wp)) = (
                data.get("camera").and_then(Value::as_str),
                disp.webpush.read().unwrap().clone(),
            ) {
                wp.unsuspend_notifications(cam);
            }
            json!({"ok": true})
        }
        "webpush_suspended_map" => {
            json!({"ok": true, "suspended": disp.suspended_map()})
        }
        other => json!({"ok": false, "error": format!("unknown op: {other}")}),
    }
}
