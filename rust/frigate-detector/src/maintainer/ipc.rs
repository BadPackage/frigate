//! ZeroMQ IPC layer for the embeddings maintainer.
//!
//! Connects to Frigate's existing ZMQ endpoints using pure JSON framing:
//! - `ipc:///tmp/cache/proxy_sub` (SUB): `event/update`, `event/finalized`,
//!   `recordings/saved`, `detection/video`
//! - `ipc:///tmp/cache/proxy_pub` (PUB): `event_metadata/*`, `detection/classification_state`
//! - `ipc:///tmp/cache/comms` (REQ): `InterProcessCommunicator` requests
//! - `ipc:///tmp/cache/embeddings` (REP): `EmbeddingsResponder` requests from `EmbeddingsContext`

use std::sync::Mutex;

use serde_json::{Value, json};

pub const DEFAULT_PROXY_PUB: &str = "ipc:///tmp/cache/proxy_pub";
pub const DEFAULT_PROXY_SUB: &str = "ipc:///tmp/cache/proxy_sub";
pub const DEFAULT_COMMS: &str = "ipc:///tmp/cache/comms";
pub const DEFAULT_EMBEDDINGS: &str = "ipc:///tmp/cache/embeddings";

pub struct MaintainerIpc {
    _ctx: zmq::Context,
    proxy_sub: Mutex<zmq::Socket>,
    proxy_pub: Mutex<zmq::Socket>,
    comms_req: Mutex<zmq::Socket>,
    embeddings_rep: Mutex<zmq::Socket>,
}

impl MaintainerIpc {
    pub fn open(
        proxy_pub_ep: &str,
        proxy_sub_ep: &str,
        comms_ep: &str,
        embeddings_ep: &str,
    ) -> Result<Self, String> {
        let ctx = zmq::Context::new();

        let proxy_sub = ctx
            .socket(zmq::SUB)
            .map_err(|e| format!("zmq SUB socket: {e}"))?;
        proxy_sub
            .connect(proxy_sub_ep)
            .map_err(|e| format!("zmq connect {proxy_sub_ep}: {e}"))?;
        for topic in [
            "event/update",
            "event/finalized",
            "recordings/saved",
            "detection/video",
        ] {
            proxy_sub
                .set_subscribe(topic.as_bytes())
                .map_err(|e| format!("zmq subscribe {topic}: {e}"))?;
        }

        let proxy_pub = ctx
            .socket(zmq::PUB)
            .map_err(|e| format!("zmq PUB socket: {e}"))?;
        proxy_pub
            .connect(proxy_pub_ep)
            .map_err(|e| format!("zmq connect {proxy_pub_ep}: {e}"))?;

        let comms_req = ctx
            .socket(zmq::REQ)
            .map_err(|e| format!("zmq REQ socket: {e}"))?;
        let _ = comms_req.set_rcvtimeo(10_000);
        let _ = comms_req.set_sndtimeo(5_000);
        let _ = comms_req.set_linger(0);
        comms_req
            .connect(comms_ep)
            .map_err(|e| format!("zmq connect {comms_ep}: {e}"))?;

        let embeddings_rep = ctx
            .socket(zmq::REP)
            .map_err(|e| format!("zmq REP socket: {e}"))?;
        let _ = embeddings_rep.set_linger(0);
        embeddings_rep
            .bind(embeddings_ep)
            .map_err(|e| format!("zmq bind {embeddings_ep}: {e}"))?;

        Ok(Self {
            _ctx: ctx,
            proxy_sub: Mutex::new(proxy_sub),
            proxy_pub: Mutex::new(proxy_pub),
            comms_req: Mutex::new(comms_req),
            embeddings_rep: Mutex::new(embeddings_rep),
        })
    }

    /// Non-blocking drain of one message from `proxy_sub`: `(topic, json_payload)`.
    pub fn poll_proxy(&self) -> Option<(String, Value)> {
        let sock = self.proxy_sub.lock().unwrap_or_else(|e| e.into_inner());
        let raw = sock.recv_string(zmq::DONTWAIT).ok()?.ok()?;
        let (topic, body) = raw.split_once(' ')?;
        let payload = serde_json::from_str::<Value>(body).ok()?;
        Some((topic.to_string(), payload))
    }

    /// Publish a JSON message on `proxy_pub` (`"{topic} {json}"`).
    pub fn publish_proxy(&self, topic: &str, payload: &Value) {
        let Ok(body) = serde_json::to_string(payload) else {
            return;
        };
        let msg = format!("{topic} {body}");
        let sock = self.proxy_pub.lock().unwrap_or_else(|e| e.into_inner());
        if let Err(err) = sock.send(&msg, zmq::DONTWAIT) {
            crate::warning!("Failed publishing proxy topic {topic}: {err}");
        }
    }

    /// Publish on `event_metadata/{sub_topic}`.
    pub fn publish_event_metadata(&self, sub_topic: &str, payload: Value) {
        self.publish_proxy(&format!("event_metadata/{sub_topic}"), &payload);
    }

    /// Publish on `detection/{sub_topic}`.
    pub fn publish_detection(&self, sub_topic: &str, payload: Value) {
        self.publish_proxy(&format!("detection/{sub_topic}"), &payload);
    }

    /// Send a synchronous `[topic, payload]` JSON request to Python's `InterProcessCommunicator`.
    pub fn send_comms(&self, topic: &str, payload: Value) -> Result<Value, String> {
        let req = serde_json::to_string(&json!([topic, payload]))
            .map_err(|e| format!("serialize comms request: {e}"))?;
        let sock = self.comms_req.lock().unwrap_or_else(|e| e.into_inner());
        sock.send(&req, 0)
            .map_err(|e| format!("comms send {topic}: {e}"))?;
        let reply = sock
            .recv_string(0)
            .map_err(|e| format!("comms recv {topic}: {e}"))?
            .map_err(|_| "comms reply not utf-8".to_string())?;
        serde_json::from_str::<Value>(&reply).map_err(|e| format!("comms reply json: {e}"))
    }

    /// Non-blocking check for one `EmbeddingsResponder` request; calls `handler(topic, data)`
    /// and sends the JSON reply (or `[]` on `None`).
    pub fn poll_embeddings_request<F>(&self, mut handler: F) -> bool
    where
        F: FnMut(&str, Value) -> Option<Value>,
    {
        let sock = self
            .embeddings_rep
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let raw = match sock.recv_string(zmq::DONTWAIT) {
            Ok(Ok(s)) => s,
            _ => return false,
        };

        let response = match serde_json::from_str::<Value>(&raw) {
            Ok(Value::Array(mut arr)) if arr.len() >= 2 => {
                let topic = arr[0].as_str().unwrap_or_default().to_string();
                let data = arr.remove(1);
                handler(&topic, data).unwrap_or_else(|| json!([]))
            }
            _ => {
                crate::warning!("Unexpected embeddings ZMQ request payload");
                json!([])
            }
        };

        let reply_str = serde_json::to_string(&response).unwrap_or_else(|_| "[]".to_string());
        if let Err(err) = sock.send(&reply_str, 0) {
            crate::warning!("Failed sending embeddings reply: {err}");
        }
        true
    }
}
