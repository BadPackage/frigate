//! WebSocket server on `127.0.0.1:5002` with Origin checking, fail-closed
//! per-camera broadcast filtering, and bounded per-client send queues.

pub mod classifier;
pub mod origin;

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use axum::Router;
use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::http::{HeaderMap, StatusCode};
use axum::response::IntoResponse;
use axum::routing::get;
use futures::{SinkExt, StreamExt};
use serde_json::Value;
use tokio::sync::mpsc;

use crate::config::CoreConfig;
use classifier::{check_ws_authorization, classify_outbound, materialize_for_client};
use origin::origin_allowed;

pub const WS_MAX_PENDING_MESSAGES: usize = 256;
pub const WS_SEND_TIMEOUT: Duration = Duration::from_secs(10);

pub type InboundCallback = Arc<dyn Fn(String, Value) + Send + Sync>;

struct ClientSlot {
    remote_role: Option<String>,
    tx: mpsc::Sender<String>,
}

pub struct WsHub {
    config: Arc<RwLock<CoreConfig>>,
    clients: RwLock<HashMap<u64, ClientSlot>>,
    next_id: AtomicU64,
    inbound: RwLock<Option<InboundCallback>>,
}

impl WsHub {
    pub fn new(config: Arc<RwLock<CoreConfig>>) -> Arc<Self> {
        Arc::new(Self {
            config,
            clients: RwLock::new(HashMap::new()),
            next_id: AtomicU64::new(1),
            inbound: RwLock::new(None),
        })
    }

    pub fn set_inbound(&self, cb: InboundCallback) {
        *self.inbound.write().unwrap() = Some(cb);
    }

    pub fn client_count(&self) -> usize {
        self.clients.read().unwrap().len()
    }

    /// Broadcast a topic/payload to all eligible WebSocket clients.
    /// Slow clients whose bounded queue (256) fills up are dropped immediately
    /// without blocking other clients.
    pub fn publish(&self, topic: &str, payload: &Value) {
        let cfg = self.config.read().unwrap().clone();
        let classified = classify_outbound(topic, payload, &cfg);
        if matches!(classified, classifier::OutboundClassification::Drop) {
            return;
        }

        let mut slow_ids = Vec::new();
        {
            let clients = self.clients.read().unwrap();
            for (&id, slot) in clients.iter() {
                let Some(msg) =
                    materialize_for_client(&classified, slot.remote_role.as_deref(), &cfg)
                else {
                    continue;
                };
                if let Err(err) = slot.tx.try_send(msg) {
                    match err {
                        mpsc::error::TrySendError::Full(_) => {
                            warning!("Dropping slow WebSocket client {id} (send queue full)");
                            slow_ids.push(id);
                        }
                        mpsc::error::TrySendError::Closed(_) => {
                            slow_ids.push(id);
                        }
                    }
                }
            }
        }

        if !slow_ids.is_empty() {
            let mut clients = self.clients.write().unwrap();
            for id in slow_ids {
                clients.remove(&id);
            }
        }
    }

    pub fn router(self: Arc<Self>) -> Router {
        Router::new()
            .route("/ws", get(ws_handler))
            .route("/", get(ws_handler))
            .with_state(self)
    }

    pub async fn serve(
        self: Arc<Self>,
        bind_addr: &str,
        mut shutdown: tokio::sync::watch::Receiver<bool>,
    ) -> Result<(), String> {
        let listener = tokio::net::TcpListener::bind(bind_addr)
            .await
            .map_err(|e| format!("failed to bind WebSocket on {bind_addr}: {e}"))?;
        info!("WebSocket server listening on {bind_addr}");
        axum::serve(listener, self.router())
            .with_graceful_shutdown(async move {
                let _ = shutdown.changed().await;
            })
            .await
            .map_err(|e| format!("WebSocket server error: {e}"))
    }
}

fn header_str<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers.get(name).and_then(|v| v.to_str().ok())
}

async fn ws_handler(
    ws: WebSocketUpgrade,
    headers: HeaderMap,
    State(hub): State<Arc<WsHub>>,
) -> impl IntoResponse {
    let origin = header_str(&headers, "origin");
    let host = header_str(&headers, "host");
    let xfh = header_str(&headers, "x-forwarded-host");

    if !origin_allowed(origin, host, xfh) {
        warning!("Rejected WebSocket handshake with disallowed Origin");
        return StatusCode::FORBIDDEN.into_response();
    }

    let remote_role = header_str(&headers, "remote-role").map(ToString::to_string);
    ws.on_upgrade(move |socket| handle_socket(socket, hub, remote_role))
        .into_response()
}

async fn handle_socket(socket: WebSocket, hub: Arc<WsHub>, remote_role: Option<String>) {
    let id = hub.next_id.fetch_add(1, Ordering::Relaxed);
    let (tx, mut rx) = mpsc::channel::<String>(WS_MAX_PENDING_MESSAGES);
    hub.clients.write().unwrap().insert(
        id,
        ClientSlot {
            remote_role: remote_role.clone(),
            tx,
        },
    );

    let (mut sink, mut stream) = socket.split();

    let writer = tokio::spawn(async move {
        while let Some(msg) = rx.recv().await {
            match tokio::time::timeout(WS_SEND_TIMEOUT, sink.send(Message::Text(msg.into()))).await
            {
                Ok(Ok(())) => {}
                _ => break,
            }
        }
        let _ = sink.close().await;
    });

    while let Some(Ok(msg)) = stream.next().await {
        match msg {
            Message::Text(text) => {
                let Ok(parsed) = serde_json::from_str::<Value>(text.as_str()) else {
                    continue;
                };
                let Some(topic) = parsed.get("topic").and_then(Value::as_str) else {
                    continue;
                };
                let payload = parsed.get("payload").cloned().unwrap_or(Value::Null);
                let allowed = {
                    let cfg = hub.config.read().unwrap();
                    check_ws_authorization(remote_role.as_deref(), topic, &cfg)
                };
                if !allowed {
                    warning!("Unauthorized WebSocket message on topic {topic}");
                    continue;
                }
                debug!("WS inbound {topic}");
                let cb = hub.inbound.read().unwrap().clone();
                if let Some(cb) = cb {
                    cb(topic.to_string(), payload);
                }
            }
            Message::Close(_) => break,
            _ => {}
        }
    }

    hub.clients.write().unwrap().remove(&id);
    writer.abort();
}
