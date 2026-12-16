//! Shared HTTP API state, embeddings ZMQ client, and response helpers.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::body::Body;
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};

use crate::bookkeeping::BookkeepingManager;
use crate::config::CoreConfig;
use crate::db::CoreDb;
use crate::dispatcher::CoreDispatcher;

use super::auth::AuthState;
use super::export::ExportJobManager;
use super::motion_search::MotionSearchManager;
use super::notices::NoticeRegistry;

/// Media sync background job state.
#[derive(Debug, Clone, serde::Serialize)]
pub struct MediaSyncJob {
    pub id: String,
    pub job_type: String,
    pub status: String,
    pub dry_run: bool,
    pub media_types: Vec<String>,
    pub force: bool,
    pub verbose: bool,
    pub start_time: f64,
    pub end_time: Option<f64>,
    pub results: Option<Value>,
    pub error_message: Option<String>,
}

/// ZMQ REQ client talking to `frigate-detector`'s embeddings responder
/// (`ipc:///tmp/cache/embeddings`). Fails fast if another call is in flight,
/// matching `frigate/comms/embeddings_updater.py`.
#[derive(Clone)]
pub struct EmbeddingsZmqClient {
    endpoint: Arc<RwLock<String>>,
    in_flight: Arc<AtomicBool>,
}

impl EmbeddingsZmqClient {
    pub fn new(endpoint: String) -> Self {
        Self {
            endpoint: Arc::new(RwLock::new(endpoint)),
            in_flight: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn set_endpoint(&self, endpoint: String) {
        if let Ok(mut guard) = self.endpoint.write() {
            *guard = endpoint;
        }
    }

    pub fn request(&self, topic: &str, data: Value) -> Result<Value, String> {
        if self
            .in_flight
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            return Err("embeddings request already in flight".to_string());
        }

        let endpoint = self
            .endpoint
            .read()
            .map(|e| e.clone())
            .unwrap_or_else(|_| "ipc:///tmp/cache/embeddings".to_string());

        let result = (|| {
            let ctx = zmq::Context::new();
            let sock = ctx
                .socket(zmq::REQ)
                .map_err(|e| format!("zmq socket: {e}"))?;
            let _ = sock.set_linger(0);
            let _ = sock.set_rcvtimeo(15_000);
            let _ = sock.set_sndtimeo(5_000);
            sock.connect(&endpoint)
                .map_err(|e| format!("zmq connect {endpoint}: {e}"))?;
            let payload =
                serde_json::to_string(&json!([topic, data])).map_err(|e| e.to_string())?;
            sock.send(&payload, 0)
                .map_err(|e| format!("zmq send: {e}"))?;
            let reply = sock.recv_string(0).map_err(|e| format!("zmq recv: {e}"))?;
            let text = reply.map_err(|_| "non-utf8 embeddings reply".to_string())?;
            serde_json::from_str::<Value>(&text).map_err(|e| format!("json parse: {e}"))
        })();

        self.in_flight.store(false, Ordering::Release);
        result
    }
}

/// Shared state passed to every Axum HTTP handler in `frigate-core`.
#[derive(Clone)]
pub struct ApiState {
    pub config: Arc<RwLock<CoreConfig>>,
    pub dispatcher: Arc<CoreDispatcher>,
    pub bookkeeping: Arc<BookkeepingManager>,
    pub auth: Arc<AuthState>,
    pub notices: Arc<NoticeRegistry>,
    pub embeddings: EmbeddingsZmqClient,
    pub exports: Arc<ExportJobManager>,
    pub motion_search: Arc<MotionSearchManager>,
    pub media_sync_jobs: Arc<Mutex<HashMap<String, MediaSyncJob>>>,
    pub current_media_sync_id: Arc<Mutex<Option<String>>>,
    pub enforce_default_admin: bool,
}

impl ApiState {
    pub fn new(
        config: Arc<RwLock<CoreConfig>>,
        dispatcher: Arc<CoreDispatcher>,
        bookkeeping: Arc<BookkeepingManager>,
    ) -> Self {
        let endpoint = config
            .read()
            .map(|c| c.embeddings_endpoint.clone())
            .unwrap_or_else(|_| "ipc:///tmp/cache/embeddings".to_string());
        let auth = Arc::new(AuthState::new(config.clone()));
        let notices = Arc::new(NoticeRegistry::new(bookkeeping.clone()));
        let exports = Arc::new(ExportJobManager::new(config.clone(), bookkeeping.clone()));
        let motion_search = Arc::new(MotionSearchManager::new(
            config.clone(),
            bookkeeping.clone(),
        ));

        Self {
            config,
            dispatcher,
            bookkeeping,
            auth,
            notices,
            embeddings: EmbeddingsZmqClient::new(endpoint),
            exports,
            motion_search,
            media_sync_jobs: Arc::new(Mutex::new(HashMap::new())),
            current_media_sync_id: Arc::new(Mutex::new(None)),
            enforce_default_admin: true,
        }
    }

    /// Initialize auth (admin user, JWT secret, session map) and notices after DB init.
    pub fn on_db_ready(&self) {
        if let Some(db) = self.bookkeeping.db() {
            self.auth.init_with_db(&db);
        }
    }

    /// Refresh derived API state after `CoreConfig` changes.
    pub fn on_config_updated(&self) {
        if let Ok(cfg) = self.config.read() {
            self.embeddings
                .set_endpoint(cfg.embeddings_endpoint.clone());
            self.auth.configure(&cfg);
        }
        if let Some(db) = self.bookkeeping.db() {
            self.auth.refresh_all_sessions(&db);
        }
    }

    pub fn db(&self) -> Result<CoreDb, Response> {
        self.bookkeeping.db().ok_or_else(|| {
            json_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "Database is not initialized",
            )
        })
    }

    pub fn cfg(&self) -> CoreConfig {
        self.config.read().map(|c| c.clone()).unwrap_or_default()
    }

    /// Forward a request to the co-located Python backend during the Step 1.4
    /// transition for endpoints whose backing subsystem moves in Step 1.5
    /// (GenAI, ONVIF, full YAML config save/validation).
    pub async fn proxy_to_python(
        &self,
        method: Method,
        path_and_query: &str,
        req_headers: &HeaderMap,
        body: Vec<u8>,
    ) -> Response {
        let Some(base) = self.cfg().python_api_url else {
            return json_error(
                StatusCode::NOT_IMPLEMENTED,
                "Endpoint requires Step 1.5 native subsystem or FRIGATE_PYTHON_API_URL",
            );
        };
        let url = format!("{}{}", base.trim_end_matches('/'), path_and_query);
        let headers = req_headers.clone();

        type ProxyOutput = (u16, Vec<(String, String)>, Vec<u8>);
        let res = tokio::task::spawn_blocking(move || -> Result<ProxyOutput, String> {
            let agent = ureq::Agent::config_builder()
                .http_status_as_error(false)
                .build()
                .new_agent();

            let mut resp = match method {
                Method::GET => {
                    let mut rb = agent.get(&url);
                    for (name, val) in headers.iter() {
                        let n = name.as_str();
                        if matches!(
                            n,
                            "host" | "connection" | "content-length" | "transfer-encoding"
                        ) {
                            continue;
                        }
                        if let Ok(v) = val.to_str() {
                            rb = rb.header(n, v);
                        }
                    }
                    rb.call().map_err(|e| e.to_string())?
                }
                Method::DELETE => {
                    let mut rb = agent.delete(&url);
                    for (name, val) in headers.iter() {
                        let n = name.as_str();
                        if matches!(
                            n,
                            "host" | "connection" | "content-length" | "transfer-encoding"
                        ) {
                            continue;
                        }
                        if let Ok(v) = val.to_str() {
                            rb = rb.header(n, v);
                        }
                    }
                    rb.call().map_err(|e| e.to_string())?
                }
                Method::POST | Method::PUT | Method::PATCH => {
                    let mut rb = match method {
                        Method::POST => agent.post(&url),
                        Method::PUT => agent.put(&url),
                        _ => agent.patch(&url),
                    };
                    for (name, val) in headers.iter() {
                        let n = name.as_str();
                        if matches!(
                            n,
                            "host" | "connection" | "content-length" | "transfer-encoding"
                        ) {
                            continue;
                        }
                        if let Ok(v) = val.to_str() {
                            rb = rb.header(n, v);
                        }
                    }
                    rb.send(&body[..]).map_err(|e| e.to_string())?
                }
                _ => return Err(format!("Unsupported method {method}")),
            };

            let status = resp.status().as_u16();
            let mut resp_headers = Vec::new();
            for (k, v) in resp.headers().iter() {
                if let Ok(vs) = v.to_str() {
                    resp_headers.push((k.as_str().to_string(), vs.to_string()));
                }
            }
            let bytes = resp.body_mut().read_to_vec().map_err(|e| e.to_string())?;
            Ok((status, resp_headers, bytes))
        })
        .await;

        match res {
            Ok(Ok((status, resp_headers, bytes))) => {
                let mut builder = Response::builder()
                    .status(StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY));
                for (k, v) in resp_headers {
                    if matches!(
                        k.to_ascii_lowercase().as_str(),
                        "transfer-encoding" | "connection" | "content-length"
                    ) {
                        continue;
                    }
                    if let (Ok(hn), Ok(hv)) = (
                        HeaderName::from_bytes(k.as_bytes()),
                        HeaderValue::from_str(&v),
                    ) {
                        builder = builder.header(hn, hv);
                    }
                }
                builder
                    .body(Body::from(bytes))
                    .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
            }
            Ok(Err(e)) => json_error(StatusCode::BAD_GATEWAY, format!("Upstream error: {e}")),
            Err(e) => json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Proxy task error: {e}"),
            ),
        }
    }
}

pub fn now_ts() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

pub fn json_ok(message: impl Into<String>) -> Response {
    (
        StatusCode::OK,
        Json(json!({ "success": true, "message": message.into() })),
    )
        .into_response()
}

pub fn json_error(status: StatusCode, message: impl Into<String>) -> Response {
    (
        status,
        Json(json!({ "success": false, "message": message.into() })),
    )
        .into_response()
}

pub fn http_detail(status: StatusCode, detail: impl Into<String>) -> Response {
    (status, Json(json!({ "detail": detail.into() }))).into_response()
}
