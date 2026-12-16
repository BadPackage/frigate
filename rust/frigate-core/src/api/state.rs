//! Shared HTTP API state, embeddings ZMQ client, native Step 1.5 managers
//! (GenAI, ONVIF, ProfileManager, DebugReplay), and response helpers.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use frigate_config::{FrigateConfig, ProfileManager};
use serde_json::{Value, json};

use crate::bookkeeping::BookkeepingManager;
use crate::config::CoreConfig;
use crate::db::CoreDb;
use crate::dispatcher::CoreDispatcher;
use crate::genai::GenAiManager;
use crate::onvif::OnvifController;
use crate::supervision::core_config_from_frigate;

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

/// Active debug replay session state.
#[derive(Debug, Clone, serde::Serialize)]
pub struct DebugReplaySession {
    pub job_id: String,
    pub replay_camera: String,
    pub source_camera: String,
    pub start_time: f64,
    pub end_time: f64,
    pub live_ready: bool,
}

/// ZMQ REQ client talking to `frigate-detector`'s embeddings responder
/// (`ipc:///tmp/cache/embeddings`).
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
    pub full_config: Arc<RwLock<FrigateConfig>>,
    pub profile_manager: Arc<Mutex<ProfileManager>>,
    pub dispatcher: Arc<CoreDispatcher>,
    pub bookkeeping: Arc<BookkeepingManager>,
    pub auth: Arc<AuthState>,
    pub notices: Arc<NoticeRegistry>,
    pub genai: Arc<GenAiManager>,
    pub onvif: Arc<OnvifController>,
    pub embeddings: EmbeddingsZmqClient,
    pub exports: Arc<ExportJobManager>,
    pub motion_search: Arc<MotionSearchManager>,
    pub media_sync_jobs: Arc<Mutex<HashMap<String, MediaSyncJob>>>,
    pub current_media_sync_id: Arc<Mutex<Option<String>>>,
    pub debug_replay: Arc<Mutex<Option<DebugReplaySession>>>,
    pub enforce_default_admin: bool,
}

impl ApiState {
    pub fn new(
        config: Arc<RwLock<CoreConfig>>,
        dispatcher: Arc<CoreDispatcher>,
        bookkeeping: Arc<BookkeepingManager>,
    ) -> Self {
        let (endpoint, config_dir) = config
            .read()
            .map(|c| (c.embeddings_endpoint.clone(), c.config_dir.clone()))
            .unwrap_or_else(|_| {
                (
                    "ipc:///tmp/cache/embeddings".to_string(),
                    std::path::PathBuf::from("/config"),
                )
            });
        let full_cfg = FrigateConfig::default();
        let profile_manager = Arc::new(Mutex::new(ProfileManager::new(&config_dir, &full_cfg)));
        let auth = Arc::new(AuthState::new(config.clone()));
        let notices = Arc::new(NoticeRegistry::new(bookkeeping.clone()));
        let genai = GenAiManager::new(BTreeMap::new());
        let onvif = OnvifController::new(BTreeMap::new());
        let exports = Arc::new(ExportJobManager::new(config.clone(), bookkeeping.clone()));
        let motion_search = Arc::new(MotionSearchManager::new(
            config.clone(),
            bookkeeping.clone(),
        ));

        Self {
            config,
            full_config: Arc::new(RwLock::new(full_cfg)),
            profile_manager,
            dispatcher,
            bookkeeping,
            auth,
            notices,
            genai,
            onvif,
            embeddings: EmbeddingsZmqClient::new(endpoint),
            exports,
            motion_search,
            media_sync_jobs: Arc::new(Mutex::new(HashMap::new())),
            current_media_sync_id: Arc::new(Mutex::new(None)),
            debug_replay: Arc::new(Mutex::new(None)),
            enforce_default_admin: true,
        }
    }

    /// Swap the live runtime `FrigateConfig` across all collaborators (port of
    /// `frigate/api/config_util.py:swap_runtime_config`).
    pub fn swap_frigate_config(&self, new_cfg: FrigateConfig) {
        let config_dir = self.cfg().config_dir;
        let new_core = core_config_from_frigate(&new_cfg, &config_dir);
        let onvif_map: BTreeMap<_, _> = new_cfg
            .cameras
            .iter()
            .map(|(k, c)| (k.clone(), c.onvif.clone()))
            .collect();
        self.genai.update_providers(new_cfg.genai.clone());
        self.onvif.update_configs(onvif_map);
        if let Ok(mut pm) = self.profile_manager.lock() {
            pm.snapshot_base(&new_cfg);
        }
        if let Ok(mut fc) = self.full_config.write() {
            *fc = new_cfg;
        }
        self.dispatcher.update_config(new_core);
        self.on_config_updated();
    }

    /// Initialize auth (admin user, JWT secret, session map) after DB init.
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
