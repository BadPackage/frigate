//! Debug replay endpoints (`frigate/api/debug_replay.py`, 4 routes).
//! Bridges to Python during Step 1.4 until runtime camera hot-swap moves to
//! `frigate-core` in Step 1.5.

use axum::Router;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, Method, Uri};
use axum::response::Response;
use axum::routing::{get, post};

use super::auth::require_role;
use super::state::ApiState;

pub fn router() -> Router<ApiState> {
    Router::new()
        .route("/debug_replay/start", post(proxy_post))
        .route("/debug_replay/start_from_export", post(proxy_post))
        .route("/debug_replay/status", get(proxy_get))
        .route("/debug_replay/stop", post(proxy_post))
}

async fn proxy_get(State(state): State<ApiState>, headers: HeaderMap, uri: Uri) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let pq = uri.path_and_query().map(|p| p.as_str()).unwrap_or("/");
    state
        .proxy_to_python(Method::GET, pq, &headers, Vec::new())
        .await
}

async fn proxy_post(
    State(state): State<ApiState>,
    headers: HeaderMap,
    uri: Uri,
    body: Bytes,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let pq = uri.path_and_query().map(|p| p.as_str()).unwrap_or("/");
    state
        .proxy_to_python(Method::POST, pq, &headers, body.to_vec())
        .await
}
