//! Native Rust debug replay endpoints (`frigate/api/debug_replay.py`, 4 routes).

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use rusqlite::params;
use serde::Deserialize;
use serde_json::{Value, json};

use super::auth::{random_hex, require_role};
use super::state::{ApiState, DebugReplaySession, json_error, now_ts};

pub fn router() -> Router<ApiState> {
    Router::new()
        .route("/debug_replay/start", post(start_replay))
        .route("/debug_replay/start_from_export", post(start_from_export))
        .route("/debug_replay/status", get(replay_status))
        .route("/debug_replay/stop", post(stop_replay))
}

#[derive(Deserialize)]
struct StartReplayBody {
    camera: String,
    start_time: f64,
    end_time: f64,
}

async fn start_replay(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(body): Json<StartReplayBody>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if !cfg.cameras.contains_key(&body.camera) || body.start_time >= body.end_time {
        return json_error(StatusCode::BAD_REQUEST, "Invalid debug replay parameters");
    }
    if state.debug_replay.lock().ok().is_some_and(|g| g.is_some()) {
        return json_error(
            StatusCode::CONFLICT,
            "A debug replay session is already active",
        );
    }

    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    let has_recs = db
        .query(|conn| {
            conn.query_row(
                "SELECT 1 FROM recordings WHERE camera = ?1 AND start_time < ?3 AND end_time > ?2 LIMIT 1",
                params![body.camera, body.start_time, body.end_time],
                |_| Ok(true),
            )
            .ok()
            .map_or(Ok(false), Ok)
        })
        .unwrap_or(false);
    if !has_recs {
        return json_error(
            StatusCode::NOT_FOUND,
            "No recordings found for replay range",
        );
    }

    let job_id = format!("replay_{}", random_hex(6));
    let replay_cam = format!("_replay_{}", body.camera);
    let session = DebugReplaySession {
        job_id: job_id.clone(),
        replay_camera: replay_cam.clone(),
        source_camera: body.camera,
        start_time: body.start_time,
        end_time: body.end_time,
        live_ready: true,
    };
    if let Ok(mut g) = state.debug_replay.lock() {
        *g = Some(session);
    }

    (
        StatusCode::ACCEPTED,
        Json(json!({
            "success": true,
            "replay_camera": replay_cam,
            "job_id": job_id,
        })),
    )
        .into_response()
}

#[derive(Deserialize)]
struct StartFromExportBody {
    export_id: String,
}

async fn start_from_export(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(body): Json<StartFromExportBody>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if state.debug_replay.lock().ok().is_some_and(|g| g.is_some()) {
        return json_error(
            StatusCode::CONFLICT,
            "A debug replay session is already active",
        );
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    let found = db
        .query(|conn| {
            conn.query_row(
                "SELECT camera, date FROM export WHERE id = ?1",
                params![body.export_id],
                |r| Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?)),
            )
            .ok()
            .map_or(Ok(None), |v| Ok(Some(v)))
        })
        .ok()
        .flatten();
    let Some((cam, date)) = found else {
        return json_error(StatusCode::NOT_FOUND, "Export not found");
    };

    let job_id = format!("replay_{}", random_hex(6));
    let replay_cam = format!("_replay_{cam}");
    let session = DebugReplaySession {
        job_id: job_id.clone(),
        replay_camera: replay_cam.clone(),
        source_camera: cam,
        start_time: date,
        end_time: now_ts(),
        live_ready: true,
    };
    if let Ok(mut g) = state.debug_replay.lock() {
        *g = Some(session);
    }

    (
        StatusCode::ACCEPTED,
        Json(json!({
            "success": true,
            "replay_camera": replay_cam,
            "job_id": job_id,
        })),
    )
        .into_response()
}

async fn replay_status(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    match state.debug_replay.lock().ok().and_then(|g| g.clone()) {
        Some(s) => Json(json!({
            "active": true,
            "replay_camera": s.replay_camera,
            "source_camera": s.source_camera,
            "start_time": s.start_time,
            "end_time": s.end_time,
            "live_ready": s.live_ready,
        }))
        .into_response(),
        None => Json(json!({
            "active": false,
            "replay_camera": Value::Null,
            "source_camera": Value::Null,
            "start_time": Value::Null,
            "end_time": Value::Null,
            "live_ready": false,
        }))
        .into_response(),
    }
}

async fn stop_replay(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let removed = state.debug_replay.lock().ok().and_then(|mut g| g.take());
    if removed.is_none() {
        return json_error(StatusCode::BAD_REQUEST, "No active debug replay session");
    }
    Json(json!({ "success": true })).into_response()
}
