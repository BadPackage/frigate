//! Export, export case, streaming ZIP download, and background ffmpeg export
//! job routes (`frigate/api/export.py`, 16 routes).

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex, RwLock};

use axum::extract::{Path as AxumPath, Query, State};
use axum::http::header::{CONTENT_DISPOSITION, CONTENT_TYPE};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, patch, post};
use axum::{Json, Router};
use rusqlite::params;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::bookkeeping::BookkeepingManager;
use crate::config::CoreConfig;

use super::auth::{
    get_allowed_cameras_for_filter, random_hex, require_authenticated, require_camera_access,
    require_role,
};
use super::state::{ApiState, json_error, json_ok, now_ts};

const MAX_EXPORT_QUEUE: usize = 50;

#[derive(Debug, Clone, Serialize)]
pub struct ExportJobModel {
    pub id: String,
    pub camera: String,
    pub name: String,
    pub status: String,
    pub start_time: f64,
    pub end_time: f64,
    pub export_case_id: Option<String>,
    pub error_message: Option<String>,
}

pub struct ExportJobManager {
    config: Arc<RwLock<CoreConfig>>,
    bookkeeping: Arc<BookkeepingManager>,
    jobs: Mutex<HashMap<String, ExportJobModel>>,
}

impl ExportJobManager {
    pub fn new(config: Arc<RwLock<CoreConfig>>, bookkeeping: Arc<BookkeepingManager>) -> Self {
        Self {
            config,
            bookkeeping,
            jobs: Mutex::new(HashMap::new()),
        }
    }

    pub fn list_active(&self, allowed_cameras: &[String]) -> Vec<ExportJobModel> {
        let allowed: HashSet<&str> = allowed_cameras.iter().map(String::as_str).collect();
        self.jobs
            .lock()
            .map(|m| {
                m.values()
                    .filter(|j| allowed.contains(j.camera.as_str()))
                    .cloned()
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn get_job(&self, export_id: &str) -> Option<ExportJobModel> {
        self.jobs
            .lock()
            .ok()
            .and_then(|m| m.get(export_id).cloned())
    }

    pub fn cancel_queued_for_case(&self, case_id: &str) {
        if let Ok(mut jobs) = self.jobs.lock() {
            for j in jobs.values_mut() {
                if j.export_case_id.as_deref() == Some(case_id) && j.status == "queued" {
                    j.status = "cancelled".to_string();
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn enqueue(
        self: &Arc<Self>,
        camera: String,
        start_time: f64,
        end_time: f64,
        name: Option<String>,
        image_path: Option<String>,
        export_case_id: Option<String>,
        stream: String,
    ) -> Result<String, (StatusCode, String)> {
        {
            let jobs = self.jobs.lock().map_err(|_| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "Export lock poisoned".to_string(),
                )
            })?;
            let active = jobs
                .values()
                .filter(|j| matches!(j.status.as_str(), "queued" | "running"))
                .count();
            if active >= MAX_EXPORT_QUEUE {
                return Err((
                    StatusCode::SERVICE_UNAVAILABLE,
                    "Export queue is full".to_string(),
                ));
            }
        }

        let cfg = self.config.read().map(|c| c.clone()).unwrap_or_default();
        let export_id = format!("{camera}_{}", random_hex(6));
        let friendly = name
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| format!("{camera}_{:.0}_{:.0}", start_time, end_time));
        let video_path = cfg
            .export_dir
            .join(format!("{export_id}.mp4"))
            .to_string_lossy()
            .to_string();
        let thumb_path = image_path.unwrap_or_else(|| {
            cfg.clips_dir
                .join("export")
                .join(format!("{export_id}.webp"))
                .to_string_lossy()
                .to_string()
        });

        let Some(db) = self.bookkeeping.db() else {
            return Err((
                StatusCode::SERVICE_UNAVAILABLE,
                "Database unavailable".to_string(),
            ));
        };
        let _ = db.query(|conn| {
            conn.execute(
                "INSERT INTO export (id, camera, name, date, video_path, thumb_path, in_progress, export_case_id)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, 1, ?7)",
                params![
                    export_id,
                    camera,
                    friendly,
                    start_time,
                    video_path,
                    thumb_path,
                    export_case_id
                ],
            )?;
            Ok(())
        });

        let job = ExportJobModel {
            id: export_id.clone(),
            camera: camera.clone(),
            name: friendly,
            status: "queued".to_string(),
            start_time,
            end_time,
            export_case_id,
            error_message: None,
        };
        if let Ok(mut jobs) = self.jobs.lock() {
            jobs.insert(export_id.clone(), job);
        }

        let mgr = Arc::clone(self);
        let eid = export_id.clone();
        tokio::task::spawn_blocking(move || {
            mgr.run_export(&eid, &camera, start_time, end_time, &video_path, &stream);
        });

        Ok(export_id)
    }

    fn run_export(
        &self,
        export_id: &str,
        camera: &str,
        start_time: f64,
        end_time: f64,
        video_path: &str,
        stream: &str,
    ) {
        if let Ok(mut jobs) = self.jobs.lock()
            && let Some(j) = jobs.get_mut(export_id)
        {
            if j.status == "cancelled" {
                return;
            }
            j.status = "running".to_string();
        }

        let cfg = self.config.read().map(|c| c.clone()).unwrap_or_default();
        let Some(db) = self.bookkeeping.db() else {
            self.mark_failed(export_id, "Database unavailable");
            return;
        };

        let fetch = |st: &str| -> Vec<String> {
            db.query(|conn| {
                let mut stmt = conn.prepare(
                    "SELECT path FROM recordings
                     WHERE camera = ?1
                       AND COALESCE(stream_type, 'main') = ?2
                       AND start_time < ?4
                       AND end_time > ?3
                     ORDER BY start_time ASC",
                )?;
                let rows = stmt.query_map(params![camera, st, start_time, end_time], |r| {
                    r.get::<_, String>(0)
                })?;
                Ok(rows.filter_map(|r| r.ok()).collect())
            })
            .unwrap_or_default()
        };

        let mut paths = match stream {
            "sub" => fetch("sub"),
            "main" => fetch("main"),
            _ => {
                let m = fetch("main");
                if m.is_empty() { fetch("sub") } else { m }
            }
        };
        paths.retain(|p| Path::new(p).exists());
        if paths.is_empty() {
            self.mark_failed(export_id, "No recordings found");
            return;
        }

        let _ = std::fs::create_dir_all(&cfg.export_dir);
        let _ = std::fs::create_dir_all(&cfg.cache_dir);
        let pl = cfg.cache_dir.join(format!("export_{export_id}.txt"));
        let mut content = String::new();
        for p in &paths {
            content.push_str(&format!("file '{}'\n", p.replace('\'', "'\\''")));
        }
        let _ = std::fs::write(&pl, content);

        let status = Command::new(&cfg.ffmpeg_path)
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
            ])
            .arg(&pl)
            .args(["-c", "copy", "-movflags", "+faststart", video_path])
            .status();

        let _ = std::fs::remove_file(&pl);

        match status {
            Ok(s) if s.success() => {
                let _ = db.query(|conn| {
                    conn.execute(
                        "UPDATE export SET in_progress = 0 WHERE id = ?1",
                        params![export_id],
                    )?;
                    Ok(())
                });
                if let Ok(mut jobs) = self.jobs.lock()
                    && let Some(j) = jobs.get_mut(export_id)
                {
                    j.status = "success".to_string();
                }
            }
            _ => self.mark_failed(export_id, "ffmpeg export failed"),
        }
    }

    fn mark_failed(&self, export_id: &str, msg: &str) {
        if let Some(db) = self.bookkeeping.db() {
            let _ = db.query(|conn| {
                conn.execute("DELETE FROM export WHERE id = ?1", params![export_id])?;
                Ok(())
            });
        }
        if let Ok(mut jobs) = self.jobs.lock()
            && let Some(j) = jobs.get_mut(export_id)
        {
            j.status = "failed".to_string();
            j.error_message = Some(msg.to_string());
        }
    }
}

pub fn router() -> Router<ApiState> {
    Router::new()
        .route("/exports", get(list_exports))
        .route("/exports/batch", post(batch_export))
        .route("/exports/delete", post(delete_exports))
        .route("/exports/reassign", post(reassign_exports))
        .route("/exports/{export_id}", get(get_export))
        .route(
            "/export/{p1}/start/{start_time}/end/{end_time}",
            post(export_recording),
        )
        .route(
            "/export/custom/{camera_name}/start/{start_time}/end/{end_time}",
            post(export_custom),
        )
        .route("/export/{p1}/rename", patch(rename_export))
        .route("/cases", get(list_cases).post(create_case))
        .route(
            "/cases/{case_id}",
            get(get_case).patch(update_case).delete(delete_case),
        )
        .route("/cases/{case_id}/download", get(download_case_zip))
        .route("/jobs/export", get(list_export_jobs))
        .route("/jobs/export/{export_id}", get(get_export_job))
}

#[derive(Deserialize)]
struct ExportsQuery {
    export_case_id: Option<String>,
    #[serde(default = "default_all")]
    cameras: String,
    start_date: Option<f64>,
    end_date: Option<f64>,
}

fn default_all() -> String {
    "all".to_string()
}

fn row_to_export(r: &rusqlite::Row<'_>) -> rusqlite::Result<Value> {
    Ok(json!({
        "id": r.get::<_, String>(0)?,
        "camera": r.get::<_, String>(1)?,
        "name": r.get::<_, String>(2)?,
        "date": r.get::<_, f64>(3)?,
        "video_path": r.get::<_, String>(4)?,
        "thumb_path": r.get::<_, String>(5)?,
        "in_progress": r.get::<_, i64>(6)? != 0,
        "export_case_id": r.get::<_, Option<String>>(7)?,
    }))
}

async fn list_exports(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Query(q): Query<ExportsQuery>,
) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let cfg = state.cfg();
    let allowed = get_allowed_cameras_for_filter(&headers, &cfg);
    let cams: Vec<String> = if q.cameras == "all" {
        allowed
    } else {
        let req: HashSet<&str> = q.cameras.split(',').map(str::trim).collect();
        allowed
            .into_iter()
            .filter(|c| req.contains(c.as_str()))
            .collect()
    };
    if cams.is_empty() {
        return Json(Vec::<Value>::new()).into_response();
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    let rows = db
        .query(|conn| {
            let ph = vec!["?"; cams.len()].join(",");
            let mut clauses = vec![format!("camera IN ({ph})")];
            let mut vals: Vec<rusqlite::types::Value> = cams
                .iter()
                .map(|c| rusqlite::types::Value::Text(c.clone()))
                .collect();

            if let Some(ref cid) = q.export_case_id {
                if cid == "unassigned" {
                    clauses.push("export_case_id IS NULL".to_string());
                } else {
                    clauses.push("export_case_id = ?".to_string());
                    vals.push(rusqlite::types::Value::Text(cid.clone()));
                }
            }
            if let Some(sd) = q.start_date {
                clauses.push("date >= ?".to_string());
                vals.push(rusqlite::types::Value::Real(sd));
            }
            if let Some(ed) = q.end_date {
                clauses.push("date <= ?".to_string());
                vals.push(rusqlite::types::Value::Real(ed));
            }
            let sql = format!(
                "SELECT id, camera, name, date, video_path, thumb_path, in_progress, export_case_id
                 FROM export WHERE {} ORDER BY date DESC",
                clauses.join(" AND ")
            );
            let mut stmt = conn.prepare(&sql)?;
            let mapped = stmt.query_map(rusqlite::params_from_iter(vals), row_to_export)?;
            Ok(mapped.filter_map(|r| r.ok()).collect::<Vec<_>>())
        })
        .unwrap_or_default();

    Json(rows).into_response()
}

async fn get_export(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(export_id): AxumPath<String>,
) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    let found = db
        .query(|conn| {
            conn.query_row(
                "SELECT id, camera, name, date, video_path, thumb_path, in_progress, export_case_id
                 FROM export WHERE id = ?1",
                params![export_id],
                row_to_export,
            )
            .ok()
            .map_or(Ok(None), |v| Ok(Some(v)))
        })
        .ok()
        .flatten();

    let Some(exp) = found else {
        return json_error(StatusCode::NOT_FOUND, "Export not found");
    };
    let cfg = state.cfg();
    if let Some(cam) = exp.get("camera").and_then(|v| v.as_str())
        && let Err(resp) = require_camera_access(&headers, &cfg, cam)
    {
        return resp;
    }
    Json(exp).into_response()
}

#[derive(Deserialize)]
struct BatchExportItem {
    camera: String,
    start_time: f64,
    end_time: f64,
    image_path: Option<String>,
    friendly_name: Option<String>,
    client_item_id: Option<String>,
}

#[derive(Deserialize)]
struct BatchExportBody {
    items: Vec<BatchExportItem>,
    export_case_id: Option<String>,
    new_case_name: Option<String>,
    new_case_description: Option<String>,
    #[serde(default = "default_auto")]
    stream: String,
}

fn default_auto() -> String {
    "auto".to_string()
}

async fn batch_export(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(body): Json<BatchExportBody>,
) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let cfg = state.cfg();
    if body.items.is_empty() || body.items.len() > 50 {
        return json_error(StatusCode::BAD_REQUEST, "items must contain 1..50 entries");
    }
    for item in &body.items {
        if let Err(resp) = require_camera_access(&headers, &cfg, &item.camera) {
            return resp;
        }
    }

    let mut case_id = body.export_case_id.clone();
    if case_id.is_some() || body.new_case_name.is_some() {
        if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
            return resp;
        }
        let db = match state.db() {
            Ok(d) => d,
            Err(r) => return r,
        };
        if let Some(ref new_name) = body.new_case_name {
            let cid = format!("case_{}", random_hex(8));
            let now = now_ts();
            let _ = db.query(|conn| {
                conn.execute(
                    "INSERT INTO exportcase (id, name, description, created_at, updated_at)
                     VALUES (?1, ?2, ?3, ?4, ?4)",
                    params![cid, new_name, body.new_case_description, now],
                )?;
                Ok(())
            });
            case_id = Some(cid);
        } else if let Some(ref cid) = case_id {
            let exists = db
                .query(|conn| {
                    conn.query_row(
                        "SELECT 1 FROM exportcase WHERE id = ?1",
                        params![cid],
                        |_| Ok(true),
                    )
                    .ok()
                    .map_or(Ok(false), Ok)
                })
                .unwrap_or(false);
            if !exists {
                return json_error(StatusCode::NOT_FOUND, "Export case not found");
            }
        }
    }

    let mut export_ids = Vec::new();
    let mut results = Vec::new();
    for (idx, item) in body.items.into_iter().enumerate() {
        match state.exports.enqueue(
            item.camera.clone(),
            item.start_time,
            item.end_time,
            item.friendly_name,
            item.image_path,
            case_id.clone(),
            body.stream.clone(),
        ) {
            Ok(eid) => {
                export_ids.push(eid.clone());
                results.push(json!({
                    "camera": item.camera,
                    "export_id": eid,
                    "success": true,
                    "status": "queued",
                    "error": Value::Null,
                    "item_index": idx,
                    "client_item_id": item.client_item_id,
                }));
            }
            Err((_st, err)) => {
                results.push(json!({
                    "camera": item.camera,
                    "export_id": Value::Null,
                    "success": false,
                    "status": "failed",
                    "error": err,
                    "item_index": idx,
                    "client_item_id": item.client_item_id,
                }));
            }
        }
    }

    (
        StatusCode::ACCEPTED,
        Json(json!({
            "export_case_id": case_id,
            "export_ids": export_ids,
            "results": results,
        })),
    )
        .into_response()
}

#[derive(Deserialize, Default)]
struct ExportRecordingsBody {
    name: Option<String>,
    image_path: Option<String>,
    export_case_id: Option<String>,
    #[serde(default = "default_auto")]
    stream: String,
}

async fn export_recording(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath((camera_name, start_time, end_time)): AxumPath<(String, f64, f64)>,
    body: Option<Json<ExportRecordingsBody>>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(&headers, &cfg, &camera_name) {
        return resp;
    }
    let b = body.map(|j| j.0).unwrap_or_default();
    if b.export_case_id.is_some()
        && let Err(resp) = require_role(&headers, &cfg, &["admin"])
    {
        return resp;
    }

    match state.exports.enqueue(
        camera_name,
        start_time,
        end_time,
        b.name,
        b.image_path,
        b.export_case_id,
        b.stream,
    ) {
        Ok(export_id) => (
            StatusCode::ACCEPTED,
            Json(json!({
                "success": true,
                "message": "Export queued.",
                "export_id": export_id,
                "status": "queued",
            })),
        )
            .into_response(),
        Err((st, msg)) => json_error(st, msg),
    }
}

async fn export_custom(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath((camera_name, start_time, end_time)): AxumPath<(String, f64, f64)>,
    body: Option<Json<ExportRecordingsBody>>,
) -> Response {
    export_recording(
        State(state),
        headers,
        AxumPath((camera_name, start_time, end_time)),
        body,
    )
    .await
}

#[derive(Deserialize)]
struct RenameExportBody {
    name: String,
}

async fn rename_export(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(event_id): AxumPath<String>,
    Json(body): Json<RenameExportBody>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if body.name.is_empty() || body.name.len() > 256 {
        return json_error(StatusCode::BAD_REQUEST, "Invalid export name");
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    let found = db
        .query(|conn| {
            conn.query_row(
                "SELECT camera, in_progress FROM export WHERE id = ?1",
                params![event_id],
                |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? != 0)),
            )
            .ok()
            .map_or(Ok(None), |v| Ok(Some(v)))
        })
        .ok()
        .flatten();

    let Some((cam, in_progress)) = found else {
        return json_error(StatusCode::NOT_FOUND, "Export not found");
    };
    if let Err(resp) = require_camera_access(&headers, &cfg, &cam) {
        return resp;
    }
    if in_progress {
        return json_error(StatusCode::BAD_REQUEST, "Cannot rename export in progress");
    }

    let res = db.query(|conn| {
        conn.execute(
            "UPDATE export SET name = ?1 WHERE id = ?2",
            params![body.name, event_id],
        )?;
        Ok(())
    });

    match res {
        Ok(_) => json_ok("Export renamed."),
        Err(_) => json_error(StatusCode::CONFLICT, "Export name conflict"),
    }
}

#[derive(Deserialize)]
struct IdsBody {
    ids: Vec<String>,
}

async fn delete_exports(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(body): Json<IdsBody>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if body.ids.is_empty() || body.ids.iter().any(|s| s.is_empty()) {
        return json_error(StatusCode::BAD_REQUEST, "Invalid export ids");
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    let rows: Vec<(String, String, String, bool)> = db
        .query(|conn| {
            let ph = vec!["?"; body.ids.len()].join(",");
            let sql = format!(
                "SELECT id, video_path, thumb_path, in_progress FROM export WHERE id IN ({ph})"
            );
            let mut stmt = conn.prepare(&sql)?;
            let pv: Vec<&dyn rusqlite::ToSql> =
                body.ids.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
            let mapped = stmt.query_map(rusqlite::params_from_iter(pv), |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, i64>(3)? != 0,
                ))
            })?;
            Ok(mapped.filter_map(|r| r.ok()).collect())
        })
        .unwrap_or_default();

    if rows.len() != body.ids.len() {
        return json_error(StatusCode::NOT_FOUND, "One or more exports not found");
    }
    if rows.iter().any(|(_, _, _, in_prog)| *in_prog) {
        return json_error(StatusCode::BAD_REQUEST, "Cannot delete export in progress");
    }

    for (_, vp, tp, _) in &rows {
        let _ = std::fs::remove_file(vp);
        let _ = std::fs::remove_file(tp);
    }

    let _ = db.query(|conn| {
        let ph = vec!["?"; body.ids.len()].join(",");
        let sql = format!("DELETE FROM export WHERE id IN ({ph})");
        let pv: Vec<&dyn rusqlite::ToSql> =
            body.ids.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
        conn.execute(&sql, rusqlite::params_from_iter(pv))?;
        Ok(())
    });

    json_ok("Exports deleted.")
}

#[derive(Deserialize)]
struct ReassignExportsBody {
    ids: Vec<String>,
    export_case_id: Option<String>,
}

async fn reassign_exports(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(body): Json<ReassignExportsBody>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if body.ids.is_empty() {
        return json_error(StatusCode::BAD_REQUEST, "ids must not be empty");
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    if let Some(ref cid) = body.export_case_id {
        let exists = db
            .query(|conn| {
                conn.query_row(
                    "SELECT 1 FROM exportcase WHERE id = ?1",
                    params![cid],
                    |_| Ok(true),
                )
                .ok()
                .map_or(Ok(false), Ok)
            })
            .unwrap_or(false);
        if !exists {
            return json_error(StatusCode::NOT_FOUND, "Export case not found");
        }
    }

    let updated = db
        .query(|conn| {
            let ph = vec!["?"; body.ids.len()].join(",");
            let mut vals: Vec<rusqlite::types::Value> = vec![match &body.export_case_id {
                Some(c) => rusqlite::types::Value::Text(c.clone()),
                None => rusqlite::types::Value::Null,
            }];
            for id in &body.ids {
                vals.push(rusqlite::types::Value::Text(id.clone()));
            }
            let sql = format!("UPDATE export SET export_case_id = ? WHERE id IN ({ph})");
            conn.execute(&sql, rusqlite::params_from_iter(vals))
        })
        .unwrap_or(0);

    if updated == 0 {
        return json_error(StatusCode::NOT_FOUND, "Exports not found");
    }
    json_ok("Exports reassigned.")
}

fn row_to_case(r: &rusqlite::Row<'_>) -> rusqlite::Result<Value> {
    Ok(json!({
        "id": r.get::<_, String>(0)?,
        "name": r.get::<_, String>(1)?,
        "description": r.get::<_, Option<String>>(2)?,
        "created_at": r.get::<_, f64>(3)?,
        "updated_at": r.get::<_, f64>(4)?,
    }))
}

async fn list_cases(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    let rows = db
        .query(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, name, description, created_at, updated_at FROM exportcase ORDER BY updated_at DESC",
            )?;
            let mapped = stmt.query_map([], row_to_case)?;
            Ok(mapped.filter_map(|r| r.ok()).collect::<Vec<_>>())
        })
        .unwrap_or_default();
    Json(rows).into_response()
}

#[derive(Deserialize)]
struct CreateCaseBody {
    name: String,
    description: Option<String>,
}

async fn create_case(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(body): Json<CreateCaseBody>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if body.name.is_empty() || body.name.len() > 100 {
        return json_error(StatusCode::BAD_REQUEST, "Invalid case name");
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    let id = format!("case_{}", random_hex(8));
    let now = now_ts();
    let _ = db.query(|conn| {
        conn.execute(
            "INSERT INTO exportcase (id, name, description, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?4)",
            params![id, body.name, body.description, now],
        )?;
        Ok(())
    });
    Json(json!({
        "id": id,
        "name": body.name,
        "description": body.description,
        "created_at": now,
        "updated_at": now,
    }))
    .into_response()
}

async fn get_case(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(case_id): AxumPath<String>,
) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    let found = db
        .query(|conn| {
            conn.query_row(
                "SELECT id, name, description, created_at, updated_at FROM exportcase WHERE id = ?1",
                params![case_id],
                row_to_case,
            )
            .ok()
            .map_or(Ok(None), |v| Ok(Some(v)))
        })
        .ok()
        .flatten();

    match found {
        Some(v) => Json(v).into_response(),
        None => json_error(StatusCode::NOT_FOUND, "Case not found"),
    }
}

#[derive(Deserialize)]
struct UpdateCaseBody {
    name: Option<String>,
    description: Option<String>,
}

async fn update_case(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(case_id): AxumPath<String>,
    Json(body): Json<UpdateCaseBody>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if let Some(ref n) = body.name
        && (n.is_empty() || n.len() > 100)
    {
        return json_error(StatusCode::BAD_REQUEST, "Invalid case name");
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    let existing: Option<(String, Option<String>)> = db
        .query(|conn| {
            conn.query_row(
                "SELECT name, description FROM exportcase WHERE id = ?1",
                params![case_id],
                |r| Ok((r.get::<_, String>(0)?, r.get::<_, Option<String>>(1)?)),
            )
            .ok()
            .map_or(Ok(None), |v| Ok(Some(v)))
        })
        .ok()
        .flatten();
    let Some((old_name, old_desc)) = existing else {
        return json_error(StatusCode::NOT_FOUND, "Case not found");
    };
    let new_name = body.name.unwrap_or(old_name);
    let new_desc = body.description.or(old_desc);
    let now = now_ts();
    let _ = db.query(|conn| {
        conn.execute(
            "UPDATE exportcase SET name = ?1, description = ?2, updated_at = ?3 WHERE id = ?4",
            params![new_name, new_desc, now, case_id],
        )?;
        Ok(())
    });
    json_ok("Case updated.")
}

#[derive(Deserialize, Default)]
struct DeleteCaseQuery {
    #[serde(default)]
    delete_exports: bool,
}

async fn delete_case(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(case_id): AxumPath<String>,
    Query(q): Query<DeleteCaseQuery>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    let exists = db
        .query(|conn| {
            conn.query_row(
                "SELECT 1 FROM exportcase WHERE id = ?1",
                params![case_id],
                |_| Ok(true),
            )
            .ok()
            .map_or(Ok(false), Ok)
        })
        .unwrap_or(false);
    if !exists {
        return json_error(StatusCode::NOT_FOUND, "Case not found");
    }

    if q.delete_exports {
        state.exports.cancel_queued_for_case(&case_id);
        let paths: Vec<(String, String)> = db
            .query(|conn| {
                let mut stmt = conn.prepare(
                    "SELECT video_path, thumb_path FROM export WHERE export_case_id = ?1",
                )?;
                let rows = stmt.query_map(params![case_id], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
                })?;
                Ok(rows.filter_map(|r| r.ok()).collect())
            })
            .unwrap_or_default();
        for (vp, tp) in paths {
            let _ = std::fs::remove_file(vp);
            let _ = std::fs::remove_file(tp);
        }
        let _ = db.query(|conn| {
            conn.execute(
                "DELETE FROM export WHERE export_case_id = ?1",
                params![case_id],
            )?;
            conn.execute("DELETE FROM exportcase WHERE id = ?1", params![case_id])?;
            Ok(())
        });
    } else {
        let _ = db.query(|conn| {
            conn.execute(
                "UPDATE export SET export_case_id = NULL WHERE export_case_id = ?1",
                params![case_id],
            )?;
            conn.execute("DELETE FROM exportcase WHERE id = ?1", params![case_id])?;
            Ok(())
        });
    }

    json_ok("Case deleted.")
}

/// Build an uncompressed `ZIP_STORED` archive in memory using `crc32fast`.
fn build_stored_zip(entries: &[(String, PathBuf)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central = Vec::new();
    let mut count = 0u16;

    for (name, path) in entries {
        let Ok(data) = std::fs::read(path) else {
            continue;
        };
        let crc = crc32fast::hash(&data);
        let size = data.len() as u32;
        let name_bytes = name.as_bytes();
        let name_len = name_bytes.len() as u16;
        let offset = out.len() as u32;

        // Local file header
        let _ = out.write_all(&0x04034b50u32.to_le_bytes());
        let _ = out.write_all(&20u16.to_le_bytes()); // version needed
        let _ = out.write_all(&0u16.to_le_bytes()); // flags
        let _ = out.write_all(&0u16.to_le_bytes()); // method = STORE
        let _ = out.write_all(&0u16.to_le_bytes()); // mod time
        let _ = out.write_all(&0u16.to_le_bytes()); // mod date
        let _ = out.write_all(&crc.to_le_bytes());
        let _ = out.write_all(&size.to_le_bytes());
        let _ = out.write_all(&size.to_le_bytes());
        let _ = out.write_all(&name_len.to_le_bytes());
        let _ = out.write_all(&0u16.to_le_bytes()); // extra len
        let _ = out.write_all(name_bytes);
        let _ = out.write_all(&data);

        // Central directory header
        let _ = central.write_all(&0x02014b50u32.to_le_bytes());
        let _ = central.write_all(&20u16.to_le_bytes());
        let _ = central.write_all(&20u16.to_le_bytes());
        let _ = central.write_all(&0u16.to_le_bytes());
        let _ = central.write_all(&0u16.to_le_bytes());
        let _ = central.write_all(&0u16.to_le_bytes());
        let _ = central.write_all(&0u16.to_le_bytes());
        let _ = central.write_all(&crc.to_le_bytes());
        let _ = central.write_all(&size.to_le_bytes());
        let _ = central.write_all(&size.to_le_bytes());
        let _ = central.write_all(&name_len.to_le_bytes());
        let _ = central.write_all(&0u16.to_le_bytes());
        let _ = central.write_all(&0u16.to_le_bytes());
        let _ = central.write_all(&0u16.to_le_bytes());
        let _ = central.write_all(&0u16.to_le_bytes());
        let _ = central.write_all(&0u32.to_le_bytes());
        let _ = central.write_all(&offset.to_le_bytes());
        let _ = central.write_all(name_bytes);
        count = count.saturating_add(1);
    }

    let cd_offset = out.len() as u32;
    let cd_size = central.len() as u32;
    let _ = out.write_all(&central);

    // End of central directory
    let _ = out.write_all(&0x06054b50u32.to_le_bytes());
    let _ = out.write_all(&0u16.to_le_bytes());
    let _ = out.write_all(&0u16.to_le_bytes());
    let _ = out.write_all(&count.to_le_bytes());
    let _ = out.write_all(&count.to_le_bytes());
    let _ = out.write_all(&cd_size.to_le_bytes());
    let _ = out.write_all(&cd_offset.to_le_bytes());
    let _ = out.write_all(&0u16.to_le_bytes());
    out
}

async fn download_case_zip(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(case_id): AxumPath<String>,
) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let cfg = state.cfg();
    let allowed: HashSet<String> = get_allowed_cameras_for_filter(&headers, &cfg)
        .into_iter()
        .collect();
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    let case_name: Option<String> = db
        .query(|conn| {
            conn.query_row(
                "SELECT name FROM exportcase WHERE id = ?1",
                params![case_id],
                |r| r.get(0),
            )
            .ok()
            .map_or(Ok(None), |n| Ok(Some(n)))
        })
        .ok()
        .flatten();
    let Some(case_name) = case_name else {
        return json_error(StatusCode::NOT_FOUND, "Case not found");
    };

    let exports: Vec<(String, PathBuf)> = db
        .query(|conn| {
            let mut stmt = conn.prepare(
                "SELECT camera, name, video_path FROM export
                 WHERE export_case_id = ?1 AND in_progress = 0",
            )?;
            let rows = stmt.query_map(params![case_id], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                ))
            })?;
            Ok(rows
                .flatten()
                .filter(|(cam, _, vp)| allowed.contains(cam) && Path::new(vp).exists())
                .map(|(_, name, vp)| {
                    let fname = if name.ends_with(".mp4") {
                        name
                    } else {
                        format!("{name}.mp4")
                    };
                    (fname, PathBuf::from(vp))
                })
                .collect())
        })
        .unwrap_or_default();

    if exports.is_empty() {
        return json_error(
            StatusCode::NOT_FOUND,
            "No completed accessible exports in case",
        );
    }

    let zip_bytes = tokio::task::spawn_blocking(move || build_stored_zip(&exports))
        .await
        .unwrap_or_default();

    let safe_name: String = case_name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | ' ') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let mut resp = (StatusCode::OK, zip_bytes).into_response();
    resp.headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static("application/zip"));
    if let Ok(hv) = HeaderValue::from_str(&format!("attachment; filename=\"{safe_name}.zip\"")) {
        resp.headers_mut().insert(CONTENT_DISPOSITION, hv);
    }
    resp
}

async fn list_export_jobs(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let cfg = state.cfg();
    let allowed = get_allowed_cameras_for_filter(&headers, &cfg);
    Json(state.exports.list_active(&allowed)).into_response()
}

async fn get_export_job(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(export_id): AxumPath<String>,
) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let Some(job) = state.exports.get_job(&export_id) else {
        return json_error(StatusCode::NOT_FOUND, "Export job not found");
    };
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(&headers, &cfg, &job.camera) {
        return resp;
    }
    Json(job).into_response()
}
