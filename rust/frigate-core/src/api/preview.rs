//! Preview clip and cached frame endpoints (`frigate/api/preview.py`, 3 routes).

use std::path::Path;
use std::sync::{Mutex, OnceLock};
use std::time::UNIX_EPOCH;

use axum::extract::{Path as AxumPath, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use serde_json::{Value, json};

use super::app::resolve_timezone;
use super::auth::{get_allowed_cameras_for_filter, require_authenticated, require_camera_access};
use super::state::{ApiState, http_detail, json_error};

pub fn router() -> Router<ApiState> {
    Router::new()
        .route(
            "/preview/{p1}/start/{start_ts}/end/{end_ts}",
            get(preview_ts),
        )
        .route(
            "/preview/{p1}/{day}/{hour}/{camera_name}/{tz_name}",
            get(preview_hour),
        )
        .route(
            "/preview/{p1}/start/{start_ts}/end/{end_ts}/frames",
            get(preview_frames),
        )
}

fn query_previews(
    state: &ApiState,
    headers: &HeaderMap,
    camera_name: &str,
    start_ts: f64,
    end_ts: f64,
) -> Response {
    if let Err(resp) = require_authenticated(headers) {
        return resp;
    }
    let cfg = state.cfg();
    let allowed = get_allowed_cameras_for_filter(headers, &cfg);
    let cams: Vec<String> = if camera_name == "all" {
        allowed
    } else {
        if !allowed.iter().any(|c| c == camera_name) {
            return http_detail(StatusCode::FORBIDDEN, "Access denied for camera");
        }
        vec![camera_name.to_string()]
    };
    if cams.is_empty() {
        return json_error(StatusCode::NOT_FOUND, "No previews found.");
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    let base_dir = cfg.base_dir.to_string_lossy().to_string();
    let clips = db
        .query(|conn| {
            let ph = vec!["?"; cams.len()].join(",");
            let mut vals: Vec<rusqlite::types::Value> = vec![
                rusqlite::types::Value::Real(start_ts),
                rusqlite::types::Value::Real(end_ts),
            ];
            for c in &cams {
                vals.push(rusqlite::types::Value::Text(c.clone()));
            }
            let sql = format!(
                "SELECT camera, path, duration, start_time, end_time
                 FROM previews
                 WHERE ((start_time BETWEEN ?1 AND ?2)
                        OR (end_time BETWEEN ?1 AND ?2)
                        OR (?1 > start_time AND ?2 < end_time))
                   AND camera IN ({ph})
                 ORDER BY start_time ASC"
            );
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt.query_map(rusqlite::params_from_iter(vals), |r| {
                let path: String = r.get(1)?;
                let src = path.replacen(&base_dir, "", 1);
                Ok(json!({
                    "camera": r.get::<_, String>(0)?,
                    "src": src,
                    "type": "video/mp4",
                    "start": r.get::<_, f64>(3)?,
                    "end": r.get::<_, f64>(4)?,
                }))
            })?;
            Ok(rows.filter_map(|r| r.ok()).collect::<Vec<Value>>())
        })
        .unwrap_or_default();

    if clips.is_empty() {
        return json_error(StatusCode::NOT_FOUND, "No previews found.");
    }
    Json(clips).into_response()
}

async fn preview_ts(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath((camera_name, start_ts, end_ts)): AxumPath<(String, f64, f64)>,
) -> Response {
    query_previews(&state, &headers, &camera_name, start_ts, end_ts)
}

async fn preview_hour(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath((year_month, day, hour, camera_name, tz_name)): AxumPath<(
        String,
        i8,
        i8,
        String,
        String,
    )>,
) -> Response {
    let Some((y_s, m_s)) = year_month.split_once('-') else {
        return json_error(StatusCode::BAD_REQUEST, "Invalid year_month");
    };
    let (Ok(year), Ok(month)) = (y_s.parse::<i16>(), m_s.parse::<i8>()) else {
        return json_error(StatusCode::BAD_REQUEST, "Invalid year_month");
    };
    let tz = resolve_timezone(&tz_name.replace(',', "/"));
    let Ok(dt) = jiff::civil::DateTime::new(year, month, day, hour, 0, 0, 0) else {
        return json_error(StatusCode::BAD_REQUEST, "Invalid date");
    };
    let Ok(zdt) = dt.to_zoned_datetime(tz) else {
        return json_error(StatusCode::BAD_REQUEST, "Invalid zoned date");
    };
    let start_ts = zdt.timestamp().as_second() as f64;
    let end_ts = start_ts + 3599.999;
    query_previews(&state, &headers, &camera_name, start_ts, end_ts)
}

static PREVIEW_LISTING_CACHE: OnceLock<Mutex<(i64, Vec<String>)>> = OnceLock::new();

fn cached_preview_listing(preview_dir: &Path) -> Vec<String> {
    let mtime_ns = std::fs::metadata(preview_dir)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos() as i64)
        .unwrap_or(-1);

    let cache = PREVIEW_LISTING_CACHE.get_or_init(|| Mutex::new((-1, Vec::new())));
    let Ok(mut guard) = cache.lock() else {
        return Vec::new();
    };
    if guard.0 == mtime_ns && mtime_ns >= 0 {
        return guard.1.clone();
    }
    let mut files: Vec<String> = std::fs::read_dir(preview_dir)
        .ok()
        .map(|rd| {
            rd.flatten()
                .filter_map(|e| e.file_name().to_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();
    files.sort();
    guard.0 = mtime_ns;
    guard.1 = files.clone();
    files
}

fn is_camera_preview_frame(filename: &str, camera_name: &str) -> bool {
    let Some(rest) = filename.strip_prefix("preview_") else {
        return false;
    };
    let Some(after_cam) = rest.strip_prefix(camera_name) else {
        return false;
    };
    let Some(ts_part) = after_cam.strip_prefix('-') else {
        return false;
    };
    let stem = ts_part.strip_suffix(".webp").unwrap_or(ts_part);
    stem.parse::<f64>().is_ok()
}

async fn preview_frames(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath((camera_name, start_ts, end_ts)): AxumPath<(String, f64, f64)>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(&headers, &cfg, &camera_name) {
        return resp;
    }
    let preview_dir = cfg.cache_dir.join("preview_frames");
    if !preview_dir.exists() {
        return Json(Vec::<String>::new()).into_response();
    }

    let file_start = format!("preview_{camera_name}-");
    let start_file = format!("{file_start}{start_ts}.webp");
    let end_file = format!("{file_start}{end_ts}.webp");

    let files = cached_preview_listing(&preview_dir);
    let left = files.partition_point(|f| f < &start_file);
    let right = files.partition_point(|f| f <= &end_file);
    let selected: Vec<String> = files[left..right]
        .iter()
        .filter(|f| is_camera_preview_frame(f, &camera_name))
        .cloned()
        .collect();

    Json(selected).into_response()
}
