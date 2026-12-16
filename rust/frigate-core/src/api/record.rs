//! Recording query, coverage, storage, summary, and deletion endpoints
//! (`frigate/api/record.py`, 7 routes).

use std::collections::{BTreeMap, BTreeSet, HashSet};

use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get};
use axum::{Json, Router};
use percent_encoding::percent_decode_str;
use rusqlite::params;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::app::resolve_timezone;
use super::auth::{
    get_allowed_cameras_for_filter, require_authenticated, require_camera_access, require_role,
};
use super::state::{ApiState, json_error, now_ts};

pub fn router() -> Router<ApiState> {
    Router::new()
        .route("/recordings/storage", get(recordings_storage))
        .route("/recordings/summary", get(recordings_summary_all))
        .route("/recordings/unavailable", get(recordings_unavailable))
        .route(
            "/recordings/start/{start}/end/{end}",
            delete(delete_recordings),
        )
        .route(
            "/{camera_name}/recordings/summary",
            get(camera_recordings_summary),
        )
        .route(
            "/{camera_name}/recordings/coverage",
            get(camera_recordings_coverage),
        )
        .route("/{camera_name}/recordings", get(camera_recordings))
}

async fn recordings_storage(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let stats = state
        .bookkeeping
        .stats()
        .map(|s| s.get_latest_stats())
        .unwrap_or_else(|| json!({}));
    let rec_dir = cfg.record_dir.to_string_lossy().to_string();
    let total_used = stats
        .get("service")
        .and_then(|s| s.get("storage"))
        .and_then(|st| st.get(&rec_dir))
        .and_then(|r| r.get("used"))
        .and_then(|u| u.as_f64())
        .unwrap_or(0.0);

    let usages = state
        .bookkeeping
        .storage()
        .map(|s| s.calculate_camera_usages())
        .unwrap_or_else(|| json!({}));
    let Some(obj) = usages.as_object() else {
        return Json(json!({})).into_response();
    };
    let mut out = Map::new();
    for (cam, val) in obj {
        let mut entry = val.clone();
        if let Some(eobj) = entry.as_object_mut() {
            let usage = eobj.get("usage").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let pct = if total_used > 0.0 {
                (usage / total_used) * 100.0
            } else {
                0.0
            };
            eobj.insert("usage_percent".to_string(), json!(pct));
        }
        out.insert(cam.clone(), entry);
    }
    Json(Value::Object(out)).into_response()
}

#[derive(Deserialize)]
struct RecordingsSummaryAllQuery {
    #[serde(default = "default_utc")]
    timezone: String,
    #[serde(default = "default_all")]
    cameras: String,
}

fn default_utc() -> String {
    "UTC".to_string()
}

fn default_all() -> String {
    "all".to_string()
}

async fn recordings_summary_all(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Query(q): Query<RecordingsSummaryAllQuery>,
) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let cfg = state.cfg();
    let allowed = get_allowed_cameras_for_filter(&headers, &cfg);
    let cams: Vec<String> = if q.cameras == "all" {
        allowed
    } else {
        let decoded = percent_decode_str(&q.cameras).decode_utf8_lossy();
        let req: HashSet<&str> = decoded.split(',').map(str::trim).collect();
        allowed
            .into_iter()
            .filter(|c| req.contains(c.as_str()))
            .collect()
    };
    if cams.is_empty() {
        return Json(json!({})).into_response();
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    let tz = resolve_timezone(&q.timezone);

    let starts: Vec<f64> = db
        .query(|conn| {
            let ph = vec!["?"; cams.len()].join(",");
            let sql = format!(
                "SELECT start_time FROM recordings WHERE camera IN ({ph}) ORDER BY start_time ASC"
            );
            let mut stmt = conn.prepare(&sql)?;
            let pv: Vec<&dyn rusqlite::ToSql> =
                cams.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
            let rows = stmt.query_map(rusqlite::params_from_iter(pv), |r| r.get::<_, f64>(0))?;
            Ok(rows.filter_map(|r| r.ok()).collect())
        })
        .unwrap_or_default();

    let mut days = BTreeSet::new();
    for st in starts {
        if let Ok(jt) = jiff::Timestamp::from_second(st as i64) {
            days.insert(
                jt.to_zoned_datetime(tz.clone())
                    .strftime("%Y-%m-%d")
                    .to_string(),
            );
        }
    }

    let mut out = Map::new();
    for day in days {
        out.insert(day, json!(true));
    }
    Json(Value::Object(out)).into_response()
}

#[derive(Deserialize)]
struct TzQuery {
    #[serde(default = "default_utc")]
    timezone: String,
}

#[derive(Default)]
struct HourSummary {
    events: i64,
    motion: i64,
    objects: i64,
    duration: f64,
    has_main: bool,
    has_sub: bool,
}

async fn camera_recordings_summary(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(camera_name): AxumPath<String>,
    Query(q): Query<TzQuery>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(&headers, &cfg, &camera_name) {
        return resp;
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    let tz = resolve_timezone(&q.timezone);

    let recs = db
        .query(|conn| {
            let mut stmt = conn.prepare(
                "SELECT start_time, duration, COALESCE(motion, 0), COALESCE(objects, 0), COALESCE(stream_type, 'main')
                 FROM recordings WHERE camera = ?1",
            )?;
            let rows = stmt.query_map(params![camera_name], |r| {
                Ok((
                    r.get::<_, f64>(0)?,
                    r.get::<_, f64>(1)?,
                    r.get::<_, i64>(2)?,
                    r.get::<_, i64>(3)?,
                    r.get::<_, String>(4)?,
                ))
            })?;
            Ok(rows.filter_map(|r| r.ok()).collect::<Vec<_>>())
        })
        .unwrap_or_default();

    let event_starts = db
        .query(|conn| {
            let mut stmt =
                conn.prepare("SELECT start_time FROM event WHERE camera = ?1 AND has_clip = 1")?;
            let rows = stmt.query_map(params![camera_name], |r| r.get::<_, f64>(0))?;
            Ok(rows.filter_map(|r| r.ok()).collect::<Vec<_>>())
        })
        .unwrap_or_default();

    let mut days: BTreeMap<String, BTreeMap<String, HourSummary>> = BTreeMap::new();
    for (st, dur, motion, objects, stream_type) in recs {
        if let Ok(jt) = jiff::Timestamp::from_second(st as i64) {
            let zdt = jt.to_zoned_datetime(tz.clone());
            let day = zdt.strftime("%Y-%m-%d").to_string();
            let hour = zdt.strftime("%H").to_string();
            let h = days.entry(day).or_default().entry(hour).or_default();
            h.motion += motion;
            h.objects += objects;
            h.duration += dur;
            if stream_type == "sub" {
                h.has_sub = true;
            } else {
                h.has_main = true;
            }
        }
    }

    for st in event_starts {
        if let Ok(jt) = jiff::Timestamp::from_second(st as i64) {
            let zdt = jt.to_zoned_datetime(tz.clone());
            let day = zdt.strftime("%Y-%m-%d").to_string();
            let hour = zdt.strftime("%H").to_string();
            if let Some(day_map) = days.get_mut(&day)
                && let Some(h) = day_map.get_mut(&hour)
            {
                h.events += 1;
            }
        }
    }

    let out: Vec<Value> = days
        .into_iter()
        .rev()
        .map(|(day, hour_map)| {
            let mut day_events = 0i64;
            let hours: Vec<Value> = hour_map
                .into_iter()
                .rev()
                .map(|(hour, h)| {
                    day_events += h.events;
                    let mut obj = Map::new();
                    obj.insert("hour".to_string(), json!(hour));
                    obj.insert("events".to_string(), json!(h.events));
                    obj.insert("motion".to_string(), json!(h.motion));
                    obj.insert("objects".to_string(), json!(h.objects));
                    obj.insert("duration".to_string(), json!(h.duration.round() as i64));
                    if h.has_sub && !h.has_main {
                        obj.insert("sub_only".to_string(), json!(true));
                    }
                    Value::Object(obj)
                })
                .collect();
            json!({
                "day": day,
                "events": day_events,
                "hours": hours,
            })
        })
        .collect();

    Json(out).into_response()
}

#[derive(Deserialize)]
struct CoverageQuery {
    after: f64,
    before: f64,
    #[serde(default)]
    timelines: bool,
}

async fn camera_recordings_coverage(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(camera_name): AxumPath<String>,
    Query(q): Query<CoverageQuery>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(&headers, &cfg, &camera_name) {
        return resp;
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    let rows = db
        .query(|conn| {
            let mut stmt = conn.prepare(
                "SELECT start_time, end_time, COALESCE(stream_type, 'main')
                 FROM recordings
                 WHERE camera = ?1
                   AND start_time < ?3
                   AND end_time > ?2
                 ORDER BY start_time ASC",
            )?;
            let mapped = stmt.query_map(params![camera_name, q.after, q.before], |r| {
                Ok((
                    r.get::<_, f64>(0)?,
                    r.get::<_, f64>(1)?,
                    r.get::<_, String>(2)?,
                ))
            })?;
            Ok(mapped.filter_map(|r| r.ok()).collect::<Vec<_>>())
        })
        .unwrap_or_default();

    let mut main_spans: Vec<(f64, f64)> = Vec::new();
    let mut sub_spans: Vec<(f64, f64)> = Vec::new();
    for (st, en, stream_type) in rows {
        let clamped_s = st.max(q.after);
        let clamped_e = en.min(q.before);
        if clamped_e <= clamped_s {
            continue;
        }
        let target = if stream_type == "sub" {
            &mut sub_spans
        } else {
            &mut main_spans
        };
        if let Some(last) = target.last_mut()
            && clamped_s <= last.1 + 1.0
        {
            last.1 = last.1.max(clamped_e);
        } else {
            target.push((clamped_s, clamped_e));
        }
    }

    let mut spans = Vec::new();
    for (s, e) in &main_spans {
        spans.push(json!({ "start": s, "end": e, "stream": "main" }));
    }
    if main_spans.is_empty() {
        for (s, e) in &sub_spans {
            spans.push(json!({ "start": s, "end": e, "stream": "sub" }));
        }
    }

    let mut resp = Map::new();
    resp.insert("spans".to_string(), Value::Array(spans));
    resp.insert("codecs_compatible".to_string(), json!(true));
    resp.insert(
        "streams".to_string(),
        json!({
            "main": { "available": !main_spans.is_empty() },
            "sub": { "available": !sub_spans.is_empty() },
        }),
    );
    if q.timelines {
        resp.insert("timelines".to_string(), json!([]));
    }
    Json(Value::Object(resp)).into_response()
}

#[derive(Deserialize)]
struct RecordingsListQuery {
    after: Option<f64>,
    before: Option<f64>,
}

async fn camera_recordings(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(camera_name): AxumPath<String>,
    Query(q): Query<RecordingsListQuery>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(&headers, &cfg, &camera_name) {
        return resp;
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    let now = now_ts();
    let before = q.before.unwrap_or(now);
    let after = q.after.unwrap_or(now - 3600.0);

    let rows = db
        .query(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, start_time, end_time, segment_size, motion, objects, motion_heatmap, duration
                 FROM recordings
                 WHERE camera = ?1
                   AND COALESCE(stream_type, 'main') = 'main'
                   AND start_time >= ?2
                   AND start_time <= ?3
                 ORDER BY start_time ASC",
            )?;
            let mapped = stmt.query_map(params![camera_name, after, before], |r| {
                let hm_str: Option<String> = r.get(6)?;
                let hm_val: Value = hm_str
                    .and_then(|s| serde_json::from_str(&s).ok())
                    .unwrap_or(Value::Null);
                Ok(json!({
                    "id": r.get::<_, String>(0)?,
                    "start_time": r.get::<_, f64>(1)?,
                    "end_time": r.get::<_, f64>(2)?,
                    "segment_size": r.get::<_, f64>(3)?,
                    "motion": r.get::<_, Option<i64>>(4)?,
                    "objects": r.get::<_, Option<i64>>(5)?,
                    "motion_heatmap": hm_val,
                    "duration": r.get::<_, f64>(7)?,
                }))
            })?;
            Ok(mapped.filter_map(|r| r.ok()).collect::<Vec<_>>())
        })
        .unwrap_or_default();

    Json(rows).into_response()
}

#[derive(Deserialize)]
struct RecordingsUnavailableQuery {
    #[serde(default = "default_all")]
    cameras: String,
    before: Option<f64>,
    after: Option<f64>,
    #[serde(default = "default_scale")]
    scale: i64,
}

fn default_scale() -> i64 {
    30
}

async fn recordings_unavailable(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Query(q): Query<RecordingsUnavailableQuery>,
) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let cfg = state.cfg();
    let allowed = get_allowed_cameras_for_filter(&headers, &cfg);
    let cams: Vec<String> = if q.cameras == "all" {
        allowed
    } else {
        let decoded = percent_decode_str(&q.cameras).decode_utf8_lossy();
        let req: HashSet<&str> = decoded.split(',').map(str::trim).collect();
        allowed
            .into_iter()
            .filter(|c| req.contains(c.as_str()))
            .collect()
    };

    let now = now_ts();
    let before = q.before.filter(|v| v.is_finite()).unwrap_or(now);
    let after = q.after.filter(|v| v.is_finite()).unwrap_or(now - 3600.0);
    let scale = q.scale.max(1);

    if cams.is_empty() || after >= before {
        return Json(Vec::<Value>::new()).into_response();
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    let spans: Vec<(f64, f64)> = db
        .query(|conn| {
            let ph = vec!["?"; cams.len()].join(",");
            let mut vals: Vec<rusqlite::types::Value> = cams
                .iter()
                .map(|c| rusqlite::types::Value::Text(c.clone()))
                .collect();
            vals.push(rusqlite::types::Value::Real(before));
            vals.push(rusqlite::types::Value::Real(after));
            let sql = format!(
                "SELECT start_time, end_time FROM recordings
                 WHERE camera IN ({ph}) AND start_time <= ? AND end_time >= ?
                 ORDER BY start_time ASC"
            );
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt.query_map(rusqlite::params_from_iter(vals), |r| {
                Ok((r.get::<_, f64>(0)?, r.get::<_, f64>(1)?))
            })?;
            Ok(rows.filter_map(|r| r.ok()).collect())
        })
        .unwrap_or_default();

    let start_slot = ((after as i64) / scale) * scale;
    let end_slot = ((before as i64) / scale) * scale;

    let mut covered: HashSet<i64> = HashSet::new();
    for (s, e) in spans {
        let mut slot = ((s.max(after) as i64) / scale) * scale;
        let stop = e.min(before) as i64;
        while slot <= stop {
            covered.insert(slot);
            slot += scale;
        }
    }

    let mut gaps = Vec::new();
    let mut cur_gap: Option<(i64, i64)> = None;
    let mut slot = start_slot;
    while slot < end_slot {
        if !covered.contains(&slot) {
            match cur_gap {
                Some((_, ref mut end)) => *end = slot + scale,
                None => cur_gap = Some((slot, slot + scale)),
            }
        } else if let Some((gs, ge)) = cur_gap.take() {
            gaps.push(json!({ "start_time": gs, "end_time": ge }));
        }
        slot += scale;
    }
    if let Some((gs, ge)) = cur_gap {
        gaps.push(json!({ "start_time": gs, "end_time": ge }));
    }

    Json(gaps).into_response()
}

#[derive(Deserialize)]
struct DeleteRecordingsQuery {
    keep: Option<String>,
    #[serde(default = "default_all")]
    cameras: String,
}

async fn delete_recordings(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath((start, end)): AxumPath<(f64, f64)>,
    Query(q): Query<DeleteRecordingsQuery>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if start >= end {
        return json_error(StatusCode::BAD_REQUEST, "start must be less than end");
    }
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
        return json_error(StatusCode::BAD_REQUEST, "No valid cameras specified");
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    let keep_flags: HashSet<String> = q
        .keep
        .as_deref()
        .map(|s| {
            s.split(',')
                .map(|x| x.trim().to_ascii_lowercase())
                .filter(|x| !x.is_empty())
                .collect()
        })
        .unwrap_or_default();

    let rows: Vec<(String, String)> = db
        .query(|conn| {
            let ph = vec!["?"; cams.len()].join(",");
            let mut clauses = vec![
                format!("camera IN ({ph})"),
                "start_time >= ?".to_string(),
                "end_time <= ?".to_string(),
            ];
            if keep_flags.contains("motion") {
                clauses.push("COALESCE(motion, 0) = 0".to_string());
            }
            if keep_flags.contains("object") {
                clauses.push("COALESCE(objects, 0) = 0".to_string());
            }
            if keep_flags.contains("audio") {
                clauses.push("COALESCE(dBFS, 0) = 0".to_string());
            }
            let mut vals: Vec<rusqlite::types::Value> = cams
                .iter()
                .map(|c| rusqlite::types::Value::Text(c.clone()))
                .collect();
            vals.push(rusqlite::types::Value::Real(start));
            vals.push(rusqlite::types::Value::Real(end));
            let sql = format!(
                "SELECT id, path FROM recordings WHERE {}",
                clauses.join(" AND ")
            );
            let mut stmt = conn.prepare(&sql)?;
            let mapped = stmt.query_map(rusqlite::params_from_iter(vals), |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })?;
            Ok(mapped.filter_map(|r| r.ok()).collect())
        })
        .unwrap_or_default();

    let total = rows.len();
    let mut file_errors = 0usize;
    let mut ids = Vec::with_capacity(total);
    for (id, path) in rows {
        ids.push(id);
        if std::path::Path::new(&path).exists() && std::fs::remove_file(&path).is_err() {
            file_errors += 1;
        }
    }

    if !ids.is_empty() {
        let _ = db.query(|conn| {
            for chunk in ids.chunks(500) {
                let ph = vec!["?"; chunk.len()].join(",");
                let sql = format!("DELETE FROM recordings WHERE id IN ({ph})");
                let pv: Vec<&dyn rusqlite::ToSql> =
                    chunk.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
                conn.execute(&sql, rusqlite::params_from_iter(pv))?;
            }
            Ok(())
        });
    }

    let msg = if file_errors > 0 {
        format!(
            "Successfully deleted {total} recording(s). {file_errors} file deletion error(s) occurred."
        )
    } else {
        format!("Successfully deleted {total} recording(s).")
    };
    Json(json!({ "success": true, "message": msg })).into_response()
}
