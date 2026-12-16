//! Event and trigger HTTP API endpoints (`frigate/api/event.py`, 20 routes).

use std::collections::{BTreeMap, HashMap, HashSet};

use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post, put};
use axum::{Json, Router};
use percent_encoding::percent_decode_str;
use regex::Regex;
use rusqlite::params;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::app::resolve_timezone;
use super::auth::{
    get_allowed_cameras_for_filter, random_hex, require_authenticated, require_camera_access,
    require_role,
};
use super::state::{ApiState, json_error, json_ok, now_ts};

pub fn router() -> Router<ApiState> {
    Router::new()
        .route("/events", get(get_events))
        .route("/events/", delete(delete_events_bulk))
        .route("/events/explore", get(get_events_explore))
        .route("/event_ids", get(get_event_ids))
        .route("/events/search", get(search_events))
        .route("/events/summary", get(get_events_summary))
        .route("/events/{p1}", get(get_event).delete(delete_event))
        .route("/events/{p1}/sub_label", post(set_sub_label))
        .route(
            "/events/{p1}/recognized_license_plate",
            post(set_recognized_license_plate),
        )
        .route("/events/{p1}/attributes", post(set_attributes))
        .route("/events/{p1}/description", post(set_description))
        .route(
            "/events/{p1}/description/regenerate",
            put(regenerate_description),
        )
        .route("/description/generate", post(generate_description))
        .route("/events/{p1}/{label}/create", post(create_manual_event))
        .route("/events/{p1}/end", put(end_manual_event))
        .route("/trigger/embedding", post(create_trigger_embedding))
        .route(
            "/trigger/embedding/{camera_name}/{name}",
            put(update_trigger_embedding).delete(delete_trigger_embedding),
        )
        .route("/triggers/status/{camera_name}", get(get_triggers_status))
}

#[derive(Deserialize)]
struct EventsQuery {
    #[serde(default = "default_all")]
    camera: String,
    #[serde(default = "default_all")]
    cameras: String,
    #[serde(default = "default_all")]
    label: String,
    #[serde(default = "default_all")]
    labels: String,
    #[serde(default = "default_all")]
    sub_label: String,
    #[serde(default = "default_all")]
    sub_labels: String,
    #[serde(default = "default_all")]
    attributes: String,
    #[serde(default = "default_all")]
    zone: String,
    #[serde(default = "default_all")]
    zones: String,
    #[serde(default = "default_event_limit")]
    limit: i64,
    #[serde(default)]
    offset: i64,
    after: Option<f64>,
    before: Option<f64>,
    #[serde(default = "default_time_range")]
    time_range: String,
    #[serde(default = "default_utc")]
    timezone: String,
    has_clip: Option<i64>,
    has_snapshot: Option<i64>,
    in_progress: Option<i64>,
    #[serde(default = "default_one")]
    include_thumbnails: i64,
    min_score: Option<f64>,
    max_score: Option<f64>,
    min_speed: Option<f64>,
    max_speed: Option<f64>,
    min_length: Option<f64>,
    max_length: Option<f64>,
    #[serde(default = "default_all")]
    recognized_license_plate: String,
    event_id: Option<String>,
    sort: Option<String>,
}

fn default_all() -> String {
    "all".to_string()
}

fn default_event_limit() -> i64 {
    100
}

fn default_time_range() -> String {
    "00:00,24:00".to_string()
}

fn default_utc() -> String {
    "UTC".to_string()
}

fn default_one() -> i64 {
    1
}

fn parse_json_col(raw: Option<String>, fallback: Value) -> Value {
    raw.and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or(fallback)
}

fn parse_csv(raw: &str) -> Vec<String> {
    percent_decode_str(raw)
        .decode_utf8_lossy()
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect()
}

fn in_time_range(ts: f64, range: &str, tz: &jiff::tz::TimeZone) -> bool {
    if range == "00:00,24:00" || range.is_empty() {
        return true;
    }
    let Some((start_s, end_s)) = range.split_once(',') else {
        return true;
    };
    let parse_hm = |s: &str| -> Option<u32> {
        let (h, m) = s.trim().split_once(':')?;
        let hh: u32 = h.parse().ok()?;
        let mm: u32 = m.parse().ok()?;
        Some(hh * 60 + mm)
    };
    let (Some(start_m), Some(end_m)) = (parse_hm(start_s), parse_hm(end_s)) else {
        return true;
    };
    let Ok(jt) = jiff::Timestamp::from_second(ts as i64) else {
        return true;
    };
    let zdt = jt.to_zoned_datetime(tz.clone());
    let cur = (zdt.hour() as u32) * 60 + (zdt.minute() as u32);
    if start_m <= end_m {
        cur >= start_m && cur <= end_m
    } else {
        // Overnight wrap, e.g. 22:00,06:00
        cur >= start_m || cur <= end_m
    }
}

fn row_to_event_json(r: &rusqlite::Row<'_>, include_thumb: bool) -> rusqlite::Result<Value> {
    let zones_str: Option<String> = r.get(3)?;
    let box_str: Option<String> = r.get(11)?;
    let data_str: Option<String> = r.get(12)?;
    let mut obj = Map::new();
    obj.insert("id".to_string(), json!(r.get::<_, String>(0)?));
    obj.insert("camera".to_string(), json!(r.get::<_, String>(1)?));
    obj.insert("label".to_string(), json!(r.get::<_, String>(2)?));
    obj.insert("zones".to_string(), parse_json_col(zones_str, json!([])));
    obj.insert("start_time".to_string(), json!(r.get::<_, f64>(4)?));
    obj.insert("end_time".to_string(), json!(r.get::<_, Option<f64>>(5)?));
    obj.insert("has_clip".to_string(), json!(r.get::<_, i64>(6)? != 0));
    obj.insert("has_snapshot".to_string(), json!(r.get::<_, i64>(7)? != 0));
    obj.insert(
        "sub_label".to_string(),
        json!(r.get::<_, Option<String>>(8)?),
    );
    obj.insert("top_score".to_string(), json!(r.get::<_, Option<f64>>(9)?));
    obj.insert(
        "false_positive".to_string(),
        json!(r.get::<_, Option<i64>>(10)?.map(|v| v != 0)),
    );
    obj.insert("box".to_string(), parse_json_col(box_str, Value::Null));
    obj.insert("data".to_string(), parse_json_col(data_str, json!({})));
    if include_thumb {
        obj.insert(
            "thumbnail".to_string(),
            json!(r.get::<_, Option<String>>(13)?),
        );
    }
    Ok(Value::Object(obj))
}

#[allow(clippy::too_many_arguments)]
fn matches_post_filters(
    ev: &Value,
    sub_labels: Option<&[String]>,
    attributes: Option<&[String]>,
    zones: Option<&[String]>,
    plates: Option<&[String]>,
    time_range: &str,
    tz: &jiff::tz::TimeZone,
) -> bool {
    if let Some(subs) = sub_labels {
        let ev_sub = ev.get("sub_label").and_then(|v| v.as_str());
        let matched = subs.iter().any(|s| {
            if s == "None" {
                ev_sub.is_none()
            } else if let Some(actual) = ev_sub {
                actual.eq_ignore_ascii_case(s)
                    || actual
                        .split(',')
                        .any(|part| part.trim().eq_ignore_ascii_case(s))
            } else {
                false
            }
        });
        if !matched {
            return false;
        }
    }

    if let Some(attrs) = attributes {
        let data_s = ev.get("data").map(|v| v.to_string()).unwrap_or_default();
        let matched = attrs.iter().any(|a| data_s.contains(a));
        if !matched {
            return false;
        }
    }

    if let Some(zs) = zones {
        let ev_zones: Vec<&str> = ev
            .get("zones")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str()).collect())
            .unwrap_or_default();
        let matched = zs.iter().any(|z| {
            if z == "None" {
                ev_zones.is_empty()
            } else {
                ev_zones.contains(&z.as_str())
            }
        });
        if !matched {
            return false;
        }
    }

    if let Some(ps) = plates {
        let plate = ev
            .get("data")
            .and_then(|d| d.get("recognized_license_plate"))
            .and_then(|v| v.as_str());
        let matched = ps.iter().any(|p| {
            if p == "None" {
                plate.is_none()
            } else if let Some(actual) = plate {
                if p.starts_with('^') || p.contains(['.', '[', ']', '?', '+', '*']) {
                    Regex::new(p).map(|re| re.is_match(actual)).unwrap_or(false)
                } else {
                    actual == p
                }
            } else {
                false
            }
        });
        if !matched {
            return false;
        }
    }

    if let Some(st) = ev.get("start_time").and_then(|v| v.as_f64())
        && !in_time_range(st, time_range, tz)
    {
        return false;
    }

    true
}

async fn get_events(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Query(q): Query<EventsQuery>,
) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let cfg = state.cfg();
    let allowed = get_allowed_cameras_for_filter(&headers, &cfg);
    let cam_raw = if q.cameras != "all" {
        &q.cameras
    } else {
        &q.camera
    };
    let cams: Vec<String> = if cam_raw == "all" {
        allowed
    } else {
        let req: HashSet<String> = parse_csv(cam_raw).into_iter().collect();
        allowed.into_iter().filter(|c| req.contains(c)).collect()
    };
    if cams.is_empty() {
        return Json(Vec::<Value>::new()).into_response();
    }

    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    let lbl_raw = if q.labels != "all" {
        &q.labels
    } else {
        &q.label
    };
    let labels_filter = if lbl_raw == "all" {
        None
    } else {
        Some(parse_csv(lbl_raw))
    };
    let sub_raw = if q.sub_labels != "all" {
        &q.sub_labels
    } else {
        &q.sub_label
    };
    let sub_filter = if sub_raw == "all" {
        None
    } else {
        Some(parse_csv(sub_raw))
    };
    let attr_filter = if q.attributes == "all" {
        None
    } else {
        Some(parse_csv(&q.attributes))
    };
    let zone_raw = if q.zones != "all" { &q.zones } else { &q.zone };
    let zone_filter = if zone_raw == "all" {
        None
    } else {
        Some(parse_csv(zone_raw))
    };
    let plate_filter = if q.recognized_license_plate == "all" {
        None
    } else {
        Some(parse_csv(&q.recognized_license_plate))
    };

    let order = match q.sort.as_deref() {
        Some("score_asc") => "COALESCE(json_extract(data, '$.score'), top_score, 0) ASC, id ASC",
        Some("score_desc") => "COALESCE(json_extract(data, '$.score'), top_score, 0) DESC, id DESC",
        Some("speed_asc") => {
            "COALESCE(json_extract(data, '$.average_estimated_speed'), 0) ASC, id ASC"
        }
        Some("speed_desc") => {
            "COALESCE(json_extract(data, '$.average_estimated_speed'), 0) DESC, id DESC"
        }
        Some("date_asc") => "start_time ASC",
        _ => "start_time DESC",
    };

    let include_thumb = q.include_thumbnails != 0;
    let tz = resolve_timezone(&q.timezone);
    let need_post_filter = sub_filter.is_some()
        || attr_filter.is_some()
        || zone_filter.is_some()
        || plate_filter.is_some()
        || (q.time_range != "00:00,24:00" && !q.time_range.is_empty());

    let res = db.query(|conn| {
        let mut clauses = Vec::new();
        let mut vals: Vec<rusqlite::types::Value> = Vec::new();

        let ph = vec!["?"; cams.len()].join(",");
        clauses.push(format!("camera IN ({ph})"));
        for c in &cams {
            vals.push(rusqlite::types::Value::Text(c.clone()));
        }
        if let Some(ref lbls) = labels_filter
            && !lbls.is_empty()
        {
            let lph = vec!["?"; lbls.len()].join(",");
            clauses.push(format!("label IN ({lph})"));
            for l in lbls {
                vals.push(rusqlite::types::Value::Text(l.clone()));
            }
        }
        if let Some(after) = q.after {
            clauses.push("start_time >= ?".to_string());
            vals.push(rusqlite::types::Value::Real(after));
        }
        if let Some(before) = q.before {
            clauses.push("start_time <= ?".to_string());
            vals.push(rusqlite::types::Value::Real(before));
        }
        if let Some(hc) = q.has_clip {
            clauses.push("has_clip = ?".to_string());
            vals.push(rusqlite::types::Value::Integer(if hc != 0 { 1 } else { 0 }));
        }
        if let Some(hs) = q.has_snapshot {
            clauses.push("has_snapshot = ?".to_string());
            vals.push(rusqlite::types::Value::Integer(if hs != 0 { 1 } else { 0 }));
        }
        if let Some(ip) = q.in_progress {
            if ip != 0 {
                clauses.push("end_time IS NULL".to_string());
            } else {
                clauses.push("end_time IS NOT NULL".to_string());
            }
        }
        if let Some(ms) = q.min_score {
            clauses.push("COALESCE(json_extract(data, '$.score'), top_score, 0) >= ?".to_string());
            vals.push(rusqlite::types::Value::Real(ms));
        }
        if let Some(ms) = q.max_score {
            clauses.push("COALESCE(json_extract(data, '$.score'), top_score, 0) <= ?".to_string());
            vals.push(rusqlite::types::Value::Real(ms));
        }
        if let Some(sp) = q.min_speed {
            clauses.push(
                "COALESCE(json_extract(data, '$.average_estimated_speed'), 0) >= ?".to_string(),
            );
            vals.push(rusqlite::types::Value::Real(sp));
        }
        if let Some(sp) = q.max_speed {
            clauses.push(
                "COALESCE(json_extract(data, '$.average_estimated_speed'), 0) <= ?".to_string(),
            );
            vals.push(rusqlite::types::Value::Real(sp));
        }
        if let Some(ml) = q.min_length {
            clauses.push("(end_time IS NOT NULL AND (end_time - start_time) >= ?)".to_string());
            vals.push(rusqlite::types::Value::Real(ml));
        }
        if let Some(ml) = q.max_length {
            clauses.push("(end_time IS NOT NULL AND (end_time - start_time) <= ?)".to_string());
            vals.push(rusqlite::types::Value::Real(ml));
        }
        if let Some(ref eid) = q.event_id {
            clauses.push("id = ?".to_string());
            vals.push(rusqlite::types::Value::Text(eid.clone()));
        }

        let thumb_col = if include_thumb { ", thumbnail" } else { "" };
        let limit_sql = if need_post_filter {
            String::new()
        } else {
            vals.push(rusqlite::types::Value::Integer(q.limit.max(0)));
            vals.push(rusqlite::types::Value::Integer(q.offset.max(0)));
            " LIMIT ? OFFSET ?".to_string()
        };

        let sql = format!(
            "SELECT id, camera, label, zones, start_time, end_time, has_clip, has_snapshot,
                    sub_label, top_score, false_positive, box, data{thumb_col}
             FROM event
             WHERE {}
             ORDER BY {order}{limit_sql}",
            clauses.join(" AND ")
        );
        let mut stmt = conn.prepare(&sql)?;
        let mapped = stmt.query_map(rusqlite::params_from_iter(vals), |r| {
            row_to_event_json(r, include_thumb)
        })?;

        let mut out = Vec::new();
        let mut skipped = 0i64;
        let offset = q.offset.max(0);
        let limit = q.limit.max(0);

        for ev in mapped.flatten() {
            if need_post_filter
                && !matches_post_filters(
                    &ev,
                    sub_filter.as_deref(),
                    attr_filter.as_deref(),
                    zone_filter.as_deref(),
                    plate_filter.as_deref(),
                    &q.time_range,
                    &tz,
                )
            {
                continue;
            }
            if need_post_filter {
                if skipped < offset {
                    skipped += 1;
                    continue;
                }
                if out.len() as i64 >= limit {
                    break;
                }
            }
            out.push(ev);
        }
        Ok(out)
    });

    Json(res.unwrap_or_default()).into_response()
}

#[derive(Deserialize)]
struct ExploreQuery {
    #[serde(default = "default_explore_limit")]
    limit: i64,
}

fn default_explore_limit() -> i64 {
    10
}

fn trim_explore_data(data: &Value) -> Value {
    const KEYS: &[&str] = &[
        "box",
        "region",
        "score",
        "top_score",
        "attributes",
        "type",
        "max_severity",
        "average_estimated_speed",
        "velocity_angle",
        "recognized_license_plate",
        "description",
    ];
    let mut out = Map::new();
    if let Some(obj) = data.as_object() {
        for k in KEYS {
            if let Some(v) = obj.get(*k) {
                out.insert((*k).to_string(), v.clone());
            }
        }
    }
    Value::Object(out)
}

async fn get_events_explore(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Query(q): Query<ExploreQuery>,
) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let cfg = state.cfg();
    let allowed = get_allowed_cameras_for_filter(&headers, &cfg);
    if allowed.is_empty() {
        return Json(Vec::<Value>::new()).into_response();
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    let rows = db
        .query(|conn| {
            let ph = vec!["?"; allowed.len()].join(",");
            let params_vec: Vec<&dyn rusqlite::ToSql> =
                allowed.iter().map(|s| s as &dyn rusqlite::ToSql).collect();

            let count_sql =
                format!("SELECT label, COUNT(*) FROM event WHERE camera IN ({ph}) GROUP BY label");
            let mut cstmt = conn.prepare(&count_sql)?;
            let counts: HashMap<String, i64> = cstmt
                .query_map(rusqlite::params_from_iter(params_vec.clone()), |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?))
                })?
                .flatten()
                .collect();

            let mut out = Vec::new();
            let lim = q.limit.max(1);
            for (label, cnt) in &counts {
                let mut vals: Vec<rusqlite::types::Value> = allowed
                    .iter()
                    .map(|c| rusqlite::types::Value::Text(c.clone()))
                    .collect();
                vals.push(rusqlite::types::Value::Text(label.clone()));
                vals.push(rusqlite::types::Value::Integer(lim));
                let sql = format!(
                    "SELECT id, camera, label, zones, start_time, end_time, has_clip, has_snapshot,
                            sub_label, top_score, false_positive, box, data
                     FROM event
                     WHERE camera IN ({ph}) AND label = ?
                     ORDER BY start_time DESC
                     LIMIT ?"
                );
                let mut stmt = conn.prepare(&sql)?;
                let items = stmt.query_map(rusqlite::params_from_iter(vals), |r| {
                    row_to_event_json(r, false)
                })?;
                for mut item in items.flatten() {
                    if let Some(obj) = item.as_object_mut() {
                        let trimmed = trim_explore_data(&obj["data"]);
                        obj.insert("data".to_string(), trimmed);
                        obj.insert("event_count".to_string(), json!(*cnt));
                    }
                    out.push(item);
                }
            }

            out.sort_by(|a, b| {
                let ac = a.get("event_count").and_then(|v| v.as_i64()).unwrap_or(0);
                let bc = b.get("event_count").and_then(|v| v.as_i64()).unwrap_or(0);
                bc.cmp(&ac).then_with(|| {
                    let at = a.get("start_time").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    let bt = b.get("start_time").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    bt.partial_cmp(&at).unwrap_or(std::cmp::Ordering::Equal)
                })
            });
            Ok(out)
        })
        .unwrap_or_default();

    Json(rows).into_response()
}

#[derive(Deserialize)]
struct EventIdsQuery {
    ids: String,
}

async fn get_event_ids(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Query(q): Query<EventIdsQuery>,
) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let ids = parse_csv(&q.ids);
    if ids.is_empty() {
        return json_error(StatusCode::BAD_REQUEST, "Valid list of ids must be sent");
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    let cfg = state.cfg();

    let rows = db
        .query(|conn| {
            let ph = vec!["?"; ids.len()].join(",");
            let sql = format!(
                "SELECT id, camera, label, zones, start_time, end_time, has_clip, has_snapshot,
                        sub_label, top_score, false_positive, box, data, thumbnail
                 FROM event WHERE id IN ({ph})"
            );
            let mut stmt = conn.prepare(&sql)?;
            let pv: Vec<&dyn rusqlite::ToSql> =
                ids.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
            let mapped = stmt.query_map(rusqlite::params_from_iter(pv), |r| {
                row_to_event_json(r, true)
            })?;
            Ok(mapped.filter_map(|r| r.ok()).collect::<Vec<_>>())
        })
        .unwrap_or_default();

    if rows.is_empty() {
        return json_error(StatusCode::BAD_REQUEST, "Events not found");
    }
    for ev in &rows {
        if let Some(cam) = ev.get("camera").and_then(|v| v.as_str())
            && let Err(resp) = require_camera_access(&headers, &cfg, cam)
        {
            return resp;
        }
    }
    Json(rows).into_response()
}

#[derive(Deserialize)]
struct EventsSearchQuery {
    query: Option<String>,
    event_id: Option<String>,
    #[serde(default = "default_search_type")]
    search_type: String,
    #[serde(default = "default_one")]
    include_thumbnails: i64,
    #[serde(default = "default_search_limit")]
    limit: i64,
    #[serde(default)]
    offset: i64,
    #[serde(default = "default_all")]
    cameras: String,
    #[serde(default = "default_all")]
    labels: String,
    #[serde(default = "default_all")]
    sub_labels: String,
    #[serde(default = "default_all")]
    attributes: String,
    #[serde(default = "default_all")]
    zones: String,
    #[serde(default = "default_all")]
    recognized_license_plate: String,
    after: Option<f64>,
    before: Option<f64>,
    #[serde(default = "default_time_range")]
    time_range: String,
    #[serde(default = "default_utc")]
    timezone: String,
    has_clip: Option<bool>,
    has_snapshot: Option<bool>,
    min_score: Option<f64>,
    max_score: Option<f64>,
    min_speed: Option<f64>,
    max_speed: Option<f64>,
    sort: Option<String>,
}

fn default_search_type() -> String {
    "thumbnail".to_string()
}

fn default_search_limit() -> i64 {
    50
}

async fn search_events(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Query(q): Query<EventsSearchQuery>,
) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let cfg = state.cfg();
    if !cfg.semantic_search_enabled {
        return json_error(StatusCode::BAD_REQUEST, "Semantic search is not enabled.");
    }
    if q.query.is_none() && q.event_id.is_none() {
        return json_error(
            StatusCode::BAD_REQUEST,
            "Either query or event_id must be provided.",
        );
    }

    let allowed = get_allowed_cameras_for_filter(&headers, &cfg);
    let cams: HashSet<String> = if q.cameras == "all" {
        allowed.into_iter().collect()
    } else {
        let req: HashSet<String> = parse_csv(&q.cameras).into_iter().collect();
        allowed.into_iter().filter(|c| req.contains(c)).collect()
    };
    if cams.is_empty() {
        return Json(Vec::<Value>::new()).into_response();
    }

    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    if let Some(ref eid) = q.event_id {
        let cam: Option<String> = db
            .query(|conn| {
                conn.query_row(
                    "SELECT camera FROM event WHERE id = ?1",
                    params![eid],
                    |r| r.get(0),
                )
                .ok()
                .map_or(Ok(None), |c| Ok(Some(c)))
            })
            .ok()
            .flatten();
        let Some(cam) = cam else {
            return json_error(StatusCode::NOT_FOUND, "Event not found");
        };
        if let Err(resp) = require_camera_access(&headers, &cfg, &cam) {
            return resp;
        }
    }

    let types: Vec<String> = parse_csv(&q.search_type);
    let emb = state.embeddings.clone();
    let query_str = q.query.clone();
    let event_id_str = q.event_id.clone();

    let hits: Vec<(String, f64, String)> = tokio::task::spawn_blocking(move || {
        let mut results: HashMap<String, (f64, String)> = HashMap::new();
        let search_thumbs = types.iter().any(|t| t == "thumbnail" || t == "similarity");
        let search_descs = types.iter().any(|t| t == "description");

        if search_thumbs {
            let payload = if let Some(ref eid) = event_id_str {
                json!({ "event_id": eid })
            } else {
                json!(query_str.as_deref().unwrap_or(""))
            };
            if let Ok(Value::Array(arr)) = emb.request("search_thumbnail", payload) {
                for item in arr {
                    if let Some(pair) = item.as_array()
                        && pair.len() >= 2
                        && let (Some(id), Some(dist)) = (pair[0].as_str(), pair[1].as_f64())
                    {
                        results
                            .entry(id.to_string())
                            .and_modify(|e| {
                                if dist < e.0 {
                                    *e = (dist, "thumbnail".to_string());
                                }
                            })
                            .or_insert((dist, "thumbnail".to_string()));
                    }
                }
            }
        }
        if search_descs
            && let Some(ref qtxt) = query_str
            && let Ok(Value::Array(arr)) = emb.request("search_description", json!(qtxt))
        {
            for item in arr {
                if let Some(pair) = item.as_array()
                    && pair.len() >= 2
                    && let (Some(id), Some(dist)) = (pair[0].as_str(), pair[1].as_f64())
                {
                    results
                        .entry(id.to_string())
                        .and_modify(|e| {
                            if dist < e.0 {
                                *e = (dist, "description".to_string());
                            }
                        })
                        .or_insert((dist, "description".to_string()));
                }
            }
        }
        results
            .into_iter()
            .map(|(id, (dist, src))| (id, dist, src))
            .collect()
    })
    .await
    .unwrap_or_default();

    if hits.is_empty() {
        return Json(Vec::<Value>::new()).into_response();
    }

    let hit_map: HashMap<String, (f64, String)> = hits
        .iter()
        .map(|(id, d, s)| (id.clone(), (*d, s.clone())))
        .collect();
    let hit_ids: Vec<String> = hit_map.keys().cloned().collect();
    let include_thumb = q.include_thumbnails != 0;

    let labels_filter = if q.labels == "all" {
        None
    } else {
        Some(parse_csv(&q.labels))
    };
    let sub_filter = if q.sub_labels == "all" {
        None
    } else {
        Some(parse_csv(&q.sub_labels))
    };
    let attr_filter = if q.attributes == "all" {
        None
    } else {
        Some(parse_csv(&q.attributes))
    };
    let zone_filter = if q.zones == "all" {
        None
    } else {
        Some(parse_csv(&q.zones))
    };
    let plate_filter = if q.recognized_license_plate == "all" {
        None
    } else {
        Some(parse_csv(&q.recognized_license_plate))
    };
    let tz = resolve_timezone(&q.timezone);

    let mut out = db
        .query(|conn| {
            let ph = vec!["?"; hit_ids.len()].join(",");
            let thumb_col = if include_thumb { ", thumbnail" } else { "" };
            let sql = format!(
                "SELECT id, camera, label, zones, start_time, end_time, has_clip, has_snapshot,
                        sub_label, top_score, false_positive, box, data{thumb_col}
                 FROM event WHERE id IN ({ph})"
            );
            let mut stmt = conn.prepare(&sql)?;
            let pv: Vec<&dyn rusqlite::ToSql> =
                hit_ids.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
            let rows = stmt.query_map(rusqlite::params_from_iter(pv), |r| {
                row_to_event_json(r, include_thumb)
            })?;

            let mut matched = Vec::new();
            for mut ev in rows.flatten() {
                let cam = ev.get("camera").and_then(|v| v.as_str()).unwrap_or("");
                if !cams.contains(cam) {
                    continue;
                }
                if let Some(ref lf) = labels_filter {
                    let lbl = ev.get("label").and_then(|v| v.as_str()).unwrap_or("");
                    if !lf.iter().any(|x| x == lbl) {
                        continue;
                    }
                }
                let st = ev.get("start_time").and_then(|v| v.as_f64()).unwrap_or(0.0);
                if q.after.is_some_and(|a| st < a) || q.before.is_some_and(|b| st > b) {
                    continue;
                }
                if q.has_clip
                    .is_some_and(|hc| ev.get("has_clip").and_then(|v| v.as_bool()) != Some(hc))
                {
                    continue;
                }
                if q.has_snapshot
                    .is_some_and(|hs| ev.get("has_snapshot").and_then(|v| v.as_bool()) != Some(hs))
                {
                    continue;
                }
                let score = ev
                    .get("data")
                    .and_then(|d| d.get("score"))
                    .and_then(|v| v.as_f64())
                    .or_else(|| ev.get("top_score").and_then(|v| v.as_f64()))
                    .unwrap_or(0.0);
                if q.min_score.is_some_and(|ms| score < ms)
                    || q.max_score.is_some_and(|ms| score > ms)
                {
                    continue;
                }
                let speed = ev
                    .get("data")
                    .and_then(|d| d.get("average_estimated_speed"))
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                if q.min_speed.is_some_and(|ms| speed < ms)
                    || q.max_speed.is_some_and(|ms| speed > ms)
                {
                    continue;
                }
                if !matches_post_filters(
                    &ev,
                    sub_filter.as_deref(),
                    attr_filter.as_deref(),
                    zone_filter.as_deref(),
                    plate_filter.as_deref(),
                    &q.time_range,
                    &tz,
                ) {
                    continue;
                }
                let eid = ev
                    .get("id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                if let Some((dist, src)) = hit_map.get(&eid)
                    && let Some(obj) = ev.as_object_mut()
                {
                    let trimmed = trim_explore_data(&obj["data"]);
                    obj.insert("data".to_string(), trimmed);
                    obj.insert("search_distance".to_string(), json!(*dist));
                    obj.insert("search_source".to_string(), json!(src));
                    obj.insert("thumb_path".to_string(), Value::Null);
                }
                matched.push(ev);
            }
            Ok(matched)
        })
        .unwrap_or_default();

    match q.sort.as_deref() {
        Some("date_asc") => out.sort_by(|a, b| {
            let at = a["start_time"].as_f64().unwrap_or(0.0);
            let bt = b["start_time"].as_f64().unwrap_or(0.0);
            at.partial_cmp(&bt).unwrap_or(std::cmp::Ordering::Equal)
        }),
        Some("date_desc") => out.sort_by(|a, b| {
            let at = a["start_time"].as_f64().unwrap_or(0.0);
            let bt = b["start_time"].as_f64().unwrap_or(0.0);
            bt.partial_cmp(&at).unwrap_or(std::cmp::Ordering::Equal)
        }),
        Some("score_asc") => out.sort_by(|a, b| {
            let av = a["top_score"].as_f64().unwrap_or(0.0);
            let bv = b["top_score"].as_f64().unwrap_or(0.0);
            av.partial_cmp(&bv).unwrap_or(std::cmp::Ordering::Equal)
        }),
        Some("score_desc") => out.sort_by(|a, b| {
            let av = a["top_score"].as_f64().unwrap_or(0.0);
            let bv = b["top_score"].as_f64().unwrap_or(0.0);
            bv.partial_cmp(&av).unwrap_or(std::cmp::Ordering::Equal)
        }),
        _ => out.sort_by(|a, b| {
            let av = a["search_distance"].as_f64().unwrap_or(f64::MAX);
            let bv = b["search_distance"].as_f64().unwrap_or(f64::MAX);
            av.partial_cmp(&bv).unwrap_or(std::cmp::Ordering::Equal)
        }),
    }

    let start = q.offset.max(0) as usize;
    let lim = q.limit.max(0) as usize;
    let paged: Vec<Value> = out.into_iter().skip(start).take(lim).collect();
    Json(paged).into_response()
}

#[derive(Deserialize)]
struct EventsSummaryQuery {
    #[serde(default = "default_utc")]
    timezone: String,
    has_clip: Option<i64>,
    has_snapshot: Option<i64>,
}

async fn get_events_summary(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Query(q): Query<EventsSummaryQuery>,
) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let cfg = state.cfg();
    let allowed = get_allowed_cameras_for_filter(&headers, &cfg);
    if allowed.is_empty() {
        return Json(Vec::<Value>::new()).into_response();
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    let rows = db
        .query(|conn| {
            let mut clauses = Vec::new();
            let mut vals: Vec<rusqlite::types::Value> = Vec::new();
            let ph = vec!["?"; allowed.len()].join(",");
            clauses.push(format!("camera IN ({ph})"));
            for c in &allowed {
                vals.push(rusqlite::types::Value::Text(c.clone()));
            }
            if let Some(hc) = q.has_clip {
                clauses.push("has_clip = ?".to_string());
                vals.push(rusqlite::types::Value::Integer(if hc != 0 { 1 } else { 0 }));
            }
            if let Some(hs) = q.has_snapshot {
                clauses.push("has_snapshot = ?".to_string());
                vals.push(rusqlite::types::Value::Integer(if hs != 0 { 1 } else { 0 }));
            }
            let sql = format!(
                "SELECT camera, label, sub_label, data, start_time, zones FROM event WHERE {}",
                clauses.join(" AND ")
            );
            let mut stmt = conn.prepare(&sql)?;
            let mapped = stmt.query_map(rusqlite::params_from_iter(vals), |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, Option<String>>(2)?,
                    r.get::<_, Option<String>>(3)?,
                    r.get::<_, f64>(4)?,
                    r.get::<_, Option<String>>(5)?,
                ))
            })?;
            Ok(mapped.filter_map(|r| r.ok()).collect::<Vec<_>>())
        })
        .unwrap_or_default();

    let tz = resolve_timezone(&q.timezone);
    type SummaryKey = (
        String,
        String,
        String,
        Option<String>,
        Option<String>,
        Option<String>,
    );
    let mut grouped: BTreeMap<SummaryKey, i64> = BTreeMap::new();

    for (camera, label, sub_label, data_str, start_time, zones_str) in rows {
        let day = jiff::Timestamp::from_second(start_time as i64)
            .map(|jt| {
                jt.to_zoned_datetime(tz.clone())
                    .strftime("%Y-%m-%d")
                    .to_string()
            })
            .unwrap_or_else(|_| "1970-01-01".to_string());
        *grouped
            .entry((day, camera, label, sub_label, data_str, zones_str))
            .or_insert(0) += 1;
    }

    let out: Vec<Value> = grouped
        .into_iter()
        .map(
            |((day, camera, label, sub_label, data_str, zones_str), count)| {
                json!({
                    "camera": camera,
                    "label": label,
                    "sub_label": sub_label,
                    "data": parse_json_col(data_str, json!({})),
                    "day": day,
                    "zones": parse_json_col(zones_str, json!([])),
                    "count": count,
                })
            },
        )
        .collect();

    Json(out).into_response()
}

async fn get_event(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(event_id): AxumPath<String>,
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
                "SELECT id, camera, label, zones, start_time, end_time, has_clip, has_snapshot,
                        sub_label, top_score, false_positive, box, data, thumbnail
                 FROM event WHERE id = ?1",
                params![event_id],
                |r| row_to_event_json(r, true),
            )
            .ok()
            .map_or(Ok(None), |v| Ok(Some(v)))
        })
        .ok()
        .flatten();

    let Some(ev) = found else {
        return (StatusCode::NOT_FOUND, Json("Event not found")).into_response();
    };
    let cfg = state.cfg();
    if let Some(cam) = ev.get("camera").and_then(|v| v.as_str())
        && let Err(resp) = require_camera_access(&headers, &cfg, cam)
    {
        return resp;
    }
    Json(ev).into_response()
}

#[derive(Deserialize)]
struct SubLabelBody {
    #[serde(rename = "subLabel")]
    sub_label: String,
    #[serde(rename = "subLabelScore")]
    sub_label_score: Option<f64>,
    camera: Option<String>,
}

async fn set_sub_label(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(event_id): AxumPath<String>,
    Json(body): Json<SubLabelBody>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if body.sub_label.len() > 100 {
        return json_error(StatusCode::BAD_REQUEST, "subLabel exceeds 100 characters");
    }
    if let Some(s) = body.sub_label_score
        && (!(0.0..=1.0).contains(&s) || s <= 0.0)
    {
        return json_error(StatusCode::BAD_REQUEST, "subLabelScore must be in (0, 1]");
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    let existing_cam: Option<String> = db
        .query(|conn| {
            conn.query_row(
                "SELECT camera FROM event WHERE id = ?1",
                params![event_id],
                |r| r.get(0),
            )
            .ok()
            .map_or(Ok(None), |c| Ok(Some(c)))
        })
        .ok()
        .flatten();

    if let Some(ref cam) = existing_cam {
        if let Err(resp) = require_camera_access(&headers, &cfg, cam) {
            return resp;
        }
    } else if body.camera.is_none() {
        return json_error(
            StatusCode::NOT_FOUND,
            format!("Event {event_id} not found."),
        );
    }

    let new_sub: Option<String> = if body.sub_label.is_empty() {
        None
    } else {
        Some(body.sub_label)
    };

    let _ = db.query(|conn| {
        if let Ok(data_str) = conn.query_row(
            "SELECT data FROM event WHERE id = ?1",
            params![event_id],
            |r| r.get::<_, String>(0),
        ) {
            let mut data: Value = serde_json::from_str(&data_str).unwrap_or_else(|_| json!({}));
            if let Some(obj) = data.as_object_mut() {
                if let Some(score) = body.sub_label_score {
                    obj.insert("sub_label_score".to_string(), json!(score));
                } else if new_sub.is_none() {
                    obj.remove("sub_label_score");
                }
            }
            conn.execute(
                "UPDATE event SET sub_label = ?1, data = ?2 WHERE id = ?3",
                params![new_sub, data.to_string(), event_id],
            )?;
        }
        Ok(())
    });

    state.dispatcher.publish(
        "event_metadata/sub_label",
        json!([event_id, new_sub, body.sub_label_score]),
        false,
        false,
        false,
    );

    json_ok(format!("Event {event_id} sub label set"))
}

#[derive(Deserialize)]
struct LprBody {
    #[serde(rename = "recognizedLicensePlate")]
    recognized_license_plate: String,
    #[serde(rename = "recognizedLicensePlateScore")]
    recognized_license_plate_score: Option<f64>,
}

async fn set_recognized_license_plate(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(event_id): AxumPath<String>,
    Json(body): Json<LprBody>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if body.recognized_license_plate.len() > 100 {
        return json_error(
            StatusCode::BAD_REQUEST,
            "License plate exceeds 100 characters",
        );
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    let found = db
        .query(|conn| {
            conn.query_row(
                "SELECT camera, data FROM event WHERE id = ?1",
                params![event_id],
                |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)),
            )
            .ok()
            .map_or(Ok(None), |v| Ok(Some(v)))
        })
        .ok()
        .flatten();

    let Some((cam, data_str)) = found else {
        return json_error(
            StatusCode::NOT_FOUND,
            format!("Event {event_id} not found."),
        );
    };
    if let Err(resp) = require_camera_access(&headers, &cfg, &cam) {
        return resp;
    }

    let plate: Option<String> = if body.recognized_license_plate.is_empty() {
        None
    } else {
        Some(body.recognized_license_plate)
    };
    let mut data: Value = serde_json::from_str(&data_str).unwrap_or_else(|_| json!({}));
    if let Some(obj) = data.as_object_mut() {
        if let Some(ref p) = plate {
            obj.insert("recognized_license_plate".to_string(), json!(p));
            if let Some(s) = body.recognized_license_plate_score {
                obj.insert("recognized_license_plate_score".to_string(), json!(s));
            }
        } else {
            obj.remove("recognized_license_plate");
            obj.remove("recognized_license_plate_score");
        }
    }
    let _ = db.query(|conn| {
        conn.execute(
            "UPDATE event SET data = ?1 WHERE id = ?2",
            params![data.to_string(), event_id],
        )?;
        Ok(())
    });

    state.dispatcher.publish(
        "event_metadata/attribute",
        json!([
            event_id,
            "recognized_license_plate",
            plate,
            body.recognized_license_plate_score
        ]),
        false,
        false,
        false,
    );

    json_ok(format!("Event {event_id} recognized license plate updated"))
}

#[derive(Deserialize)]
struct AttributesBody {
    #[serde(default)]
    attributes: Vec<String>,
}

async fn set_attributes(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(event_id): AxumPath<String>,
    Json(body): Json<AttributesBody>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    let found = db
        .query(|conn| {
            conn.query_row(
                "SELECT camera, label, data FROM event WHERE id = ?1",
                params![event_id],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                    ))
                },
            )
            .ok()
            .map_or(Ok(None), |v| Ok(Some(v)))
        })
        .ok()
        .flatten();

    let Some((cam, label, data_str)) = found else {
        return json_error(
            StatusCode::NOT_FOUND,
            format!("Event {event_id} not found."),
        );
    };
    if let Err(resp) = require_camera_access(&headers, &cfg, &cam) {
        return resp;
    }

    let mut applied = Vec::new();
    let mut data: Value = serde_json::from_str(&data_str).unwrap_or_else(|_| json!({}));

    for (model_key, model_cfg) in &cfg.custom_classifications {
        if !model_cfg.objects.is_empty() && !model_cfg.objects.iter().any(|o| o == &label) {
            continue;
        }
        let ds_dir = cfg.clips_dir.join(model_key).join("dataset");
        let categories: HashSet<String> = std::fs::read_dir(&ds_dir)
            .ok()
            .map(|rd| {
                rd.flatten()
                    .filter(|e| e.file_type().map(|t| t.is_dir()).unwrap_or(false))
                    .filter_map(|e| e.file_name().to_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();

        for attr in &body.attributes {
            if categories.contains(attr) {
                applied.push(json!({
                    "model": model_key,
                    "label": attr,
                    "score": 1.0,
                }));
                if let Some(obj) = data.as_object_mut() {
                    obj.insert(model_key.clone(), json!(attr));
                }
                state.dispatcher.publish(
                    "event_metadata/attribute",
                    json!([event_id, model_key, attr, 1.0]),
                    false,
                    false,
                    false,
                );
            }
        }
    }

    if !body.attributes.is_empty() && applied.is_empty() {
        return json_error(
            StatusCode::BAD_REQUEST,
            "No matching attributes found for this object type.",
        );
    }

    let _ = db.query(|conn| {
        conn.execute(
            "UPDATE event SET data = ?1 WHERE id = ?2",
            params![data.to_string(), event_id],
        )?;
        Ok(())
    });

    Json(json!({
        "success": true,
        "message": format!("Updated {} attribute(s)", applied.len()),
        "applied": applied,
    }))
    .into_response()
}

#[derive(Deserialize)]
struct DescriptionBody {
    description: Option<String>,
}

async fn set_description(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(event_id): AxumPath<String>,
    Json(body): Json<DescriptionBody>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    let found = db
        .query(|conn| {
            conn.query_row(
                "SELECT camera, data FROM event WHERE id = ?1",
                params![event_id],
                |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)),
            )
            .ok()
            .map_or(Ok(None), |v| Ok(Some(v)))
        })
        .ok()
        .flatten();

    let Some((cam, data_str)) = found else {
        return json_error(
            StatusCode::NOT_FOUND,
            format!("Event {event_id} not found."),
        );
    };
    if let Err(resp) = require_camera_access(&headers, &cfg, &cam) {
        return resp;
    }

    let mut data: Value = serde_json::from_str(&data_str).unwrap_or_else(|_| json!({}));
    if let Some(obj) = data.as_object_mut() {
        match body.description.as_deref().filter(|s| !s.is_empty()) {
            Some(desc) => {
                obj.insert("description".to_string(), json!(desc));
            }
            None => {
                obj.remove("description");
            }
        }
    }
    let _ = db.query(|conn| {
        conn.execute(
            "UPDATE event SET data = ?1 WHERE id = ?2",
            params![data.to_string(), event_id],
        )?;
        Ok(())
    });

    if cfg.semantic_search_enabled {
        if let Some(desc) = body.description.filter(|s| !s.is_empty()) {
            let emb = state.embeddings.clone();
            let eid = event_id.clone();
            let _ = tokio::task::spawn_blocking(move || {
                emb.request(
                    "embed_description",
                    json!({ "id": eid, "description": desc }),
                )
            })
            .await;
        } else {
            db.delete_embeddings("vec_descriptions", std::slice::from_ref(&event_id));
        }
    }

    json_ok(format!("Event {event_id} description updated"))
}

#[derive(Deserialize)]
struct RegenerateQuery {
    #[serde(default = "default_thumbnails")]
    source: String,
    #[serde(default)]
    force: bool,
}

fn default_thumbnails() -> String {
    "thumbnails".to_string()
}

async fn regenerate_description(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(event_id): AxumPath<String>,
    Query(q): Query<RegenerateQuery>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    let cam = db
        .query(|conn| {
            conn.query_row(
                "SELECT camera FROM event WHERE id = ?1",
                params![event_id],
                |r| r.get::<_, String>(0),
            )
            .ok()
            .map_or(Ok(None), |c| Ok(Some(c)))
        })
        .ok()
        .flatten();

    let Some(cam) = cam else {
        return json_error(
            StatusCode::NOT_FOUND,
            format!("Event {event_id} not found."),
        );
    };
    if let Err(resp) = require_camera_access(&headers, &cfg, &cam) {
        return resp;
    }
    let genai_on = cfg
        .cameras
        .get(&cam)
        .map(|c| c.object_genai_enabled)
        .unwrap_or(false);
    if !genai_on && !q.force {
        return json_error(
            StatusCode::BAD_REQUEST,
            "GenAI is not enabled for this camera.",
        );
    }

    state.dispatcher.publish(
        "event_metadata/regenerate_description",
        json!([event_id, q.source, q.force]),
        false,
        false,
        false,
    );
    json_ok(format!(
        "Event {event_id} description regeneration requested"
    ))
}

async fn generate_description(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(body): Json<DescriptionBody>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let desc = body.description.unwrap_or_default();
    let emb = state.embeddings.clone();
    let _ =
        tokio::task::spawn_blocking(move || emb.request("embed_description", json!(desc))).await;
    json_ok("Description embedding generated")
}

fn delete_event_from_db_and_disk(
    db: &crate::db::CoreDb,
    clips_dir: &std::path::Path,
    thumb_dir: &std::path::Path,
    event_id: &str,
    camera: &str,
) {
    for suffix in [".jpg", "-clean.png", "-clean.webp"] {
        let p = clips_dir.join(format!("{camera}-{event_id}{suffix}"));
        let _ = std::fs::remove_file(p);
    }
    let thumb = thumb_dir.join(camera).join(format!("{event_id}.webp"));
    let _ = std::fs::remove_file(thumb);

    let ids = [event_id.to_string()];
    db.delete_embeddings("vec_thumbnails", &ids);
    db.delete_embeddings("vec_descriptions", &ids);
    let _ = db.query(|conn| {
        conn.execute(
            "DELETE FROM timeline WHERE source_id = ?1",
            params![event_id],
        )?;
        conn.execute("DELETE FROM event WHERE id = ?1", params![event_id])?;
        Ok(())
    });
}

async fn delete_event(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(event_id): AxumPath<String>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    let cam = db
        .query(|conn| {
            conn.query_row(
                "SELECT camera FROM event WHERE id = ?1",
                params![event_id],
                |r| r.get::<_, String>(0),
            )
            .ok()
            .map_or(Ok(None), |c| Ok(Some(c)))
        })
        .ok()
        .flatten();

    let Some(cam) = cam else {
        return json_error(StatusCode::NOT_FOUND, format!("Event {event_id} not found"));
    };
    if let Err(resp) = require_camera_access(&headers, &cfg, &cam) {
        return resp;
    }

    delete_event_from_db_and_disk(&db, &cfg.clips_dir, &cfg.thumb_dir, &event_id, &cam);
    json_ok(format!("Event {event_id} deleted"))
}

#[derive(Deserialize)]
struct EventsDeleteBody {
    event_ids: Vec<String>,
}

async fn delete_events_bulk(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(body): Json<EventsDeleteBody>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if body.event_ids.is_empty() {
        return json_error(StatusCode::NOT_FOUND, "No event IDs provided.");
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    let mut deleted = Vec::new();
    let mut not_found = Vec::new();

    for eid in &body.event_ids {
        let cam = db
            .query(|conn| {
                conn.query_row(
                    "SELECT camera FROM event WHERE id = ?1",
                    params![eid],
                    |r| r.get::<_, String>(0),
                )
                .ok()
                .map_or(Ok(None), |c| Ok(Some(c)))
            })
            .ok()
            .flatten();
        let Some(cam) = cam else {
            not_found.push(eid.clone());
            continue;
        };
        if let Err(resp) = require_camera_access(&headers, &cfg, &cam) {
            return resp;
        }
        delete_event_from_db_and_disk(&db, &cfg.clips_dir, &cfg.thumb_dir, eid, &cam);
        deleted.push(eid.clone());
    }

    Json(json!({
        "success": true,
        "deleted_events": deleted,
        "not_found_events": not_found,
    }))
    .into_response()
}

#[derive(Deserialize, Default)]
struct ManualEventCreateBody {
    sub_label: Option<String>,
    score: Option<f64>,
    duration: Option<i64>,
    include_recording: Option<bool>,
    draw: Option<Value>,
    pre_capture: Option<i64>,
}

async fn create_manual_event(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath((camera_name, label)): AxumPath<(String, String)>,
    body: Option<Json<ManualEventCreateBody>>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if !cfg.cameras.contains_key(&camera_name) || label.trim().is_empty() {
        return json_error(StatusCode::NOT_FOUND, "Invalid camera or label");
    }
    let b = body.map(|j| j.0).unwrap_or_default();
    let now = now_ts();
    let event_id = format!("{now:.6}-{}", random_hex(3));
    let payload = json!({
        "event_id": event_id,
        "camera": camera_name,
        "label": label,
        "sub_label": b.sub_label,
        "score": b.score.unwrap_or(0.0),
        "duration": b.duration.unwrap_or(30),
        "include_recording": b.include_recording.unwrap_or(true),
        "draw": b.draw.unwrap_or_else(|| json!({})),
        "pre_capture": b.pre_capture,
        "start_time": now,
    });
    state.dispatcher.publish(
        "event_metadata/manual_event_create",
        payload,
        false,
        false,
        false,
    );

    Json(json!({
        "success": true,
        "message": "Successfully created event.",
        "event_id": event_id,
    }))
    .into_response()
}

#[derive(Deserialize, Default)]
struct ManualEventEndBody {
    end_time: Option<f64>,
}

async fn end_manual_event(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(event_id): AxumPath<String>,
    body: Option<Json<ManualEventEndBody>>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    let found = db
        .query(|conn| {
            conn.query_row(
                "SELECT camera, start_time FROM event WHERE id = ?1",
                params![event_id],
                |r| Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?)),
            )
            .ok()
            .map_or(Ok(None), |v| Ok(Some(v)))
        })
        .ok()
        .flatten();

    let Some((cam, start_time)) = found else {
        return json_error(StatusCode::NOT_FOUND, format!("Event {event_id} not found"));
    };
    if let Err(resp) = require_camera_access(&headers, &cfg, &cam) {
        return resp;
    }
    let end_time = body.and_then(|j| j.0.end_time).unwrap_or_else(now_ts);
    if end_time < start_time {
        return json_error(StatusCode::BAD_REQUEST, "end_time must be >= start_time");
    }

    state.dispatcher.publish(
        "event_metadata/manual_event_end",
        json!([event_id, end_time]),
        false,
        false,
        false,
    );
    json_ok("Event successfully ended.")
}

#[derive(Deserialize)]
struct TriggerCreateQuery {
    camera_name: String,
    name: String,
}

#[derive(Deserialize)]
struct TriggerEmbeddingBody {
    #[serde(rename = "type")]
    trigger_type: String,
    data: String,
    #[serde(default = "default_threshold")]
    threshold: f64,
}

fn default_threshold() -> f64 {
    0.5
}

fn serialize_f32_embedding(val: &Value) -> Option<Vec<u8>> {
    let arr = val.as_array()?;
    let mut bytes = Vec::with_capacity(arr.len() * 4);
    for v in arr {
        let f = v.as_f64()? as f32;
        bytes.extend_from_slice(&f.to_le_bytes());
    }
    Some(bytes)
}

async fn create_trigger_embedding(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Query(q): Query<TriggerCreateQuery>,
    Json(body): Json<TriggerEmbeddingBody>,
) -> Response {
    upsert_trigger_inner(state, headers, q.camera_name, q.name, body, false).await
}

async fn update_trigger_embedding(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath((camera_name, name)): AxumPath<(String, String)>,
    Json(body): Json<TriggerEmbeddingBody>,
) -> Response {
    upsert_trigger_inner(state, headers, camera_name, name, body, true).await
}

async fn upsert_trigger_inner(
    state: ApiState,
    headers: HeaderMap,
    camera_name: String,
    name: String,
    body: TriggerEmbeddingBody,
    is_update: bool,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if !matches!(body.trigger_type.as_str(), "description" | "thumbnail") {
        return json_error(StatusCode::BAD_REQUEST, "Invalid trigger type");
    }
    if !(0.0..=1.0).contains(&body.threshold) {
        return json_error(StatusCode::BAD_REQUEST, "Threshold must be between 0 and 1");
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    let emb = state.embeddings.clone();
    let ttype = body.trigger_type.clone();
    let tdata = body.data.clone();
    let emb_bytes = tokio::task::spawn_blocking(move || {
        let topic = if ttype == "description" {
            "embed_description"
        } else {
            "embed_thumbnail"
        };
        emb.request(topic, json!(tdata))
            .ok()
            .and_then(|v| serialize_f32_embedding(&v))
            .unwrap_or_default()
    })
    .await
    .unwrap_or_default();

    let row = crate::db::embeddings::TriggerRow {
        camera: camera_name.clone(),
        name: name.clone(),
        trigger_type: body.trigger_type.clone(),
        model: "jinav1".to_string(),
        data: body.data.clone(),
        threshold: body.threshold,
        embedding: if emb_bytes.is_empty() {
            None
        } else {
            Some(emb_bytes)
        },
        triggering_event_id: None,
        last_triggered: None,
    };

    let res = if is_update {
        db.update_trigger(&row)
    } else {
        db.insert_trigger(&row)
    };

    match res {
        Ok(_) => json_ok(format!("Trigger {name} saved")),
        Err(e) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Trigger error: {e}"),
        ),
    }
}

async fn delete_trigger_embedding(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath((camera_name, name)): AxumPath<(String, String)>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    let old_data: Option<String> = db
        .query(|conn| {
            conn.query_row(
                "SELECT data FROM trigger WHERE camera = ?1 AND name = ?2",
                params![camera_name, name],
                |r| r.get(0),
            )
            .ok()
            .map_or(Ok(None), |d| Ok(Some(d)))
        })
        .ok()
        .flatten();

    if old_data.is_none() {
        return json_error(
            StatusCode::UNAUTHORIZED,
            format!("Trigger {name} not deleted"),
        );
    }

    match db.delete_triggers(&camera_name, std::slice::from_ref(&name)) {
        Ok(()) => {
            if let Some(d) = old_data {
                let p = cfg.trigger_dir.join(&camera_name).join(format!("{d}.webp"));
                let _ = std::fs::remove_file(p);
            }
            json_ok(format!("Trigger {name} deleted"))
        }
        Err(e) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Trigger error: {e}"),
        ),
    }
}

async fn get_triggers_status(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(camera_name): AxumPath<String>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    let map = db
        .query(|conn| {
            let mut stmt = conn.prepare(
                "SELECT name, last_triggered, triggering_event_id FROM trigger WHERE camera = ?1",
            )?;
            let mut out = Map::new();
            let rows = stmt.query_map(params![camera_name], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, Option<f64>>(1)?,
                    r.get::<_, Option<String>>(2)?,
                ))
            })?;
            for (name, last, eid) in rows.flatten() {
                out.insert(
                    name,
                    json!({
                        "last_triggered": last,
                        "triggering_event_id": eid,
                    }),
                );
            }
            Ok(out)
        })
        .unwrap_or_default();

    if map.is_empty() {
        return json_error(StatusCode::NOT_FOUND, "No triggers found for camera");
    }
    Json(json!({ "success": true, "triggers": Value::Object(map) })).into_response()
}
