//! Review segment endpoints (`frigate/api/review.py`, 11 routes).

use std::collections::{BTreeMap, HashMap, HashSet};

use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post, put};
use axum::{Json, Router};
use rusqlite::params;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::app::resolve_timezone;
use super::auth::{
    get_allowed_cameras_for_filter, get_current_user, require_authenticated, require_camera_access,
    require_full_camera_access, require_role,
};
use super::state::{ApiState, json_error, json_ok, now_ts};

pub fn router() -> Router<ApiState> {
    Router::new()
        .route("/review", get(get_review))
        .route("/review_ids", get(get_review_ids))
        .route("/review/summary", get(get_review_summary))
        .route("/reviews/viewed", post(set_multiple_reviewed))
        .route("/reviews/delete", post(delete_reviews))
        .route("/review/activity/motion", get(get_review_activity_motion))
        .route("/review/event/{event_id}", get(get_review_by_event))
        .route("/review/{review_id}", get(get_review_by_id))
        .route(
            "/review/{review_id}/regenerate_description",
            put(regenerate_review_description),
        )
        .route("/review/{review_id}/viewed", delete(set_not_viewed))
        .route(
            "/review/summarize/start/{start_ts}/end/{end_ts}",
            post(summarize_review),
        )
}

#[derive(Deserialize)]
struct ReviewQuery {
    #[serde(default = "default_all")]
    cameras: String,
    #[serde(default = "default_all")]
    labels: String,
    #[serde(default = "default_all")]
    zones: String,
    reviewed: Option<i64>,
    limit: Option<i64>,
    severity: Option<String>,
    before: Option<f64>,
    after: Option<f64>,
    sort: Option<String>,
}

fn default_all() -> String {
    "all".to_string()
}

fn default_utc() -> String {
    "UTC".to_string()
}

fn parse_review_data(raw: &str) -> Value {
    serde_json::from_str(raw).unwrap_or_else(|_| json!({}))
}

fn review_matches_labels(data: &Value, wanted: &HashSet<String>) -> bool {
    if let Some(objs) = data.get("objects").and_then(|v| v.as_array()) {
        for o in objs {
            if let Some(s) = o.as_str() {
                let base = s.strip_suffix("-verified").unwrap_or(s);
                if wanted.contains(s) || wanted.contains(base) {
                    return true;
                }
            }
        }
    }
    if let Some(audio) = data.get("audio").and_then(|v| v.as_array()) {
        for a in audio {
            if let Some(s) = a.as_str()
                && wanted.contains(s)
            {
                return true;
            }
        }
    }
    false
}

fn review_matches_zones(data: &Value, wanted: &HashSet<String>) -> bool {
    if let Some(zones) = data.get("zones").and_then(|v| v.as_array()) {
        for z in zones {
            if let Some(s) = z.as_str()
                && wanted.contains(s)
            {
                return true;
            }
        }
    }
    false
}

async fn get_review(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Query(q): Query<ReviewQuery>,
) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let (username, _role) = match get_current_user(&headers) {
        Ok(u) => u,
        Err(r) => return r,
    };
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

    let now = now_ts();
    let before = q.before.unwrap_or(now);
    let after = q.after.unwrap_or_else(|| {
        if q.before.is_some() {
            0.0
        } else {
            now - 86400.0
        }
    });

    let label_filter: Option<HashSet<String>> = if q.labels == "all" {
        None
    } else {
        Some(
            q.labels
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect(),
        )
    };
    let zone_filter: Option<HashSet<String>> = if q.zones == "all" {
        None
    } else {
        Some(
            q.zones
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect(),
        )
    };

    let order = if q.sort.as_deref() == Some("date_asc") {
        "r.start_time ASC"
    } else {
        "r.start_time DESC"
    };

    let rows = db
        .query(|conn| {
            let mut clauses = Vec::new();
            let mut vals: Vec<rusqlite::types::Value> = Vec::new();

            // Parameter ?1 is username for LEFT JOIN
            vals.push(rusqlite::types::Value::Text(username.clone()));

            let cam_ph = vec!["?"; cams.len()].join(",");
            clauses.push(format!("r.camera IN ({cam_ph})"));
            for c in &cams {
                vals.push(rusqlite::types::Value::Text(c.clone()));
            }
            clauses.push("r.start_time >= ?".to_string());
            vals.push(rusqlite::types::Value::Real(after));
            clauses.push("r.start_time <= ?".to_string());
            vals.push(rusqlite::types::Value::Real(before));

            if let Some(ref sev) = q.severity {
                clauses.push("r.severity = ?".to_string());
                vals.push(rusqlite::types::Value::Text(sev.clone()));
            }
            if let Some(rev) = q.reviewed {
                if rev == 0 {
                    clauses.push(
                        "(u.has_been_reviewed IS NULL OR u.has_been_reviewed = 0)".to_string(),
                    );
                } else {
                    clauses.push("u.has_been_reviewed = 1".to_string());
                }
            }

            let sql = format!(
                "SELECT r.id, r.camera, r.start_time, r.end_time, r.severity, r.thumb_path, r.data,
                        COALESCE(u.has_been_reviewed, 0)
                 FROM reviewsegment r
                 LEFT OUTER JOIN userreviewstatus u
                   ON u.review_segment_id = r.id AND u.user_id = ?
                 WHERE {}
                 ORDER BY {order}",
                clauses.join(" AND ")
            );
            let mut stmt = conn.prepare(&sql)?;
            let mapped = stmt.query_map(rusqlite::params_from_iter(vals), |r| {
                let data_str: String = r.get(6)?;
                let data_val = parse_review_data(&data_str);
                let reviewed_i: i64 = r.get(7)?;
                Ok(json!({
                    "id": r.get::<_, String>(0)?,
                    "camera": r.get::<_, String>(1)?,
                    "start_time": r.get::<_, f64>(2)?,
                    "end_time": r.get::<_, Option<f64>>(3)?,
                    "severity": r.get::<_, String>(4)?,
                    "thumb_path": r.get::<_, String>(5)?,
                    "data": data_val,
                    "has_been_reviewed": reviewed_i != 0,
                }))
            })?;

            let mut out = Vec::new();
            for item in mapped.flatten() {
                if let Some(ref lf) = label_filter
                    && !review_matches_labels(&item["data"], lf)
                {
                    continue;
                }
                if let Some(ref zf) = zone_filter
                    && !review_matches_zones(&item["data"], zf)
                {
                    continue;
                }
                out.push(item);
                if let Some(lim) = q.limit
                    && out.len() as i64 >= lim.max(0)
                {
                    break;
                }
            }
            Ok(out)
        })
        .unwrap_or_default();

    Json(rows).into_response()
}

#[derive(Deserialize)]
struct ReviewIdsQuery {
    ids: String,
}

async fn get_review_ids(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Query(q): Query<ReviewIdsQuery>,
) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let ids: Vec<String> = q
        .ids
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect();
    if ids.is_empty() {
        return json_error(StatusCode::BAD_REQUEST, "Valid list of ids must be sent");
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    let cfg = state.cfg();

    let found = db
        .query(|conn| {
            let ph = vec!["?"; ids.len()].join(",");
            let sql = format!(
                "SELECT id, camera, start_time, end_time, severity, thumb_path, data
                 FROM reviewsegment WHERE id IN ({ph})"
            );
            let mut stmt = conn.prepare(&sql)?;
            let params_vec: Vec<&dyn rusqlite::ToSql> =
                ids.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
            let rows = stmt.query_map(rusqlite::params_from_iter(params_vec), |r| {
                let id: String = r.get(0)?;
                let cam: String = r.get(1)?;
                let data_str: String = r.get(6)?;
                Ok((
                    id.clone(),
                    cam.clone(),
                    json!({
                        "id": id,
                        "camera": cam,
                        "start_time": r.get::<_, f64>(2)?,
                        "end_time": r.get::<_, Option<f64>>(3)?,
                        "severity": r.get::<_, String>(4)?,
                        "thumb_path": r.get::<_, String>(5)?,
                        "data": parse_review_data(&data_str),
                    }),
                ))
            })?;
            let mut map = HashMap::new();
            for (id, cam, val) in rows.flatten() {
                map.insert(id, (cam, val));
            }
            Ok(map)
        })
        .unwrap_or_default();

    let mut out = Vec::with_capacity(ids.len());
    for id in &ids {
        let Some((cam, val)) = found.get(id) else {
            return json_error(StatusCode::NOT_FOUND, format!("Review {id} not found"));
        };
        if let Err(resp) = require_camera_access(&headers, &cfg, cam) {
            return resp;
        }
        out.push(val.clone());
    }
    Json(out).into_response()
}

#[derive(Deserialize)]
struct ReviewSummaryQuery {
    #[serde(default = "default_all")]
    cameras: String,
    #[serde(default = "default_all")]
    labels: String,
    #[serde(default = "default_all")]
    zones: String,
    #[serde(default = "default_utc")]
    timezone: String,
}

#[derive(Default)]
struct DayCounts {
    reviewed_alert: i64,
    reviewed_detection: i64,
    total_alert: i64,
    total_detection: i64,
}

async fn get_review_summary(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Query(q): Query<ReviewSummaryQuery>,
) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let (username, _role) = match get_current_user(&headers) {
        Ok(u) => u,
        Err(r) => return r,
    };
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
        return Json(json!({})).into_response();
    }

    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    let label_filter: Option<HashSet<String>> = if q.labels == "all" {
        None
    } else {
        Some(
            q.labels
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect(),
        )
    };
    let zone_filter: Option<HashSet<String>> = if q.zones == "all" {
        None
    } else {
        Some(
            q.zones
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect(),
        )
    };

    let rows = db
        .query(|conn| {
            let cam_ph = vec!["?"; cams.len()].join(",");
            let mut vals: Vec<rusqlite::types::Value> =
                vec![rusqlite::types::Value::Text(username.clone())];
            for c in &cams {
                vals.push(rusqlite::types::Value::Text(c.clone()));
            }
            let sql = format!(
                "SELECT r.start_time, r.severity, r.data, COALESCE(u.has_been_reviewed, 0)
                 FROM reviewsegment r
                 LEFT OUTER JOIN userreviewstatus u
                   ON u.review_segment_id = r.id AND u.user_id = ?
                 WHERE r.camera IN ({cam_ph})"
            );
            let mut stmt = conn.prepare(&sql)?;
            let mapped = stmt.query_map(rusqlite::params_from_iter(vals), |r| {
                let data_str: String = r.get(2)?;
                Ok((
                    r.get::<_, f64>(0)?,
                    r.get::<_, String>(1)?,
                    parse_review_data(&data_str),
                    r.get::<_, i64>(3)? != 0,
                ))
            })?;
            Ok(mapped.filter_map(|r| r.ok()).collect::<Vec<_>>())
        })
        .unwrap_or_default();

    let tz = resolve_timezone(&q.timezone);
    let last_24h_cutoff = now_ts() - 86400.0;
    let mut last_24 = DayCounts::default();
    let mut days: BTreeMap<String, DayCounts> = BTreeMap::new();

    for (start_time, severity, data, reviewed) in rows {
        // Last 24h honors labels + zones
        if start_time >= last_24h_cutoff {
            let lbl_ok = label_filter
                .as_ref()
                .is_none_or(|lf| review_matches_labels(&data, lf));
            let zone_ok = zone_filter
                .as_ref()
                .is_none_or(|zf| review_matches_zones(&data, zf));
            if lbl_ok && zone_ok {
                if severity == "alert" {
                    last_24.total_alert += 1;
                    if reviewed {
                        last_24.reviewed_alert += 1;
                    }
                } else {
                    last_24.total_detection += 1;
                    if reviewed {
                        last_24.reviewed_detection += 1;
                    }
                }
            }
        }

        // Daily summary filters by objects label (if set)
        let day_lbl_ok = label_filter.as_ref().is_none_or(|lf| {
            data.get("objects")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter().any(|o| {
                        o.as_str().is_some_and(|s| {
                            let base = s.strip_suffix("-verified").unwrap_or(s);
                            lf.contains(s) || lf.contains(base)
                        })
                    })
                })
                .unwrap_or(false)
        });
        if !day_lbl_ok {
            continue;
        }

        if let Ok(jt) = jiff::Timestamp::from_second(start_time as i64) {
            let day = jt
                .to_zoned_datetime(tz.clone())
                .strftime("%Y-%m-%d")
                .to_string();
            let entry = days.entry(day).or_default();
            if severity == "alert" {
                entry.total_alert += 1;
                if reviewed {
                    entry.reviewed_alert += 1;
                }
            } else {
                entry.total_detection += 1;
                if reviewed {
                    entry.reviewed_detection += 1;
                }
            }
        }
    }

    let mut out = Map::new();
    out.insert(
        "last24Hours".to_string(),
        json!({
            "reviewed_alert": last_24.reviewed_alert,
            "reviewed_detection": last_24.reviewed_detection,
            "total_alert": last_24.total_alert,
            "total_detection": last_24.total_detection,
        }),
    );
    for (day, c) in days {
        out.insert(
            day.clone(),
            json!({
                "day": day,
                "reviewed_alert": c.reviewed_alert,
                "reviewed_detection": c.reviewed_detection,
                "total_alert": c.total_alert,
                "total_detection": c.total_detection,
            }),
        );
    }

    Json(Value::Object(out)).into_response()
}

#[derive(Deserialize)]
struct ReviewModifyMultipleBody {
    ids: Vec<String>,
    #[serde(default = "default_true")]
    reviewed: bool,
}

fn default_true() -> bool {
    true
}

async fn set_multiple_reviewed(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(body): Json<ReviewModifyMultipleBody>,
) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let (username, _role) = match get_current_user(&headers) {
        Ok(u) => u,
        Err(r) => return r,
    };
    if body.ids.is_empty() || body.ids.iter().any(|s| s.is_empty()) {
        return json_error(StatusCode::BAD_REQUEST, "Invalid review ids");
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    let cfg = state.cfg();

    let found: Vec<(String, String)> = db
        .query(|conn| {
            let ph = vec!["?"; body.ids.len()].join(",");
            let sql = format!("SELECT id, camera FROM reviewsegment WHERE id IN ({ph})");
            let mut stmt = conn.prepare(&sql)?;
            let params_vec: Vec<&dyn rusqlite::ToSql> =
                body.ids.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
            let rows = stmt.query_map(rusqlite::params_from_iter(params_vec), |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })?;
            Ok(rows.filter_map(|r| r.ok()).collect())
        })
        .unwrap_or_default();

    for (_id, cam) in &found {
        if let Err(resp) = require_camera_access(&headers, &cfg, cam) {
            return resp;
        }
    }

    let rev_val: i64 = if body.reviewed { 1 } else { 0 };
    let _ = db.query(|conn| {
        for (id, _) in &found {
            conn.execute(
                "INSERT INTO userreviewstatus (user_id, review_segment_id, has_been_reviewed)
                 VALUES (?1, ?2, ?3)
                 ON CONFLICT(user_id, review_segment_id) DO UPDATE SET has_been_reviewed = excluded.has_been_reviewed",
                params![username, id, rev_val],
            )?;
        }
        Ok(())
    });

    if body.reviewed {
        json_ok("Marked multiple items as reviewed")
    } else {
        json_ok("Marked multiple items as unreviewed")
    }
}

async fn delete_reviews(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(body): Json<ReviewModifyMultipleBody>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if body.ids.is_empty() {
        return json_ok("Deleted review items.");
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    let segments: Vec<(String, String, f64, Option<f64>)> = db
        .query(|conn| {
            let ph = vec!["?"; body.ids.len()].join(",");
            let sql = format!(
                "SELECT id, camera, start_time, end_time FROM reviewsegment WHERE id IN ({ph})"
            );
            let mut stmt = conn.prepare(&sql)?;
            let params_vec: Vec<&dyn rusqlite::ToSql> =
                body.ids.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
            let rows = stmt.query_map(rusqlite::params_from_iter(params_vec), |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, f64>(2)?,
                    r.get::<_, Option<f64>>(3)?,
                ))
            })?;
            Ok(rows.filter_map(|r| r.ok()).collect())
        })
        .unwrap_or_default();

    let mut recording_paths = Vec::new();
    let mut recording_ids = Vec::new();

    for (_id, cam, start, end_opt) in &segments {
        let end = end_opt.unwrap_or_else(now_ts);
        if let Ok(recs) = db.query(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, path FROM recordings
                 WHERE camera = ?1
                   AND ((start_time BETWEEN ?2 AND ?3)
                        OR (end_time BETWEEN ?2 AND ?3)
                        OR (start_time <= ?2 AND end_time >= ?3))",
            )?;
            let rows = stmt.query_map(params![cam, start, end], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })?;
            Ok(rows.filter_map(|r| r.ok()).collect::<Vec<_>>())
        }) {
            for (rid, rpath) in recs {
                recording_ids.push(rid);
                recording_paths.push(rpath);
            }
        }
    }

    for p in recording_paths {
        let _ = std::fs::remove_file(&p);
    }

    let _ = db.query(|conn| {
        if !recording_ids.is_empty() {
            for chunk in recording_ids.chunks(500) {
                let ph = vec!["?"; chunk.len()].join(",");
                let sql = format!("DELETE FROM recordings WHERE id IN ({ph})");
                let pv: Vec<&dyn rusqlite::ToSql> =
                    chunk.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
                conn.execute(&sql, rusqlite::params_from_iter(pv))?;
            }
        }
        let ph = vec!["?"; body.ids.len()].join(",");
        let pv: Vec<&dyn rusqlite::ToSql> =
            body.ids.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
        conn.execute(
            &format!("DELETE FROM userreviewstatus WHERE review_segment_id IN ({ph})"),
            rusqlite::params_from_iter(pv.clone()),
        )?;
        conn.execute(
            &format!("DELETE FROM reviewsegment WHERE id IN ({ph})"),
            rusqlite::params_from_iter(pv),
        )?;
        Ok(())
    });

    json_ok("Deleted review items.")
}

#[derive(Deserialize)]
struct ActivityMotionQuery {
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

async fn get_review_activity_motion(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Query(q): Query<ActivityMotionQuery>,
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

    let now = now_ts();
    let before = q.before.unwrap_or(now);
    let after = q.after.unwrap_or(now - 3600.0);
    let scale = q.scale.max(1);

    let raw = db
        .query(|conn| {
            let ph = vec!["?"; cams.len()].join(",");
            let mut vals: Vec<rusqlite::types::Value> = cams
                .iter()
                .map(|c| rusqlite::types::Value::Text(c.clone()))
                .collect();
            vals.push(rusqlite::types::Value::Real(after));
            vals.push(rusqlite::types::Value::Real(before));
            let sql = format!(
                "SELECT camera, start_time, end_time, motion
                 FROM recordings
                 WHERE camera IN ({ph})
                   AND stream_type = 'main'
                   AND motion > 0
                   AND start_time >= ?
                   AND start_time <= ?
                 ORDER BY start_time ASC"
            );
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt.query_map(rusqlite::params_from_iter(vals), |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, f64>(1)?,
                    r.get::<_, f64>(2)?,
                    r.get::<_, i64>(3)?,
                ))
            })?;
            Ok(rows.filter_map(|r| r.ok()).collect::<Vec<_>>())
        })
        .unwrap_or_default();

    // Resample motion counts into scale-second buckets per camera
    let mut buckets: BTreeMap<(i64, String), f64> = BTreeMap::new();
    for (cam, start, _end, motion) in raw {
        let bucket = ((start as i64) / scale) * scale;
        *buckets.entry((bucket, cam)).or_insert(0.0) += motion as f64;
    }

    let out: Vec<Value> = buckets
        .into_iter()
        .map(|((ts, cam), motion)| {
            json!({
                "start_time": ts,
                "motion": motion,
                "camera": cam,
            })
        })
        .collect();

    Json(out).into_response()
}

async fn get_review_by_event(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(event_id): AxumPath<String>,
) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let cfg = state.cfg();
    let allowed = get_allowed_cameras_for_filter(&headers, &cfg);
    if allowed.is_empty() {
        return json_error(StatusCode::NOT_FOUND, "Review item not found");
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    let needle = format!("\"{event_id}\"");
    let found = db
        .query(|conn| {
            let ph = vec!["?"; allowed.len()].join(",");
            let mut vals: Vec<rusqlite::types::Value> = allowed
                .iter()
                .map(|c| rusqlite::types::Value::Text(c.clone()))
                .collect();
            vals.push(rusqlite::types::Value::Text(needle));
            let sql = format!(
                "SELECT id, camera, start_time, end_time, severity, thumb_path, data
                 FROM reviewsegment
                 WHERE camera IN ({ph})
                   AND instr(json_extract(data, '$.detections'), ?) > 0
                 LIMIT 1"
            );
            conn.query_row(&sql, rusqlite::params_from_iter(vals), |r| {
                let data_str: String = r.get(6)?;
                Ok(json!({
                    "id": r.get::<_, String>(0)?,
                    "camera": r.get::<_, String>(1)?,
                    "start_time": r.get::<_, f64>(2)?,
                    "end_time": r.get::<_, Option<f64>>(3)?,
                    "severity": r.get::<_, String>(4)?,
                    "thumb_path": r.get::<_, String>(5)?,
                    "data": parse_review_data(&data_str),
                }))
            })
            .ok()
            .map_or(Ok(None), |v| Ok(Some(v)))
        })
        .ok()
        .flatten();

    match found {
        Some(v) => Json(v).into_response(),
        None => json_error(StatusCode::NOT_FOUND, "Review item not found"),
    }
}

async fn get_review_by_id(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(review_id): AxumPath<String>,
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
                "SELECT id, camera, start_time, end_time, severity, thumb_path, data
                 FROM reviewsegment WHERE id = ?1",
                params![review_id],
                |r| {
                    let cam: String = r.get(1)?;
                    let data_str: String = r.get(6)?;
                    Ok((
                        cam.clone(),
                        json!({
                            "id": r.get::<_, String>(0)?,
                            "camera": cam,
                            "start_time": r.get::<_, f64>(2)?,
                            "end_time": r.get::<_, Option<f64>>(3)?,
                            "severity": r.get::<_, String>(4)?,
                            "thumb_path": r.get::<_, String>(5)?,
                            "data": parse_review_data(&data_str),
                        }),
                    ))
                },
            )
            .ok()
            .map_or(Ok(None), |v| Ok(Some(v)))
        })
        .ok()
        .flatten();

    let Some((cam, val)) = found else {
        return json_error(StatusCode::NOT_FOUND, "Review item not found");
    };
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(&headers, &cfg, &cam) {
        return resp;
    }
    Json(val).into_response()
}

async fn regenerate_review_description(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(review_id): AxumPath<String>,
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
                "SELECT camera, end_time FROM reviewsegment WHERE id = ?1",
                params![review_id],
                |r| Ok((r.get::<_, String>(0)?, r.get::<_, Option<f64>>(1)?)),
            )
            .ok()
            .map_or(Ok(None), |v| Ok(Some(v)))
        })
        .ok()
        .flatten();

    let Some((cam, end_time)) = found else {
        return json_error(StatusCode::NOT_FOUND, "Review item not found");
    };
    if let Err(resp) = require_camera_access(&headers, &cfg, &cam) {
        return resp;
    }
    if end_time.is_none() {
        return json_error(StatusCode::BAD_REQUEST, "Review item has not ended yet");
    }
    if !cfg
        .cameras
        .get(&cam)
        .map(|c| c.review_genai_enabled)
        .unwrap_or(false)
    {
        return json_error(
            StatusCode::BAD_REQUEST,
            "GenAI review descriptions are not enabled for this camera",
        );
    }

    let emb = state.embeddings.clone();
    let rid = review_id.clone();
    let _ = tokio::task::spawn_blocking(move || {
        emb.request("regenerate_review_description", json!(rid))
    })
    .await;

    (
        StatusCode::ACCEPTED,
        Json(json!({
            "success": true,
            "message": format!("Review {review_id} description generation has been requested"),
        })),
    )
        .into_response()
}

async fn set_not_viewed(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(review_id): AxumPath<String>,
) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let (username, _role) = match get_current_user(&headers) {
        Ok(u) => u,
        Err(r) => return r,
    };
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    let cam = db
        .query(|conn| {
            conn.query_row(
                "SELECT camera FROM reviewsegment WHERE id = ?1",
                params![review_id],
                |r| r.get::<_, String>(0),
            )
            .ok()
            .map_or(Ok(None), |v| Ok(Some(v)))
        })
        .ok()
        .flatten();

    let Some(cam) = cam else {
        return json_error(StatusCode::NOT_FOUND, "Review item not found");
    };
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(&headers, &cfg, &cam) {
        return resp;
    }

    let _ = db.query(|conn| {
        conn.execute(
            "DELETE FROM userreviewstatus WHERE user_id = ?1 AND review_segment_id = ?2",
            params![username, review_id],
        )?;
        Ok(())
    });

    json_ok(format!("Set Review {review_id} as not viewed"))
}

async fn summarize_review(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath((start_ts, end_ts)): AxumPath<(f64, f64)>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_full_camera_access(&headers, &cfg) {
        return resp;
    }
    let emb = state.embeddings.clone();
    let res = tokio::task::spawn_blocking(move || {
        emb.request("summarize_review", json!([start_ts, end_ts]))
    })
    .await;

    match res {
        Ok(Ok(val)) if !val.is_null() && val != json!("") => {
            Json(json!({ "success": true, "summary": val })).into_response()
        }
        _ => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Failed to create summary",
        ),
    }
}
