//! Notice registry backed by SQLite `notice` and `noticestats` tables, plus
//! the 7 `/notices*` HTTP API endpoints.

use std::sync::Arc;

use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use rusqlite::params;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::bookkeeping::BookkeepingManager;

use super::state::{ApiState, json_error, json_ok, now_ts};

/// Notice registry matching `frigate/notices/registry.py` and the migrated
/// `notice(id, kind, scope, params, first_seen, last_seen, count, acknowledged_at, muted_at)`
/// and `noticestats(kind, occurrences, acknowledgements, mutes, first_seen, last_seen)` tables.
pub struct NoticeRegistry {
    bookkeeping: Arc<BookkeepingManager>,
}

impl NoticeRegistry {
    pub fn new(bookkeeping: Arc<BookkeepingManager>) -> Self {
        Self { bookkeeping }
    }

    pub fn raise_notice(
        &self,
        id: &str,
        kind: &str,
        severity: &str,
        camera: Option<&str>,
        message: &str,
        data: Option<&Value>,
    ) {
        let Some(db) = self.bookkeeping.db() else {
            return;
        };
        let now = now_ts();
        let scope = camera.unwrap_or("").to_string();
        let mut params_obj = match data {
            Some(Value::Object(m)) => m.clone(),
            _ => serde_json::Map::new(),
        };
        params_obj.insert("severity".to_string(), json!(severity));
        params_obj.insert("message".to_string(), json!(message));
        let params_json = Value::Object(params_obj).to_string();

        let _ = db.query(|conn| {
            let existing: Option<i64> = conn
                .query_row("SELECT count FROM notice WHERE id = ?1", params![id], |r| {
                    r.get(0)
                })
                .ok();
            if let Some(count) = existing {
                conn.execute(
                    "UPDATE notice
                     SET params = ?1, last_seen = ?2, count = ?3, acknowledged_at = NULL
                     WHERE id = ?4",
                    params![params_json, now, count + 1, id],
                )?;
            } else {
                conn.execute(
                    "INSERT INTO notice
                     (id, kind, scope, params, first_seen, last_seen, count, acknowledged_at, muted_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?5, 1, NULL, NULL)",
                    params![id, kind, scope, params_json, now],
                )?;
            }
            conn.execute(
                "INSERT INTO noticestats (kind, occurrences, acknowledgements, mutes, first_seen, last_seen)
                 VALUES (?1, 1, 0, 0, ?2, ?2)
                 ON CONFLICT(kind) DO UPDATE SET
                   occurrences = occurrences + 1,
                   last_seen = excluded.last_seen",
                params![kind, now],
            )?;
            Ok(())
        });
    }

    pub fn active(&self, include_hidden: bool) -> Vec<Value> {
        let Some(db) = self.bookkeeping.db() else {
            return Vec::new();
        };
        db.query(|conn| {
            let sql = if include_hidden {
                "SELECT id, kind, scope, params, first_seen, last_seen, count, acknowledged_at, muted_at
                 FROM notice
                 ORDER BY last_seen DESC"
            } else {
                "SELECT id, kind, scope, params, first_seen, last_seen, count, acknowledged_at, muted_at
                 FROM notice
                 WHERE muted_at IS NULL AND acknowledged_at IS NULL
                 ORDER BY last_seen DESC"
            };
            let mut stmt = conn.prepare(sql)?;
            let rows = stmt.query_map([], |r| {
                let params_str: String = r.get(3)?;
                let params_val: Value =
                    serde_json::from_str(&params_str).unwrap_or_else(|_| json!({}));
                let ack: Option<f64> = r.get(7)?;
                let muted_at: Option<f64> = r.get(8)?;
                Ok(json!({
                    "id": r.get::<_, String>(0)?,
                    "kind": r.get::<_, String>(1)?,
                    "scope": r.get::<_, String>(2)?,
                    "params": params_val,
                    "first_seen": r.get::<_, f64>(4)?,
                    "last_seen": r.get::<_, f64>(5)?,
                    "count": r.get::<_, i64>(6)?,
                    "acknowledged_at": ack,
                    "muted_at": muted_at,
                }))
            })?;
            Ok(rows.filter_map(|r| r.ok()).collect())
        })
        .unwrap_or_default()
    }

    pub fn stats(&self) -> serde_json::Map<String, Value> {
        let Some(db) = self.bookkeeping.db() else {
            return serde_json::Map::new();
        };
        db.query(|conn| {
            let mut stmt = conn.prepare(
                "SELECT kind, occurrences, acknowledgements, mutes, first_seen, last_seen
                 FROM noticestats",
            )?;
            let mut out = serde_json::Map::new();
            let rows = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, i64>(2)?,
                    r.get::<_, i64>(3)?,
                    r.get::<_, f64>(4)?,
                    r.get::<_, f64>(5)?,
                ))
            })?;
            for (kind, occ, acks, mutes, first_seen, last_seen) in rows.flatten() {
                out.insert(
                    kind,
                    json!({
                        "occurrences": occ,
                        "acknowledgements": acks,
                        "mutes": mutes,
                        "first_seen": first_seen,
                        "last_seen": last_seen,
                    }),
                );
            }
            Ok(out)
        })
        .unwrap_or_default()
    }

    pub fn muted_checks(&self) -> Vec<Value> {
        let Some(db) = self.bookkeeping.db() else {
            return Vec::new();
        };
        db.query(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, kind, scope, params, first_seen, last_seen, count, muted_at
                 FROM notice
                 WHERE muted_at IS NOT NULL
                   AND (kind = 'config_check' OR kind = 'stream_check' OR id LIKE 'config_check:%' OR id LIKE 'stream_check:%')
                 ORDER BY last_seen DESC",
            )?;
            let rows = stmt.query_map([], |r| {
                let params_str: String = r.get(3)?;
                let params_val: Value =
                    serde_json::from_str(&params_str).unwrap_or_else(|_| json!({}));
                Ok(json!({
                    "id": r.get::<_, String>(0)?,
                    "kind": r.get::<_, String>(1)?,
                    "scope": r.get::<_, String>(2)?,
                    "params": params_val,
                    "first_seen": r.get::<_, f64>(4)?,
                    "last_seen": r.get::<_, f64>(5)?,
                    "count": r.get::<_, i64>(6)?,
                    "muted_at": r.get::<_, Option<f64>>(7)?,
                }))
            })?;
            Ok(rows.filter_map(|r| r.ok()).collect())
        })
        .unwrap_or_default()
    }

    pub fn unhide_all(&self) {
        let Some(db) = self.bookkeeping.db() else {
            return;
        };
        let _ = db.query(|conn| {
            conn.execute(
                "UPDATE notice SET acknowledged_at = NULL, muted_at = NULL
                 WHERE acknowledged_at IS NOT NULL OR muted_at IS NOT NULL",
                [],
            )?;
            Ok(())
        });
    }

    pub fn acknowledge(&self, id: &str) -> bool {
        let Some(db) = self.bookkeeping.db() else {
            return false;
        };
        let now = now_ts();
        db.query(|conn| {
            let kind: Option<String> = conn
                .query_row("SELECT kind FROM notice WHERE id = ?1", params![id], |r| {
                    r.get(0)
                })
                .ok();
            let changed = conn.execute(
                "UPDATE notice SET acknowledged_at = ?1 WHERE id = ?2",
                params![now, id],
            )?;
            if changed > 0
                && let Some(k) = kind
            {
                let _ = conn.execute(
                    "UPDATE noticestats SET acknowledgements = acknowledgements + 1 WHERE kind = ?1",
                    params![k],
                );
            }
            Ok(changed > 0)
        })
        .unwrap_or(false)
    }

    pub fn mute(&self, id: &str) -> bool {
        let Some(db) = self.bookkeeping.db() else {
            return false;
        };
        let now = now_ts();
        db.query(|conn| {
            let kind: Option<String> = conn
                .query_row("SELECT kind FROM notice WHERE id = ?1", params![id], |r| {
                    r.get(0)
                })
                .ok();
            let changed = conn.execute(
                "UPDATE notice SET muted_at = ?1 WHERE id = ?2",
                params![now, id],
            )?;
            if changed > 0
                && let Some(k) = kind
            {
                let _ = conn.execute(
                    "UPDATE noticestats SET mutes = mutes + 1 WHERE kind = ?1",
                    params![k],
                );
            }
            Ok(changed > 0)
        })
        .unwrap_or(false)
    }

    pub fn unhide(&self, id: &str) -> bool {
        let Some(db) = self.bookkeeping.db() else {
            return false;
        };
        db.query(|conn| {
            let changed = conn.execute(
                "UPDATE notice SET acknowledged_at = NULL, muted_at = NULL WHERE id = ?1",
                params![id],
            )?;
            Ok(changed > 0)
        })
        .unwrap_or(false)
    }
}

#[derive(Deserialize)]
struct NoticesQuery {
    #[serde(default)]
    include_hidden: bool,
}

#[derive(Deserialize)]
struct NoticeIdBody {
    id: String,
}

pub fn router() -> Router<ApiState> {
    Router::new()
        .route("/notices", get(get_notices))
        .route("/notices/stats", get(get_notice_stats))
        .route("/notices/muted_checks", get(get_muted_checks))
        .route("/notices/hidden", delete(unhide_all_notices))
        .route("/notices/acknowledge", post(acknowledge_notice))
        .route("/notices/mute", post(mute_notice))
        .route("/notices/unhide", post(unhide_notice))
}

async fn get_notices(State(state): State<ApiState>, Query(q): Query<NoticesQuery>) -> Response {
    Json(state.notices.active(q.include_hidden)).into_response()
}

async fn get_notice_stats(State(state): State<ApiState>) -> Response {
    Json(Value::Object(state.notices.stats())).into_response()
}

async fn get_muted_checks(State(state): State<ApiState>) -> Response {
    Json(state.notices.muted_checks()).into_response()
}

async fn unhide_all_notices(State(state): State<ApiState>) -> Response {
    state.notices.unhide_all();
    json_ok("Notices shown again")
}

async fn acknowledge_notice(
    State(state): State<ApiState>,
    Json(body): Json<NoticeIdBody>,
) -> Response {
    if !state.notices.acknowledge(&body.id) {
        return json_error(StatusCode::NOT_FOUND, "Notice not found");
    }
    json_ok("Notice acknowledged")
}

async fn mute_notice(State(state): State<ApiState>, Json(body): Json<NoticeIdBody>) -> Response {
    if !state.notices.mute(&body.id) {
        return json_error(StatusCode::NOT_FOUND, "Notice not found");
    }
    json_ok("Notice muted")
}

async fn unhide_notice(State(state): State<ApiState>, Json(body): Json<NoticeIdBody>) -> Response {
    if !state.notices.unhide(&body.id) {
        return json_error(StatusCode::NOT_FOUND, "Notice not found");
    }
    json_ok("Notice shown again")
}
