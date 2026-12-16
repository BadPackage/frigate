//! WebPush notification endpoints (`frigate/api/notification.py`, 2 routes).

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use p256::SecretKey;
use p256::elliptic_curve::sec1::ToSec1Point;
use p256::pkcs8::DecodePrivateKey;
use rusqlite::params;
use serde_json::{Value, json};

use crate::config::{PushSubscription, PushSubscriptionKeys, UserPushInfo};
use crate::webpush::validate::validate_push_endpoint;

use super::auth::require_authenticated;
use super::state::{ApiState, json_error, json_ok};

pub fn router() -> Router<ApiState> {
    Router::new()
        .route("/notifications/pubkey", get(get_vapid_pub_key))
        .route("/notifications/register", post(register_notifications))
}

fn validate_subscription(sub: &Value) -> Result<(), String> {
    let Some(obj) = sub.as_object() else {
        return Err("subscription must be an object".to_string());
    };
    let endpoint = obj.get("endpoint").and_then(|v| v.as_str()).unwrap_or("");
    validate_push_endpoint(endpoint)?;
    let Some(keys) = obj.get("keys").and_then(|v| v.as_object()) else {
        return Err("subscription must include keys".to_string());
    };
    for name in ["p256dh", "auth"] {
        if !keys
            .get(name)
            .and_then(|v| v.as_str())
            .is_some_and(|s| !s.is_empty())
        {
            return Err(format!("subscription keys must include {name}"));
        }
    }
    Ok(())
}

async fn get_vapid_pub_key(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let cfg = state.cfg();
    let enabled = cfg.notifications.enabled
        || cfg
            .cameras
            .values()
            .any(|c| c.enabled && c.notifications.enabled);
    if !enabled {
        return json_error(StatusCode::BAD_REQUEST, "Notifications are not enabled.");
    }

    let pem_path = if cfg.notifications.vapid_pem_path.exists() {
        cfg.notifications.vapid_pem_path.clone()
    } else {
        cfg.config_dir.join("notifications.pem")
    };
    let Ok(pem_text) = std::fs::read_to_string(&pem_path) else {
        return json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Failed to read VAPID key.",
        );
    };
    let secret =
        SecretKey::from_sec1_pem(&pem_text).or_else(|_| SecretKey::from_pkcs8_pem(&pem_text));
    let Ok(sk) = secret else {
        return json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Failed to parse VAPID key.",
        );
    };
    let uncompressed = sk.public_key().to_sec1_point(false);
    let b64 = URL_SAFE_NO_PAD.encode(uncompressed.as_bytes());
    Json(b64).into_response()
}

async fn register_notifications(
    State(state): State<ApiState>,
    headers: HeaderMap,
    body: Option<Json<Value>>,
) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let cfg = state.cfg();
    let username = if cfg.auth.enabled {
        headers
            .get("remote-user")
            .and_then(|v| v.to_str().ok())
            .filter(|s| !s.is_empty())
            .unwrap_or("admin")
            .to_string()
    } else {
        "admin".to_string()
    };

    let body_val = body.map(|b| b.0).unwrap_or_else(|| json!({}));
    let Some(sub) = body_val.get("sub") else {
        return json_error(StatusCode::BAD_REQUEST, "Subscription must be provided.");
    };
    if sub.is_null() {
        return json_error(StatusCode::BAD_REQUEST, "Subscription must be provided.");
    }

    if let Err(reason) = validate_subscription(sub) {
        warning!("Rejected notification registration for {username}: {reason}");
        return json_error(
            StatusCode::BAD_REQUEST,
            format!("Invalid subscription: {reason}"),
        );
    }

    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    let updated = db
        .query(|conn| {
            let existing: Option<(String, String)> = conn
                .query_row(
                    "SELECT role, notification_tokens FROM user WHERE username = ?1",
                    params![username],
                    |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)),
                )
                .ok();
            let Some((role, tokens_json)) = existing else {
                return Ok(None);
            };
            let mut tokens: Vec<Value> = serde_json::from_str(&tokens_json).unwrap_or_default();
            tokens.push(sub.clone());
            let new_json = serde_json::to_string(&tokens).unwrap_or_else(|_| "[]".to_string());
            conn.execute(
                "UPDATE user SET notification_tokens = ?1 WHERE username = ?2",
                params![new_json, username],
            )?;
            Ok(Some((role, tokens)))
        })
        .ok()
        .flatten();

    let Some((role, tokens)) = updated else {
        warning!("Rejected notification registration for unknown user {username}");
        return json_error(StatusCode::NOT_FOUND, "Could not find user.");
    };

    // Sync live in-memory WebPush user tokens immediately
    let parsed_subs: Vec<PushSubscription> = tokens
        .iter()
        .filter_map(|v| {
            let ep = v.get("endpoint")?.as_str()?.to_string();
            let keys = v.get("keys")?;
            let p256dh = keys.get("p256dh")?.as_str()?.to_string();
            let auth = keys.get("auth")?.as_str()?.to_string();
            Some(PushSubscription {
                endpoint: ep,
                keys: PushSubscriptionKeys { p256dh, auth },
            })
        })
        .collect();

    if let Ok(mut guard) = state.config.write() {
        guard.notifications.users.insert(
            username,
            UserPushInfo {
                role,
                tokens: parsed_subs,
            },
        );
    }

    json_ok("Successfully saved token.")
}
