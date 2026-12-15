//! Fail-closed per-camera WebSocket outbound classifier and inbound command
//! authorization (exact port of `frigate/comms/ws.py` and `scope_stats_for_non_admin`).

use std::collections::HashSet;

use serde_json::{Map, Value, json};

use crate::config::CoreConfig;

/// Internal IPC topics never accepted from WebSocket clients (even admins).
pub const WS_BLOCKED_TOPICS: &[&str] = &[
    "insert_many_recordings",
    "insert_preview",
    "upsert_review_segment",
    "clear_ongoing_review_segments",
    "update_camera_activity",
    "update_camera_activity_snapshot",
    "publish_dispatcher_batch",
    "ptz_autotrack_actions",
    "update_audio_activity",
    "expire_audio_activity",
    "update_event_description",
    "update_review_description",
    "update_model_state",
    "handle_embeddings_reindex_progress",
    "update_birdseye_layout",
    "update_audio_transcription_state",
    "update_notice",
];

/// Read-only query topics any authenticated viewer may send.
pub const WS_VIEWER_TOPICS: &[&str] = &[
    "onConnect",
    "modelState",
    "audioTranscriptionState",
    "birdseyeLayout",
    "embeddingsReindexProgress",
    "jobState",
];

/// Global outbound topics sent to every connected client (even without role header).
const GLOBAL_OUTBOUND_TOPICS: &[&str] = &[
    "model_state",
    "embeddings_reindex_progress",
    "audio_transcription_state",
    "profile/state",
    "notifications/state",
    "notification_test",
];

fn split_raw_roles<'a>(remote_role: &'a str, sep: &str) -> Vec<&'a str> {
    if sep.is_empty() {
        let trimmed = remote_role.trim();
        return if trimmed.is_empty() {
            Vec::new()
        } else {
            vec![trimmed]
        };
    }
    remote_role
        .split(sep)
        .map(str::trim)
        .filter(|r| !r.is_empty())
        .collect()
}

fn valid_roles<'a>(remote_role: Option<&'a str>, cfg: &CoreConfig) -> Vec<&'a str> {
    let Some(raw) = remote_role else {
        return Vec::new();
    };
    split_raw_roles(raw, &cfg.auth.proxy_separator)
        .into_iter()
        .filter(|r| cfg.auth.roles.contains_key(*r))
        .collect()
}

pub fn ws_is_admin(remote_role: Option<&str>, cfg: &CoreConfig) -> bool {
    valid_roles(remote_role, cfg).contains(&"admin")
}

/// True if the client holds `"admin"` or any configured role whose camera
/// allow-list is empty (such as built-in `"viewer"`).
pub fn ws_is_unrestricted(remote_role: Option<&str>, cfg: &CoreConfig) -> bool {
    for role in valid_roles(remote_role, cfg) {
        if role == "admin" {
            return true;
        }
        if let Some(cams) = cfg.auth.roles.get(role)
            && cams.is_empty()
        {
            return true;
        }
    }
    false
}

/// Allowed cameras for a client role header.
pub fn ws_allowed_cameras(remote_role: Option<&str>, cfg: &CoreConfig) -> HashSet<String> {
    let mut allowed = HashSet::new();
    let roles = valid_roles(remote_role, cfg);
    for role in roles {
        if role == "admin" {
            return cfg.cameras.keys().cloned().collect();
        }
        if let Some(cams) = cfg.auth.roles.get(role) {
            if cams.is_empty() {
                return cfg.cameras.keys().cloned().collect();
            }
            for c in cams {
                if cfg.cameras.contains_key(c) {
                    allowed.insert(c.clone());
                }
            }
        }
    }
    allowed
}

pub fn ws_has_camera_access(remote_role: Option<&str>, camera: &str, cfg: &CoreConfig) -> bool {
    if !cfg.cameras.contains_key(camera) {
        return false;
    }
    if ws_is_unrestricted(remote_role, cfg) {
        return true;
    }
    ws_allowed_cameras(remote_role, cfg).contains(camera)
}

/// Inbound WebSocket command authorization (port of `_check_ws_authorization`).
pub fn check_ws_authorization(remote_role: Option<&str>, topic: &str, cfg: &CoreConfig) -> bool {
    if WS_BLOCKED_TOPICS.contains(&topic) {
        return false;
    }

    let raw_roles = remote_role
        .map(|r| split_raw_roles(r, &cfg.auth.proxy_separator))
        .unwrap_or_default();

    if raw_roles.contains(&"admin") {
        return true;
    }

    if WS_VIEWER_TOPICS.contains(&topic) {
        return true;
    }

    // Camera-scoped PTZ command: `<camera>/ptz`
    let parts: Vec<&str> = topic.split('/').collect();
    if parts.len() == 2 && parts[1] == "ptz" {
        let camera = parts[0];
        let effective_role = if raw_roles.is_empty() {
            Some("viewer")
        } else {
            remote_role
        };
        return ws_has_camera_access(effective_role, camera, cfg);
    }

    false
}

/// Pre-classified outbound broadcast evaluated once per publish, then
/// materialized cheaply per connected client.
#[derive(Debug, Clone)]
pub enum OutboundClassification {
    Global(String),
    AdminOnly(String),
    UnrestrictedOnly(String),
    Camera {
        camera: String,
        envelope: String,
    },
    ReshapeByCameraKey {
        topic: String,
        full_envelope: String,
        parsed: Map<String, Value>,
    },
    ReshapeJobState {
        full_envelope: String,
        parsed: Map<String, Value>,
    },
    ReshapeStats {
        full_envelope: String,
        parsed: Map<String, Value>,
    },
    Drop,
}

pub fn wrap_envelope(topic: &str, payload: &Value) -> String {
    json!({
        "topic": topic,
        "payload": payload,
    })
    .to_string()
}

fn parse_json_payload(payload: &Value) -> Option<Value> {
    match payload {
        Value::String(s) => serde_json::from_str(s).ok(),
        Value::Object(_) | Value::Array(_) => Some(payload.clone()),
        _ => None,
    }
}

fn extract_str_path<'a>(val: &'a Value, path: &[&str]) -> Option<&'a str> {
    let mut cur = val;
    for &key in path {
        cur = cur.get(key)?;
    }
    cur.as_str()
}

/// Fail-closed classifier for every outbound WebSocket broadcast.
/// Any unrecognized topic or malformed payload-inspected message returns `Drop`.
pub fn classify_outbound(topic: &str, payload: &Value, cfg: &CoreConfig) -> OutboundClassification {
    let full_envelope = wrap_envelope(topic, payload);

    if GLOBAL_OUTBOUND_TOPICS.contains(&topic) {
        return OutboundClassification::Global(full_envelope);
    }

    if topic == "notices" {
        return OutboundClassification::AdminOnly(full_envelope);
    }

    if topic == "birdseye_layout" {
        return OutboundClassification::UnrestrictedOnly(full_envelope);
    }

    if topic == "events" || topic == "reviews" {
        let Some(parsed) = parse_json_payload(payload) else {
            return OutboundClassification::Drop;
        };
        let Some(cam) = extract_str_path(&parsed, &["after", "camera"]) else {
            return OutboundClassification::Drop;
        };
        return OutboundClassification::Camera {
            camera: cam.to_string(),
            envelope: full_envelope,
        };
    }

    if matches!(
        topic,
        "tracked_object_update" | "triggers" | "camera_monitoring"
    ) {
        let Some(parsed) = parse_json_payload(payload) else {
            return OutboundClassification::Drop;
        };
        let Some(cam) = extract_str_path(&parsed, &["camera"]) else {
            return OutboundClassification::Drop;
        };
        return OutboundClassification::Camera {
            camera: cam.to_string(),
            envelope: full_envelope,
        };
    }

    if topic == "camera_activity" || topic == "audio_detections" {
        let Some(Value::Object(parsed)) = parse_json_payload(payload) else {
            return OutboundClassification::Drop;
        };
        return OutboundClassification::ReshapeByCameraKey {
            topic: topic.to_string(),
            full_envelope,
            parsed,
        };
    }

    if topic == "job_state" {
        let Some(Value::Object(parsed)) = parse_json_payload(payload) else {
            return OutboundClassification::Drop;
        };
        return OutboundClassification::ReshapeJobState {
            full_envelope,
            parsed,
        };
    }

    if topic == "stats" {
        let Some(Value::Object(parsed)) = parse_json_payload(payload) else {
            return OutboundClassification::Drop;
        };
        return OutboundClassification::ReshapeStats {
            full_envelope,
            parsed,
        };
    }

    if let Some((prefix, _)) = topic.split_once('/') {
        if cfg.cameras.contains_key(prefix) {
            return OutboundClassification::Camera {
                camera: prefix.to_string(),
                envelope: full_envelope,
            };
        }
        if cfg.all_zone_names().iter().any(|z| z == prefix) {
            return OutboundClassification::UnrestrictedOnly(full_envelope);
        }
    }

    OutboundClassification::Drop
}

/// Filter a single `job_state` entry to cameras in `allowed`.
/// Entries with no camera reference (e.g. `media_sync`) are preserved as global.
fn scope_job_entry_to_allowed(entry: &Value, allowed: &HashSet<String>) -> Option<Value> {
    let Some(obj) = entry.as_object() else {
        return Some(entry.clone());
    };

    // Top-level camera / source_camera
    for key in ["camera", "source_camera"] {
        if let Some(cam) = obj.get(key).and_then(Value::as_str) {
            return if allowed.contains(cam) {
                Some(entry.clone())
            } else {
                None
            };
        }
    }

    if let Some(results) = obj.get("results").and_then(Value::as_object) {
        if let Some(jobs) = results.get("jobs").and_then(Value::as_array) {
            let filtered_jobs: Vec<Value> = jobs
                .iter()
                .filter(|j| {
                    let cam = j
                        .get("camera")
                        .or_else(|| j.get("source_camera"))
                        .and_then(Value::as_str);
                    match cam {
                        Some(c) => allowed.contains(c),
                        None => true,
                    }
                })
                .cloned()
                .collect();
            if filtered_jobs.is_empty() && !jobs.is_empty() {
                return None;
            }
            let mut new_results = results.clone();
            new_results.insert("jobs".to_string(), Value::Array(filtered_jobs));
            let mut new_obj = obj.clone();
            new_obj.insert("results".to_string(), Value::Object(new_results));
            return Some(Value::Object(new_obj));
        }

        for key in ["camera", "source_camera"] {
            if let Some(cam) = results.get(key).and_then(Value::as_str) {
                return if allowed.contains(cam) {
                    Some(entry.clone())
                } else {
                    None
                };
            }
        }
    }

    Some(entry.clone())
}

/// Exact port of `frigate.util.builtin.scope_stats_for_non_admin`.
pub fn scope_stats_for_non_admin(
    stats: &Map<String, Value>,
    allowed: &HashSet<String>,
) -> Map<String, Value> {
    let mut out = stats.clone();
    out.remove("bandwidth_usages");

    if let Some(Value::Object(cams)) = out.get("cameras") {
        let filtered: Map<String, Value> = cams
            .iter()
            .filter(|(k, _)| allowed.contains(*k))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        out.insert("cameras".to_string(), Value::Object(filtered));
    }

    if let Some(Value::Object(cpus)) = out.get("cpu_usages") {
        let mut scrubbed = Map::new();
        for (pid, entry) in cpus {
            if let Value::Object(m) = entry {
                let mut m2 = m.clone();
                m2.remove("cmdline");
                scrubbed.insert(pid.clone(), Value::Object(m2));
            } else {
                scrubbed.insert(pid.clone(), entry.clone());
            }
        }
        out.insert("cpu_usages".to_string(), Value::Object(scrubbed));
    }

    out
}

/// Materialize a classified outbound message for a specific WebSocket client.
/// Returns `None` if the client must NOT receive this message.
pub fn materialize_for_client(
    classified: &OutboundClassification,
    remote_role: Option<&str>,
    cfg: &CoreConfig,
) -> Option<String> {
    match classified {
        OutboundClassification::Drop => None,
        OutboundClassification::Global(env) => Some(env.clone()),
        OutboundClassification::AdminOnly(env) => {
            if remote_role.is_some() && ws_is_admin(remote_role, cfg) {
                Some(env.clone())
            } else {
                None
            }
        }
        OutboundClassification::UnrestrictedOnly(env) => {
            if remote_role.is_some() && ws_is_unrestricted(remote_role, cfg) {
                Some(env.clone())
            } else {
                None
            }
        }
        OutboundClassification::Camera { camera, envelope } => {
            if remote_role.is_some() && ws_has_camera_access(remote_role, camera, cfg) {
                Some(envelope.clone())
            } else {
                None
            }
        }
        OutboundClassification::ReshapeByCameraKey {
            topic,
            full_envelope,
            parsed,
        } => {
            remote_role?;
            if ws_is_unrestricted(remote_role, cfg) {
                return Some(full_envelope.clone());
            }
            let allowed = ws_allowed_cameras(remote_role, cfg);
            let filtered: Map<String, Value> = parsed
                .iter()
                .filter(|(k, _)| allowed.contains(*k))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            if filtered.is_empty() {
                return None;
            }
            let payload_str = Value::String(Value::Object(filtered).to_string());
            Some(wrap_envelope(topic, &payload_str))
        }
        OutboundClassification::ReshapeJobState {
            full_envelope,
            parsed,
        } => {
            remote_role?;
            if ws_is_unrestricted(remote_role, cfg) {
                return Some(full_envelope.clone());
            }
            let allowed = ws_allowed_cameras(remote_role, cfg);
            let mut filtered = Map::new();
            for (job_type, entry) in parsed {
                if let Some(kept) = scope_job_entry_to_allowed(entry, &allowed) {
                    filtered.insert(job_type.clone(), kept);
                }
            }
            if filtered.is_empty() {
                return None;
            }
            let payload_str = Value::String(Value::Object(filtered).to_string());
            Some(wrap_envelope("job_state", &payload_str))
        }
        OutboundClassification::ReshapeStats {
            full_envelope,
            parsed,
        } => {
            remote_role?;
            if ws_is_admin(remote_role, cfg) {
                return Some(full_envelope.clone());
            }
            let allowed = ws_allowed_cameras(remote_role, cfg);
            let scoped = scope_stats_for_non_admin(parsed, &allowed);
            let payload_str = Value::String(Value::Object(scoped).to_string());
            Some(wrap_envelope("stats", &payload_str))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{CameraCoreConfig, ToggleConfig};

    fn test_cfg() -> CoreConfig {
        let mut cfg = CoreConfig::default();
        cfg.auth
            .roles
            .insert("front_only".to_string(), vec!["front".to_string()]);
        let mut front = CameraCoreConfig::default();
        front
            .zones
            .insert("yard".to_string(), ToggleConfig::default());
        cfg.cameras.insert("front".to_string(), front);
        cfg.cameras
            .insert("back".to_string(), CameraCoreConfig::default());
        cfg
    }

    #[test]
    fn inbound_blocks_internal_ipc_even_for_admin() {
        let cfg = test_cfg();
        for &blocked in WS_BLOCKED_TOPICS {
            assert!(!check_ws_authorization(Some("admin"), blocked, &cfg));
        }
        assert!(check_ws_authorization(
            Some("admin"),
            "front/detect/set",
            &cfg
        ));
        assert!(check_ws_authorization(Some("admin"), "restart", &cfg));
    }

    #[test]
    fn inbound_viewer_and_restricted_ptz() {
        let cfg = test_cfg();
        assert!(check_ws_authorization(Some("viewer"), "onConnect", &cfg));
        assert!(check_ws_authorization(Some("front_only"), "jobState", &cfg));
        assert!(!check_ws_authorization(
            Some("viewer"),
            "front/detect/set",
            &cfg
        ));
        assert!(check_ws_authorization(
            Some("front_only"),
            "front/ptz",
            &cfg
        ));
        assert!(!check_ws_authorization(
            Some("front_only"),
            "back/ptz",
            &cfg
        ));
        // Missing role falls back to viewer for PTZ
        assert!(check_ws_authorization(None, "front/ptz", &cfg));
        assert!(!check_ws_authorization(None, "front/detect/set", &cfg));
    }

    #[test]
    fn outbound_classifier_is_fail_closed() {
        let cfg = test_cfg();

        // Unknown topic dropped for everyone including admin
        let unknown = classify_outbound("totally/unknown", &json!("hi"), &cfg);
        assert!(materialize_for_client(&unknown, Some("admin"), &cfg).is_none());

        // Global allowed even without role
        let global = classify_outbound("model_state", &json!("{}"), &cfg);
        assert!(materialize_for_client(&global, None, &cfg).is_some());

        // Notices admin-only
        let notices = classify_outbound("notices", &json!("[]"), &cfg);
        assert!(materialize_for_client(&notices, Some("admin"), &cfg).is_some());
        assert!(materialize_for_client(&notices, Some("viewer"), &cfg).is_none());
        assert!(materialize_for_client(&notices, Some("front_only"), &cfg).is_none());
        assert!(materialize_for_client(&notices, None, &cfg).is_none());

        // Zone topic & birdseye_layout unrestricted-only
        let zone = classify_outbound("yard/person", &json!(1), &cfg);
        assert!(materialize_for_client(&zone, Some("viewer"), &cfg).is_some());
        assert!(materialize_for_client(&zone, Some("front_only"), &cfg).is_none());
        assert!(materialize_for_client(&zone, None, &cfg).is_none());

        // Camera topic scoped
        let cam = classify_outbound("front/motion", &json!("ON"), &cfg);
        assert!(materialize_for_client(&cam, Some("front_only"), &cfg).is_some());
        assert!(materialize_for_client(&cam, None, &cfg).is_none());
        let cam_back = classify_outbound("back/motion", &json!("ON"), &cfg);
        assert!(materialize_for_client(&cam_back, Some("front_only"), &cfg).is_none());

        // Payload camera (events)
        let ev_payload = json!(json!({"after": {"camera": "back"}}).to_string());
        let ev = classify_outbound("events", &ev_payload, &cfg);
        assert!(materialize_for_client(&ev, Some("viewer"), &cfg).is_some());
        assert!(materialize_for_client(&ev, Some("front_only"), &cfg).is_none());

        // Malformed payload drops fail-closed
        let bad_ev = classify_outbound("events", &json!("not-json"), &cfg);
        assert!(materialize_for_client(&bad_ev, Some("admin"), &cfg).is_none());
    }

    #[test]
    fn outbound_reshaping_for_activity_jobs_and_stats() {
        let cfg = test_cfg();

        // camera_activity filters keys for restricted role
        let act_str = json!({"front": {"motion": true}, "back": {"motion": false}}).to_string();
        let act = classify_outbound("camera_activity", &Value::String(act_str), &cfg);
        let msg = materialize_for_client(&act, Some("front_only"), &cfg).unwrap();
        let env: Value = serde_json::from_str(&msg).unwrap();
        let inner: Value = serde_json::from_str(env["payload"].as_str().unwrap()).unwrap();
        assert!(inner.get("front").is_some());
        assert!(inner.get("back").is_none());

        // stats strips bandwidth_usages, filters cameras, scrubs cmdline for non-admins
        let stats_str = json!({
            "bandwidth_usages": {"front": 100},
            "cameras": {"front": {"fps": 5}, "back": {"fps": 5}},
            "cpu_usages": {"123": {"cpu": "1.0", "cmdline": "secret"}}
        })
        .to_string();
        let stats = classify_outbound("stats", &Value::String(stats_str), &cfg);
        let admin_msg = materialize_for_client(&stats, Some("admin"), &cfg).unwrap();
        assert!(admin_msg.contains("bandwidth_usages"));
        assert!(admin_msg.contains("cmdline"));

        let restricted_msg = materialize_for_client(&stats, Some("front_only"), &cfg).unwrap();
        let env: Value = serde_json::from_str(&restricted_msg).unwrap();
        let inner: Value = serde_json::from_str(env["payload"].as_str().unwrap()).unwrap();
        assert!(inner.get("bandwidth_usages").is_none());
        assert!(inner["cameras"].get("front").is_some());
        assert!(inner["cameras"].get("back").is_none());
        assert!(inner["cpu_usages"]["123"].get("cmdline").is_none());

        // job_state filters export sub-jobs and keeps global media_sync
        let jobs_str = json!({
            "media_sync": {"status": "running"},
            "export": {"results": {"jobs": [{"camera": "front"}, {"camera": "back"}]}},
            "motion_search": {"camera": "back"}
        })
        .to_string();
        let js = classify_outbound("job_state", &Value::String(jobs_str), &cfg);
        let msg = materialize_for_client(&js, Some("front_only"), &cfg).unwrap();
        let env: Value = serde_json::from_str(&msg).unwrap();
        let inner: Value = serde_json::from_str(env["payload"].as_str().unwrap()).unwrap();
        assert!(inner.get("media_sync").is_some());
        assert!(inner.get("motion_search").is_none());
        assert_eq!(
            inner["export"]["results"]["jobs"].as_array().unwrap().len(),
            1
        );
    }
}
