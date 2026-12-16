//! ZMQ REP control/publish server (`ipc:///tmp/cache/core_comms`).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};

use base64::Engine as _;
use rusqlite::params;
use serde_json::{Value, json};

use crate::api::ApiState;
use crate::bookkeeping::BookkeepingManager;
use crate::bookkeeping::recordings::SegmentReport;
use crate::bookkeeping::stats::GenAiStatsCache;
use crate::config::CoreConfig;
use crate::db::embeddings::TriggerRow;
use crate::dispatcher::CoreDispatcher;

/// Python's `Dispatcher._receive` for the `[topic, payload]` requests the
/// Rust services send.
fn handle_topic(
    topic: &str,
    data: &Value,
    disp: &CoreDispatcher,
    bk: &BookkeepingManager,
    api: Option<&ApiState>,
) -> Value {
    match topic {
        "update_model_state" => {
            if let (Some(model), Some(state)) = (
                data.get("model").and_then(Value::as_str),
                data.get("state").and_then(Value::as_str),
            ) {
                disp.update_model_state(model, state);
            }
        }
        "handle_embeddings_reindex_progress" => {
            if let Some(m) = data.as_object() {
                disp.snapshots.write().unwrap().embeddings_reindex = m.clone();
            }
            disp.publish(
                "embeddings_reindex_progress",
                Value::String(data.to_string()),
                false,
                false,
                false,
            );
        }
        "update_audio_transcription_state" => {
            if let Some(s) = data.as_str() {
                disp.snapshots.write().unwrap().audio_transcription_state = s.to_string();
            }
            disp.publish(
                "audio_transcription_state",
                Value::String(data.to_string()),
                false,
                false,
                false,
            );
        }
        "update_birdseye_layout" => {
            if let Some(m) = data.as_object() {
                disp.snapshots.write().unwrap().birdseye_layout = m.clone();
                disp.publish(
                    "birdseye_layout",
                    Value::String(data.to_string()),
                    false,
                    false,
                    false,
                );
            }
        }
        "update_camera_activity_snapshot" => {
            if let Some(m) = data.as_object() {
                disp.snapshots.write().unwrap().camera_activity = m.clone();
            }
        }
        "publish_dispatcher_batch" => {
            for item in data.as_array().into_iter().flatten() {
                if let Some(t) = item.get("topic").and_then(Value::as_str) {
                    disp.publish(
                        t,
                        item.get("payload").cloned().unwrap_or(Value::Null),
                        item.get("retain").and_then(Value::as_bool).unwrap_or(false),
                        item.get("binary").and_then(Value::as_bool).unwrap_or(false),
                        false,
                    );
                }
            }
        }
        "insert_preview" => {
            return handle_request(
                &json!(["db_insert_preview", data]).to_string(),
                disp,
                bk,
                api,
            );
        }
        "update_event_description" => update_event_description(data, disp, bk),
        "update_audio_activity" => {
            if let Some(api) = api {
                let cfg = api.full_config.read().unwrap().clone();
                disp.audio_activity
                    .lock()
                    .unwrap()
                    .update(disp, data, |cam| {
                        crate::audio_activity::max_not_heard(&cfg, cam)
                    });
            }
        }
        "expire_audio_activity" => {
            if let Some(camera) = data.as_str() {
                disp.audio_activity.lock().unwrap().expire_all(disp, camera);
            }
        }
        "genai_embed" => return json!([]),
        "genai_transcribe" | "ptz_autotrack_actions" => return Value::Null,
        _ => disp.publish(topic, data.clone(), false, false, false),
    }
    Value::Null
}

fn update_event_description(data: &Value, disp: &CoreDispatcher, bk: &BookkeepingManager) {
    let (Some(id), Some(description)) = (
        data.get("id").and_then(Value::as_str),
        data.get("description").and_then(Value::as_str),
    ) else {
        return;
    };
    let Ok(db) = bk.ensure_db(false) else {
        return;
    };
    let camera: Option<String> = {
        let conn = db.lock();
        let row: Option<(String, Option<String>)> = conn
            .query_row(
                "SELECT camera, data FROM event WHERE id = ?1",
                params![id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .ok();
        row.map(|(camera, raw)| {
            let mut event_data: Value = raw
                .as_deref()
                .and_then(|s| serde_json::from_str(s).ok())
                .unwrap_or_else(|| json!({}));
            event_data["description"] = json!(description);
            let _ = conn.execute(
                "UPDATE event SET data = ?1 WHERE id = ?2",
                params![event_data.to_string(), id],
            );
            camera
        })
    };
    let Some(camera) = camera else {
        return;
    };
    disp.publish(
        "tracked_object_update",
        Value::String(
            json!({"type": "description", "id": id, "description": description, "camera": camera})
                .to_string(),
        ),
        false,
        false,
        false,
    );
}

/// The XSUB/XPUB detection bus every service publishes to and subscribes on
/// (Python's `ZmqProxy`).
pub fn start_detection_proxy(
    pub_endpoint: &str,
    sub_endpoint: &str,
) -> Result<JoinHandle<()>, String> {
    let ctx = zmq::Context::new();
    let incoming = ctx.socket(zmq::XSUB).map_err(|e| e.to_string())?;
    incoming
        .bind(pub_endpoint)
        .map_err(|e| format!("bind {pub_endpoint}: {e}"))?;
    let outgoing = ctx.socket(zmq::XPUB).map_err(|e| e.to_string())?;
    outgoing
        .bind(sub_endpoint)
        .map_err(|e| format!("bind {sub_endpoint}: {e}"))?;
    thread::Builder::new()
        .name("detection_proxy".into())
        .spawn(move || {
            let _ctx = ctx;
            if let Err(e) = zmq::proxy(&incoming, &outgoing) {
                error!("Detection proxy stopped: {e}");
            }
        })
        .map_err(|e| e.to_string())
}

pub struct CoreIpcServer {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl CoreIpcServer {
    pub fn start(endpoint: String, dispatcher: Arc<CoreDispatcher>) -> Result<Self, String> {
        let bookkeeping = BookkeepingManager::new(dispatcher.config.clone(), dispatcher.clone());
        Self::start_with_bookkeeping(endpoint, dispatcher, bookkeeping)
    }

    pub fn start_with_bookkeeping(
        endpoint: String,
        dispatcher: Arc<CoreDispatcher>,
        bookkeeping: Arc<BookkeepingManager>,
    ) -> Result<Self, String> {
        Self::start_with_api(endpoint, dispatcher, bookkeeping, None)
    }

    pub fn start_with_api(
        endpoint: String,
        dispatcher: Arc<CoreDispatcher>,
        bookkeeping: Arc<BookkeepingManager>,
        api: Option<ApiState>,
    ) -> Result<Self, String> {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = stop.clone();

        // Bind eagerly before returning so callers can connect immediately.
        let ctx = zmq::Context::new();
        let rep = ctx
            .socket(zmq::REP)
            .map_err(|e| format!("core_comms REP socket failed: {e}"))?;
        let _ = rep.set_linger(0);
        let _ = rep.set_rcvtimeo(250);
        rep.bind(&endpoint)
            .map_err(|e| format!("core_comms bind {endpoint} failed: {e}"))?;

        info!("Core ZMQ IPC listening on {endpoint}");

        let thread = thread::Builder::new()
            .name("core_ipc_rep".to_string())
            .spawn(move || {
                let _ctx = ctx;
                while !stop_flag.load(Ordering::Acquire) {
                    let raw = match rep.recv_string(0) {
                        Ok(Ok(s)) => s,
                        Ok(Err(_)) => {
                            let _ = rep.send("[]", 0);
                            continue;
                        }
                        Err(zmq::Error::EAGAIN) => continue,
                        Err(_) => break,
                    };

                    let reply = handle_request(&raw, &dispatcher, &bookkeeping, api.as_ref());
                    let reply_str =
                        serde_json::to_string(&reply).unwrap_or_else(|_| "[]".to_string());
                    let _ = rep.send(&reply_str, 0);
                }
            })
            .map_err(|e| format!("failed spawning core_ipc_rep: {e}"))?;

        Ok(Self {
            stop,
            thread: Some(thread),
        })
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

impl Drop for CoreIpcServer {
    fn drop(&mut self) {
        self.stop();
    }
}

fn handle_request(
    raw: &str,
    disp: &CoreDispatcher,
    bk: &BookkeepingManager,
    api: Option<&ApiState>,
) -> Value {
    let Ok(parsed) = serde_json::from_str::<Value>(raw) else {
        return json!({"ok": false, "error": "invalid json"});
    };
    let Some(arr) = parsed.as_array() else {
        return json!({"ok": false, "error": "expected [op, payload]"});
    };
    if arr.len() < 2 {
        return json!({"ok": false, "error": "missing payload"});
    }
    let Some(op) = arr[0].as_str() else {
        return json!({"ok": false, "error": "op must be string"});
    };
    let data = &arr[1];

    match op {
        "ping" => json!({"ok": true}),
        "configure" => match serde_json::from_value::<CoreConfig>(data.clone()) {
            Ok(cfg) => {
                disp.update_config(cfg);
                if let Some(st) = bk.storage() {
                    st.mark_all_needs_refresh();
                }
                if let Some(a) = api {
                    a.on_config_updated();
                }
                json!({"ok": true})
            }
            Err(e) => json!({"ok": false, "error": format!("invalid CoreConfig: {e}")}),
        },
        "publish" => {
            if let Some(obj) = data.as_object()
                && let Some(topic) = obj.get("topic").and_then(Value::as_str)
            {
                let payload = obj.get("payload").cloned().unwrap_or(Value::Null);
                let retain = obj.get("retain").and_then(Value::as_bool).unwrap_or(false);
                let binary = obj.get("binary").and_then(Value::as_bool).unwrap_or(false);
                let local_only = obj
                    .get("local_only")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                disp.publish(topic, payload, retain, binary, local_only);
            }
            json!({"ok": true})
        }
        "publish_batch" => {
            if let Some(items) = data.as_array() {
                for item in items {
                    if let Some(obj) = item.as_object()
                        && let Some(topic) = obj.get("topic").and_then(Value::as_str)
                    {
                        let payload = obj.get("payload").cloned().unwrap_or(Value::Null);
                        let retain = obj.get("retain").and_then(Value::as_bool).unwrap_or(false);
                        let binary = obj.get("binary").and_then(Value::as_bool).unwrap_or(false);
                        let local_only = obj
                            .get("local_only")
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        disp.publish(topic, payload, retain, binary, local_only);
                    }
                }
            }
            json!({"ok": true})
        }
        "update_snapshot" => {
            if let Some(kind) = data.get("kind").and_then(Value::as_str)
                && let Some(val) = data.get("data")
            {
                let mut snaps = disp.snapshots.write().unwrap();
                match kind {
                    "camera_activity" => {
                        if let Some(m) = val.as_object() {
                            snaps.camera_activity = m.clone();
                        }
                    }
                    "audio_detections" => {
                        if let Some(m) = val.as_object() {
                            snaps.audio_detections = m.clone();
                        }
                    }
                    "model_state" => {
                        if let Some(m) = val.as_object() {
                            snaps.model_state = m.clone();
                        }
                    }
                    "job_state" => {
                        if let Some(m) = val.as_object() {
                            snaps.job_state = m.clone();
                        }
                    }
                    "embeddings_reindex" => {
                        if let Some(m) = val.as_object() {
                            snaps.embeddings_reindex = m.clone();
                        }
                    }
                    "birdseye_layout" => {
                        if let Some(m) = val.as_object() {
                            snaps.birdseye_layout = m.clone();
                        }
                    }
                    "notices" => {
                        if let Some(a) = val.as_array() {
                            snaps.notices = a.clone();
                        }
                    }
                    "audio_transcription_state" => {
                        if let Some(s) = val.as_str() {
                            snaps.audio_transcription_state = s.to_string();
                        }
                    }
                    "active_profile" => {
                        disp.config.write().unwrap().active_profile =
                            val.as_str().map(ToString::to_string);
                    }
                    _ => {}
                }
            }
            json!({"ok": true})
        }
        "publish_runtime_snapshot" => {
            disp.publish_runtime_snapshot(false);
            json!({"ok": true})
        }
        "runtime_state_load" => {
            let data = disp.runtime_state.read().unwrap().load();
            json!({"ok": true, "cameras": data})
        }
        "runtime_state_set" => {
            if let (Some(cam), Some(topic), Some(val)) = (
                data.get("camera").and_then(Value::as_str),
                data.get("topic").and_then(Value::as_str),
                data.get("value").and_then(Value::as_bool),
            ) {
                disp.runtime_state.read().unwrap().set(cam, topic, val);
            }
            json!({"ok": true})
        }
        "runtime_state_clear_all" => {
            disp.runtime_state.read().unwrap().clear_all();
            json!({"ok": true})
        }
        "runtime_state_clear_camera" => {
            if let Some(cam) = data.get("camera").and_then(Value::as_str) {
                disp.runtime_state.read().unwrap().clear_camera(cam);
            }
            json!({"ok": true})
        }
        "runtime_state_clear_yaml_keys" => {
            if let Some(keys) = data.get("keys").and_then(Value::as_array) {
                let list: Vec<String> = keys
                    .iter()
                    .filter_map(Value::as_str)
                    .map(ToString::to_string)
                    .collect();
                disp.runtime_state
                    .read()
                    .unwrap()
                    .clear_for_yaml_keys(&list);
            }
            json!({"ok": true})
        }
        "webpush_suspend" => {
            let until = if let (Some(cam), Some(mins), Some(wp)) = (
                data.get("camera").and_then(Value::as_str),
                data.get("minutes")
                    .or_else(|| data.get("duration"))
                    .and_then(Value::as_i64),
                disp.webpush.read().unwrap().clone(),
            ) {
                if mins == 0 {
                    wp.unsuspend_notifications(cam);
                    0
                } else {
                    wp.suspend_notifications(cam, mins)
                }
            } else {
                0
            };
            json!({"ok": true, "suspended_until": until})
        }
        "webpush_unsuspend" => {
            if let (Some(cam), Some(wp)) = (
                data.get("camera").and_then(Value::as_str),
                disp.webpush.read().unwrap().clone(),
            ) {
                wp.unsuspend_notifications(cam);
            }
            json!({"ok": true})
        }
        "webpush_suspended_map" => {
            json!({"ok": true, "suspended": disp.suspended_map()})
        }
        "db_init" => {
            let run_vac = data
                .get("run_vacuum_check")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            match bk.ensure_db(run_vac) {
                Ok(_) => {
                    if let Some(a) = api {
                        a.on_db_ready();
                    }
                    json!({"ok": true})
                }
                Err(e) => json!({"ok": false, "error": e}),
            }
        }
        "start_bookkeeping" => {
            let run_vac = data
                .get("run_vacuum_check")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            match bk.start(run_vac) {
                Ok(()) => {
                    if let Some(a) = api {
                        a.on_db_ready();
                    }
                    json!({"ok": true})
                }
                Err(e) => json!({"ok": false, "error": e}),
            }
        }
        "stop_before_recording_flush" => {
            bk.stop_before_recording_flush();
            json!({"ok": true})
        }
        "flush_recordings_and_stop" => {
            bk.flush_recordings_and_stop();
            json!({"ok": true})
        }
        "segment_report" => match serde_json::from_value::<SegmentReport>(data.clone()) {
            Ok(report) => {
                bk.reports().push(report);
                json!({"ok": true})
            }
            Err(e) => json!({"ok": false, "error": format!("invalid segment_report: {e}")}),
        },
        "get_latest_stats" => {
            let stats = bk
                .stats()
                .map(|s| s.get_latest_stats())
                .unwrap_or_else(|| json!({}));
            json!({"ok": true, "stats": stats})
        }
        "get_stats_history" => {
            let keys: Option<Vec<String>> = data.get("keys").and_then(Value::as_array).map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(String::from)
                    .collect()
            });
            let history = bk
                .stats()
                .map(|s| s.get_stats_history(keys.as_deref()))
                .unwrap_or_default();
            json!({"ok": true, "history": history})
        }
        "get_camera_storage_usages" => {
            let usages = bk
                .storage()
                .map(|s| s.calculate_camera_usages())
                .unwrap_or_else(|| json!({}));
            json!({"ok": true, "usages": usages})
        }
        "update_genai_stats" => {
            if let Some(st) = bk.stats() {
                st.update_genai_stats(GenAiStatsCache {
                    review_description_speed: data
                        .get("review_description_speed")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0),
                    review_description_dps: data
                        .get("review_description_dps")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0),
                    object_description_speed: data
                        .get("object_description_speed")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0),
                    object_description_dps: data
                        .get("object_description_dps")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0),
                });
            }
            json!({"ok": true})
        }
        "db_insert_preview" => match bk.ensure_db(false) {
            Ok(db) => {
                let conn = db.lock();
                match conn.execute(
                    "INSERT INTO previews (id, camera, path, start_time, end_time, duration)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                    params![
                        data.get("id").and_then(Value::as_str).unwrap_or(""),
                        data.get("camera").and_then(Value::as_str).unwrap_or(""),
                        data.get("path").and_then(Value::as_str).unwrap_or(""),
                        data.get("start_time")
                            .and_then(Value::as_f64)
                            .unwrap_or(0.0),
                        data.get("end_time").and_then(Value::as_f64).unwrap_or(0.0),
                        data.get("duration").and_then(Value::as_f64).unwrap_or(0.0),
                    ],
                ) {
                    Ok(_) => json!({"ok": true}),
                    Err(e) => json!({"ok": false, "error": e.to_string()}),
                }
            }
            Err(e) => json!({"ok": false, "error": e}),
        },
        "db_create_embeddings_tables" => match bk.ensure_db(false) {
            Ok(db) => match db.create_embeddings_tables() {
                Ok(()) => json!({"ok": true}),
                Err(e) => json!({"ok": false, "error": e}),
            },
            Err(e) => json!({"ok": false, "error": e}),
        },
        "db_drop_embeddings_tables" => match bk.ensure_db(false) {
            Ok(db) => match db.drop_embeddings_tables() {
                Ok(()) => json!({"ok": true}),
                Err(e) => json!({"ok": false, "error": e}),
            },
            Err(e) => json!({"ok": false, "error": e}),
        },
        "db_upsert_embeddings" => match bk.ensure_db(false) {
            Ok(db) => {
                let table = data.get("table").and_then(Value::as_str).unwrap_or("");
                let column = data.get("column").and_then(Value::as_str).unwrap_or("");
                let mut items = Vec::new();
                if let Some(arr) = data.get("items").and_then(Value::as_array) {
                    for pair in arr {
                        if let Some(p) = pair.as_array()
                            && p.len() >= 2
                            && let (Some(id), Some(b64)) = (p[0].as_str(), p[1].as_str())
                            && let Ok(bytes) = base64::engine::general_purpose::STANDARD.decode(b64)
                        {
                            items.push((id.to_string(), bytes));
                        }
                    }
                }
                match db.upsert_embeddings(table, column, &items) {
                    Ok(()) => json!({"ok": true}),
                    Err(e) => json!({"ok": false, "error": e}),
                }
            }
            Err(e) => json!({"ok": false, "error": e}),
        },
        "db_delete_embeddings" => match bk.ensure_db(false) {
            Ok(db) => {
                let table = data.get("table").and_then(Value::as_str).unwrap_or("");
                let ids: Vec<String> = data
                    .get("ids")
                    .and_then(Value::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(Value::as_str)
                            .map(String::from)
                            .collect()
                    })
                    .unwrap_or_default();
                db.delete_embeddings(table, &ids);
                json!({"ok": true})
            }
            Err(e) => json!({"ok": false, "error": e}),
        },
        "db_insert_trigger" | "db_update_trigger" => match bk.ensure_db(false) {
            Ok(db) => {
                let embedding = data
                    .get("embedding_b64")
                    .and_then(Value::as_str)
                    .and_then(|s| base64::engine::general_purpose::STANDARD.decode(s).ok());
                let row = TriggerRow {
                    camera: data
                        .get("camera")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    name: data
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    trigger_type: data
                        .get("type")
                        .and_then(Value::as_str)
                        .unwrap_or("description")
                        .to_string(),
                    model: data
                        .get("model")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    data: data
                        .get("data")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    threshold: data.get("threshold").and_then(Value::as_f64).unwrap_or(0.5),
                    embedding,
                    triggering_event_id: data
                        .get("triggering_event_id")
                        .and_then(Value::as_str)
                        .map(String::from),
                    last_triggered: data.get("last_triggered").and_then(Value::as_f64),
                };
                let res = if op == "db_insert_trigger" {
                    db.insert_trigger(&row)
                } else {
                    db.update_trigger(&row)
                };
                match res {
                    Ok(()) => json!({"ok": true}),
                    Err(e) => json!({"ok": false, "error": e}),
                }
            }
            Err(e) => json!({"ok": false, "error": e}),
        },
        "db_update_trigger_fired" => match bk.ensure_db(false) {
            Ok(db) => {
                let camera = data.get("camera").and_then(Value::as_str).unwrap_or("");
                let name = data.get("name").and_then(Value::as_str).unwrap_or("");
                let event_id = data.get("event_id").and_then(Value::as_str).unwrap_or("");
                let ts = data.get("timestamp").and_then(Value::as_f64).unwrap_or(0.0);
                match db.update_trigger_fired(camera, name, event_id, ts) {
                    Ok(()) => json!({"ok": true}),
                    Err(e) => json!({"ok": false, "error": e}),
                }
            }
            Err(e) => json!({"ok": false, "error": e}),
        },
        "db_delete_triggers" => match bk.ensure_db(false) {
            Ok(db) => {
                let camera = data.get("camera").and_then(Value::as_str).unwrap_or("");
                let names: Vec<String> = data
                    .get("names")
                    .and_then(Value::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(Value::as_str)
                            .map(String::from)
                            .collect()
                    })
                    .unwrap_or_default();
                match db.delete_triggers(camera, &names) {
                    Ok(()) => json!({"ok": true}),
                    Err(e) => json!({"ok": false, "error": e}),
                }
            }
            Err(e) => json!({"ok": false, "error": e}),
        },
        topic => handle_topic(topic, data, disp, bk, api),
    }
}

#[cfg(test)]
mod proxy_tests {
    use super::*;

    #[test]
    fn detection_proxy_forwards_publications() {
        let dir = std::env::temp_dir().join(format!("frigate-proxy-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let pub_ep = format!("ipc://{}/pub", dir.display());
        let sub_ep = format!("ipc://{}/sub", dir.display());
        start_detection_proxy(&pub_ep, &sub_ep).unwrap();

        let ctx = zmq::Context::new();
        let sub = ctx.socket(zmq::SUB).unwrap();
        sub.set_subscribe(b"").unwrap();
        sub.connect(&sub_ep).unwrap();
        let publisher = ctx.socket(zmq::PUB).unwrap();
        publisher.connect(&pub_ep).unwrap();

        let got = (0..250).find_map(|_| {
            publisher.send("detection/x {}", 0).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(20));
            sub.recv_string(zmq::DONTWAIT).ok().and_then(Result::ok)
        });
        assert_eq!(got.as_deref(), Some("detection/x {}"));
    }
}
