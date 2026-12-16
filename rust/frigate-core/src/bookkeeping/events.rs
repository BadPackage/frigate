//! `EventProcessor`: maintains the `event` table from `event/update` and
//! `event_metadata/{sub_label,attribute}` ZMQ streams, forwards diffs to
//! `TimelineProcessor`, and emits `event/finalized`.

use std::collections::{HashMap, HashSet};
use std::sync::mpsc::Sender;
use std::sync::{Arc, RwLock};
use std::time::Duration;

use rusqlite::params;
use serde_json::{Map, Value, json};

use crate::config::CoreConfig;
use crate::db::CoreDb;
use crate::guard::StopSignal;

/// Message forwarded from `EventProcessor` to `TimelineProcessor`.
#[derive(Debug, Clone)]
pub struct TimelineInput {
    pub camera: String,
    pub source_type: String,
    pub event_type: String,
    pub prev_event_data: Option<Value>,
    pub event_data: Value,
}

/// Convert pixel `[xmin, ymin, xmax, ymax]` to relative `[x, y, w, h]`.
pub fn to_relative_box(width: u32, height: u32, box_px: &Value) -> Option<Value> {
    let arr = box_px.as_array()?;
    if arr.len() < 4 || width == 0 || height == 0 {
        return None;
    }
    let xmin = arr[0].as_f64()?;
    let ymin = arr[1].as_f64()?;
    let xmax = arr[2].as_f64()?;
    let ymax = arr[3].as_f64()?;
    let w = width as f64;
    let h = height as f64;
    Some(json!([
        xmin / w,
        ymin / h,
        (xmax - xmin) / w,
        (ymax - ymin) / h
    ]))
}

/// Exact port of `frigate/events/maintainer.py:should_update_db`.
pub fn should_update_db(prev: &Value, curr: &Value) -> bool {
    let prev_has_clip = prev
        .get("has_clip")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let prev_has_snap = prev
        .get("has_snapshot")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let curr_has_clip = curr
        .get("has_clip")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let curr_has_snap = curr
        .get("has_snapshot")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    // Always persist end_time for an already-saved event even if retention toggles off mid-event.
    if prev.get("end_time").is_none_or(Value::is_null)
        && !curr.get("end_time").is_none_or(Value::is_null)
        && (prev_has_clip || prev_has_snap)
    {
        return true;
    }

    if !(curr_has_clip || curr_has_snap) {
        return false;
    }

    if !prev_has_clip && !prev_has_snap {
        return true;
    }

    const TRACKED_FIELDS: &[&str] = &[
        "top_score",
        "entered_zones",
        "end_time",
        "average_estimated_speed",
        "velocity_angle",
        "recognized_license_plate",
        "path_data",
        "max_severity",
    ];

    TRACKED_FIELDS.iter().any(|k| prev.get(*k) != curr.get(*k))
}

/// Exact port of `frigate/events/maintainer.py:should_update_state`.
pub fn should_update_state(prev: &Value, curr: &Value) -> bool {
    if prev.get("stationary") != curr.get("stationary") {
        return true;
    }
    if prev.get("attributes") != curr.get("attributes") {
        return true;
    }
    if prev.get("sub_label") != curr.get("sub_label") {
        return true;
    }
    let zone_set = |v: &Value| -> HashSet<String> {
        v.get("current_zones")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(ToString::to_string)
                    .collect()
            })
            .unwrap_or_default()
    };
    zone_set(prev) != zone_set(curr)
}

type FinalizedSink = Box<dyn Fn(&str, &str, bool) + Send>;

pub struct EventProcessor {
    config: Arc<RwLock<CoreConfig>>,
    db: CoreDb,
    timeline_tx: Sender<TimelineInput>,
    events_in_process: HashMap<String, Value>,
    finalized_sink: Option<FinalizedSink>,
}

impl EventProcessor {
    pub fn new(
        config: Arc<RwLock<CoreConfig>>,
        db: CoreDb,
        timeline_tx: Sender<TimelineInput>,
    ) -> Self {
        Self {
            config,
            db,
            timeline_tx,
            events_in_process: HashMap::new(),
            finalized_sink: None,
        }
    }

    pub fn set_finalized_sink(&mut self, sink: impl Fn(&str, &str, bool) + Send + 'static) {
        self.finalized_sink = Some(Box::new(sink));
    }

    /// Run the ZMQ event loop until `stop` is signaled.
    pub fn run(mut self, stop: StopSignal) {
        if let Err(e) = self.db.close_dangling_events_on_startup() {
            crate::warning!("Failed closing dangling events on startup: {e}");
        }

        let (proxy_sub, proxy_pub) = {
            let cfg = self.config.read().unwrap();
            (cfg.ipc.proxy_sub.clone(), cfg.ipc.proxy_pub.clone())
        };

        let ctx = zmq::Context::new();
        let sub_events = ctx.socket(zmq::SUB).expect("event/update SUB socket");
        let _ = sub_events.set_linger(0);
        let _ = sub_events.set_rcvtimeo(500);
        let _ = sub_events.set_subscribe(b"event/update");
        if let Err(e) = sub_events.connect(&proxy_sub) {
            crate::error!("EventProcessor connect {proxy_sub} failed: {e}");
            return;
        }

        let sub_meta = ctx.socket(zmq::SUB).expect("event_metadata SUB socket");
        let _ = sub_meta.set_linger(0);
        let _ = sub_meta.set_rcvtimeo(0);
        let _ = sub_meta.set_subscribe(b"event_metadata/");
        if let Err(e) = sub_meta.connect(&proxy_sub) {
            crate::error!("EventProcessor meta connect {proxy_sub} failed: {e}");
            return;
        }

        let pub_end = ctx.socket(zmq::PUB).expect("event/finalized PUB socket");
        let _ = pub_end.set_linger(0);
        if let Err(e) = pub_end.connect(&proxy_pub) {
            crate::warning!("EventProcessor pub connect {proxy_pub} failed: {e}");
        }

        let pub_arc = Arc::new(std::sync::Mutex::new(pub_end));
        let pub_clone = pub_arc.clone();
        self.set_finalized_sink(move |event_id, camera, updated_db| {
            let msg = format!("event/finalized {}", json!([event_id, camera, updated_db]));
            if let Ok(sock) = pub_clone.lock() {
                let _ = sock.send(&msg, 0);
            }
        });

        while !stop.is_stopped() {
            // Drain non-blocking metadata updates first
            while let Ok(Ok(raw)) = sub_meta.recv_string(zmq::DONTWAIT) {
                if let Some((topic, body)) = raw.split_once(' ')
                    && let Ok(payload) = serde_json::from_str::<Value>(body)
                {
                    self.handle_metadata_update(topic, &payload);
                }
            }

            match sub_events.recv_string(0) {
                Ok(Ok(raw)) => {
                    if let Some((_, body)) = raw.split_once(' ')
                        && let Ok(Value::Array(arr)) = serde_json::from_str::<Value>(body)
                        && arr.len() >= 5
                    {
                        let source_type = arr[0].as_str().unwrap_or("");
                        let event_type = arr[1].as_str().unwrap_or("");
                        let camera = arr[2].as_str().unwrap_or("");
                        let event_data = arr[4].clone();
                        self.process_update(source_type, event_type, camera, event_data);
                    }
                }
                Err(zmq::Error::EAGAIN) => {}
                Err(e) => {
                    crate::warning!("EventProcessor recv error: {e}");
                    if stop.wait_timeout(Duration::from_millis(200)) {
                        break;
                    }
                }
                Ok(Err(_)) => {}
            }
        }
    }

    pub fn handle_metadata_update(&self, topic: &str, payload: &Value) {
        let sub_topic = topic.strip_prefix("event_metadata/").unwrap_or(topic);
        let Some(arr) = payload.as_array() else {
            return;
        };
        match sub_topic {
            "sub_label" if arr.len() >= 3 => {
                let Some(event_id) = arr[0].as_str() else {
                    return;
                };
                let sub_label = arr[1].as_str();
                let score = arr[2].as_f64();
                self.set_sub_label(event_id, sub_label, score);
            }
            "attribute" if arr.len() >= 4 => {
                let Some(event_id) = arr[0].as_str() else {
                    return;
                };
                let Some(field_name) = arr[1].as_str() else {
                    return;
                };
                let field_value = if arr[2].is_null() {
                    None
                } else {
                    Some(&arr[2])
                };
                let score = arr[3].as_f64();
                self.set_object_attribute(event_id, field_name, field_value, score);
            }
            _ => {}
        }
    }

    pub fn process_update(
        &mut self,
        source_type: &str,
        event_type: &str,
        camera: &str,
        event_data: Value,
    ) {
        match source_type {
            "tracked_object" => {
                let Some(event_id) = event_data
                    .get("id")
                    .and_then(Value::as_str)
                    .map(String::from)
                else {
                    return;
                };
                let prev = self.events_in_process.get(&event_id).cloned();
                let _ = self.timeline_tx.send(TimelineInput {
                    camera: camera.to_string(),
                    source_type: "tracked_object".to_string(),
                    event_type: event_type.to_string(),
                    prev_event_data: prev,
                    event_data: event_data.clone(),
                });

                if event_type == "start" || !self.events_in_process.contains_key(&event_id) {
                    self.events_in_process.insert(event_id, event_data);
                    return;
                }

                self.handle_object_detection(event_type, camera, event_data);
            }
            "api" => {
                let _ = self.timeline_tx.send(TimelineInput {
                    camera: camera.to_string(),
                    source_type: "api".to_string(),
                    event_type: event_type.to_string(),
                    prev_event_data: Some(json!({})),
                    event_data: event_data.clone(),
                });
                self.handle_external_detection(event_type, &event_data);
            }
            _ => {}
        }
    }

    fn handle_object_detection(&mut self, event_type: &str, camera: &str, mut event_data: Value) {
        let Some(event_id) = event_data
            .get("id")
            .and_then(Value::as_str)
            .map(String::from)
        else {
            return;
        };
        let Some(prev) = self.events_in_process.get(&event_id).cloned() else {
            return;
        };

        let mut updated_db = false;
        if should_update_db(&prev, &event_data) {
            updated_db = true;

            let (width, height, model_hash, model_type, detector_type, custom_attrs) = {
                let cfg = self.config.read().unwrap();
                let Some(cam_cfg) = cfg.cameras.get(camera) else {
                    return;
                };
                let (Some(w), Some(h)) = (cam_cfg.detect.width, cam_cfg.detect.height) else {
                    return;
                };
                (
                    w,
                    h,
                    cam_cfg.model_hash.clone(),
                    cam_cfg.model_type.clone(),
                    cam_cfg.detector_type.clone(),
                    cfg.custom_attribute_models.clone(),
                )
            };

            // Sticky has_clip / has_snapshot flags once enabled
            if let Some(obj) = event_data.as_object_mut() {
                if prev.get("has_clip").and_then(Value::as_bool) == Some(true) {
                    obj.insert("has_clip".to_string(), Value::Bool(true));
                }
                if prev.get("has_snapshot").and_then(Value::as_bool) == Some(true) {
                    obj.insert("has_snapshot".to_string(), Value::Bool(true));
                }
            }

            let snap = event_data.get("snapshot").filter(|v| !v.is_null());
            let (score, region, rbox, attrs, snap_ft, snap_area, snap_speed) = match snap {
                Some(s) => {
                    let score = s.get("score").cloned().unwrap_or(Value::Null);
                    let region = s
                        .get("region")
                        .and_then(|b| to_relative_box(width, height, b))
                        .unwrap_or(Value::Null);
                    let rbox = s
                        .get("box")
                        .and_then(|b| to_relative_box(width, height, b))
                        .unwrap_or(Value::Null);
                    let attrs = s
                        .get("attributes")
                        .and_then(Value::as_array)
                        .map(|arr| {
                            Value::Array(
                                arr.iter()
                                    .map(|a| {
                                        json!({
                                            "box": a.get("box").and_then(|b| to_relative_box(width, height, b)).unwrap_or(Value::Null),
                                            "label": a.get("label").cloned().unwrap_or(Value::Null),
                                            "score": a.get("score").cloned().unwrap_or(Value::Null),
                                        })
                                    })
                                    .collect(),
                            )
                        })
                        .unwrap_or(Value::Null);
                    let snap_ft = s.get("frame_time").cloned().unwrap_or(Value::Null);
                    let snap_area = s.get("area").cloned().unwrap_or(Value::Null);
                    let snap_speed = s
                        .get("current_estimated_speed")
                        .cloned()
                        .unwrap_or(Value::Null);
                    (score, region, rbox, attrs, snap_ft, snap_area, snap_speed)
                }
                None => (
                    Value::Null,
                    Value::Null,
                    Value::Null,
                    Value::Null,
                    Value::Null,
                    Value::Null,
                    Value::Null,
                ),
            };

            let mut data_map = Map::new();
            data_map.insert("box".to_string(), rbox);
            data_map.insert("region".to_string(), region);
            data_map.insert("score".to_string(), score);
            data_map.insert(
                "top_score".to_string(),
                event_data.get("top_score").cloned().unwrap_or(Value::Null),
            );
            data_map.insert("attributes".to_string(), attrs);
            data_map.insert(
                "snapshot_clean".to_string(),
                Value::Bool(
                    event_data
                        .get("snapshot_clean")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                ),
            );
            data_map.insert("snapshot_frame_time".to_string(), snap_ft);
            data_map.insert("snapshot_area".to_string(), snap_area);
            data_map.insert("snapshot_estimated_speed".to_string(), snap_speed);
            data_map.insert(
                "average_estimated_speed".to_string(),
                event_data
                    .get("average_estimated_speed")
                    .cloned()
                    .unwrap_or(json!(0.0)),
            );
            data_map.insert(
                "velocity_angle".to_string(),
                event_data
                    .get("velocity_angle")
                    .cloned()
                    .unwrap_or(json!(0.0)),
            );
            data_map.insert("type".to_string(), json!("object"));
            data_map.insert(
                "max_severity".to_string(),
                event_data
                    .get("max_severity")
                    .cloned()
                    .unwrap_or(Value::Null),
            );
            data_map.insert(
                "path_data".to_string(),
                event_data.get("path_data").cloned().unwrap_or(Value::Null),
            );

            let sub_label_col: Option<String> =
                if let Some(arr) = event_data.get("sub_label").and_then(Value::as_array) {
                    if arr.len() >= 2 {
                        data_map.insert("sub_label_score".to_string(), arr[1].clone());
                        arr[0].as_str().map(String::from)
                    } else {
                        None
                    }
                } else {
                    None
                };

            if let Some(arr) = event_data
                .get("recognized_license_plate")
                .and_then(Value::as_array)
                && arr.len() >= 2
            {
                data_map.insert("recognized_license_plate".to_string(), arr[0].clone());
                data_map.insert("recognized_license_plate_score".to_string(), arr[1].clone());
            }

            for attr_name in &custom_attrs {
                if let Some(arr) = event_data.get(attr_name).and_then(Value::as_array)
                    && arr.len() >= 2
                {
                    data_map.insert(attr_name.clone(), arr[0].clone());
                    data_map.insert(format!("{attr_name}_score"), arr[1].clone());
                }
            }

            let label = event_data
                .get("label")
                .and_then(Value::as_str)
                .unwrap_or("");
            let start_time = event_data
                .get("start_time")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let end_time = event_data.get("end_time").and_then(Value::as_f64);
            let zones_json = event_data
                .get("entered_zones")
                .map(|z| z.to_string())
                .unwrap_or_else(|| "[]".to_string());
            let thumbnail: Option<String> = event_data
                .get("thumbnail")
                .and_then(Value::as_str)
                .map(String::from);
            let has_clip = event_data
                .get("has_clip")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let has_snapshot = event_data
                .get("has_snapshot")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let data_json = Value::Object(data_map).to_string();

            let conn = self.db.lock();
            let res = if let Some(ref sl) = sub_label_col {
                conn.execute(
                    "INSERT INTO event
                     (id, label, camera, start_time, end_time, zones, thumbnail,
                      has_clip, has_snapshot, model_hash, model_type, detector_type,
                      sub_label, data)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)
                     ON CONFLICT(id) DO UPDATE SET
                      label = excluded.label,
                      camera = excluded.camera,
                      start_time = excluded.start_time,
                      end_time = excluded.end_time,
                      zones = excluded.zones,
                      thumbnail = excluded.thumbnail,
                      has_clip = excluded.has_clip,
                      has_snapshot = excluded.has_snapshot,
                      model_hash = excluded.model_hash,
                      model_type = excluded.model_type,
                      detector_type = excluded.detector_type,
                      sub_label = excluded.sub_label,
                      data = excluded.data",
                    params![
                        event_id,
                        label,
                        camera,
                        start_time,
                        end_time,
                        zones_json,
                        thumbnail,
                        has_clip,
                        has_snapshot,
                        model_hash,
                        model_type,
                        detector_type,
                        sl,
                        data_json,
                    ],
                )
            } else {
                conn.execute(
                    "INSERT INTO event
                     (id, label, camera, start_time, end_time, zones, thumbnail,
                      has_clip, has_snapshot, model_hash, model_type, detector_type, data)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)
                     ON CONFLICT(id) DO UPDATE SET
                      label = excluded.label,
                      camera = excluded.camera,
                      start_time = excluded.start_time,
                      end_time = excluded.end_time,
                      zones = excluded.zones,
                      thumbnail = excluded.thumbnail,
                      has_clip = excluded.has_clip,
                      has_snapshot = excluded.has_snapshot,
                      model_hash = excluded.model_hash,
                      model_type = excluded.model_type,
                      detector_type = excluded.detector_type,
                      data = excluded.data",
                    params![
                        event_id,
                        label,
                        camera,
                        start_time,
                        end_time,
                        zones_json,
                        thumbnail,
                        has_clip,
                        has_snapshot,
                        model_hash,
                        model_type,
                        detector_type,
                        data_json,
                    ],
                )
            };
            if let Err(e) = res {
                crate::warning!("EventProcessor upsert {event_id} failed: {e}");
            }
        }

        if updated_db || should_update_state(&prev, &event_data) {
            self.events_in_process.insert(event_id.clone(), event_data);
        }

        if event_type == "end" {
            self.events_in_process.remove(&event_id);
            if let Some(sink) = &self.finalized_sink {
                sink(&event_id, camera, updated_db);
            }
        }
    }

    fn handle_external_detection(&self, event_type: &str, event_data: &Value) {
        let camera = event_data
            .get("camera")
            .and_then(Value::as_str)
            .unwrap_or("");
        if camera.starts_with("_replay_") {
            return;
        }
        let Some(event_id) = event_data.get("id").and_then(Value::as_str) else {
            return;
        };

        if event_type == "start" {
            let label = event_data
                .get("label")
                .and_then(Value::as_str)
                .unwrap_or("");
            let sub_label = event_data.get("sub_label").and_then(Value::as_str);
            let start_time = event_data
                .get("start_time")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let end_time = event_data.get("end_time").and_then(Value::as_f64);
            let thumbnail = event_data.get("thumbnail").and_then(Value::as_str);
            let has_clip = event_data
                .get("has_clip")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let has_snapshot = event_data
                .get("has_snapshot")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let score = event_data.get("score").cloned().unwrap_or(json!(0.0));
            let ev_type = event_data
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("api");

            let mut data_map = Map::new();
            data_map.insert("type".to_string(), json!(ev_type));
            data_map.insert("score".to_string(), score.clone());
            data_map.insert("top_score".to_string(), score.clone());
            data_map.insert(
                "snapshot_clean".to_string(),
                Value::Bool(
                    event_data
                        .get("snapshot_clean")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                ),
            );
            if let Some(draw) = event_data.get("draw").filter(|v| !v.is_null()) {
                data_map.insert("draw".to_string(), draw.clone());
            }
            if let Some(plate) = event_data
                .get("recognized_license_plate")
                .filter(|v| !v.is_null())
            {
                data_map.insert("recognized_license_plate".to_string(), plate.clone());
                data_map.insert("recognized_license_plate_score".to_string(), score);
            }

            let conn = self.db.lock();
            if let Err(e) = conn.execute(
                "INSERT INTO event
                 (id, label, sub_label, camera, start_time, end_time, thumbnail,
                  has_clip, has_snapshot, zones, data)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, '[]', ?10)",
                params![
                    event_id,
                    label,
                    sub_label,
                    camera,
                    start_time,
                    end_time,
                    thumbnail,
                    has_clip,
                    has_snapshot,
                    Value::Object(data_map).to_string(),
                ],
            ) {
                crate::warning!("EventProcessor external insert {event_id} failed: {e}");
            }
        } else if event_type == "end" {
            let end_time = event_data.get("end_time").and_then(Value::as_f64);
            let conn = self.db.lock();
            if let Err(e) = conn.execute(
                "UPDATE event SET end_time = ?1 WHERE id = ?2",
                params![end_time, event_id],
            ) {
                crate::warning!("EventProcessor external end {event_id} failed: {e}");
            }
        }
    }

    pub fn set_sub_label(&self, event_id: &str, sub_label: Option<&str>, score: Option<f64>) {
        let conn = self.db.lock();
        let row: Option<String> = conn
            .query_row("SELECT data FROM event WHERE id = ?1", [event_id], |r| {
                r.get(0)
            })
            .ok();
        let Some(data_raw) = row else {
            return;
        };
        let mut data: Value =
            serde_json::from_str(&data_raw).unwrap_or_else(|_| Value::Object(Map::new()));
        if let Some(map) = data.as_object_mut() {
            if sub_label.is_none() {
                map.insert("sub_label_score".to_string(), Value::Null);
            } else if let Some(s) = score {
                map.insert("sub_label_score".to_string(), json!(s));
            }
        }
        let _ = conn.execute(
            "UPDATE event SET sub_label = ?1, data = ?2 WHERE id = ?3",
            params![sub_label, data.to_string(), event_id],
        );

        // Update matching timeline entries
        let patch = json!({"sub_label": [sub_label, score]}).to_string();
        let _ = conn.execute(
            "UPDATE timeline SET data = json_patch(data, ?1) WHERE source_id = ?2",
            params![patch, event_id],
        );

        // Sync ended ReviewSegment containing this event_id
        let pattern = format!("%\"{event_id}\"%");
        let review_row: Option<(String, String)> = conn
            .query_row(
                "SELECT id, data FROM reviewsegment
                 WHERE json_extract(data, '$.detections') LIKE ?1 AND end_time IS NOT NULL
                 LIMIT 1",
                [&pattern],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .ok();

        if let Some((rev_id, rev_data_raw)) = review_row
            && let Ok(mut rev_data) = serde_json::from_str::<Value>(&rev_data_raw)
        {
            let det_ids: Vec<String> = rev_data
                .get("detections")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .map(String::from)
                        .collect()
                })
                .unwrap_or_default();

            if !det_ids.is_empty() {
                let placeholders = vec!["?"; det_ids.len()].join(",");
                let sql =
                    format!("SELECT id, label, sub_label FROM event WHERE id IN ({placeholders})");
                let mut sub_labels: Vec<String> = Vec::new();
                let mut objects: Vec<String> = Vec::new();
                if let Ok(mut stmt) = conn.prepare(&sql) {
                    let params_vec: Vec<&dyn rusqlite::ToSql> =
                        det_ids.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
                    if let Ok(rows) = stmt.query_map(params_vec.as_slice(), |r| {
                        Ok((
                            r.get::<_, String>(0)?,
                            r.get::<_, String>(1)?,
                            r.get::<_, Option<String>>(2)?,
                        ))
                    }) {
                        for r in rows.flatten() {
                            let (_id, lbl, sl) = r;
                            if let Some(s) = sl.filter(|s| !s.is_empty()) {
                                if !sub_labels.contains(&s) {
                                    sub_labels.push(s);
                                }
                                objects.push(format!("{lbl}-verified"));
                            } else {
                                objects.push(lbl);
                            }
                        }
                    }
                }
                if let Some(m) = rev_data.as_object_mut() {
                    m.insert("sub_labels".to_string(), json!(sub_labels));
                    m.insert("objects".to_string(), json!(objects));
                }
                let _ = conn.execute(
                    "UPDATE reviewsegment SET data = ?1 WHERE id = ?2",
                    params![rev_data.to_string(), rev_id],
                );
            }
        }
    }

    pub fn set_object_attribute(
        &self,
        event_id: &str,
        field_name: &str,
        field_value: Option<&Value>,
        score: Option<f64>,
    ) {
        let conn = self.db.lock();
        let row: Option<String> = conn
            .query_row("SELECT data FROM event WHERE id = ?1", [event_id], |r| {
                r.get(0)
            })
            .ok();
        let Some(data_raw) = row else {
            return;
        };
        let mut data: Value =
            serde_json::from_str(&data_raw).unwrap_or_else(|_| Value::Object(Map::new()));
        if let Some(map) = data.as_object_mut() {
            match field_value {
                None => {
                    map.insert(field_name.to_string(), Value::Null);
                    map.insert(format!("{field_name}_score"), Value::Null);
                }
                Some(v) => {
                    map.insert(field_name.to_string(), v.clone());
                    if let Some(s) = score {
                        map.insert(format!("{field_name}_score"), json!(s));
                    }
                }
            }
        }
        let _ = conn.execute(
            "UPDATE event SET data = ?1 WHERE id = ?2",
            params![data.to_string(), event_id],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::CameraCoreConfig;
    use std::sync::mpsc;

    #[test]
    fn should_update_db_matches_python_rules() {
        let base = json!({
            "has_clip": false,
            "has_snapshot": false,
            "top_score": 0.7,
            "entered_zones": [],
            "end_time": null,
            "max_severity": null
        });
        // Ignored when neither has_clip nor has_snapshot
        let mut changed_sev = base.clone();
        changed_sev["max_severity"] = json!("alert");
        assert!(!should_update_db(&base, &changed_sev));

        // Saved once has_clip becomes true
        let mut saved = base.clone();
        saved["has_clip"] = json!(true);
        assert!(should_update_db(&base, &saved));

        // max_severity change triggers update on saved event
        let mut saved_alert = saved.clone();
        saved_alert["max_severity"] = json!("alert");
        assert!(should_update_db(&saved, &saved_alert));

        // Ending a previously saved event updates even if has_clip turned false
        let mut ended_off = base.clone();
        ended_off["end_time"] = json!(100.0);
        assert!(should_update_db(&saved, &ended_off));
    }

    #[test]
    fn event_processor_inserts_updates_and_syncs_sub_label() {
        let db = CoreDb::open_in_memory().unwrap();
        let mut cfg = CoreConfig::default();
        let mut cam = CameraCoreConfig::default();
        cam.detect.width = Some(1000);
        cam.detect.height = Some(500);
        cam.model_hash = Some("abc".to_string());
        cam.model_type = Some("ssd".to_string());
        cam.detector_type = Some("onnx".to_string());
        cfg.cameras.insert("front".to_string(), cam);

        let (tx, _rx) = mpsc::channel();
        let mut proc = EventProcessor::new(Arc::new(RwLock::new(cfg)), db.clone(), tx);

        let start = json!({
            "id": "ev-1",
            "label": "person",
            "start_time": 100.0,
            "end_time": null,
            "top_score": 0.8,
            "entered_zones": [],
            "current_zones": [],
            "has_clip": false,
            "has_snapshot": false,
            "stationary": false,
            "attributes": {},
            "sub_label": null,
            "snapshot": null
        });
        proc.process_update("tracked_object", "start", "front", start.clone());

        let mut upd = start.clone();
        upd["has_clip"] = json!(true);
        upd["entered_zones"] = json!(["yard"]);
        upd["snapshot"] = json!({
            "score": 0.85,
            "region": [0, 0, 500, 250],
            "box": [100, 50, 300, 250],
            "attributes": [],
            "frame_time": 101.0,
            "area": 40000,
            "current_estimated_speed": 1.5
        });
        proc.process_update("tracked_object", "update", "front", upd);

        let (zones, data_str): (String, String) = db
            .lock()
            .query_row("SELECT zones, data FROM event WHERE id = 'ev-1'", [], |r| {
                Ok((r.get(0)?, r.get(1)?))
            })
            .unwrap();
        assert_eq!(zones, r#"["yard"]"#);
        let data: Value = serde_json::from_str(&data_str).unwrap();
        assert_eq!(data["box"], json!([0.1, 0.1, 0.2, 0.4]));
        assert_eq!(data["score"], json!(0.85));

        // Insert ended reviewsegment referencing ev-1, then set_sub_label
        db.lock()
            .execute(
                "INSERT INTO reviewsegment (id, camera, start_time, end_time, severity, thumb_path, data)
                 VALUES ('rev-1', 'front', 100.0, 110.0, 'alert', '/tmp/t.webp', ?1)",
                [json!({"detections": ["ev-1"], "objects": ["person"], "sub_labels": []}).to_string()],
            )
            .unwrap();
        proc.set_sub_label("ev-1", Some("Alice"), Some(0.92));

        let rev_data_str: String = db
            .lock()
            .query_row(
                "SELECT data FROM reviewsegment WHERE id = 'rev-1'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        let rev_data: Value = serde_json::from_str(&rev_data_str).unwrap();
        assert_eq!(rev_data["sub_labels"], json!(["Alice"]));
        assert_eq!(rev_data["objects"], json!(["person-verified"]));
    }
}
