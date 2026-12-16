//! `TimelineProcessor`: converts event lifecycle diffs from `EventProcessor`
//! into `timeline` table rows, buffering unsaved events in `pre_event_cache`
//! until `has_clip` or `has_snapshot` becomes true.

use std::collections::{HashMap, HashSet};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use rusqlite::params;
use serde_json::{Map, Value, json};

use crate::bookkeeping::events::{TimelineInput, to_relative_box};
use crate::config::CoreConfig;
use crate::db::CoreDb;
use crate::guard::StopSignal;

#[derive(Debug, Clone)]
struct TimelineEntry {
    timestamp: f64,
    camera: String,
    source: String,
    source_id: String,
    class_type: String,
    data: Value,
}

pub struct TimelineProcessor {
    config: Arc<RwLock<CoreConfig>>,
    db: CoreDb,
    pre_event_cache: HashMap<String, Vec<TimelineEntry>>,
}

impl TimelineProcessor {
    pub fn new(config: Arc<RwLock<CoreConfig>>, db: CoreDb) -> Self {
        Self {
            config,
            db,
            pre_event_cache: HashMap::new(),
        }
    }

    pub fn run(mut self, rx: Receiver<TimelineInput>, stop: StopSignal) {
        while !stop.is_stopped() {
            match rx.recv_timeout(Duration::from_secs(1)) {
                Ok(msg) => self.handle_input(msg),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        // Drain any remaining queued messages before exit
        while let Ok(msg) = rx.try_recv() {
            self.handle_input(msg);
        }
    }

    pub fn handle_input(&mut self, msg: TimelineInput) {
        match msg.source_type.as_str() {
            "tracked_object" => {
                if msg.event_type != "start" && msg.prev_event_data.is_none() {
                    return;
                }
                self.handle_object_detection(
                    &msg.camera,
                    &msg.event_type,
                    msg.prev_event_data.as_ref(),
                    &msg.event_data,
                );
            }
            "api" => {
                self.handle_api_entry(&msg.camera, &msg.event_type, &msg.event_data);
            }
            _ => {}
        }
    }

    fn insert_entry(&self, entry: &TimelineEntry) {
        let conn = self.db.lock();
        if let Err(e) = conn.execute(
            "INSERT INTO timeline (timestamp, camera, source, source_id, class_type, data)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                entry.timestamp,
                entry.camera,
                entry.source,
                entry.source_id,
                entry.class_type,
                entry.data.to_string(),
            ],
        ) {
            crate::warning!("TimelineProcessor insert failed: {e}");
        }
    }

    fn insert_or_save(&mut self, entry: TimelineEntry, event_data: &Value) {
        let has_clip = event_data
            .get("has_clip")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let has_snapshot = event_data
            .get("has_snapshot")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let id = entry.source_id.clone();

        if !has_clip && !has_snapshot {
            self.pre_event_cache.entry(id).or_default().push(entry);
            return;
        }

        if let Some(cached) = self.pre_event_cache.remove(&id) {
            for item in &cached {
                self.insert_entry(item);
            }
        }
        self.insert_entry(&entry);
    }

    fn handle_object_detection(
        &mut self,
        camera: &str,
        event_type: &str,
        prev_event_data: Option<&Value>,
        event_data: &Value,
    ) {
        let (width, height) = {
            let cfg = self.config.read().unwrap();
            let Some(cam) = cfg.cameras.get(camera) else {
                return;
            };
            let (Some(w), Some(h)) = (cam.detect.width, cam.detect.height) else {
                return;
            };
            (w, h)
        };

        let Some(event_id) = event_data.get("id").and_then(Value::as_str) else {
            return;
        };

        // Backfill sub_label on pre-event cached entries if it changed
        if let Some(prev) = prev_event_data
            && prev.get("sub_label") != event_data.get("sub_label")
            && let Some(cached) = self.pre_event_cache.get_mut(event_id)
        {
            let new_sl = event_data.get("sub_label").cloned().unwrap_or(Value::Null);
            for item in cached.iter_mut() {
                if let Some(map) = item.data.as_object_mut() {
                    map.insert("sub_label".to_string(), new_sl.clone());
                }
            }
        }

        let base_data = || -> Map<String, Value> {
            let mut m = Map::new();
            m.insert(
                "box".to_string(),
                event_data
                    .get("box")
                    .and_then(|b| to_relative_box(width, height, b))
                    .unwrap_or(Value::Null),
            );
            m.insert(
                "label".to_string(),
                event_data.get("label").cloned().unwrap_or(Value::Null),
            );
            m.insert(
                "sub_label".to_string(),
                event_data.get("sub_label").cloned().unwrap_or(Value::Null),
            );
            m.insert(
                "region".to_string(),
                event_data
                    .get("region")
                    .and_then(|b| to_relative_box(width, height, b))
                    .unwrap_or(Value::Null),
            );
            m.insert("attribute".to_string(), json!(""));
            m.insert(
                "score".to_string(),
                event_data.get("score").cloned().unwrap_or(Value::Null),
            );
            m.insert(
                "computed_score".to_string(),
                event_data
                    .get("computed_score")
                    .cloned()
                    .unwrap_or(Value::Null),
            );
            m.insert(
                "top_score".to_string(),
                event_data.get("top_score").cloned().unwrap_or(Value::Null),
            );
            m
        };

        let timestamp = event_data
            .get("frame_time")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);

        let make_entry = |class_type: &str, data_map: Map<String, Value>| TimelineEntry {
            timestamp,
            camera: camera.to_string(),
            source: "tracked_object".to_string(),
            source_id: event_id.to_string(),
            class_type: class_type.to_string(),
            data: Value::Object(data_map),
        };

        match event_type {
            "start" => {
                self.insert_or_save(make_entry("visible", base_data()), event_data);
            }
            "update" => {
                let Some(prev) = prev_event_data else {
                    return;
                };

                // 1. Zone entry change
                let prev_zones = extract_zone_set(prev);
                let curr_zones = extract_zone_set(event_data);
                let stationary = event_data
                    .get("stationary")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                if prev_zones != curr_zones && !stationary && !curr_zones.is_empty() {
                    let mut m = base_data();
                    m.insert(
                        "zones".to_string(),
                        event_data
                            .get("current_zones")
                            .cloned()
                            .unwrap_or_else(|| json!([])),
                    );
                    self.insert_or_save(make_entry("entered_zone", m), event_data);
                }

                // 2. Stationary status change
                let prev_stationary = prev
                    .get("stationary")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                if prev_stationary != stationary {
                    let cls = if stationary { "stationary" } else { "active" };
                    self.insert_or_save(make_entry(cls, base_data()), event_data);
                }

                // 3. First attribute appeared (empty -> non-empty transition)
                let prev_attrs_empty = prev
                    .get("attributes")
                    .and_then(Value::as_object)
                    .is_none_or(Map::is_empty);
                let curr_attrs = event_data.get("attributes").and_then(Value::as_object);
                if prev_attrs_empty
                    && let Some(attrs) = curr_attrs
                    && let Some((first_attr, _)) = attrs.iter().next()
                {
                    let mut m = base_data();
                    m.insert("attribute".to_string(), json!(first_attr));
                    if let Some(curr_list) = event_data
                        .get("current_attributes")
                        .and_then(Value::as_array)
                        && let Some(first) = curr_list.first()
                        && let Some(abox) = first
                            .get("box")
                            .and_then(|b| to_relative_box(width, height, b))
                    {
                        m.insert("attribute_box".to_string(), abox);
                    }
                    self.insert_or_save(make_entry("attribute", m), event_data);
                }
            }
            "end" => {
                self.insert_or_save(make_entry("gone", base_data()), event_data);
                self.pre_event_cache.remove(event_id);
            }
            _ => {}
        }
    }

    fn handle_api_entry(&self, camera: &str, event_type: &str, event_data: &Value) {
        if event_type != "start" {
            return;
        }
        let Some(event_id) = event_data.get("id").and_then(Value::as_str) else {
            return;
        };
        let ev_type = event_data
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("api");
        let (source, class_type) = if ev_type == "audio" {
            ("audio", "heard")
        } else {
            ("api", "external")
        };
        let entry = TimelineEntry {
            timestamp: event_data
                .get("start_time")
                .and_then(Value::as_f64)
                .unwrap_or(0.0),
            camera: camera.to_string(),
            source: source.to_string(),
            source_id: event_id.to_string(),
            class_type: class_type.to_string(),
            data: json!({
                "label": event_data.get("label").cloned().unwrap_or(Value::Null),
                "sub_label": event_data.get("sub_label").cloned().unwrap_or(Value::Null),
            }),
        };
        self.insert_entry(&entry);
    }
}

fn extract_zone_set(v: &Value) -> HashSet<String> {
    v.get("current_zones")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(ToString::to_string)
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::CameraCoreConfig;

    #[test]
    fn unsaved_event_writes_nothing_and_clears_cache_on_end() {
        let db = CoreDb::open_in_memory().unwrap();
        let mut cfg = CoreConfig::default();
        let mut cam = CameraCoreConfig::default();
        cam.detect.width = Some(1000);
        cam.detect.height = Some(1000);
        cfg.cameras.insert("front".to_string(), cam);
        let mut proc = TimelineProcessor::new(Arc::new(RwLock::new(cfg)), db.clone());

        let base = json!({
            "id": "ev-unsaved",
            "label": "person",
            "frame_time": 100.0,
            "box": [0, 0, 100, 100],
            "region": [0, 0, 200, 200],
            "score": 0.7,
            "has_clip": false,
            "has_snapshot": false,
            "stationary": false,
            "current_zones": [],
            "attributes": {}
        });
        proc.handle_input(TimelineInput {
            camera: "front".into(),
            source_type: "tracked_object".into(),
            event_type: "start".into(),
            prev_event_data: None,
            event_data: base.clone(),
        });
        proc.handle_input(TimelineInput {
            camera: "front".into(),
            source_type: "tracked_object".into(),
            event_type: "end".into(),
            prev_event_data: Some(base.clone()),
            event_data: base,
        });

        let count: i64 = db
            .lock()
            .query_row("SELECT COUNT(*) FROM timeline", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 0);
        assert!(proc.pre_event_cache.is_empty());
    }

    #[test]
    fn pre_event_cache_flushes_with_backfilled_sub_label_once_saved() {
        let db = CoreDb::open_in_memory().unwrap();
        let mut cfg = CoreConfig::default();
        let mut cam = CameraCoreConfig::default();
        cam.detect.width = Some(1000);
        cam.detect.height = Some(1000);
        cfg.cameras.insert("front".to_string(), cam);
        let mut proc = TimelineProcessor::new(Arc::new(RwLock::new(cfg)), db.clone());

        let start = json!({
            "id": "ev-saved",
            "label": "person",
            "frame_time": 100.0,
            "box": [0, 0, 100, 100],
            "region": [0, 0, 200, 200],
            "score": 0.8,
            "sub_label": null,
            "has_clip": false,
            "has_snapshot": false,
            "stationary": false,
            "current_zones": [],
            "attributes": {}
        });
        proc.handle_input(TimelineInput {
            camera: "front".into(),
            source_type: "tracked_object".into(),
            event_type: "start".into(),
            prev_event_data: None,
            event_data: start.clone(),
        });

        let mut upd = start.clone();
        upd["frame_time"] = json!(101.0);
        upd["has_clip"] = json!(true);
        upd["sub_label"] = json!(["Bob", 0.9]);
        upd["current_zones"] = json!(["porch"]);
        proc.handle_input(TimelineInput {
            camera: "front".into(),
            source_type: "tracked_object".into(),
            event_type: "update".into(),
            prev_event_data: Some(start),
            event_data: upd,
        });

        let rows: Vec<(String, String)> = db
            .lock()
            .prepare("SELECT class_type, data FROM timeline ORDER BY timestamp ASC")
            .unwrap()
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].0, "visible");
        assert_eq!(rows[1].0, "entered_zone");
        let first_data: Value = serde_json::from_str(&rows[0].1).unwrap();
        assert_eq!(first_data["sub_label"], json!(["Bob", 0.9]));
    }
}
