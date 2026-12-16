//! Golden parity and integration tests for Step 1.3 (`frigate-core` DB
//! migrations, EventProcessor, TimelineProcessor, and BookkeepingManager IPC).

use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, RwLock, mpsc};

use frigate_core::bookkeeping::BookkeepingManager;
use frigate_core::bookkeeping::events::EventProcessor;
use frigate_core::bookkeeping::timeline::TimelineProcessor;
use frigate_core::config::{CameraCoreConfig, CoreConfig};
use frigate_core::db::CoreDb;
use frigate_core::dispatcher::CoreDispatcher;
use frigate_core::ipc::CoreIpcServer;
use serde_json::{Value, json};

fn assert_json_numeric_eq(actual: &Value, expected: &Value, ctx: &str) {
    match (actual, expected) {
        (Value::Number(a), Value::Number(b)) => {
            let af = a.as_f64().unwrap();
            let bf = b.as_f64().unwrap();
            assert!(
                (af - bf).abs() < 1e-6,
                "numeric mismatch at {ctx}: actual={af}, expected={bf}"
            );
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len(), "array len mismatch at {ctx}");
            for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                assert_json_numeric_eq(x, y, &format!("{ctx}[{i}]"));
            }
        }
        (Value::Object(a), Value::Object(b)) => {
            assert_eq!(
                a.len(),
                b.len(),
                "object len mismatch at {ctx}: {a:?} vs {b:?}"
            );
            for (k, v) in b {
                let av = a
                    .get(k)
                    .unwrap_or_else(|| panic!("missing key `{k}` at {ctx}"));
                assert_json_numeric_eq(av, v, &format!("{ctx}.{k}"));
            }
        }
        _ => assert_eq!(actual, expected, "mismatch at {ctx}"),
    }
}

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/bookkeeping")
        .join(name)
}

#[test]
fn migrated_sqlite_schema_matches_python_peewee_migrate_fixture() {
    let fixture: Value =
        serde_json::from_str(&fs::read_to_string(fixture_path("schema.json")).unwrap()).unwrap();

    let dir = std::env::temp_dir().join(format!("frigate-schema-par-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let db_path = dir.join("frigate.db");

    let db = CoreDb::open(&db_path, 1, None, false).unwrap();
    let conn = db.lock();

    // 1. Exact tables
    let mut tables: Vec<String> = conn
        .prepare("SELECT name FROM sqlite_master WHERE type='table' AND name != 'sqlite_sequence'")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    tables.sort();
    let expected_tables: Vec<String> = fixture["tables"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    assert_eq!(tables, expected_tables);

    // 2. Exact columns (name, notnull, pk) per table
    for table in &tables {
        let actual_cols: Vec<(String, bool, i64)> = conn
            .prepare(&format!("PRAGMA table_info(\"{table}\")"))
            .unwrap()
            .query_map([], |r| Ok((r.get(1)?, r.get::<_, i64>(3)? != 0, r.get(5)?)))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        let expected_cols: Vec<(String, bool, i64)> = fixture["columns"][table]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| {
                (
                    c["name"].as_str().unwrap().to_string(),
                    c["notnull"].as_bool().unwrap(),
                    c["pk"].as_i64().unwrap(),
                )
            })
            .collect();
        assert_eq!(
            actual_cols, expected_cols,
            "column mismatch on table `{table}`"
        );
    }

    // 3. Exact indexes
    let mut indexes: Vec<String> = conn
        .prepare("SELECT name FROM sqlite_master WHERE type='index' AND sql IS NOT NULL")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    indexes.sort();
    let expected_indexes: Vec<String> = fixture["indexes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    assert_eq!(indexes, expected_indexes);

    // 4. Exact migratehistory sequence
    let migrations: Vec<String> = conn
        .prepare("SELECT name FROM migratehistory ORDER BY id")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let expected_migrations: Vec<String> = fixture["migrations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    assert_eq!(migrations, expected_migrations);

    drop(conn);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn event_and_timeline_rows_match_python_golden_fixture() {
    let fixture: Value =
        serde_json::from_str(&fs::read_to_string(fixture_path("event_timeline.json")).unwrap())
            .unwrap();

    let dir = std::env::temp_dir().join(format!("frigate-evtl-par-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let db = CoreDb::open(dir.join("frigate.db"), 1, None, false).unwrap();

    let expected_ev0 = &fixture["events"][0];
    let mut cfg = CoreConfig::default();
    let mut cam = CameraCoreConfig::default();
    cam.detect.width = Some(1000);
    cam.detect.height = Some(500);
    cam.model_hash = expected_ev0["model_hash"].as_str().map(String::from);
    cam.model_type = expected_ev0["model_type"].as_str().map(String::from);
    cam.detector_type = expected_ev0["detector_type"].as_str().map(String::from);
    cfg.cameras.insert("front".to_string(), cam);
    let cfg_arc = Arc::new(RwLock::new(cfg));

    let (tx, rx) = mpsc::channel();
    let mut ev_proc = EventProcessor::new(cfg_arc.clone(), db.clone(), tx);
    let mut tl_proc = TimelineProcessor::new(cfg_arc, db.clone());

    for step in fixture["steps"].as_array().unwrap() {
        ev_proc.process_update(
            step["source_type"].as_str().unwrap(),
            step["event_type"].as_str().unwrap(),
            step["camera"].as_str().unwrap(),
            step["event_data"].clone(),
        );
    }
    while let Ok(msg) = rx.try_recv() {
        tl_proc.handle_input(msg);
    }

    // Compare Event rows
    let conn = db.lock();
    let actual_events: Vec<Value> = conn
        .prepare(
            "SELECT id, label, camera, start_time, end_time, zones, has_clip, has_snapshot,
                    sub_label, model_hash, detector_type, model_type, data
             FROM event ORDER BY start_time ASC",
        )
        .unwrap()
        .query_map([], |r| {
            let zones: Value = serde_json::from_str(&r.get::<_, String>(5)?).unwrap();
            let data: Value = serde_json::from_str(&r.get::<_, String>(12)?).unwrap();
            Ok(json!({
                "id": r.get::<_, String>(0)?,
                "label": r.get::<_, String>(1)?,
                "camera": r.get::<_, String>(2)?,
                "start_time": r.get::<_, f64>(3)?,
                "end_time": r.get::<_, Option<f64>>(4)?,
                "zones": zones,
                "has_clip": r.get::<_, i64>(6)?,
                "has_snapshot": r.get::<_, i64>(7)?,
                "sub_label": r.get::<_, Option<String>>(8)?,
                "model_hash": r.get::<_, Option<String>>(9)?,
                "detector_type": r.get::<_, Option<String>>(10)?,
                "model_type": r.get::<_, Option<String>>(11)?,
                "data": data,
            }))
        })
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();

    let expected_events = fixture["events"].as_array().unwrap();
    assert_eq!(actual_events.len(), expected_events.len());
    for (act, exp) in actual_events.iter().zip(expected_events.iter()) {
        for field in [
            "id",
            "label",
            "camera",
            "start_time",
            "end_time",
            "zones",
            "has_clip",
            "has_snapshot",
            "sub_label",
            "model_hash",
            "detector_type",
            "model_type",
            "data",
        ] {
            assert_json_numeric_eq(&act[field], &exp[field], &format!("event.{field}"));
        }
    }

    // Compare Timeline rows
    let actual_timeline: Vec<Value> = conn
        .prepare("SELECT timestamp, camera, source, source_id, class_type, data FROM timeline ORDER BY rowid ASC")
        .unwrap()
        .query_map([], |r| {
            let data: Value = serde_json::from_str(&r.get::<_, String>(5)?).unwrap();
            Ok(json!({
                "timestamp": r.get::<_, f64>(0)?,
                "camera": r.get::<_, String>(1)?,
                "source": r.get::<_, String>(2)?,
                "source_id": r.get::<_, Option<String>>(3)?,
                "class_type": r.get::<_, String>(4)?,
                "data": data,
            }))
        })
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();

    let expected_timeline = fixture["timeline"].as_array().unwrap();
    assert_eq!(actual_timeline.len(), expected_timeline.len());
    for (i, (act, exp)) in actual_timeline
        .iter()
        .zip(expected_timeline.iter())
        .enumerate()
    {
        assert_json_numeric_eq(act, exp, &format!("timeline[{i}]"));
    }

    drop(conn);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn bookkeeping_ipc_lifecycle_and_detector_trigger_write_routing() {
    let dir = std::env::temp_dir().join(format!("frigate-bk-ipc-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let endpoint = format!("ipc://{}", dir.join("core_comms.sock").display());
    let db_path = dir.join("frigate.db");

    let mut cfg = CoreConfig {
        database_path: db_path.clone(),
        clips_dir: dir.join("clips"),
        thumb_dir: dir.join("clips/thumbs"),
        record_dir: dir.join("recordings"),
        cache_dir: dir.join("cache"),
        runtime_state_path: dir.join(".runtime_state.json"),
        ..Default::default()
    };
    cfg.ipc.proxy_pub = format!("ipc://{}", dir.join("proxy_pub.sock").display());
    cfg.ipc.proxy_sub = format!("ipc://{}", dir.join("proxy_sub.sock").display());
    let mut cam = CameraCoreConfig::default();
    cam.record.enabled = true;
    cfg.cameras.insert("front".to_string(), cam);

    let shared_cfg = Arc::new(RwLock::new(cfg.clone()));
    let disp = CoreDispatcher::new(shared_cfg.clone());
    let bk = BookkeepingManager::new(shared_cfg, disp.clone());
    let mut server =
        CoreIpcServer::start_with_bookkeeping(endpoint.clone(), disp, bk.clone()).unwrap();

    let ctx = zmq::Context::new();
    let req = ctx.socket(zmq::REQ).unwrap();
    req.set_linger(0).unwrap();
    req.set_rcvtimeo(5000).unwrap();
    req.connect(&endpoint).unwrap();

    let call = |op: &str, data: Value| -> Value {
        req.send(&json!([op, data]).to_string(), 0).unwrap();
        let raw = req.recv_string(0).unwrap().unwrap();
        serde_json::from_str(&raw).unwrap()
    };

    assert_eq!(
        call("db_init", json!({"run_vacuum_check": false}))["ok"],
        true
    );
    assert_eq!(
        call("start_bookkeeping", json!({"run_vacuum_check": false}))["ok"],
        true
    );

    // Insert trigger via IPC (as frigate-detector does)
    assert_eq!(
        call(
            "db_insert_trigger",
            json!({
                "camera": "front",
                "name": "pkg",
                "type": "description",
                "model": "jina",
                "data": "package",
                "threshold": 0.7,
                "embedding_b64": "AQIDBA==",
                "triggering_event_id": "",
                "last_triggered": null
            })
        )["ok"],
        true
    );
    assert_eq!(
        call(
            "db_update_trigger_fired",
            json!({"camera": "front", "name": "pkg", "event_id": "e-1", "timestamp": 1700000000.0})
        )["ok"],
        true
    );

    // Insert preview via IPC
    assert_eq!(
        call(
            "db_insert_preview",
            json!({
                "id": "p-1",
                "camera": "front",
                "path": "/tmp/p1.mp4",
                "start_time": 100.0,
                "end_time": 160.0,
                "duration": 60.0
            })
        )["ok"],
        true
    );

    // Query stats & storage usages via IPC
    let stats = call("get_latest_stats", json!({}));
    assert_eq!(stats["ok"], true);
    assert!(stats["stats"]["cameras"]["front"].is_object());
    let usages = call("get_camera_storage_usages", json!({}));
    assert_eq!(usages["ok"], true);
    assert!(usages["usages"]["front"].is_object());

    // Push segment report & cleanly run 2-stage shutdown
    assert_eq!(
        call(
            "segment_report",
            json!({"name": "front@20260417150000+0000.mp4", "stream_type": "main", "start": 1776438000.0, "duration": 10.0})
        )["ok"],
        true
    );
    assert_eq!(call("stop_before_recording_flush", json!({}))["ok"], true);
    assert_eq!(call("flush_recordings_and_stop", json!({}))["ok"], true);

    server.stop();
    let _ = fs::remove_dir_all(&dir);
}
