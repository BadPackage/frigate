use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use frigate_detector::state::activity::CameraActivityManager;
use frigate_detector::state::camera_state::{AutotrackObjSnap, CameraState};
use frigate_detector::state::config::{
    AutotrackingStateConfig, CameraMqttConfig, CameraStateConfig, DrawOptions,
    ReviewCategoryConfig, ReviewConfig, SnapshotsConfig, ZoneConfig,
};
use frigate_detector::state::coordinator::StateRegistry;
use frigate_detector::state::geometry::{Severity, calculate_real_world_speed};
use frigate_detector::state::ptz_math::{
    PtzAction, PtzMetricsSnapshot, PtzRuntimeStatus, PtzTrackerMath, calculate_max_target_box,
    ptz_moving_at_frame_time,
};
use frigate_detector::state::tracked_object::{DetectionInput, TrackedObjectState};
use frigate_detector::track::BoxI;
use frigate_detector::track::camera::Attribute;
use serde_json::{Value, json};

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/state")
        .join(name)
}

fn strip_score_history(v: &Value) -> Value {
    match v {
        Value::Object(m) => Value::Object(
            m.iter()
                .filter(|(k, _)| k.as_str() != "score_history")
                .map(|(k, val)| (k.clone(), strip_score_history(val)))
                .collect(),
        ),
        Value::Array(arr) => Value::Array(arr.iter().map(strip_score_history).collect()),
        other => other.clone(),
    }
}

fn close(a: &Value, b: &Value) -> bool {
    let a = strip_score_history(a);
    let b = strip_score_history(b);
    close_inner(&a, &b)
}

fn close_inner(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            let (x, y) = (x.as_f64().unwrap(), y.as_f64().unwrap());
            x == y || (x - y).abs() <= 1e-6 * x.abs().max(y.abs()).max(1.0)
        }
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(a, b)| close_inner(a, b))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len()
                && x.iter()
                    .all(|(k, v)| y.get(k).is_some_and(|yv| close_inner(v, yv)))
        }
        _ => a == b,
    }
}

fn parse_box(v: &Value) -> BoxI {
    let arr = v.as_array().unwrap();
    [
        arr[0].as_i64().unwrap(),
        arr[1].as_i64().unwrap(),
        arr[2].as_i64().unwrap(),
        arr[3].as_i64().unwrap(),
    ]
}

fn test_camera_state_config() -> CameraStateConfig {
    let mut thresholds = HashMap::new();
    thresholds.insert("person".to_string(), 0.7);
    thresholds.insert("car".to_string(), 0.7);
    thresholds.insert("package".to_string(), 0.65);

    let zones = vec![
        (
            "yard".to_string(),
            ZoneConfig {
                contour: vec![[0, 0], [320, 0], [320, 480], [0, 480]],
                enabled: true,
                inertia: 2,
                loitering_time: 0.0,
                objects: vec!["person".into(), "car".into(), "package".into()],
                filters: HashMap::new(),
                distances: Vec::new(),
                speed_threshold: None,
                color: [0, 0, 0],
            },
        ),
        (
            "porch".to_string(),
            ZoneConfig {
                contour: vec![[0, 0], [192, 0], [192, 288], [0, 288]],
                enabled: true,
                inertia: 1,
                loitering_time: 1.0,
                objects: vec!["person".into()],
                filters: HashMap::new(),
                distances: Vec::new(),
                speed_threshold: None,
                color: [0, 0, 0],
            },
        ),
        (
            "road".to_string(),
            ZoneConfig {
                contour: vec![[320, 0], [640, 0], [640, 480], [320, 480]],
                enabled: true,
                inertia: 1,
                loitering_time: 0.0,
                objects: vec!["car".into()],
                filters: HashMap::new(),
                distances: vec![10.0, 20.0, 10.0, 20.0],
                speed_threshold: Some(5.0),
                color: [0, 0, 0],
            },
        ),
    ];

    let mut attributes_map = HashMap::new();
    attributes_map.insert("person".to_string(), vec!["face".to_string()]);
    attributes_map.insert("package".to_string(), vec!["amazon".to_string()]);
    attributes_map.insert(
        "car".to_string(),
        vec!["amazon".to_string(), "license_plate".to_string()],
    );

    CameraStateConfig {
        detect_fps: 5.0,
        width: 640,
        height: 480,
        stationary_threshold: 5,
        track_labels: vec!["person".into(), "car".into(), "package".into()],
        object_thresholds: thresholds,
        zones,
        snapshots: SnapshotsConfig {
            enabled: true,
            required_zones: vec!["yard".into()],
            quality: 70,
            ..Default::default()
        },
        record_enabled: true,
        record_event_pre_capture: 5.0,
        review: ReviewConfig {
            alerts: ReviewCategoryConfig {
                enabled: true,
                labels: Some(vec!["person".into(), "car".into()]),
                required_zones: vec!["yard".into()],
            },
            detections: ReviewCategoryConfig {
                enabled: true,
                labels: Some(vec!["person".into(), "car".into(), "package".into()]),
                required_zones: Vec::new(),
            },
        },
        mqtt: CameraMqttConfig {
            enabled: true,
            required_zones: Vec::new(),
            ..Default::default()
        },
        motion_mqtt_off_delay: 30.0,
        motion_mask: None,
        timestamp_style: Default::default(),
        best_image_timeout: 60.0,
        face_recognition_min_obj_area: 0,
        lpr_min_obj_area: 0,
        lp_objects: vec!["car".into()],
        colormap: HashMap::new(),
        all_attributes: vec!["face".into(), "amazon".into(), "license_plate".into()],
        all_attribute_logos: vec!["amazon".into()],
        non_logo_attributes: vec!["face".into(), "license_plate".into()],
        attributes_map,
        unit_system: "metric".into(),
        clips_dir: PathBuf::from("/tmp/frigate_test_clips"),
        thumb_dir: PathBuf::from("/tmp/frigate_test_thumbs"),
        is_replay: true,
        autotracking: AutotrackingStateConfig::default(),
    }
}

#[test]
fn camera_state_matches_python_fixture() {
    let raw = std::fs::read_to_string(fixture_path("camera_state.json")).unwrap();
    let fixture: Value = serde_json::from_str(&raw).unwrap();
    let frames = fixture["frames"].as_array().unwrap();
    let steps = fixture["steps"].as_array().unwrap();

    let mut state = CameraState::new("front".to_string(), test_camera_state_config());
    let dummy_yuv = vec![80u8; 640 * 480 * 3 / 2];

    for (idx, (frame, expected_step)) in frames.iter().zip(steps).enumerate() {
        let frame_name = frame["frame_name"].as_str().unwrap();
        let ft = frame["frame_time"].as_f64().unwrap();
        let dets_map = frame["detections"].as_object().unwrap();

        let mut dets = Vec::new();
        for (_, d) in dets_map {
            let vel_arr = d["estimate_velocity"].as_array().unwrap();
            let v0 = vel_arr[0].as_array().unwrap();
            let v1 = vel_arr[1].as_array().unwrap();
            let attrs: Vec<Attribute> = d["attributes"]
                .as_array()
                .unwrap()
                .iter()
                .map(|a| Attribute {
                    label: a["label"].as_str().unwrap().to_string(),
                    score: a["score"].as_f64().unwrap(),
                    bbox: parse_box(&a["box"]),
                })
                .collect();
            dets.push(DetectionInput {
                id: d["id"].as_str().unwrap().to_string(),
                label: d["label"].as_str().unwrap().to_string(),
                score: d["score"].as_f64().unwrap(),
                bbox: parse_box(&d["box"]),
                area: d["area"].as_i64().unwrap(),
                ratio: d["ratio"].as_f64().unwrap(),
                region: parse_box(&d["region"]),
                frame_time: d["frame_time"].as_f64().unwrap(),
                centroid: [
                    d["centroid"][0].as_i64().unwrap(),
                    d["centroid"][1].as_i64().unwrap(),
                ],
                estimate: parse_box(&d["estimate"]),
                estimate_velocity: [
                    v0[0].as_f64().unwrap(),
                    v0[1].as_f64().unwrap(),
                    v1[0].as_f64().unwrap(),
                    v1[1].as_f64().unwrap(),
                ],
                start_time: d["start_time"].as_f64().unwrap(),
                motionless_count: d["motionless_count"].as_i64().unwrap(),
                position_changes: d["position_changes"].as_i64().unwrap(),
                score_history: d["score_history"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap())
                    .collect(),
                attributes: attrs,
            });
        }

        let motion_boxes: Vec<BoxI> = frame["motion_boxes"]
            .as_array()
            .unwrap()
            .iter()
            .map(parse_box)
            .collect();
        let regions: Vec<BoxI> = frame["regions"]
            .as_array()
            .unwrap()
            .iter()
            .map(parse_box)
            .collect();

        let outputs = state
            .update(
                frame_name,
                ft,
                Some(&dummy_yuv),
                dets,
                motion_boxes,
                regions,
                Some(1800000000.0),
                false,
            )
            .unwrap();

        // Finalize ended objects immediately, matching fixture script
        for evt in &outputs.event_updates {
            if evt.state == "end" {
                let oid = evt.obj_json["id"].as_str().unwrap();
                state.finished(oid);
            }
        }

        // Compare tracked_objects dictionary key-by-key
        let got_objs: serde_json::Map<String, Value> = state
            .tracked_objects
            .iter()
            .map(|(k, v)| (k.clone(), v.to_json_value()))
            .collect();
        let want_objs = expected_step["tracked_objects"].as_object().unwrap();

        assert_eq!(
            got_objs.len(),
            want_objs.len(),
            "frame {idx}: tracked_objects count mismatch"
        );
        for (oid, want) in want_objs {
            let got = got_objs
                .get(oid)
                .unwrap_or_else(|| panic!("frame {idx}: missing tracked object {oid}"));
            assert!(
                close(got, want),
                "frame {idx} object {oid} mismatch:\n  rust:   {got}\n  python: {want}"
            );
        }

        // Compare emitted MQTT events (before/after/type)
        let want_events = expected_step["events"].as_array().unwrap();
        let mut want_mqtt: Vec<&Value> = want_events
            .iter()
            .filter_map(|e| e.get("mqtt_event").filter(|m| !m.is_null()))
            .collect();
        want_mqtt.sort_by_key(|m| {
            format!(
                "{}:{}",
                m["after"]["id"].as_str().unwrap_or(""),
                m["type"].as_str().unwrap_or("")
            )
        });

        let mut got_mqtt: Vec<Value> = outputs
            .mqtt_events
            .iter()
            .map(|m| {
                json!({
                    "before": m.before,
                    "after": m.after,
                    "type": m.event_type,
                })
            })
            .collect();
        got_mqtt.sort_by_key(|m| {
            format!(
                "{}:{}",
                m["after"]["id"].as_str().unwrap_or(""),
                m["type"].as_str().unwrap_or("")
            )
        });

        assert_eq!(
            got_mqtt.len(),
            want_mqtt.len(),
            "frame {idx}: mqtt events count mismatch\n  rust:   {got_mqtt:?}\n  python: {want_mqtt:?}"
        );
        for (g, w) in got_mqtt.iter().zip(want_mqtt.iter()) {
            let mut g_cmp = g.clone();
            let mut w_cmp = (*w).clone();
            // Python TrackedObject.to_dict() returns `self.attributes` by reference
            // without .copy(), so mutating self.attributes retroactively mutates
            // `previous["attributes"]`. Rust keeps the true previous snapshot;
            // verify `after.attributes` strictly and skip aliased `before.attributes`.
            if let Some(m) = g_cmp.get_mut("before").and_then(Value::as_object_mut) {
                m.remove("attributes");
            }
            if let Some(m) = w_cmp.get_mut("before").and_then(Value::as_object_mut) {
                m.remove("attributes");
            }
            assert!(
                close(&g_cmp, &w_cmp),
                "frame {idx}: mqtt event mismatch:\n  rust:   {g}\n  python: {w}"
            );
        }

        // Compare camera_activity objects (sorted by id)
        let want_act = want_events
            .iter()
            .find(|e| e["kind"] == "camera_activity")
            .unwrap()["activity"]
            .clone();
        assert_eq!(
            outputs.camera_activity["motion"], want_act["motion"],
            "frame {idx}: activity motion mismatch"
        );
        let mut got_act_objs = outputs.camera_activity["objects"]
            .as_array()
            .unwrap()
            .clone();
        let mut want_act_objs = want_act["objects"].as_array().unwrap().clone();
        got_act_objs.sort_by_key(|o| o["id"].as_str().unwrap().to_string());
        want_act_objs.sort_by_key(|o| o["id"].as_str().unwrap().to_string());
        assert!(
            close(
                &Value::Array(got_act_objs.clone()),
                &Value::Array(want_act_objs.clone())
            ),
            "frame {idx}: camera_activity objects mismatch:\n  rust:   {got_act_objs:?}\n  python: {want_act_objs:?}"
        );
    }
}

#[test]
fn activity_manager_matches_python_fixture() {
    let raw = std::fs::read_to_string(fixture_path("activity_manager.json")).unwrap();
    let fixture: Value = serde_json::from_str(&raw).unwrap();

    let mut mgr = CameraActivityManager::new();
    let front_zones = vec![
        (
            "yard".to_string(),
            ZoneConfig {
                contour: vec![[0, 0], [1, 0], [1, 1], [0, 1]],
                enabled: true,
                inertia: 1,
                loitering_time: 0.0,
                objects: vec!["person".into(), "car".into()],
                filters: HashMap::new(),
                distances: Vec::new(),
                speed_threshold: None,
                color: [0, 0, 0],
            },
        ),
        (
            "shared".to_string(),
            ZoneConfig {
                contour: vec![[0, 0], [1, 0], [1, 1], [0, 1]],
                enabled: true,
                inertia: 1,
                loitering_time: 0.0,
                objects: Vec::new(),
                filters: HashMap::new(),
                distances: Vec::new(),
                speed_threshold: None,
                color: [0, 0, 0],
            },
        ),
    ];
    let mut front_cfg = test_camera_state_config();
    front_cfg.track_labels = vec!["person".into(), "car".into()];
    front_cfg.zones = front_zones;
    mgr.upsert_camera("front", &front_cfg);

    let back_zones = vec![(
        "shared".to_string(),
        ZoneConfig {
            contour: vec![[0, 0], [1, 0], [1, 1], [0, 1]],
            enabled: true,
            inertia: 1,
            loitering_time: 0.0,
            objects: Vec::new(),
            filters: HashMap::new(),
            distances: Vec::new(),
            speed_threshold: None,
            color: [0, 0, 0],
        },
    )];
    let mut back_cfg = test_camera_state_config();
    back_cfg.track_labels = vec!["person".into(), "dog".into()];
    back_cfg.zones = back_zones;
    mgr.upsert_camera("back", &back_cfg);

    for (idx, step) in fixture["steps"].as_array().unwrap().iter().enumerate() {
        let input: BTreeMap<String, Value> = step["input"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let mut got: BTreeMap<String, usize> = mgr.update_activity(input).into_iter().collect();
        let mut want: BTreeMap<String, usize> = step["published"]
            .as_array()
            .unwrap()
            .iter()
            .map(|pair| {
                (
                    pair[0].as_str().unwrap().to_string(),
                    pair[1].as_u64().unwrap() as usize,
                )
            })
            .collect();

        assert_eq!(got, want, "activity step {idx} mismatch");
        got.clear();
        want.clear();
    }
}

#[test]
fn velocity_and_ptz_math_match_python_fixture() {
    let raw = std::fs::read_to_string(fixture_path("velocity_ptz.json")).unwrap();
    let fixture: Value = serde_json::from_str(&raw).unwrap();

    let (s1, a1) = calculate_real_world_speed(
        &[[320, 0], [640, 0], [640, 480], [320, 480]],
        &[10.0, 20.0, 10.0, 20.0],
        [10.0, 0.0, 10.0, 0.0],
        [480, 240],
        5.0,
    );
    let v0 = &fixture["velocity"][0];
    assert!((s1 - v0["speed"].as_f64().unwrap()).abs() < 1e-9);
    assert!((a1 - v0["angle"].as_f64().unwrap()).abs() < 1e-9);

    let (s2, a2) = calculate_real_world_speed(
        &[[320, 480], [640, 480], [640, 0], [320, 0]],
        &[10.0, 20.0, 10.0, 20.0],
        [-5.0, 5.0, -7.0, 3.0],
        [400, 120],
        10.0,
    );
    let v1 = &fixture["velocity"][1];
    assert!((s2 - v1["speed"].as_f64().unwrap()).abs() < 1e-9);
    assert!((a2 - v1["angle"].as_f64().unwrap()).abs() < 1e-9);

    assert!(
        (calculate_max_target_box(0.3) - fixture["max_target_box_03"].as_f64().unwrap()).abs()
            < 1e-12
    );

    for case in fixture["ptz_moving_cases"].as_array().unwrap() {
        let a = case["args"].as_array().unwrap();
        let got = ptz_moving_at_frame_time(
            a[0].as_f64().unwrap(),
            a[1].as_f64().unwrap(),
            a[2].as_f64().unwrap(),
        );
        assert_eq!(got, case["result"].as_bool().unwrap());
    }

    let mut cfg = test_camera_state_config();
    cfg.width = 1280;
    cfg.height = 720;
    cfg.detect_fps = 5.0;
    cfg.autotracking = AutotrackingStateConfig {
        enabled: true,
        enabled_in_config: true,
        required_zones: vec!["yard".into()],
        track: vec!["person".into()],
        zooming: "relative".into(),
        zoom_factor: 0.3,
        movement_weights: vec![0.0, 1.0, 0.2, 0.2, 0.8, 1.5],
    };

    let mut ptz_math = PtzTrackerMath::new(5.0);
    ptz_math.runtime = PtzRuntimeStatus {
        initialized: true,
        calibrating: false,
        intercept: Some(0.2),
        move_coefficients: vec![0.2, 0.8],
        zoom_time: 1.5,
    };

    let ptz_metrics = PtzMetricsSnapshot {
        start_time: 0.0,
        stop_time: 0.0,
        zoom_level: 0.2,
        min_zoom: 0.0,
        max_zoom: 1.0,
    };

    for (idx, step) in fixture["ptz_steps"].as_array().unwrap().iter().enumerate() {
        let inp = &step["input"];
        let vel = inp["vel"].as_array().unwrap();
        let snap = AutotrackObjSnap {
            id: inp["id"].as_str().unwrap().to_string(),
            label: "person".to_string(),
            bbox: parse_box(&inp["box"]),
            centroid: [
                inp["centroid"][0].as_i64().unwrap(),
                inp["centroid"][1].as_i64().unwrap(),
            ],
            region: [0, 0, 1280, 720],
            frame_time: inp["frame_time"].as_f64().unwrap(),
            estimate_velocity: [
                vel[0][0].as_f64().unwrap(),
                vel[0][1].as_f64().unwrap(),
                vel[1][0].as_f64().unwrap(),
                vel[1][1].as_f64().unwrap(),
            ],
            entered_zones: vec!["yard".into()],
            false_positive: false,
            prev_false_positive: false,
            active: true,
        };

        let actions = ptz_math.autotrack_object(&cfg, ptz_metrics, &snap);
        let got_moves: Vec<Value> = actions
            .into_iter()
            .filter_map(|a| match a {
                PtzAction::Move(m) => Some(json!({
                    "camera": "ptz_cam",
                    "frame_time": m.frame_time,
                    "pan": m.pan,
                    "tilt": m.tilt,
                    "zoom": m.zoom,
                })),
                _ => None,
            })
            .collect();
        let want_moves = step["moves"].as_array().unwrap();
        assert_eq!(
            got_moves.len(),
            want_moves.len(),
            "ptz step {idx}: moves len mismatch\n  rust:   {got_moves:?}\n  python: {want_moves:?}"
        );
        for (g, w) in got_moves.iter().zip(want_moves.iter()) {
            assert!(
                close(g, w),
                "ptz step {idx}: move mismatch:\n  rust:   {g}\n  python: {w}"
            );
        }
    }
}

fn zone_test_cfg() -> CameraStateConfig {
    let mut cfg = test_camera_state_config();
    cfg.detect_fps = 5.0;
    cfg.stationary_threshold = 50;
    cfg.zones = vec![(
        "zone".to_string(),
        ZoneConfig {
            contour: vec![[320, 0], [640, 0], [640, 480], [320, 480]],
            enabled: true,
            inertia: 3,
            loitering_time: 0.0,
            objects: Vec::new(),
            filters: HashMap::new(),
            distances: Vec::new(),
            speed_threshold: None,
            color: [0, 0, 0],
        },
    )];
    cfg
}

fn car_det(x: i64, ft: f64) -> DetectionInput {
    DetectionInput {
        id: "1000.0-abcdef".to_string(),
        label: "car".to_string(),
        score: 0.9,
        bbox: [x - 40, 200, x + 40, 260],
        area: 4800,
        ratio: 1.33,
        region: [0, 0, 640, 480],
        frame_time: ft,
        centroid: [x, 230],
        estimate: [x - 40, 200, x + 40, 260],
        estimate_velocity: [0.0; 4],
        start_time: 1000.0,
        motionless_count: 0,
        position_changes: 1,
        score_history: vec![0.9],
        attributes: Vec::new(),
    }
}

#[test]
fn ported_zone_entry_rules_for_lost_and_detected_objects() {
    let cfg = zone_test_cfg();

    // 1. Lost object does not enter zone
    let mut obj = TrackedObjectState::new("cam".into(), &cfg, car_det(200, 1000.0));
    let mut last = car_det(480, 1000.2);
    obj.update(&cfg, 1000.2, last.clone(), false);
    for i in 2..=10 {
        obj.update(&cfg, 1000.0 + i as f64 * 0.2, last.clone(), false);
    }
    assert!(obj.current_zones.is_empty());
    assert!(obj.entered_zones.is_empty());

    // 2. Lost object enters zone when detected again
    let mut obj = TrackedObjectState::new("cam".into(), &cfg, car_det(200, 1000.0));
    last = car_det(480, 1000.2);
    obj.update(&cfg, 1000.2, last.clone(), false);
    for i in 2..=4 {
        obj.update(&cfg, 1000.0 + i as f64 * 0.2, last.clone(), false);
    }
    let ft = 1000.0 + 5.0 * 0.2;
    obj.update(&cfg, ft, car_det(480, ft), false);
    assert_eq!(obj.entered_zones, vec!["zone"]);

    // 3. Detected object enters zone on inertia-th frame
    let mut obj = TrackedObjectState::new("cam".into(), &cfg, car_det(200, 1000.0));
    for i in 1..=2 {
        let ft = 1000.0 + i as f64 * 0.2;
        obj.update(&cfg, ft, car_det(480, ft), false);
    }
    assert!(obj.entered_zones.is_empty());
    obj.update(&cfg, 1000.6, car_det(480, 1000.6), false);
    assert_eq!(obj.current_zones, vec!["zone"]);
    assert_eq!(obj.entered_zones, vec!["zone"]);

    // 4. Object already in zone stays in zone while lost
    for i in 4..=6 {
        obj.update(&cfg, 1000.0 + i as f64 * 0.2, car_det(480, 1000.6), false);
    }
    assert_eq!(obj.current_zones, vec!["zone"]);
}

#[test]
fn ported_max_severity_lifecycle_rules() {
    let mut cfg = zone_test_cfg();
    cfg.zones[0].0 = "porch".to_string();
    cfg.review = ReviewConfig {
        alerts: ReviewCategoryConfig {
            enabled: true,
            labels: Some(vec!["person".into()]),
            required_zones: vec!["porch".into()],
        },
        detections: ReviewCategoryConfig {
            enabled: true,
            labels: None,
            required_zones: Vec::new(),
        },
    };
    let stationary_threshold = cfg.effective_stationary_threshold();

    let make_det = |x: i64, score: f64, ft: f64, pos: i64, mc: i64| DetectionInput {
        id: "1000.0-abcdef".to_string(),
        label: "person".to_string(),
        score,
        bbox: [x - 40, 200, x + 40, 360],
        area: 12800,
        ratio: 0.5,
        region: [0, 0, 640, 480],
        frame_time: ft,
        centroid: [x, 280],
        estimate: [x - 40, 200, x + 40, 360],
        estimate_velocity: [0.0; 4],
        start_time: 1000.0,
        motionless_count: mc,
        position_changes: pos,
        score_history: vec![score],
        attributes: Vec::new(),
    };

    let run_scenario = |initial_score: f64| {
        let cfg = cfg.clone();
        let mut obj = TrackedObjectState::new(
            "cam".into(),
            &cfg,
            make_det(160, initial_score, 1000.0, 0, 0),
        );
        let mut frame = 0i64;
        let mut pos = 0i64;
        let mut mc = 0i64;
        let mut last = make_det(160, initial_score, 1000.0, 0, 0);

        move |x: i64, score: f64, moved: bool, detected: bool| {
            frame += 1;
            let ft = 1000.0 + (frame as f64) / 5.0;
            if detected {
                if moved {
                    if pos == 0 || mc >= stationary_threshold {
                        pos += 1;
                    }
                    mc = 0;
                } else {
                    mc += 1;
                }
                last = make_det(x, score, ft, pos, mc);
            }
            let flags = obj.update(&cfg, ft, last.clone(), false);
            (
                flags.significant_change,
                obj.false_positive,
                obj.position_changes,
                obj.entered_zones.clone(),
                obj.max_severity,
            )
        }
    };

    // Object confirmed while stationary in zone never gets severity
    let mut s1 = run_scenario(0.6);
    for i in 0..10 {
        s1(160 + i * 40, 0.6, true, true);
    }
    for _ in 0..stationary_threshold {
        s1(480, 0.6, false, true);
    }
    let mut last_res = (false, true, 0, Vec::new(), None);
    for _ in 0..10 {
        last_res = s1(480, 0.9, false, true);
    }
    assert!(!last_res.1);
    assert_eq!(last_res.2, 1);
    assert_eq!(last_res.3, vec!["porch"]);
    assert_eq!(last_res.4, None);

    // Detection upgrades to alert and is never downgraded
    let mut s2 = run_scenario(0.6);
    for _ in 0..8 {
        last_res = s2(160, 0.9, true, true);
    }
    assert_eq!(last_res.4, Some(Severity::Detection));
    for _ in 0..5 {
        last_res = s2(480, 0.9, true, true);
    }
    assert_eq!(last_res.4, Some(Severity::Alert));
    for _ in 0..5 {
        last_res = s2(160, 0.9, true, true);
    }
    assert_eq!(last_res.4, Some(Severity::Alert));
}

#[test]
fn state_registry_serves_frames_snapshots_thumbnails_and_frame_times() {
    let cfg = test_camera_state_config();
    let yuv = vec![120u8; 640 * 480 * 3 / 2];
    let state = Arc::new(Mutex::new(CameraState::new("front".into(), cfg)));
    let registry = StateRegistry::new();
    registry.insert("front".into(), state.clone());

    let out1 = state
        .lock()
        .unwrap()
        .update(
            "front_frame1",
            1700000001.0,
            Some(&yuv),
            vec![car_det(100, 1700000001.0)],
            vec![[60, 200, 140, 260]],
            vec![[0, 0, 320, 320]],
            Some(1700000001.0),
            false,
        )
        .unwrap();
    assert_eq!(out1.event_updates[0].state, "start");
    assert_eq!(out1.event_updates[0].frame_name, "front_frame1");
    assert_eq!(out1.event_updates[0].frame_time, 1700000001.0);

    // Confirm object on frame 2 (becomes true positive)
    let out2 = state
        .lock()
        .unwrap()
        .update(
            "front_frame2",
            1700000001.2,
            Some(&yuv),
            vec![car_det(120, 1700000001.2)],
            vec![],
            vec![],
            Some(1700000001.2),
            false,
        )
        .unwrap();
    assert!(
        out2.event_updates
            .iter()
            .any(|e| e.state == "update" && e.frame_time == 1700000001.2)
    );

    // Query StateRegistry APIs (backing EnrichmentServer RPC endpoints)
    assert_eq!(registry.current_frame_time("front"), 1700000001.2);
    assert_eq!(registry.current_frame_time("missing"), 0.0);
    assert_eq!(
        registry.has_tracked_object("1000.0-abcdef"),
        Some("front".to_string())
    );
    assert_eq!(registry.has_tracked_object("nope"), None);

    let (img, ft) = registry
        .current_frame(
            "front",
            &DrawOptions {
                bounding_boxes: true,
                timestamp: true,
                zones: true,
                motion_boxes: true,
                regions: true,
                paths: true,
                mask: false,
            },
        )
        .unwrap();
    assert_eq!((img.width, img.height, img.channels), (640, 480, 3));
    assert_eq!(ft, 1700000001.2);

    let (cam, jpg, snap_ft) = registry
        .event_snapshot(
            "1000.0-abcdef",
            "jpg",
            Some(true),
            Some(true),
            Some(false),
            Some(240),
            Some(70),
        )
        .unwrap();
    assert_eq!(cam, "front");
    assert!(jpg.starts_with(&[0xFF, 0xD8]));
    assert!(snap_ft > 0.0);

    let (cam_t, webp) = registry.event_thumbnail("1000.0-abcdef", "webp").unwrap();
    assert_eq!(cam_t, "front");
    assert_eq!(&webp[..4], b"RIFF");
    assert_eq!(&webp[8..12], b"WEBP");

    let (cam_c, clean) = registry.event_clean_webp("1000.0-abcdef").unwrap();
    assert_eq!(cam_c, "front");
    assert_eq!(&clean[..4], b"RIFF");

    let (live_ft, objs) = registry.live_objects("front").unwrap();
    assert_eq!(live_ft, 1700000001.2);
    assert_eq!(objs.len(), 1);

    // End event carries frame_time of frame 3
    let out3 = state
        .lock()
        .unwrap()
        .update(
            "front_frame3",
            1700000001.4,
            Some(&yuv),
            vec![],
            vec![],
            vec![],
            Some(1700000001.4),
            false,
        )
        .unwrap();
    assert!(out3.event_updates.iter().any(|e| e.state == "end"
        && e.frame_name == "front_frame3"
        && e.frame_time == 1700000001.4));
}
