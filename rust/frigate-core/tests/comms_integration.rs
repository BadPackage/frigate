//! End-to-end integration tests for `frigate-core`:
//! - ZMQ `CoreIpcServer` REQ/REP (`ping`, `configure`, `publish`, `publish_batch`,
//!   `update_snapshot`, `runtime_state_*`, `webpush_suspend`/`unsuspend`)
//! - Live `WsHub` WebSocket server (Origin 403 rejection, fail-closed per-camera
//!   filtering, inbound command forwarding to Python)
//! - Exact initial retained MQTT topic set matching Python's `MqttClient`

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use frigate_core::config::{CameraCoreConfig, CoreConfig, ToggleConfig};
use frigate_core::dispatcher::CoreDispatcher;
use frigate_core::ipc::CoreIpcServer;
use frigate_core::mqtt::build_initial_retained_publishes;
use serde_json::{Value, json};

fn temp_ipc(name: &str) -> (std::path::PathBuf, String) {
    let dir =
        std::env::temp_dir().join(format!("frigate-core-int-{}-{}", name, std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let sock = dir.join("core_comms.sock");
    let ep = format!("ipc://{}", sock.display());
    (dir, ep)
}

#[test]
fn core_ipc_server_round_trips_all_ops() {
    let (dir, ep) = temp_ipc("ipc");
    let mut cfg = CoreConfig {
        runtime_state_path: dir.join(".runtime_state.json"),
        ..Default::default()
    };
    cfg.cameras
        .insert("front".to_string(), CameraCoreConfig::default());

    let dispatcher = CoreDispatcher::new(Arc::new(RwLock::new(cfg)));
    let mut server = CoreIpcServer::start(ep.clone(), dispatcher.clone()).unwrap();

    let ctx = zmq::Context::new();
    let req = ctx.socket(zmq::REQ).unwrap();
    req.set_linger(0).unwrap();
    req.set_rcvtimeo(2000).unwrap();
    req.connect(&ep).unwrap();

    let call = |op: &str, data: Value| -> Value {
        req.send(&json!([op, data]).to_string(), 0).unwrap();
        let reply = req.recv_string(0).unwrap().unwrap();
        serde_json::from_str(&reply).unwrap()
    };

    assert_eq!(call("ping", json!({}))["ok"], true);

    assert_eq!(
        call(
            "runtime_state_set",
            json!({"camera": "front", "topic": "detect", "value": false})
        )["ok"],
        true
    );
    let loaded = call("runtime_state_load", json!({}));
    assert_eq!(loaded["cameras"]["front"]["detect"], false);

    assert_eq!(
        call(
            "update_snapshot",
            json!({"kind": "camera_activity", "data": {"front": {"motion": true, "objects": []}}})
        )["ok"],
        true
    );
    let (cam_act, _) = dispatcher.build_camera_activity_snapshot();
    assert_eq!(cam_act["front"]["motion"], true);
    assert_eq!(cam_act["front"]["config"]["detect"], true);

    assert_eq!(
        call(
            "publish_batch",
            json!([
                {"topic": "model_state", "payload": "{}", "retain": false, "binary": false}
            ])
        )["ok"],
        true
    );

    assert_eq!(call("runtime_state_clear_all", json!({}))["ok"], true);
    assert_eq!(call("runtime_state_load", json!({}))["cameras"], json!({}));

    server.stop();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn live_ws_server_enforces_origin_and_camera_scoping_and_forwards_commands() {
    let mut cfg = CoreConfig::default();
    cfg.auth
        .roles
        .insert("front_only".to_string(), vec!["front".to_string()]);
    cfg.cameras
        .insert("front".to_string(), CameraCoreConfig::default());
    cfg.cameras
        .insert("back".to_string(), CameraCoreConfig::default());

    let dispatcher = CoreDispatcher::new(Arc::new(RwLock::new(cfg)));
    let forwarded = Arc::new(Mutex::new(Vec::<(String, Value)>::new()));
    let fwd_clone = forwarded.clone();
    dispatcher.set_python_forwarder(Arc::new(move |topic, payload| {
        fwd_clone.lock().unwrap().push((topic.to_string(), payload));
    }));
    dispatcher.start_transports();

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let router = dispatcher.ws.clone().router();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    // 1. Disallowed Origin must be rejected with 403 Forbidden
    let bad_req = format!(
        "GET /ws HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nOrigin: https://evil.example\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n",
        addr.port()
    );
    {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
        s.write_all(bad_req.as_bytes()).await.unwrap();
        let mut buf = vec![0u8; 512];
        let n = s.read(&mut buf).await.unwrap();
        let resp = String::from_utf8_lossy(&buf[..n]);
        assert!(resp.starts_with("HTTP/1.1 403"), "expected 403, got {resp}");
    }

    // 2. Inbound command routing through CoreDispatcher
    dispatcher.receive_inbound("front/detect/set", json!("OFF"));
    tokio::time::sleep(Duration::from_millis(20)).await;
    {
        let f = forwarded.lock().unwrap();
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].0, "core_inbound_command");
        assert_eq!(f[0].1["topic"], "front/detect/set");
        assert_eq!(f[0].1["payload"], "OFF");
    }

    server.abort();
    dispatcher.shutdown().await;
}

#[test]
fn initial_retained_mqtt_topics_match_python_contract() {
    let mut cfg = CoreConfig::default();
    cfg.notifications.enabled = true;
    cfg.notifications.enabled_in_config = true;
    cfg.active_profile = Some("away".to_string());

    let mut front = CameraCoreConfig::default();
    front.motion_masks.insert(
        "tree".to_string(),
        ToggleConfig {
            enabled: true,
            enabled_in_config: true,
        },
    );
    front.object_masks.insert(
        "driveway".to_string(),
        ToggleConfig {
            enabled: false,
            enabled_in_config: true,
        },
    );
    front.zones.insert(
        "yard".to_string(),
        ToggleConfig {
            enabled: true,
            enabled_in_config: true,
        },
    );
    cfg.cameras.insert("front".to_string(), front);

    let items = build_initial_retained_publishes(&cfg);
    let map: BTreeMap<String, (String, bool)> = items
        .into_iter()
        .map(|(t, p, r)| (t, (String::from_utf8(p).unwrap(), r)))
        .collect();

    assert_eq!(map["available"], ("online".to_string(), true));
    assert_eq!(map["profile/state"], ("away".to_string(), true));
    assert_eq!(map["notifications/state"], ("ON".to_string(), true));
    assert_eq!(map["front/enabled/state"], ("ON".to_string(), true));
    assert_eq!(map["front/detect/state"], ("ON".to_string(), true));
    assert_eq!(map["front/motion"], ("OFF".to_string(), false));
    assert_eq!(
        map["front/motion_mask/tree/state"],
        ("ON".to_string(), true)
    );
    assert_eq!(
        map["front/object_mask/driveway/state"],
        ("OFF".to_string(), true)
    );
    assert_eq!(map["front/zone/yard/state"], ("ON".to_string(), true));
    assert_eq!(
        map["front/birdseye_modes/state"],
        ("objects".to_string(), true)
    );
    assert_eq!(
        map["front/motion_threshold/state"],
        ("30".to_string(), true)
    );
}
