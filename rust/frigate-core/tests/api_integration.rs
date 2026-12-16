use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use frigate_core::api::auth::hash_password;
use frigate_core::api::{ApiState, build_router};
use frigate_core::bookkeeping::BookkeepingManager;
use frigate_core::config::{CameraCoreConfig, CoreConfig};
use frigate_core::dispatcher::CoreDispatcher;
use rusqlite::params;
use serde_json::{Value, json};
use tokio::net::TcpListener;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let p =
            std::env::temp_dir().join(format!("frigate-core-api-{tag}-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

async fn spawn_test_api(mut cfg: CoreConfig) -> (String, ApiState, TempDir) {
    let tmp = TempDir::new("test");
    cfg.config_dir = tmp.path().join("config");
    cfg.database_path = cfg.config_dir.join("frigate.db");
    cfg.clips_dir = tmp.path().join("clips");
    cfg.thumb_dir = cfg.clips_dir.join("thumbs");
    cfg.record_dir = tmp.path().join("recordings");
    cfg.export_dir = tmp.path().join("exports");
    cfg.cache_dir = tmp.path().join("cache");
    std::fs::create_dir_all(&cfg.config_dir).unwrap();
    std::fs::create_dir_all(&cfg.clips_dir).unwrap();
    std::fs::create_dir_all(&cfg.record_dir).unwrap();
    std::fs::create_dir_all(&cfg.export_dir).unwrap();

    let shared_cfg = Arc::new(RwLock::new(cfg));
    let dispatcher = CoreDispatcher::new(shared_cfg.clone());
    let bookkeeping = BookkeepingManager::new(shared_cfg.clone(), dispatcher.clone());
    bookkeeping.ensure_db(false).expect("db init");
    let state = ApiState::new(shared_cfg, dispatcher, bookkeeping);
    state.on_db_ready();

    let router = build_router(state.clone());
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    (format!("http://{addr}"), state, tmp)
}

fn http_agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .http_status_as_error(false)
        .max_redirects(0)
        .build()
        .new_agent()
}

#[tokio::test]
async fn auth_jwt_pbkdf2_csrf_rbac_and_media_uri_end_to_end() {
    let mut cfg = CoreConfig::default();
    cfg.auth.enabled = true;
    cfg.auth.hash_iterations = 1000;
    cfg.auth.roles.insert("admin".to_string(), Vec::new());
    cfg.auth.roles.insert("viewer".to_string(), Vec::new());
    cfg.auth
        .roles
        .insert("front_only".to_string(), vec!["front".to_string()]);
    cfg.cameras
        .insert("front".to_string(), CameraCoreConfig::default());
    cfg.cameras
        .insert("back".to_string(), CameraCoreConfig::default());

    let (base, state, _tmp) = spawn_test_api(cfg).await;

    let db = state.bookkeeping.db().unwrap();
    let admin_hash = hash_password("SuperSecretAdmin123", None, 1000);
    let restricted_hash = hash_password("RestrictedUserPass123", None, 1000);
    db.query(|conn| {
        conn.execute(
            "UPDATE user SET password_hash = ?1 WHERE username = 'admin'",
            params![admin_hash],
        )?;
        conn.execute(
            "INSERT INTO user (username, role, password_hash, notification_tokens)
             VALUES ('alice', 'front_only', ?1, '[]')",
            params![restricted_hash],
        )?;
        Ok(())
    })
    .unwrap();
    state.auth.refresh_all_sessions(&db);

    let base_clone = base.clone();
    tokio::task::spawn_blocking(move || {
        let agent = http_agent();

        let r = agent.get(&format!("{base_clone}/")).call().unwrap();
        assert_eq!(r.status().as_u16(), 200);
        let r = agent.get(&format!("{base_clone}/version")).call().unwrap();
        assert_eq!(r.status().as_u16(), 200);
        let mut r = agent
            .get(&format!("{base_clone}/auth/first_time_login"))
            .call()
            .unwrap();
        assert_eq!(r.status().as_u16(), 200);
        let ftl: Value = serde_json::from_str(&r.body_mut().read_to_string().unwrap()).unwrap();
        assert_eq!(ftl["admin_first_time_login"], json!(true));

        let r = agent
            .post(&format!("{base_clone}/login"))
            .content_type("application/json")
            .send(r#"{"user":"admin","password":"wrongpassword"}"#)
            .unwrap();
        assert_eq!(r.status().as_u16(), 401);

        let r = agent
            .post(&format!("{base_clone}/login"))
            .content_type("application/json")
            .send(r#"{"user":"admin","password":"SuperSecretAdmin123"}"#)
            .unwrap();
        assert_eq!(r.status().as_u16(), 200);
        let set_cookie = r
            .headers()
            .get("set-cookie")
            .expect("Set-Cookie missing")
            .to_str()
            .unwrap()
            .to_string();
        assert!(set_cookie.contains("frigate_token="));
        assert!(set_cookie.contains("HttpOnly"));
        let admin_cookie = set_cookie.split(';').next().unwrap().to_string();

        let r = agent
            .get(&format!("{base_clone}/auth"))
            .header("cookie", &admin_cookie)
            .call()
            .unwrap();
        assert_eq!(r.status().as_u16(), 202);
        assert_eq!(r.headers().get("remote-user").unwrap(), "admin");
        assert_eq!(r.headers().get("remote-role").unwrap(), "admin");

        let r = agent
            .get(&format!("{base_clone}/auth"))
            .header("x-server-port", "5000")
            .call()
            .unwrap();
        assert_eq!(r.status().as_u16(), 202);
        assert_eq!(r.headers().get("remote-user").unwrap(), "anonymous");
        assert_eq!(r.headers().get("remote-role").unwrap(), "admin");

        let r = agent
            .post(&format!("{base_clone}/login"))
            .content_type("application/json")
            .send(r#"{"user":"alice","password":"RestrictedUserPass123"}"#)
            .unwrap();
        assert_eq!(r.status().as_u16(), 200);
        let alice_cookie = r
            .headers()
            .get("set-cookie")
            .unwrap()
            .to_str()
            .unwrap()
            .split(';')
            .next()
            .unwrap()
            .to_string();

        let r = agent
            .get(&format!("{base_clone}/auth"))
            .header("cookie", &alice_cookie)
            .header("x-original-url", "/clips/front-123.jpg")
            .call()
            .unwrap();
        assert_eq!(r.status().as_u16(), 202);

        let r = agent
            .get(&format!("{base_clone}/auth"))
            .header("cookie", &alice_cookie)
            .header("x-original-url", "/clips/back-123.jpg")
            .call()
            .unwrap();
        assert_eq!(r.status().as_u16(), 403);

        let r = agent
            .get(&format!("{base_clone}/auth"))
            .header("cookie", &alice_cookie)
            .header(
                "x-original-url",
                "/recordings/2026-01-01/12/front/../back/00.mp4",
            )
            .call()
            .unwrap();
        assert_eq!(r.status().as_u16(), 403);

        let r = agent
            .post(&format!("{base_clone}/cases"))
            .header("remote-user", "admin")
            .header("remote-role", "admin")
            .header("origin", "https://evil.example")
            .content_type("application/json")
            .send(r#"{"name":"Case 1"}"#)
            .unwrap();
        assert_eq!(r.status().as_u16(), 401);

        let r = agent
            .get(&format!("{base_clone}/users"))
            .header("remote-user", "alice")
            .header("remote-role", "front_only")
            .call()
            .unwrap();
        assert_eq!(r.status().as_u16(), 403);

        let mut r = agent
            .get(&format!("{base_clone}/users"))
            .header("remote-user", "admin")
            .header("remote-role", "admin")
            .call()
            .unwrap();
        assert_eq!(r.status().as_u16(), 200);
        let users: Value = serde_json::from_str(&r.body_mut().read_to_string().unwrap()).unwrap();
        assert_eq!(users.as_array().unwrap().len(), 2);

        let r = agent
            .post(&format!("{base_clone}/users"))
            .header("remote-user", "admin")
            .header("remote-role", "admin")
            .header("x-csrf-token", "1")
            .content_type("application/json")
            .send(r#"{"username":"bob","password":"BobStrongPassword123","role":"viewer"}"#)
            .unwrap();
        assert_eq!(r.status().as_u16(), 200);

        let r = agent
            .put(&format!("{base_clone}/users/bob/role"))
            .header("remote-user", "admin")
            .header("remote-role", "admin")
            .content_type("application/json")
            .send(r#"{"role":"front_only"}"#)
            .unwrap();
        assert_eq!(r.status().as_u16(), 200);

        let r = agent
            .delete(&format!("{base_clone}/users/bob"))
            .header("remote-user", "admin")
            .header("remote-role", "admin")
            .call()
            .unwrap();
        assert_eq!(r.status().as_u16(), 200);
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn events_review_recordings_vod_cases_notices_and_config_redaction() {
    let mut cfg = CoreConfig::default();
    cfg.auth.roles.insert("admin".to_string(), Vec::new());
    cfg.auth
        .roles
        .insert("front_only".to_string(), vec!["front".to_string()]);
    cfg.cameras
        .insert("front".to_string(), CameraCoreConfig::default());
    cfg.cameras
        .insert("back".to_string(), CameraCoreConfig::default());

    let (base, state, tmp) = spawn_test_api(cfg).await;
    *state.full_config.write().unwrap() = frigate_config::FrigateConfig::parse_yaml(
        r#"
mqtt:
  host: broker
  password: secret-mqtt-password
proxy:
  auth_secret: secret-proxy-token
environment_vars:
  SECRET: "1"
restream:
  streams:
    front: ["rtsp://u:p@cam/1"]
cameras:
  front:
    ffmpeg:
      inputs:
        - path: rtsp://user:pass@cam/stream
          roles: [detect]
    onvif:
      host: 10.0.0.2
      password: onvif-secret
"#,
    )
    .unwrap();
    let db = state.bookkeeping.db().unwrap();

    let rec_file = tmp.path().join("recordings").join("seg1.mp4");
    std::fs::write(&rec_file, b"fake-mp4-data").unwrap();

    db.query(|conn| {
        conn.execute(
            "INSERT INTO event (id, label, camera, start_time, end_time, top_score, score, false_positive, zones, thumbnail, has_clip, has_snapshot, data)
             VALUES ('ev-1', 'person', 'front', 1700000100.0, 1700000120.0, 0.9, 0.9, 0, '[\"porch\"]', '', 1, 1, '{\"score\":0.9}')",
            [],
        )?;
        conn.execute(
            "INSERT INTO event (id, label, camera, start_time, end_time, top_score, score, false_positive, zones, thumbnail, has_clip, has_snapshot, data)
             VALUES ('ev-2', 'car', 'back', 1700000200.0, 1700000220.0, 0.85, 0.85, 0, '[]', '', 1, 0, '{\"score\":0.85}')",
            [],
        )?;
        conn.execute(
            "INSERT INTO reviewsegment (id, camera, start_time, end_time, severity, thumb_path, data)
             VALUES ('rev-1', 'front', 1700000100.0, 1700000125.0, 'alert', '/clips/review/thumb-front-rev-1.webp', '{\"objects\":[\"person\"],\"zones\":[\"porch\"],\"detections\":[\"ev-1\"]}')",
            [],
        )?;
        conn.execute(
            "INSERT INTO recordings (id, camera, path, start_time, end_time, duration, motion, objects, segment_size, stream_type)
             VALUES ('rec-1', 'front', ?1, 1700000090.0, 1700000100.0, 10.0, 120, 1, 1.5, 'main')",
            params![rec_file.to_string_lossy().to_string()],
        )?;
        Ok(())
    })
    .unwrap();

    let base_clone = base.clone();
    tokio::task::spawn_blocking(move || {
        let agent = http_agent();

        let mut r = agent
            .get(&format!("{base_clone}/config"))
            .header("remote-user", "admin")
            .header("remote-role", "admin")
            .call()
            .unwrap();
        assert_eq!(r.status().as_u16(), 200);
        let admin_cfg: Value =
            serde_json::from_str(&r.body_mut().read_to_string().unwrap()).unwrap();
        assert_eq!(admin_cfg["mqtt"]["password"], json!("**********"));
        assert_eq!(admin_cfg["proxy"]["auth_secret"], json!("**********"));
        assert!(admin_cfg.get("go2rtc").is_some());

        let mut r = agent
            .get(&format!("{base_clone}/config"))
            .header("remote-user", "alice")
            .header("remote-role", "front_only")
            .call()
            .unwrap();
        assert_eq!(r.status().as_u16(), 200);
        let viewer_cfg: Value =
            serde_json::from_str(&r.body_mut().read_to_string().unwrap()).unwrap();
        assert!(viewer_cfg.get("environment_vars").is_none());
        assert_eq!(
            viewer_cfg["cameras"]["front"]["ffmpeg"]["inputs"][0]["path"],
            json!("")
        );

        let mut r = agent
            .get(&format!("{base_clone}/events"))
            .header("remote-user", "alice")
            .header("remote-role", "front_only")
            .call()
            .unwrap();
        assert_eq!(r.status().as_u16(), 200);
        let evs: Value = serde_json::from_str(&r.body_mut().read_to_string().unwrap()).unwrap();
        assert_eq!(evs.as_array().unwrap().len(), 1);
        assert_eq!(evs[0]["id"], json!("ev-1"));

        let r = agent
            .post(&format!("{base_clone}/events/ev-1/sub_label"))
            .header("remote-user", "admin")
            .header("remote-role", "admin")
            .content_type("application/json")
            .send(r#"{"subLabel":"Freddy","subLabelScore":0.95}"#)
            .unwrap();
        assert_eq!(r.status().as_u16(), 200);

        let mut r = agent
            .get(&format!("{base_clone}/events/ev-1"))
            .header("remote-user", "admin")
            .header("remote-role", "admin")
            .call()
            .unwrap();
        assert_eq!(r.status().as_u16(), 200);
        let ev1: Value = serde_json::from_str(&r.body_mut().read_to_string().unwrap()).unwrap();
        assert_eq!(ev1["sub_label"], json!("Freddy"));

        let r = agent
            .post(&format!("{base_clone}/reviews/viewed"))
            .header("remote-user", "alice")
            .header("remote-role", "front_only")
            .content_type("application/json")
            .send(r#"{"ids":["rev-1"],"reviewed":true}"#)
            .unwrap();
        assert_eq!(r.status().as_u16(), 200);

        let mut r = agent
            .get(&format!(
                "{base_clone}/review?after=1700000000&before=1700001000"
            ))
            .header("remote-user", "alice")
            .header("remote-role", "front_only")
            .call()
            .unwrap();
        assert_eq!(r.status().as_u16(), 200);
        let revs: Value = serde_json::from_str(&r.body_mut().read_to_string().unwrap()).unwrap();
        assert_eq!(revs.as_array().unwrap().len(), 1);
        assert_eq!(revs[0]["has_been_reviewed"], json!(true));

        let mut r = agent
            .get(&format!(
                "{base_clone}/vod/front/start/1700000090/end/1700000100"
            ))
            .header("remote-user", "alice")
            .header("remote-role", "front_only")
            .call()
            .unwrap();
        assert_eq!(r.status().as_u16(), 200);
        let vod: Value = serde_json::from_str(&r.body_mut().read_to_string().unwrap()).unwrap();
        assert_eq!(vod["durations"][0], json!(10000));
        assert_eq!(vod["sequences"][0]["clips"].as_array().unwrap().len(), 1);

        let mut r = agent
            .post(&format!("{base_clone}/cases"))
            .header("remote-user", "admin")
            .header("remote-role", "admin")
            .content_type("application/json")
            .send(r#"{"name":"Incident A","description":"Test"}"#)
            .unwrap();
        assert_eq!(r.status().as_u16(), 200);
        let case_v: Value = serde_json::from_str(&r.body_mut().read_to_string().unwrap()).unwrap();
        let case_id = case_v["id"].as_str().unwrap().to_string();

        let r = agent
            .patch(&format!("{base_clone}/cases/{case_id}"))
            .header("remote-user", "admin")
            .header("remote-role", "admin")
            .content_type("application/json")
            .send(r#"{"name":"Incident A Renamed"}"#)
            .unwrap();
        assert_eq!(r.status().as_u16(), 200);

        let r = agent
            .delete(&format!("{base_clone}/cases/{case_id}"))
            .header("remote-user", "admin")
            .header("remote-role", "admin")
            .call()
            .unwrap();
        assert_eq!(r.status().as_u16(), 200);

        let mut r = agent
            .get(&format!("{base_clone}/metrics"))
            .header("remote-user", "admin")
            .header("remote-role", "admin")
            .call()
            .unwrap();
        assert_eq!(r.status().as_u16(), 200);
        let prom = r.body_mut().read_to_string().unwrap();
        assert!(prom.contains("frigate_camera_events"));

        let mut r = agent
            .get(&format!("{base_clone}/hardware/probe"))
            .header("remote-user", "admin")
            .header("remote-role", "admin")
            .call()
            .unwrap();
        assert_eq!(r.status().as_u16(), 200);
        let hw: Value = serde_json::from_str(&r.body_mut().read_to_string().unwrap()).unwrap();
        assert!(hw.as_array().unwrap().iter().any(|h| h["key"] == "cpu"));
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn login_rate_limiter_enforces_429() {
    let mut cfg = CoreConfig::default();
    cfg.auth.enabled = true;
    cfg.auth.hash_iterations = 100;
    cfg.auth.failed_login_rate_limit = Some("2/minute".to_string());
    cfg.auth.roles = HashMap::from([
        ("admin".to_string(), Vec::new()),
        ("viewer".to_string(), Vec::new()),
    ]);

    let (base, _state, _tmp) = spawn_test_api(cfg).await;
    tokio::task::spawn_blocking(move || {
        let agent = http_agent();
        for expected in [401u16, 401u16, 429u16] {
            let r = agent
                .post(&format!("{base}/login"))
                .content_type("application/json")
                .send(r#"{"user":"admin","password":"nope"}"#)
                .unwrap();
            assert_eq!(r.status().as_u16(), expected);
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn regression_dot_model_delete_skip_save_and_push_token_reload() {
    let mut cfg = CoreConfig::default();
    cfg.auth.roles = HashMap::from([("admin".to_string(), Vec::new())]);
    let (base, state, tmp) = spawn_test_api(cfg).await;

    let config_yml = tmp.path().join("config.yml");
    std::fs::write(
        &config_yml,
        "mqtt:\n  enabled: false\nrecord:\n  continuous:\n    days: 7\ncameras:\n  front:\n    detect:\n      fps: 5\n",
    )
    .unwrap();
    let parsed = frigate_config::FrigateConfig::parse_file(&config_yml).unwrap();
    state.swap_frigate_config(parsed);

    // Global record_retention is populated (#5)
    assert_eq!(state.cfg().record_retention.continuous_days, 7.0);

    // Seed clips and model_cache sentinel files (#7)
    let clip_sentinel = tmp.path().join("clips/keep.txt");
    let cache_sentinel = tmp.path().join("model_cache/keep.txt");
    std::fs::create_dir_all(clip_sentinel.parent().unwrap()).unwrap();
    std::fs::create_dir_all(cache_sentinel.parent().unwrap()).unwrap();
    std::fs::write(&clip_sentinel, b"ok").unwrap();
    std::fs::write(&cache_sentinel, b"ok").unwrap();

    // Register a push token in SQLite and verify it reloads across swap_frigate_config (#12)
    let db = state.bookkeeping.db().unwrap();
    let token_json = serde_json::to_string(&vec![json!({
        "endpoint": "https://push.example.com/sub/123",
        "keys": { "p256dh": "k1", "auth": "a1" }
    })])
    .unwrap();
    db.query(|conn| {
        conn.execute(
            "UPDATE user SET notification_tokens = ?1 WHERE username = 'admin'",
            params![token_json],
        )?;
        Ok(())
    })
    .unwrap();
    state.on_db_ready();
    assert_eq!(state.cfg().notifications.users["admin"].tokens.len(), 1);

    // Trigger swap_frigate_config and ensure push tokens are NOT wiped (#12)
    let reloaded = frigate_config::FrigateConfig::parse_file(&config_yml).unwrap();
    state.swap_frigate_config(reloaded);
    assert_eq!(state.cfg().notifications.users["admin"].tokens.len(), 1);

    let base_clone = base.clone();
    tokio::task::spawn_blocking(move || {
        let agent = http_agent();

        // #7: DELETE /classification/%2e MUST return 400 and not touch clips/model_cache
        let r = agent
            .delete(&format!("{base_clone}/classification/%2e"))
            .header("remote-user", "admin")
            .header("remote-role", "admin")
            .call()
            .unwrap();
        assert_eq!(r.status().as_u16(), 400);

        // #14: PUT /config/set with skip_save: true updates in-memory config without touching disk
        let r = agent
            .put(&format!("{base_clone}/config/set"))
            .header("remote-user", "admin")
            .header("remote-role", "admin")
            .content_type("application/json")
            .send(r#"{"skip_save":true,"config_data":{"cameras":{"front":{"detect":{"fps":12}}}}}"#)
            .unwrap();
        assert_eq!(r.status().as_u16(), 200);
    })
    .await
    .unwrap();

    assert!(clip_sentinel.exists(), "clips_dir must not be deleted");
    assert!(
        cache_sentinel.exists(),
        "model_cache_dir must not be deleted"
    );
    assert_eq!(
        state.full_config.read().unwrap().cameras["front"]
            .detect
            .fps,
        12
    );
    assert_eq!(state.cfg().cameras["front"].detect.fps, 12);
    // Disk config.yml remained untouched at fps: 5
    let disk_raw = std::fs::read_to_string(&config_yml).unwrap();
    assert!(disk_raw.contains("fps: 5"));
}

#[tokio::test]
async fn in_progress_event_images_come_from_the_detector() {
    use std::io::{Read, Write};
    use std::os::unix::net::UnixListener;

    let mut cfg = CoreConfig::default();
    cfg.cameras
        .insert("front".to_string(), CameraCoreConfig::default());
    let (base, state, tmp) = spawn_test_api(cfg).await;

    let socket = tmp.path().join("enrichment.sock");
    let listener = UnixListener::bind(&socket).unwrap();
    // SAFETY: no other test in this binary reads the enrichment socket variable
    unsafe { std::env::set_var("FRIGATE_ENRICHMENT_SOCKET", &socket) };

    let mut jpeg = Vec::new();
    image::RgbImage::from_pixel(4, 4, image::Rgb([200, 10, 10]))
        .write_to(
            &mut std::io::Cursor::new(&mut jpeg),
            image::ImageFormat::Jpeg,
        )
        .unwrap();
    let served = jpeg.clone();
    let requests = std::thread::spawn(move || {
        let mut ops = Vec::new();
        for stream in listener.incoming().take(2) {
            let mut stream = stream.unwrap();
            let mut len = [0u8; 4];
            stream.read_exact(&mut len).unwrap();
            let mut header = vec![0u8; u32::from_le_bytes(len) as usize];
            stream.read_exact(&mut header).unwrap();
            let request: Value = serde_json::from_slice(&header).unwrap();
            ops.push(request["op"].as_str().unwrap().to_string());
            let reply = serde_json::to_vec(&json!({
                "ok": true,
                "found": true,
                "camera": "front",
                "frame_time": 1700000105.5,
                "bytes": served.len(),
            }))
            .unwrap();
            stream
                .write_all(&(reply.len() as u32).to_le_bytes())
                .unwrap();
            stream.write_all(&reply).unwrap();
            stream.write_all(&served).unwrap();
        }
        ops
    });

    state
        .bookkeeping
        .db()
        .unwrap()
        .query(|conn| {
            conn.execute(
                "INSERT INTO event (id, label, camera, start_time, end_time, top_score, score, false_positive, zones, thumbnail, has_clip, has_snapshot, data)
                 VALUES ('live-1', 'person', 'front', 1700000100.0, NULL, 0.9, 0.9, 0, '[]', NULL, 1, 1, '{}')",
                [],
            )
        })
        .unwrap();

    let (thumb, snapshot) = tokio::task::spawn_blocking(move || {
        let agent = http_agent();
        let get = |path: &str| {
            agent
                .get(&format!("{base}{path}"))
                .header("remote-user", "admin")
                .header("remote-role", "admin")
                .call()
                .unwrap()
        };
        let thumb = get("/events/live-1/thumbnail.webp");
        let mut snapshot = get("/events/live-1/snapshot.jpg");
        (
            (
                thumb.status().as_u16(),
                thumb.headers()["cache-control"]
                    .to_str()
                    .unwrap()
                    .to_string(),
            ),
            (
                snapshot.status().as_u16(),
                snapshot.headers()["x-frame-time"]
                    .to_str()
                    .unwrap()
                    .to_string(),
                snapshot.body_mut().read_to_vec().unwrap(),
            ),
        )
    })
    .await
    .unwrap();

    assert_eq!(thumb, (200, "no-store".to_string()));
    assert_eq!(snapshot.0, 200);
    assert_eq!(snapshot.1, "1700000105.5");
    assert_eq!(snapshot.2, jpeg);
    assert_eq!(
        requests.join().unwrap(),
        vec!["state_event_thumbnail", "state_event_snapshot"]
    );
}
