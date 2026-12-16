//! Core application, stats, Prometheus metrics, config, logs, labels,
//! timeline, media sync, and GenAI proxy routes (`frigate/api/app.py`, 31 routes).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Command;

use axum::body::{Body, Bytes};
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post, put};
use axum::{Json, Router};
use futures::stream;
use jiff::tz::TimeZone;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::auth::{
    get_allowed_cameras_for_filter, random_hex, require_authenticated, require_role,
};
use super::state::{ApiState, MediaSyncJob, json_error, json_ok, now_ts};

pub fn router() -> Router<ApiState> {
    Router::new()
        .route("/", get(is_healthy))
        .route("/config/schema.json", get(config_schema))
        .route("/version", get(version))
        .route("/stats", get(stats))
        .route("/stats/history", get(stats_history))
        .route("/metrics", get(metrics))
        .route("/genai/models", get(genai_models))
        .route("/genai/roles", get(genai_roles))
        .route("/genai/probe", post(genai_probe))
        .route("/config", get(get_config))
        .route("/profiles", get(get_profiles))
        .route("/profile/active", get(get_active_profile))
        .route("/ffmpeg/presets", get(get_ffmpeg_presets))
        .route("/config/raw_paths", get(get_config_raw_paths))
        .route("/config/raw", get(get_config_raw))
        .route("/config/save", post(config_save))
        .route("/config/set", put(config_set))
        .route("/vainfo", get(vainfo))
        .route("/nvinfo", get(nvinfo))
        .route("/logs/{service}", get(get_logs))
        .route("/restart", post(restart))
        .route("/media/sync", post(start_media_sync))
        .route("/media/sync/current", get(get_current_media_sync))
        .route("/media/sync/status/{job_id}", get(get_media_sync_status))
        .route("/labels", get(get_labels))
        .route("/sub_labels", get(get_sub_labels))
        .route(
            "/categorized_object_names",
            get(get_categorized_object_names),
        )
        .route("/audio_labels", get(get_audio_labels))
        .route(
            "/recognized_license_plates",
            get(get_recognized_license_plates),
        )
        .route("/timeline", get(get_timeline))
        .route("/timeline/hourly", get(get_timeline_hourly))
}

async fn is_healthy() -> Response {
    (
        StatusCode::OK,
        [("content-type", "text/plain; charset=utf-8")],
        "Frigate is running. Alive and healthy!",
    )
        .into_response()
}

async fn version(State(state): State<ApiState>) -> Response {
    let v = state.cfg().version;
    (
        StatusCode::OK,
        [("content-type", "text/plain; charset=utf-8")],
        v,
    )
        .into_response()
}

async fn config_schema(State(state): State<ApiState>) -> Response {
    if let Some(schema) = state.cfg().config_schema_json {
        return Json(schema).into_response();
    }
    Json(frigate_config::generate_config_schema()).into_response()
}

/// Filter `/stats` for non-admin users so only permitted cameras and safe service
/// fields are exposed, matching `scope_stats_for_non_admin` in Python.
pub fn scope_stats_for_non_admin(stats: &Value, allowed_cameras: &[String]) -> Value {
    let Some(obj) = stats.as_object() else {
        return stats.clone();
    };
    let allowed: HashSet<&str> = allowed_cameras.iter().map(String::as_str).collect();
    let mut out = Map::new();
    if let Some(cams) = obj.get("cameras").and_then(|v| v.as_object()) {
        let mut filtered_cams = Map::new();
        for (name, cam_stats) in cams {
            if allowed.contains(name.as_str()) {
                filtered_cams.insert(name.clone(), cam_stats.clone());
            }
        }
        out.insert("cameras".to_string(), Value::Object(filtered_cams));
    }
    if let Some(svc) = obj.get("service").and_then(|v| v.as_object()) {
        let mut safe_svc = Map::new();
        for k in ["uptime", "version", "latest_version", "last_updated"] {
            if let Some(v) = svc.get(k) {
                safe_svc.insert(k.to_string(), v.clone());
            }
        }
        out.insert("service".to_string(), Value::Object(safe_svc));
    }
    if let Some(camera_fps) = obj.get("camera_fps") {
        out.insert("camera_fps".to_string(), camera_fps.clone());
    }
    Value::Object(out)
}

async fn stats(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let cfg = state.cfg();
    let latest = state
        .bookkeeping
        .stats()
        .map(|s| s.get_latest_stats())
        .unwrap_or_else(|| json!({}));
    let role = headers
        .get("remote-role")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    if role == "admin" {
        Json(latest).into_response()
    } else {
        let allowed = get_allowed_cameras_for_filter(&headers, &cfg);
        Json(scope_stats_for_non_admin(&latest, &allowed)).into_response()
    }
}

#[derive(Deserialize)]
struct StatsHistoryQuery {
    keys: Option<String>,
}

async fn stats_history(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Query(q): Query<StatsHistoryQuery>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let keys: Option<Vec<String>> = q.keys.map(|s| {
        s.split(',')
            .map(str::trim)
            .filter(|k| !k.is_empty())
            .map(String::from)
            .collect()
    });
    let hist = state
        .bookkeeping
        .stats()
        .map(|s| s.get_stats_history(keys.as_deref()))
        .unwrap_or_default();
    Json(hist).into_response()
}

fn prom_escape(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

async fn metrics(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let latest = state
        .bookkeeping
        .stats()
        .map(|s| s.get_latest_stats())
        .unwrap_or_else(|| json!({}));
    let mut out = String::with_capacity(4096);

    if let Some(cams) = latest.get("cameras").and_then(|v| v.as_object()) {
        out.push_str("# HELP frigate_camera_fps Frames per second being consumed from your camera.\n# TYPE frigate_camera_fps gauge\n");
        for (cam, c) in cams {
            let e = prom_escape(cam);
            if let Some(v) = c.get("camera_fps").and_then(|x| x.as_f64()) {
                out.push_str(&format!("frigate_camera_fps{{camera_name=\"{e}\"}} {v}\n"));
            }
        }
        out.push_str("# HELP frigate_detection_fps Number of times detection is run per second.\n# TYPE frigate_detection_fps gauge\n");
        for (cam, c) in cams {
            let e = prom_escape(cam);
            if let Some(v) = c.get("detection_fps").and_then(|x| x.as_f64()) {
                out.push_str(&format!(
                    "frigate_detection_fps{{camera_name=\"{e}\"}} {v}\n"
                ));
            }
        }
        out.push_str("# HELP frigate_process_fps Frames per second being processed by frigate.\n# TYPE frigate_process_fps gauge\n");
        for (cam, c) in cams {
            let e = prom_escape(cam);
            if let Some(v) = c.get("process_fps").and_then(|x| x.as_f64()) {
                out.push_str(&format!("frigate_process_fps{{camera_name=\"{e}\"}} {v}\n"));
            }
        }
        out.push_str("# HELP frigate_skipped_fps Frames per second skip for processing by frigate.\n# TYPE frigate_skipped_fps gauge\n");
        for (cam, c) in cams {
            let e = prom_escape(cam);
            if let Some(v) = c.get("skipped_fps").and_then(|x| x.as_f64()) {
                out.push_str(&format!("frigate_skipped_fps{{camera_name=\"{e}\"}} {v}\n"));
            }
        }
    }

    if let Some(dets) = latest.get("detectors").and_then(|v| v.as_object()) {
        out.push_str("# HELP frigate_detector_inference_speed_seconds Time spent running object detection in seconds.\n# TYPE frigate_detector_inference_speed_seconds gauge\n");
        for (name, d) in dets {
            let e = prom_escape(name);
            if let Some(ms) = d.get("inference_speed").and_then(|x| x.as_f64()) {
                out.push_str(&format!(
                    "frigate_detector_inference_speed_seconds{{name=\"{e}\"}} {}\n",
                    ms / 1000.0
                ));
            }
        }
    }

    if let Some(svc) = latest.get("service").and_then(|v| v.as_object()) {
        if let Some(uptime) = svc.get("uptime").and_then(|x| x.as_f64()) {
            out.push_str("# HELP frigate_service_uptime_seconds Uptime seconds\n# TYPE frigate_service_uptime_seconds gauge\n");
            out.push_str(&format!("frigate_service_uptime_seconds {uptime}\n"));
        }
        if let Some(storage) = svc.get("storage").and_then(|x| x.as_object()) {
            out.push_str("# HELP frigate_storage_free_bytes Storage free bytes\n# TYPE frigate_storage_free_bytes gauge\n");
            for (path, st) in storage {
                let ep = prom_escape(path);
                if let Some(free) = st.get("free").and_then(|x| x.as_f64()) {
                    out.push_str(&format!(
                        "frigate_storage_free_bytes{{storage=\"{ep}\"}} {}\n",
                        free * 1_000_000.0
                    ));
                }
            }
        }
    }

    if let Some(db) = state.bookkeeping.db()
        && let Ok(counts) = db.query(|conn| {
            let mut stmt =
                conn.prepare("SELECT camera, label, COUNT(*) FROM event GROUP BY camera, label")?;
            let rows = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, i64>(2)?,
                ))
            })?;
            Ok(rows.filter_map(|r| r.ok()).collect::<Vec<_>>())
        })
    {
        out.push_str("# HELP frigate_camera_events Count of camera events since exporter started.\n# TYPE frigate_camera_events counter\n");
        for (cam, label, cnt) in counts {
            out.push_str(&format!(
                "frigate_camera_events{{camera=\"{}\",label=\"{}\"}} {cnt}\n",
                prom_escape(&cam),
                prom_escape(&label)
            ));
        }
    }

    (
        StatusCode::OK,
        [("content-type", "text/plain; version=0.0.4; charset=utf-8")],
        out,
    )
        .into_response()
}

/// Redact sensitive secrets in `/config` and scope non-admin responses,
/// matching `frigate/api/app.py:config()`.
fn redact_config_for_response(mut val: Value, is_admin: bool) -> Value {
    let Some(root) = val.as_object_mut() else {
        return val;
    };

    if let Some(mqtt) = root.get_mut("mqtt").and_then(|v| v.as_object_mut())
        && mqtt.get("password").and_then(|v| v.as_str()).is_some()
    {
        mqtt.insert(
            "password".to_string(),
            Value::String("**********".to_string()),
        );
    }
    if let Some(proxy) = root.get_mut("proxy").and_then(|v| v.as_object_mut())
        && proxy.get("auth_secret").and_then(|v| v.as_str()).is_some()
    {
        proxy.insert(
            "auth_secret".to_string(),
            Value::String("**********".to_string()),
        );
    }
    if let Some(genai) = root.get_mut("genai").and_then(|v| v.as_object_mut()) {
        for (_name, prov) in genai.iter_mut() {
            if let Some(pobj) = prov.as_object_mut()
                && pobj.get("api_key").and_then(|v| v.as_str()).is_some()
            {
                pobj.insert(
                    "api_key".to_string(),
                    Value::String("**********".to_string()),
                );
            }
        }
    }

    if let Some(cameras) = root.get_mut("cameras").and_then(|v| v.as_object_mut()) {
        for (_name, cam) in cameras.iter_mut() {
            if let Some(cobj) = cam.as_object_mut() {
                if let Some(onvif) = cobj.get_mut("onvif").and_then(|v| v.as_object_mut())
                    && onvif.get("password").and_then(|v| v.as_str()).is_some()
                {
                    onvif.insert(
                        "password".to_string(),
                        Value::String("**********".to_string()),
                    );
                }
                if !is_admin {
                    cobj.insert("ffmpeg_cmds".to_string(), json!([]));
                    cobj.remove("webui_url");
                    if let Some(ff) = cobj.get_mut("ffmpeg").and_then(|v| v.as_object_mut()) {
                        for key in ["global_args", "input_args", "output_args"] {
                            ff.remove(key);
                        }
                        if let Some(inputs) = ff.get_mut("inputs").and_then(|v| v.as_array_mut()) {
                            for inp in inputs {
                                if let Some(iobj) = inp.as_object_mut() {
                                    iobj.insert("path".to_string(), Value::String(String::new()));
                                    for key in ["global_args", "input_args", "output_args"] {
                                        iobj.remove(key);
                                    }
                                }
                            }
                        }
                    }
                    if let Some(notif) = cobj
                        .get_mut("notifications")
                        .and_then(|v| v.as_object_mut())
                    {
                        notif.insert("email".to_string(), Value::Null);
                    }
                }
            }
        }
    }

    if !is_admin {
        root.remove("environment_vars");
        root.remove("webui_url");
        if let Some(notif) = root
            .get_mut("notifications")
            .and_then(|v| v.as_object_mut())
        {
            notif.insert("email".to_string(), Value::Null);
        }
        if let Some(ff) = root.get_mut("ffmpeg").and_then(|v| v.as_object_mut()) {
            ff.remove("global_args");
            ff.remove("input_args");
            ff.remove("output_args");
        }
        if let Some(restream) = root.get("restream").and_then(|v| v.as_object()) {
            let mut safe_streams = Map::new();
            if let Some(streams) = restream.get("streams").and_then(|v| v.as_object()) {
                for name in streams.keys() {
                    safe_streams.insert(name.clone(), Value::Array(Vec::new()));
                }
            }
            let webrtc = restream.get("webrtc").cloned().unwrap_or(Value::Null);
            let safe_restream = json!({
                "streams": Value::Object(safe_streams),
                "webrtc": webrtc,
            });
            root.insert("restream".to_string(), safe_restream.clone());
            root.insert("go2rtc".to_string(), safe_restream);
        }
    } else if let Some(restream) = root.get("restream").cloned() {
        root.insert("go2rtc".to_string(), restream);
    }

    val
}

async fn get_config(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let cfg = state.cfg();
    let is_admin = headers.get("remote-role").and_then(|v| v.to_str().ok()) == Some("admin");

    if let (Ok(fc), Ok(pm)) = (state.full_config.read(), state.profile_manager.lock()) {
        let view = super::config_view::config_view(&fc, pm.base_cameras());
        return Json(redact_config_for_response(view, is_admin)).into_response();
    }

    // Minimal synthesized fallback when Python hasn't pushed full_config_json
    let cameras: Map<String, Value> = cfg
        .cameras
        .iter()
        .map(|(k, v)| (k.clone(), serde_json::to_value(v).unwrap_or(Value::Null)))
        .collect();
    Json(json!({
        "version": cfg.version,
        "safe_mode": cfg.safe_mode,
        "active_profile": cfg.active_profile,
        "cameras": Value::Object(cameras),
        "auth": { "enabled": cfg.auth.enabled, "roles": cfg.auth.roles },
    }))
    .into_response()
}

async fn get_profiles(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let cfg = state.cfg();
    if let Some(info) = cfg.profiles_info_json {
        return Json(info).into_response();
    }
    if let (Ok(pm), Ok(fc)) = (state.profile_manager.lock(), state.full_config.read()) {
        return Json(pm.get_profile_info(&fc)).into_response();
    }
    Json(json!({
        "active_profile": cfg.active_profile,
        "profiles": [],
    }))
    .into_response()
}

async fn get_active_profile(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    Json(json!({ "active_profile": state.cfg().active_profile })).into_response()
}

async fn get_ffmpeg_presets(headers: HeaderMap) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let arch = std::env::consts::ARCH;
    let hwaccel_args: Vec<&str> = match arch {
        "x86_64" => vec![
            "preset-vaapi",
            "preset-intel-qsv-h264",
            "preset-intel-qsv-h265",
            "preset-nvidia",
            "preset-nvidia-h264",
            "preset-nvidia-h265",
            "preset-nvidia-mjpeg",
        ],
        "aarch64" => vec![
            "preset-vaapi",
            "preset-nvidia",
            "preset-rpi-64-h264",
            "preset-rpi-64-h265",
            "preset-rk-h264",
            "preset-rk-h265",
            "preset-jetson-h264",
            "preset-jetson-h265",
        ],
        _ => vec!["preset-vaapi"],
    };
    Json(json!({
        "hwaccel_args": hwaccel_args,
        "input_args": [
            "preset-rtsp-generic",
            "preset-rtsp-restream",
            "preset-rtsp-restream-low-latency",
            "preset-rtsp-udp",
            "preset-rtmp-generic",
            "preset-http-jpeg-generic",
            "preset-http-mjpeg-generic",
            "preset-http-reolink",
        ],
        "output_args": {
            "record": [
                "preset-record-generic",
                "preset-record-generic-audio-copy",
                "preset-record-generic-audio-aac",
                "preset-record-ubiquiti",
            ],
            "detect": [],
        },
    }))
    .into_response()
}

async fn get_config_raw_paths(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let mut cams = Map::new();
    for (name, cam) in &cfg.cameras {
        let inputs: Vec<Value> = cam
            .ffmpeg_inputs
            .iter()
            .map(|i| json!({ "path": i.path, "roles": i.roles }))
            .collect();
        cams.insert(name.clone(), json!({ "ffmpeg": { "inputs": inputs } }));
    }
    Json(json!({
        "cameras": Value::Object(cams),
        "restream": { "streams": cfg.restream_streams },
    }))
    .into_response()
}

fn find_config_file(config_dir: &Path) -> Option<PathBuf> {
    if let Ok(p) = std::env::var("CONFIG_FILE")
        && !p.is_empty()
    {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return Some(pb);
        }
    }
    for name in ["config.yaml", "config.yml"] {
        let candidate = config_dir.join(name);
        if candidate.exists() {
            return Some(candidate);
        }
    }
    None
}

async fn get_config_raw(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let Some(path) = find_config_file(&cfg.config_dir) else {
        return json_error(StatusCode::NOT_FOUND, "Could not find file");
    };
    match std::fs::read_to_string(&path) {
        Ok(raw) => {
            // Matches Python `JSONResponse(content=raw_config, media_type="text/plain")`
            let body = serde_json::to_string(&raw).unwrap_or_else(|_| "\"\"".to_string());
            (
                StatusCode::OK,
                [("content-type", "text/plain; charset=utf-8")],
                body,
            )
                .into_response()
        }
        Err(_) => json_error(StatusCode::NOT_FOUND, "Could not find file"),
    }
}

#[derive(Deserialize, Default)]
struct ConfigSaveQuery {
    #[serde(default)]
    save_option: String,
}

async fn config_save(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Query(q): Query<ConfigSaveQuery>,
    body: Bytes,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let raw = String::from_utf8_lossy(&body).into_owned();
    if raw.trim().is_empty() {
        return json_error(StatusCode::BAD_REQUEST, "Config body cannot be empty");
    }
    let config_file = frigate_config::types::find_config_file(&cfg.config_dir);
    let parsed = match frigate_config::yaml_edit::save_raw_config(&config_file, &raw) {
        Ok(p) => p,
        Err(e) => return json_error(StatusCode::BAD_REQUEST, e),
    };
    state.swap_frigate_config(parsed);

    if q.save_option == "restart" {
        let _ = restart_process();
        return json_ok(
            "Config successfully saved, restarting (this can take up to one minute)...",
        );
    }
    json_ok("Config successfully saved, restart to apply")
}

#[derive(Deserialize, Default)]
struct ConfigSetBody {
    #[serde(default = "default_one_i32")]
    requires_restart: i32,
    #[serde(default)]
    update_topic: Option<String>,
    #[serde(default)]
    config_data: Option<Value>,
    #[serde(default)]
    skip_save: bool,
    #[serde(default)]
    replace_paths: Vec<String>,
}

fn default_one_i32() -> i32 {
    1
}

async fn config_set(
    State(state): State<ApiState>,
    headers: HeaderMap,
    uri: Uri,
    body: Option<Json<ConfigSetBody>>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let b = body.map(|j| j.0).unwrap_or_default();
    let mut updates = BTreeMap::new();

    // Query params take precedence over body.config_data
    if let Some(q) = uri.query() {
        for (k, v) in url::form_urlencoded::parse(q.as_bytes()) {
            let parsed_val: Value = serde_json::from_str(&v).unwrap_or_else(|_| json!(v.as_ref()));
            updates.insert(k.into_owned(), parsed_val);
        }
    }
    if updates.is_empty()
        && let Some(ref data) = b.config_data
        && let Err(e) = frigate_config::yaml_edit::flatten_config_data(data, "", &mut updates)
    {
        return json_error(StatusCode::BAD_REQUEST, e);
    }

    if b.skip_save {
        let mut doc = {
            let fc = state
                .full_config
                .read()
                .map(|c| c.clone())
                .unwrap_or_default();
            serde_json::to_value(&fc).unwrap_or_else(|_| json!({}))
        };
        frigate_config::yaml_edit::apply_dotted_updates(&mut doc, &b.replace_paths, &updates);
        let mut updated_cfg: frigate_config::FrigateConfig = match serde_json::from_value(doc) {
            Ok(c) => c,
            Err(e) => {
                return json_error(
                    StatusCode::BAD_REQUEST,
                    format!("Config validation error: {e}"),
                );
            }
        };
        if let Err(e) = updated_cfg.normalize_and_validate() {
            return json_error(StatusCode::BAD_REQUEST, e);
        }
        state.swap_frigate_config(updated_cfg);
        if let Some(ref topic) = b.update_topic {
            state
                .dispatcher
                .publish(topic, json!({}), false, false, false);
        }
        return json_ok("Config applied in-memory");
    }

    let config_file = frigate_config::types::find_config_file(&cfg.config_dir);
    let updated_cfg = match frigate_config::yaml_edit::update_config_file(
        &config_file,
        &b.replace_paths,
        &updates,
    ) {
        Ok(c) => c,
        Err(e) => return json_error(StatusCode::BAD_REQUEST, e),
    };

    let keys: Vec<String> = updates.keys().cloned().collect();
    state
        .dispatcher
        .runtime_state
        .read()
        .unwrap()
        .clear_for_yaml_keys(&keys);

    if b.requires_restart == 0 || b.update_topic.is_some() {
        state.swap_frigate_config(updated_cfg);
        if let Some(ref topic) = b.update_topic {
            state
                .dispatcher
                .publish(topic, json!({}), false, false, false);
        }
    }

    let msg = if b.requires_restart == 0 {
        "Config successfully updated"
    } else {
        "Config successfully updated, restart to apply"
    };
    Json(json!({
        "success": true,
        "message": msg,
        "restream_synced": true,
    }))
    .into_response()
}

async fn genai_models(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let genai = state.genai.clone();
    let models = tokio::task::spawn_blocking(move || genai.list_models())
        .await
        .unwrap_or_else(|_| json!({}));
    Json(models).into_response()
}

async fn genai_roles(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    Json(state.genai.role_info()).into_response()
}

#[derive(Deserialize)]
struct GenAiProbeBody {
    provider: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    api_key: Option<String>,
    #[serde(default)]
    base_url: Option<String>,
    #[serde(default)]
    provider_options: BTreeMap<String, Value>,
}

async fn genai_probe(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(body): Json<GenAiProbeBody>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if crate::genai::GenAiProviderKind::parse(&body.provider).is_none() {
        return json_error(StatusCode::BAD_REQUEST, "Unknown provider");
    }
    let api_key = if body.api_key.as_deref() == Some("__FRIGATE_SAVED_CREDENTIAL__") {
        body.name
            .as_deref()
            .and_then(|n| state.genai.saved_api_key(n))
    } else {
        body.api_key
    };
    let probe_cfg = frigate_config::types::GenAiProviderConfig {
        provider: body.provider,
        api_key,
        base_url: body.base_url,
        model: String::new(),
        roles: Vec::new(),
        provider_options: body.provider_options,
        runtime_options: BTreeMap::new(),
    };
    let genai = state.genai.clone();
    match tokio::task::spawn_blocking(move || genai.probe(&probe_cfg)).await {
        Ok(Ok(models)) => Json(json!({ "success": true, "models": models })).into_response(),
        Ok(Err(e)) => Json(json!({ "success": false, "message": e })).into_response(),
        Err(e) => Json(json!({ "success": false, "message": e.to_string() })).into_response(),
    }
}

async fn vainfo(headers: HeaderMap) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let res = tokio::task::spawn_blocking(|| match Command::new("vainfo").output() {
        Ok(out) => json!({
            "return_code": out.status.code().unwrap_or(-1),
            "stderr": String::from_utf8_lossy(&out.stderr).to_string(),
            "stdout": String::from_utf8_lossy(&out.stdout).to_string(),
        }),
        Err(e) => json!({
            "return_code": -1,
            "stderr": e.to_string(),
            "stdout": "",
        }),
    })
    .await
    .unwrap_or_else(|_| json!({ "return_code": -1, "stderr": "task failed", "stdout": "" }));

    Json(res).into_response()
}

async fn nvinfo(headers: HeaderMap) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let res = tokio::task::spawn_blocking(|| {
        let mut out = Map::new();
        if let Ok(output) = Command::new("nvidia-smi")
            .args([
                "--query-gpu=index,name,driver_version,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ])
            .output()
            && output.status.success()
        {
            for line in String::from_utf8_lossy(&output.stdout).lines() {
                let parts: Vec<&str> = line.split(',').map(str::trim).collect();
                if parts.len() >= 3 {
                    out.insert(
                        parts[0].to_string(),
                        json!({
                            "name": parts[1],
                            "driver": parts[2],
                        }),
                    );
                }
            }
        }
        Value::Object(out)
    })
    .await
    .unwrap_or_else(|_| json!({}));

    Json(res).into_response()
}

#[derive(Deserialize)]
struct LogsQuery {
    download: Option<String>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    start: Option<usize>,
    #[serde(default)]
    end: Option<usize>,
}

async fn get_logs(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(service): AxumPath<String>,
    Query(q): Query<LogsQuery>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }

    let (log_path, filter_stream) = match service.as_str() {
        "frigate" => (cfg.log_dir.join("frigate").join("current"), false),
        "stream" | "go2rtc" => (cfg.log_dir.join("frigate").join("current"), true),
        "http" => (cfg.log_dir.join("http").join("current"), false),
        _ => return json_error(StatusCode::NOT_FOUND, "Not a valid service"),
    };

    if !log_path.exists() {
        return json_error(StatusCode::INTERNAL_SERVER_ERROR, "Could not find log file");
    }

    if q.download
        .as_deref()
        .is_some_and(|s| !s.is_empty() && s != "0" && s != "false")
    {
        let Ok(content) = std::fs::read_to_string(&log_path) else {
            return json_error(StatusCode::INTERNAL_SERVER_ERROR, "Could not find log file");
        };
        let filtered = if filter_stream {
            content
                .lines()
                .filter(|l| l.contains(" frigate.stream: "))
                .collect::<Vec<_>>()
                .join("\n")
        } else {
            content
        };
        return Json(filtered).into_response();
    }

    if q.stream.unwrap_or(false) {
        let initial_len = std::fs::metadata(&log_path).map(|m| m.len()).unwrap_or(0);
        let tail_stream = stream::unfold(
            (log_path, initial_len, filter_stream),
            |(path, mut pos, filt)| async move {
                tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                let mut chunk = String::new();
                if let Ok(bytes) = std::fs::read(&path) {
                    let len = bytes.len() as u64;
                    if len < pos {
                        pos = 0;
                    }
                    if len > pos {
                        let slice = &bytes[pos as usize..];
                        pos = len;
                        let text = String::from_utf8_lossy(slice);
                        if filt {
                            for line in text.lines() {
                                if line.contains(" frigate.stream: ") {
                                    chunk.push_str(line);
                                    chunk.push('\n');
                                }
                            }
                        } else {
                            chunk.push_str(&text);
                        }
                    }
                }
                Some((Ok::<_, std::io::Error>(chunk), (path, pos, filt)))
            },
        );
        let mut resp = Response::new(Body::from_stream(tail_stream));
        resp.headers_mut().insert(
            "content-type",
            HeaderValue::from_static("text/plain; charset=utf-8"),
        );
        return resp;
    }

    let Ok(content) = std::fs::read_to_string(&log_path) else {
        return json_error(StatusCode::INTERNAL_SERVER_ERROR, "Could not find log file");
    };
    let all_lines: Vec<String> = content
        .lines()
        .filter(|l| !filter_stream || l.contains(" frigate.stream: "))
        .map(String::from)
        .collect();
    let total = all_lines.len();
    let start = q.start.unwrap_or(0).min(total);
    let end = q.end.unwrap_or(total).min(total);
    let lines = if start <= end {
        all_lines[start..end].to_vec()
    } else {
        Vec::new()
    };

    Json(json!({
        "totalLines": total,
        "lines": lines,
    }))
    .into_response()
}

fn restart_process() -> bool {
    if Path::new("/run/s6/services/frigate").exists() {
        Command::new("s6-svc")
            .args(["-r", "/run/s6/services/frigate"])
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    } else {
        #[cfg(unix)]
        unsafe {
            libc::kill(libc::getpid(), libc::SIGTERM) == 0
        }
        #[cfg(not(unix))]
        false
    }
}

async fn restart(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let result = tokio::task::spawn_blocking(restart_process)
        .await
        .unwrap_or(false);

    if result {
        json_ok("Restarting (this can take up to one minute)...")
    } else {
        json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Unable to restart Frigate.",
        )
    }
}

#[derive(Deserialize)]
struct MediaSyncBody {
    #[serde(default = "default_true")]
    dry_run: bool,
    #[serde(default = "default_media_types")]
    media_types: Vec<String>,
    #[serde(default)]
    force: bool,
    #[serde(default)]
    verbose: bool,
}

fn default_true() -> bool {
    true
}

fn default_media_types() -> Vec<String> {
    vec!["all".to_string()]
}

async fn start_media_sync(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(body): Json<MediaSyncBody>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }

    let current_running = state
        .current_media_sync_id
        .lock()
        .ok()
        .and_then(|g| g.clone());
    if let Some(ref cur_id) = current_running
        && let Ok(jobs) = state.media_sync_jobs.lock()
        && let Some(job) = jobs.get(cur_id)
        && matches!(job.status.as_str(), "queued" | "running")
    {
        return (
            StatusCode::CONFLICT,
            Json(json!({
                "error": "A media sync job is already running",
                "current_job_id": cur_id,
            })),
        )
            .into_response();
    }

    let job_id = format!("media_sync_{}", random_hex(8));
    let job = MediaSyncJob {
        id: job_id.clone(),
        job_type: "media_sync".to_string(),
        status: "queued".to_string(),
        dry_run: body.dry_run,
        media_types: body.media_types.clone(),
        force: body.force,
        verbose: body.verbose,
        start_time: now_ts(),
        end_time: None,
        results: None,
        error_message: None,
    };

    if let Ok(mut jobs) = state.media_sync_jobs.lock() {
        jobs.insert(job_id.clone(), job);
    }
    if let Ok(mut cur) = state.current_media_sync_id.lock() {
        *cur = Some(job_id.clone());
    }

    let state_bg = state.clone();
    let jid_bg = job_id.clone();
    tokio::task::spawn_blocking(move || {
        run_media_sync_job(&state_bg, &jid_bg);
    });

    (
        StatusCode::ACCEPTED,
        Json(json!({
            "job": {
                "job_type": "media_sync",
                "status": "queued",
                "id": job_id,
            }
        })),
    )
        .into_response()
}

fn run_media_sync_job(state: &ApiState, job_id: &str) {
    let (dry_run, media_types) = {
        let Ok(mut jobs) = state.media_sync_jobs.lock() else {
            return;
        };
        let Some(j) = jobs.get_mut(job_id) else {
            return;
        };
        j.status = "running".to_string();
        (j.dry_run, j.media_types.clone())
    };

    let sync_all = media_types.iter().any(|m| m == "all");
    let mut orphaned_recordings = 0usize;
    let mut orphaned_previews = 0usize;
    let mut orphaned_thumbnails = 0usize;

    if let Some(db) = state.bookkeeping.db() {
        if sync_all || media_types.iter().any(|m| m == "recordings") {
            let paths: Vec<(String, String)> = db
                .query(|conn| {
                    let mut stmt = conn.prepare("SELECT id, path FROM recordings")?;
                    let rows = stmt
                        .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
                    Ok(rows.filter_map(|r| r.ok()).collect())
                })
                .unwrap_or_default();
            let missing_ids: Vec<String> = paths
                .into_iter()
                .filter(|(_, p)| !Path::new(p).exists())
                .map(|(id, _)| id)
                .collect();
            orphaned_recordings = missing_ids.len();
            if !dry_run && !missing_ids.is_empty() {
                let _ = db.query(|conn| {
                    for chunk in missing_ids.chunks(500) {
                        let placeholders = vec!["?"; chunk.len()].join(",");
                        let sql = format!("DELETE FROM recordings WHERE id IN ({placeholders})");
                        let params_vec: Vec<&dyn rusqlite::ToSql> =
                            chunk.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
                        conn.execute(&sql, rusqlite::params_from_iter(params_vec))?;
                    }
                    Ok(())
                });
            }
        }
        if sync_all || media_types.iter().any(|m| m == "previews") {
            let paths: Vec<(String, String)> = db
                .query(|conn| {
                    let mut stmt = conn.prepare("SELECT id, path FROM previews")?;
                    let rows = stmt
                        .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
                    Ok(rows.filter_map(|r| r.ok()).collect())
                })
                .unwrap_or_default();
            let missing_ids: Vec<String> = paths
                .into_iter()
                .filter(|(_, p)| !Path::new(p).exists())
                .map(|(id, _)| id)
                .collect();
            orphaned_previews = missing_ids.len();
            if !dry_run && !missing_ids.is_empty() {
                let _ = db.query(|conn| {
                    for chunk in missing_ids.chunks(500) {
                        let placeholders = vec!["?"; chunk.len()].join(",");
                        let sql = format!("DELETE FROM previews WHERE id IN ({placeholders})");
                        let params_vec: Vec<&dyn rusqlite::ToSql> =
                            chunk.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
                        conn.execute(&sql, rusqlite::params_from_iter(params_vec))?;
                    }
                    Ok(())
                });
            }
        }
        if sync_all || media_types.iter().any(|m| m == "thumbnails") {
            let cfg = state.cfg();
            let event_ids: HashSet<String> = db
                .query(|conn| {
                    let mut stmt = conn.prepare("SELECT id FROM event")?;
                    let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
                    Ok(rows.filter_map(|r| r.ok()).collect())
                })
                .unwrap_or_default();
            if cfg.thumb_dir.exists() {
                for entry in walkdir::WalkDir::new(&cfg.thumb_dir).into_iter().flatten() {
                    if entry.file_type().is_file()
                        && let Some(stem) = entry.path().file_stem().and_then(|s| s.to_str())
                        && !event_ids.contains(stem)
                    {
                        orphaned_thumbnails += 1;
                        if !dry_run {
                            let _ = std::fs::remove_file(entry.path());
                        }
                    }
                }
            }
        }
    }

    if let Ok(mut jobs) = state.media_sync_jobs.lock()
        && let Some(j) = jobs.get_mut(job_id)
    {
        j.status = "success".to_string();
        j.end_time = Some(now_ts());
        j.results = Some(json!({
            "dry_run": dry_run,
            "orphaned_recordings": orphaned_recordings,
            "orphaned_previews": orphaned_previews,
            "orphaned_thumbnails": orphaned_thumbnails,
        }));
    }
}

async fn get_current_media_sync(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let cur = state
        .current_media_sync_id
        .lock()
        .ok()
        .and_then(|g| g.clone());
    let job = cur.and_then(|id| {
        state
            .media_sync_jobs
            .lock()
            .ok()
            .and_then(|m| m.get(&id).cloned())
    });
    Json(json!({ "job": job })).into_response()
}

async fn get_media_sync_status(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(job_id): AxumPath<String>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let job = state
        .media_sync_jobs
        .lock()
        .ok()
        .and_then(|m| m.get(&job_id).cloned());
    match job {
        Some(j) => Json(json!({ "job": j })).into_response(),
        None => (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": "Job not found" })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct LabelsQuery {
    #[serde(default)]
    camera: String,
}

async fn get_labels(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Query(q): Query<LabelsQuery>,
) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let cfg = state.cfg();
    let allowed = get_allowed_cameras_for_filter(&headers, &cfg);
    if !q.camera.is_empty() && !allowed.iter().any(|c| c == &q.camera) {
        return json_error(
            StatusCode::FORBIDDEN,
            format!("Access denied to camera '{}'", q.camera),
        );
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    let cams: Vec<String> = if q.camera.is_empty() {
        allowed
    } else {
        vec![q.camera]
    };
    if cams.is_empty() {
        return Json(Vec::<String>::new()).into_response();
    }

    let res = db.query(|conn| {
        let placeholders = vec!["?"; cams.len()].join(",");
        let sql = format!(
            "SELECT DISTINCT label FROM event WHERE camera IN ({placeholders}) ORDER BY label ASC"
        );
        let mut stmt = conn.prepare(&sql)?;
        let params_vec: Vec<&dyn rusqlite::ToSql> =
            cams.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
        let rows = stmt.query_map(rusqlite::params_from_iter(params_vec), |r| {
            r.get::<_, String>(0)
        })?;
        Ok(rows.filter_map(|r| r.ok()).collect::<Vec<_>>())
    });

    match res {
        Ok(labels) => Json(labels).into_response(),
        Err(_) => json_error(StatusCode::NOT_FOUND, "Failed to get labels"),
    }
}

#[derive(Deserialize)]
struct SplitJoinedQuery {
    split_joined: Option<i64>,
}

async fn get_sub_labels(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Query(q): Query<SplitJoinedQuery>,
) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let cfg = state.cfg();
    let allowed = get_allowed_cameras_for_filter(&headers, &cfg);
    if allowed.is_empty() {
        return Json(Vec::<String>::new()).into_response();
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    let res = db.query(|conn| {
        let placeholders = vec!["?"; allowed.len()].join(",");
        let sql = format!(
            "SELECT DISTINCT sub_label FROM event WHERE sub_label IS NOT NULL AND camera IN ({placeholders})"
        );
        let mut stmt = conn.prepare(&sql)?;
        let params_vec: Vec<&dyn rusqlite::ToSql> =
            allowed.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
        let rows = stmt.query_map(rusqlite::params_from_iter(params_vec), |r| {
            r.get::<_, String>(0)
        })?;
        Ok(rows.filter_map(|r| r.ok()).collect::<Vec<_>>())
    });

    match res {
        Ok(raw) => {
            let mut set = BTreeSet::new();
            let split = q.split_joined.unwrap_or(0) != 0;
            for item in raw {
                if split {
                    for part in item.split(',') {
                        let t = part.trim();
                        if !t.is_empty() {
                            set.insert(t.to_string());
                        }
                    }
                } else if !item.is_empty() {
                    set.insert(item);
                }
            }
            Json(set.into_iter().collect::<Vec<_>>()).into_response()
        }
        Err(_) => json_error(StatusCode::NOT_FOUND, "Failed to get sub_labels"),
    }
}

#[derive(Deserialize)]
struct CategorizedQuery {
    object_type: Option<String>,
}

async fn get_categorized_object_names(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Query(q): Query<CategorizedQuery>,
) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let cfg = state.cfg();
    let allowed = get_allowed_cameras_for_filter(&headers, &cfg);
    let mut out = Map::new();

    // Faces (person)
    let want_person = q.object_type.as_deref().is_none_or(|t| t == "person");
    if want_person && cfg.face_recognition_enabled && cfg.face_dir.exists() {
        let mut faces = Vec::new();
        if let Ok(entries) = std::fs::read_dir(&cfg.face_dir) {
            for e in entries.flatten() {
                if e.file_type().map(|t| t.is_dir()).unwrap_or(false)
                    && let Some(name) = e.file_name().to_str()
                    && name != "train"
                {
                    faces.push(name.to_string());
                }
            }
        }
        faces.sort();
        if !faces.is_empty() {
            out.insert("faces".to_string(), json!(faces));
        }
    }

    // Recognized license plates (car)
    let want_car = q.object_type.as_deref().is_none_or(|t| t == "car");
    if want_car
        && !allowed.is_empty()
        && let Some(db) = state.bookkeeping.db()
    {
        let plates = db
            .query(|conn| {
                let placeholders = vec!["?"; allowed.len()].join(",");
                let sql = format!(
                    "SELECT DISTINCT json_extract(data, '$.recognized_license_plate')
                     FROM event
                     WHERE camera IN ({placeholders})
                       AND json_extract(data, '$.recognized_license_plate') IS NOT NULL"
                );
                let mut stmt = conn.prepare(&sql)?;
                let params_vec: Vec<&dyn rusqlite::ToSql> =
                    allowed.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
                let rows = stmt.query_map(rusqlite::params_from_iter(params_vec), |r| {
                    r.get::<_, String>(0)
                })?;
                let mut s = BTreeSet::new();
                for p in rows.flatten() {
                    if !p.is_empty() {
                        s.insert(p);
                    }
                }
                Ok(s.into_iter().collect::<Vec<_>>())
            })
            .unwrap_or_default();
        if !plates.is_empty() {
            out.insert("license_plates".to_string(), json!(plates));
        }
    }

    // Custom classification models
    for (model_key, model_cfg) in &cfg.custom_classifications {
        if !model_cfg.enabled {
            continue;
        }
        if let Some(ref obj_t) = q.object_type
            && !model_cfg.objects.is_empty()
            && !model_cfg.objects.iter().any(|o| o == obj_t)
        {
            continue;
        }
        let ds_dir = cfg.clips_dir.join(model_key).join("dataset");
        let mut cats = Vec::new();
        if let Ok(entries) = std::fs::read_dir(&ds_dir) {
            for e in entries.flatten() {
                if e.file_type().map(|t| t.is_dir()).unwrap_or(false)
                    && let Some(n) = e.file_name().to_str()
                    && n != "none"
                {
                    cats.push(n.to_string());
                }
            }
        }
        cats.sort();
        if !cats.is_empty() {
            out.insert(model_key.clone(), json!(cats));
        }
    }

    Json(Value::Object(out)).into_response()
}

async fn get_audio_labels(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let cfg = state.cfg();
    let mut labels: BTreeMap<i32, String> = BTreeMap::new();

    if let Ok(text) = std::fs::read_to_string("/audio-labelmap.txt") {
        for (idx, line) in text.lines().enumerate() {
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                labels.insert(idx as i32, trimmed.to_string());
            }
        }
    }
    for (k, v) in &cfg.audio_labelmap {
        labels.insert(*k, v.clone());
    }

    Json(labels).into_response()
}

async fn get_recognized_license_plates(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Query(q): Query<SplitJoinedQuery>,
) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let cfg = state.cfg();
    let allowed = get_allowed_cameras_for_filter(&headers, &cfg);
    if allowed.is_empty() {
        return Json(Vec::<String>::new()).into_response();
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    let res = db.query(|conn| {
        let placeholders = vec!["?"; allowed.len()].join(",");
        let sql = format!(
            "SELECT DISTINCT json_extract(data, '$.recognized_license_plate')
             FROM event
             WHERE camera IN ({placeholders})
               AND json_extract(data, '$.recognized_license_plate') IS NOT NULL"
        );
        let mut stmt = conn.prepare(&sql)?;
        let params_vec: Vec<&dyn rusqlite::ToSql> =
            allowed.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
        let rows = stmt.query_map(rusqlite::params_from_iter(params_vec), |r| {
            r.get::<_, String>(0)
        })?;
        Ok(rows.filter_map(|r| r.ok()).collect::<Vec<_>>())
    });

    match res {
        Ok(raw) => {
            let mut set = BTreeSet::new();
            let split = q.split_joined.unwrap_or(0) != 0;
            for item in raw {
                if split {
                    for part in item.split(',') {
                        let t = part.trim();
                        if !t.is_empty() {
                            set.insert(t.to_string());
                        }
                    }
                } else if !item.is_empty() {
                    set.insert(item);
                }
            }
            Json(set.into_iter().collect::<Vec<_>>()).into_response()
        }
        Err(_) => json_error(
            StatusCode::NOT_FOUND,
            "Failed to get recognized license plates",
        ),
    }
}

#[derive(Deserialize)]
struct TimelineQuery {
    #[serde(default = "default_all")]
    camera: String,
    #[serde(default = "default_timeline_limit")]
    limit: i64,
    source_id: Option<String>,
}

fn default_all() -> String {
    "all".to_string()
}

fn default_timeline_limit() -> i64 {
    100
}

async fn get_timeline(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Query(q): Query<TimelineQuery>,
) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let cfg = state.cfg();
    let allowed = get_allowed_cameras_for_filter(&headers, &cfg);
    let cams: Vec<String> = if q.camera == "all" {
        allowed
    } else {
        allowed.into_iter().filter(|c| c == &q.camera).collect()
    };
    if cams.is_empty() {
        return Json(Vec::<Value>::new()).into_response();
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    let source_ids: Vec<String> = q
        .source_id
        .as_deref()
        .map(|s| {
            s.split(',')
                .map(str::trim)
                .filter(|x| !x.is_empty())
                .map(String::from)
                .collect()
        })
        .unwrap_or_default();

    let rows = db
        .query(|conn| {
            let mut clauses = Vec::new();
            let mut vals: Vec<rusqlite::types::Value> = Vec::new();

            let cam_ph = vec!["?"; cams.len()].join(",");
            clauses.push(format!("camera IN ({cam_ph})"));
            for c in &cams {
                vals.push(rusqlite::types::Value::Text(c.clone()));
            }
            if !source_ids.is_empty() {
                let sid_ph = vec!["?"; source_ids.len()].join(",");
                clauses.push(format!("source_id IN ({sid_ph})"));
                for s in &source_ids {
                    vals.push(rusqlite::types::Value::Text(s.clone()));
                }
            }
            vals.push(rusqlite::types::Value::Integer(q.limit.max(0)));

            let sql = format!(
                "SELECT timestamp, camera, source, source_id, class_type, data
                 FROM timeline
                 WHERE {}
                 ORDER BY timestamp ASC
                 LIMIT ?",
                clauses.join(" AND ")
            );
            let mut stmt = conn.prepare(&sql)?;
            let mapped = stmt.query_map(rusqlite::params_from_iter(vals), |r| {
                let data_str: String = r.get(5)?;
                let data_val: Value = serde_json::from_str(&data_str).unwrap_or_else(|_| json!({}));
                Ok(json!({
                    "timestamp": r.get::<_, f64>(0)?,
                    "camera": r.get::<_, String>(1)?,
                    "source": r.get::<_, String>(2)?,
                    "source_id": r.get::<_, String>(3)?,
                    "class_type": r.get::<_, String>(4)?,
                    "data": data_val,
                }))
            })?;
            Ok(mapped.filter_map(|r| r.ok()).collect::<Vec<_>>())
        })
        .unwrap_or_default();

    Json(rows).into_response()
}

#[derive(Deserialize)]
struct TimelineHourlyQuery {
    #[serde(default = "default_all")]
    cameras: String,
    #[serde(default = "default_all")]
    labels: String,
    after: Option<f64>,
    before: Option<f64>,
    #[serde(default = "default_hourly_limit")]
    limit: i64,
    #[serde(default = "default_utc")]
    timezone: String,
}

fn default_hourly_limit() -> i64 {
    200
}

fn default_utc() -> String {
    "UTC".to_string()
}

pub fn resolve_timezone(tz_name: &str) -> TimeZone {
    TimeZone::get(tz_name).unwrap_or_else(|_| {
        warning!("Unknown timezone '{tz_name}', falling back to UTC");
        TimeZone::UTC
    })
}

async fn get_timeline_hourly(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Query(q): Query<TimelineHourlyQuery>,
) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let cfg = state.cfg();
    let allowed = get_allowed_cameras_for_filter(&headers, &cfg);
    let cams: Vec<String> = if q.cameras == "all" {
        allowed
    } else {
        let req: HashSet<&str> = q.cameras.split(',').map(str::trim).collect();
        allowed
            .into_iter()
            .filter(|c| req.contains(c.as_str()))
            .collect()
    };

    let now = now_ts();
    let before = q.before.unwrap_or(now);
    let after = q.after.unwrap_or(before - 86400.0);

    if cams.is_empty() {
        return Json(json!({
            "start": after,
            "end": before,
            "count": 0,
            "hours": {},
        }))
        .into_response();
    }

    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    let label_filter: Option<HashSet<String>> = if q.labels == "all" {
        None
    } else {
        Some(
            q.labels
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect(),
        )
    };

    let rows = db
        .query(|conn| {
            let cam_ph = vec!["?"; cams.len()].join(",");
            let mut vals: Vec<rusqlite::types::Value> = cams
                .iter()
                .map(|c| rusqlite::types::Value::Text(c.clone()))
                .collect();
            vals.push(rusqlite::types::Value::Real(after));
            vals.push(rusqlite::types::Value::Real(before));
            vals.push(rusqlite::types::Value::Integer(q.limit.max(0)));

            let sql = format!(
                "SELECT camera, timestamp, data, class_type, source_id, source
                 FROM timeline
                 WHERE camera IN ({cam_ph})
                   AND timestamp >= ?
                   AND timestamp <= ?
                 ORDER BY timestamp DESC
                 LIMIT ?"
            );
            let mut stmt = conn.prepare(&sql)?;
            let mapped = stmt.query_map(rusqlite::params_from_iter(vals), |r| {
                let data_str: String = r.get(2)?;
                let data_val: Value = serde_json::from_str(&data_str).unwrap_or_else(|_| json!({}));
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, f64>(1)?,
                    data_val,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, String>(5)?,
                ))
            })?;
            Ok(mapped.filter_map(|r| r.ok()).collect::<Vec<_>>())
        })
        .unwrap_or_default();

    let tz = resolve_timezone(&q.timezone);
    let mut buckets: HashMap<i64, Vec<Value>> = HashMap::new();
    let mut count = 0usize;

    for (camera, ts, data, class_type, source_id, source) in rows {
        if let Some(ref lf) = label_filter {
            let lbl = data.get("label").and_then(|v| v.as_str()).unwrap_or("");
            if !lf.contains(lbl) {
                continue;
            }
        }
        let hour_epoch = if let Ok(jt) = jiff::Timestamp::from_second(ts as i64) {
            let zdt = jt.to_zoned_datetime(tz.clone());
            zdt.with()
                .minute(0)
                .second(0)
                .subsec_nanosecond(0)
                .build()
                .map(|h| h.timestamp().as_second())
                .unwrap_or(((ts as i64) / 3600) * 3600)
        } else {
            ((ts as i64) / 3600) * 3600
        };

        buckets.entry(hour_epoch).or_default().push(json!({
            "camera": camera,
            "timestamp": ts,
            "data": data,
            "class_type": class_type,
            "source_id": source_id,
            "source": source,
        }));
        count += 1;
    }

    let mut hours = Map::new();
    for (k, mut items) in buckets {
        // Ascending order inside each hourly bucket (SQL was DESC)
        items.reverse();
        hours.insert(format!("{k}.0"), Value::Array(items));
    }

    Json(json!({
        "start": after,
        "end": before,
        "count": count,
        "hours": Value::Object(hours),
    }))
    .into_response()
}
