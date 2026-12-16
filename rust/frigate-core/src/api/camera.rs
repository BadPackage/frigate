//! Camera, restream/go2rtc proxy, ffprobe, keyframe analysis, Reolink detect,
//! ONVIF probe, and feature toggle endpoints (`frigate/api/camera.py`, 18 routes).

use std::collections::HashSet;
use std::process::Command;

use axum::extract::{Path as AxumPath, Query, State};
use axum::http::header::{CACHE_CONTROL, CONTENT_TYPE};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, put};
use axum::{Json, Router};
use percent_encoding::{NON_ALPHANUMERIC, utf8_percent_encode};
use regex::Regex;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::auth::{
    get_allowed_cameras_for_filter, require_authenticated, require_restream_access, require_role,
    stream_owner_cameras,
};
use super::state::{ApiState, json_error};

pub fn router() -> Router<ApiState> {
    Router::new()
        .route("/restream/streams", get(restream_streams))
        .route("/go2rtc/streams", get(restream_streams))
        .route(
            "/restream/streams/{stream_name}",
            get(restream_stream_get)
                .put(restream_stream_put)
                .delete(restream_stream_delete),
        )
        .route(
            "/go2rtc/streams/{stream_name}",
            get(restream_stream_get)
                .put(restream_stream_put)
                .delete(restream_stream_delete),
        )
        .route(
            "/restream/streams/{stream_name}/bitrate",
            get(restream_stream_bitrate),
        )
        .route(
            "/go2rtc/streams/{stream_name}/bitrate",
            get(restream_stream_bitrate),
        )
        .route("/ffprobe", get(ffprobe_route))
        .route("/keyframe_analysis", get(keyframe_analysis))
        .route("/ffprobe/snapshot", get(ffprobe_snapshot))
        .route("/reolink/detect", get(reolink_detect))
        .route("/onvif/probe", get(onvif_probe))
        .route("/cameras/{camera_name}", delete(delete_camera))
        .route(
            "/camera/{camera_name}/set/{feature}",
            put(set_camera_feature),
        )
        .route(
            "/camera/{camera_name}/set/{feature}/{sub_command}",
            put(set_camera_feature_sub),
        )
}

fn mask_credentials_in_url(s: &str) -> String {
    let re = Regex::new(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^:@/\s]+):([^@/\s]+)@")
        .expect("valid cred regex");
    re.replace_all(s, "${1}***:***@").into_owned()
}

fn clean_stream_info(mut val: Value, is_admin: bool) -> Value {
    if !is_admin {
        let producers = val
            .get("producers")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .map(|p| {
                        json!({
                            "medias": p.get("medias").cloned().unwrap_or_else(|| json!([])),
                        })
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        return json!({ "producers": producers });
    }
    if let Some(producers) = val.get_mut("producers").and_then(|v| v.as_array_mut()) {
        for p in producers {
            if let Some(obj) = p.as_object_mut()
                && let Some(u) = obj.get("url").and_then(|v| v.as_str())
            {
                obj.insert("url".to_string(), json!(mask_credentials_in_url(u)));
            }
        }
    }
    val
}

async fn restream_streams(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let cfg = state.cfg();
    let is_admin = headers.get("remote-role").and_then(|v| v.to_str().ok()) == Some("admin");
    let allowed: HashSet<String> = get_allowed_cameras_for_filter(&headers, &cfg)
        .into_iter()
        .collect();
    let url = format!("{}/api/streams", cfg.stream_api_url.trim_end_matches('/'));

    let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
        let mut resp = ureq::get(&url).call().map_err(|e| e.to_string())?;
        let text = resp
            .body_mut()
            .read_to_string()
            .map_err(|e| e.to_string())?;
        serde_json::from_str(&text).map_err(|e| e.to_string())
    })
    .await;

    let Ok(Ok(Value::Object(streams))) = res else {
        return json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Failed to query stream server",
        );
    };

    let mut out = Map::new();
    for (name, info) in streams {
        if !is_admin {
            let owners = stream_owner_cameras(&name, &cfg);
            if owners.is_empty() || !owners.iter().any(|c| allowed.contains(c)) {
                continue;
            }
        }
        out.insert(name, clean_stream_info(info, is_admin));
    }
    Json(Value::Object(out)).into_response()
}

async fn restream_stream_get(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(stream_name): AxumPath<String>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_restream_access(&headers, &cfg, &stream_name) {
        return resp;
    }
    let is_admin = headers.get("remote-role").and_then(|v| v.to_str().ok()) == Some("admin");
    let encoded = utf8_percent_encode(&stream_name, NON_ALPHANUMERIC).to_string();
    let url = format!(
        "{}/api/streams?src={encoded}&video=all&audio=all&microphone=",
        cfg.stream_api_url.trim_end_matches('/')
    );

    let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
        let agent = ureq::Agent::config_builder()
            .timeout_global(Some(std::time::Duration::from_secs(35)))
            .build()
            .new_agent();
        let mut resp = agent.get(&url).call().map_err(|e| e.to_string())?;
        let text = resp
            .body_mut()
            .read_to_string()
            .map_err(|e| e.to_string())?;
        serde_json::from_str(&text).map_err(|e| e.to_string())
    })
    .await;

    match res {
        Ok(Ok(val)) => Json(clean_stream_info(val, is_admin)).into_response(),
        _ => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Failed to query stream info",
        ),
    }
}

#[derive(Deserialize, Default)]
struct StreamPutQuery {
    #[serde(default)]
    src: String,
}

fn is_restricted_source(src: &str) -> bool {
    let lc = src.trim().to_ascii_lowercase();
    lc.starts_with("exec:") || lc.starts_with("echo:") || lc.contains("ffmpeg:")
}

async fn restream_stream_put(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(stream_name): AxumPath<String>,
    Query(q): Query<StreamPutQuery>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if is_restricted_source(&q.src) {
        return json_error(StatusCode::BAD_REQUEST, "Restricted stream source");
    }
    let name_enc = utf8_percent_encode(&stream_name, NON_ALPHANUMERIC).to_string();
    let src_enc = utf8_percent_encode(&q.src, NON_ALPHANUMERIC).to_string();
    let url = format!(
        "{}/api/streams?name={name_enc}&src={src_enc}",
        cfg.stream_api_url.trim_end_matches('/')
    );

    let res = tokio::task::spawn_blocking(move || {
        let agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .build()
            .new_agent();
        agent.put(&url).send_empty().map(|r| r.status().as_u16())
    })
    .await;

    match res {
        Ok(Ok(code)) if (200..300).contains(&code) => {
            Json(json!({ "success": true, "message": format!("Updated stream {stream_name}") }))
                .into_response()
        }
        Ok(Ok(code)) => json_error(
            StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
            "Failed to update stream",
        ),
        _ => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Failed to reach stream server",
        ),
    }
}

async fn restream_stream_delete(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(stream_name): AxumPath<String>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let src_enc = utf8_percent_encode(&stream_name, NON_ALPHANUMERIC).to_string();
    let url = format!(
        "{}/api/streams?src={src_enc}",
        cfg.stream_api_url.trim_end_matches('/')
    );

    let res = tokio::task::spawn_blocking(move || {
        let agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .build()
            .new_agent();
        agent.delete(&url).call().map(|r| r.status().as_u16())
    })
    .await;

    match res {
        Ok(Ok(code)) if (200..300).contains(&code) => {
            Json(json!({ "success": true, "message": format!("Deleted stream {stream_name}") }))
                .into_response()
        }
        Ok(Ok(code)) => json_error(
            StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
            "Failed to delete stream",
        ),
        _ => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Failed to reach stream server",
        ),
    }
}

async fn restream_stream_bitrate(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(stream_name): AxumPath<String>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let known =
        cfg.restream_streams.contains_key(&stream_name) || cfg.cameras.contains_key(&stream_name);
    if !known {
        return json_error(StatusCode::NOT_FOUND, "Stream not found");
    }

    let url = format!(
        "{}/api/streams?src={}",
        cfg.stream_api_url.trim_end_matches('/'),
        utf8_percent_encode(&stream_name, NON_ALPHANUMERIC)
    );
    let res = tokio::task::spawn_blocking(move || -> Option<i64> {
        let mut resp = ureq::get(&url).call().ok()?;
        let val: Value = serde_json::from_str(&resp.body_mut().read_to_string().ok()?).ok()?;
        let bytes_recv = val
            .get("producers")?
            .as_array()?
            .first()?
            .get("bytes_recv")?
            .as_u64()?;
        Some(((bytes_recv * 8) / 1000) as i64)
    })
    .await
    .ok()
    .flatten();

    match res {
        Some(kbps) => Json(json!({ "success": true, "kbps": kbps })).into_response(),
        None => json_error(StatusCode::BAD_GATEWAY, "Stream sent no data"),
    }
}

#[derive(Deserialize, Default)]
struct FfprobeQuery {
    #[serde(default)]
    paths: String,
    #[serde(default)]
    #[allow(dead_code)]
    detailed: bool,
}

async fn ffprobe_route(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Query(q): Query<FfprobeQuery>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if q.paths.trim().is_empty() {
        return json_error(StatusCode::NOT_FOUND, "No paths provided");
    }

    let mut targets = Vec::new();
    if let Some(cam_name) = q.paths.strip_prefix("camera:") {
        let Some(cam) = cfg.cameras.get(cam_name) else {
            return json_error(StatusCode::NOT_FOUND, "Camera not found");
        };
        if !cam.enabled {
            return json_error(StatusCode::NOT_FOUND, "Camera is disabled");
        }
        for inp in &cam.ffmpeg_inputs {
            if !inp.path.is_empty() {
                targets.push(inp.path.clone());
            }
        }
    } else {
        for p in q.paths.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            if p.starts_with('-') || p.contains('\0') {
                return json_error(StatusCode::BAD_REQUEST, "Invalid probe path");
            }
            targets.push(p.to_string());
        }
    }

    if targets.is_empty() {
        return json_error(StatusCode::NOT_FOUND, "No valid paths found");
    }

    let ffprobe_path = cfg.ffprobe_path.clone();
    let results = tokio::task::spawn_blocking(move || {
        let mut out = Vec::with_capacity(targets.len());
        for path in targets {
            let cmd = Command::new(&ffprobe_path)
                .args([
                    "-v",
                    "error",
                    "-print_format",
                    "json",
                    "-show_error",
                    "-show_streams",
                    "-show_format",
                    "-i",
                    &path,
                ])
                .output();
            match cmd {
                Ok(o) => {
                    let rc = o.status.code().unwrap_or(-1);
                    let stderr_lines: Vec<String> = String::from_utf8_lossy(&o.stderr)
                        .lines()
                        .map(String::from)
                        .collect();
                    let stdout_val: Value = serde_json::from_slice(&o.stdout)
                        .unwrap_or_else(|_| Value::String(String::new()));
                    out.push(json!({
                        "return_code": rc,
                        "stderr": stderr_lines,
                        "stdout": stdout_val,
                    }));
                }
                Err(e) => {
                    out.push(json!({
                        "return_code": -1,
                        "stderr": [e.to_string()],
                        "stdout": "",
                    }));
                }
            }
        }
        out
    })
    .await
    .unwrap_or_default();

    Json(results).into_response()
}

#[derive(Deserialize, Default)]
struct KeyframeQuery {
    #[serde(default)]
    camera: String,
}

async fn keyframe_analysis(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Query(q): Query<KeyframeQuery>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let Some(cam) = cfg.cameras.get(&q.camera) else {
        return json_error(StatusCode::NOT_FOUND, "Camera not found");
    };
    if !cam.enabled {
        return json_error(StatusCode::NOT_FOUND, "Camera is disabled");
    }
    if !cam.record.enabled {
        return Json(json!({ "severity": "record_disabled" })).into_response();
    }
    let record_input = cam
        .ffmpeg_inputs
        .iter()
        .find(|i| i.roles.iter().any(|r| r == "record"))
        .map(|i| i.path.clone())
        .unwrap_or_default();
    if record_input.is_empty() {
        return Json(json!({ "severity": "unknown" })).into_response();
    }

    let ffprobe_path = cfg.ffprobe_path.clone();
    let res = tokio::task::spawn_blocking(move || {
        let out = Command::new(&ffprobe_path)
            .args([
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "packet=pts_time,flags",
                "-of",
                "csv=p=0",
                "-read_intervals",
                "%+15",
                &record_input,
            ])
            .output();
        let Ok(o) = out else {
            return json!({ "severity": "unknown" });
        };
        let mut kf_times: Vec<f64> = Vec::new();
        for line in String::from_utf8_lossy(&o.stdout).lines() {
            let mut parts = line.split(',');
            if let (Some(ts_s), Some(flags)) = (parts.next(), parts.next())
                && flags.contains('K')
                && let Ok(ts) = ts_s.trim().parse::<f64>()
            {
                kf_times.push(ts);
            }
        }
        if kf_times.len() < 2 {
            return json!({
                "keyframe_count": kf_times.len(),
                "severity": "unknown",
                "segment_time": 10,
                "thresholds": { "warning": 5.0, "error": 10.0 },
            });
        }
        let gaps: Vec<f64> = kf_times
            .windows(2)
            .map(|w| (w[1] - w[0]).max(0.0))
            .collect();
        let min_gap = gaps.iter().copied().fold(f64::INFINITY, f64::min);
        let max_gap = gaps.iter().copied().fold(0.0_f64, f64::max);
        let mean_gap = gaps.iter().sum::<f64>() / gaps.len() as f64;
        let pattern = if (max_gap - min_gap) < 0.25 {
            "fixed"
        } else {
            "variable"
        };
        let severity = if max_gap >= 10.0 {
            "error"
        } else if max_gap >= 5.0 {
            "warning"
        } else {
            "ok"
        };
        json!({
            "keyframe_count": kf_times.len(),
            "max_gap": max_gap,
            "mean_gap": mean_gap,
            "min_gap": min_gap,
            "pattern": pattern,
            "segment_time": 10,
            "severity": severity,
            "thresholds": { "warning": 5.0, "error": 10.0 },
            "duration_observed": kf_times.last().unwrap_or(&0.0) - kf_times.first().unwrap_or(&0.0),
            "stream_index": 0,
        })
    })
    .await
    .unwrap_or_else(|_| json!({ "severity": "unknown" }));

    Json(res).into_response()
}

#[derive(Deserialize, Default)]
struct FfprobeSnapshotQuery {
    #[serde(default)]
    url: String,
    #[serde(default = "default_snap_timeout")]
    #[allow(dead_code)]
    timeout: u64,
}

fn default_snap_timeout() -> u64 {
    10
}

async fn ffprobe_snapshot(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Query(q): Query<FfprobeSnapshotQuery>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let url = q.url.trim().to_string();
    if url.is_empty() {
        return json_error(StatusCode::BAD_REQUEST, "Missing url parameter");
    }
    let allowed_scheme = [
        "rtsp://", "rtsps://", "http://", "https://", "rtmp://", "rtmps://", "srt://", "udp://",
        "tcp://",
    ]
    .iter()
    .any(|s| url.to_ascii_lowercase().starts_with(s));
    if !allowed_scheme || url.starts_with('-') || url.contains('\0') {
        return json_error(StatusCode::BAD_REQUEST, "Invalid stream URL scheme");
    }
    let ffmpeg_path = cfg.ffmpeg_path.clone();
    let res = tokio::task::spawn_blocking(move || {
        Command::new(&ffmpeg_path)
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-rtsp_transport",
                "tcp",
                "-i",
                &url,
                "-frames:v",
                "1",
                "-c:v",
                "mjpeg",
                "-f",
                "image2pipe",
                "pipe:1",
            ])
            .output()
    })
    .await;

    match res {
        Ok(Ok(o)) if o.status.success() && !o.stdout.is_empty() => {
            let mut resp = (StatusCode::OK, o.stdout).into_response();
            resp.headers_mut()
                .insert(CONTENT_TYPE, HeaderValue::from_static("image/jpeg"));
            resp.headers_mut()
                .insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
            resp
        }
        _ => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Failed to capture snapshot",
        ),
    }
}

#[derive(Deserialize, Default)]
struct ReolinkDetectQuery {
    #[serde(default)]
    host: String,
    #[serde(default)]
    username: String,
    #[serde(default)]
    password: String,
}

async fn reolink_detect(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Query(q): Query<ReolinkDetectQuery>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if q.host.trim().is_empty() {
        return json_error(StatusCode::BAD_REQUEST, "Host is required");
    }
    let url = format!(
        "http://{}/api.cgi?cmd=GetEnc&user={}&password={}",
        q.host.trim(),
        utf8_percent_encode(&q.username, NON_ALPHANUMERIC),
        utf8_percent_encode(&q.password, NON_ALPHANUMERIC)
    );

    let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
        let agent = ureq::Agent::config_builder()
            .timeout_global(Some(std::time::Duration::from_secs(5)))
            .build()
            .new_agent();
        let mut resp = agent.get(&url).call().map_err(|e| e.to_string())?;
        let text = resp
            .body_mut()
            .read_to_string()
            .map_err(|e| e.to_string())?;
        serde_json::from_str(&text).map_err(|e| e.to_string())
    })
    .await;

    match res {
        Ok(Ok(val)) => {
            let size = val
                .as_array()
                .and_then(|a| a.first())
                .and_then(|v| v.get("value"))
                .and_then(|v| v.get("Enc"))
                .and_then(|v| v.get("mainStream"))
                .and_then(|v| v.get("size"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if let Some((w_s, h_s)) = size.split_once('*').or_else(|| size.split_once('x'))
                && let (Ok(w), Ok(h)) = (w_s.parse::<u32>(), h_s.parse::<u32>())
            {
                let mp = ((w as f64) * (h as f64)) / 1_000_000.0;
                let proto = if mp > 5.5 { "rtsp" } else { "http-flv" };
                return Json(json!({
                    "success": true,
                    "protocol": proto,
                    "resolution": format!("{w}x{h}"),
                    "megapixels": (mp * 10.0).round() / 10.0,
                }))
                .into_response();
            }
            Json(json!({
                "success": false,
                "protocol": Value::Null,
                "message": "Could not determine Reolink resolution",
            }))
            .into_response()
        }
        _ => Json(json!({
            "success": false,
            "protocol": Value::Null,
            "message": "Failed to connect to Reolink camera",
        }))
        .into_response(),
    }
}

#[derive(Deserialize)]
struct OnvifProbeQuery {
    host: String,
    #[serde(default = "default_onvif_probe_port")]
    port: u16,
    #[serde(default)]
    username: String,
    #[serde(default)]
    password: String,
}

fn default_onvif_probe_port() -> u16 {
    80
}

async fn onvif_probe(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Query(q): Query<OnvifProbeQuery>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let res = tokio::task::spawn_blocking(move || {
        crate::onvif::probe_onvif_camera(&q.host, q.port, &q.username, &q.password)
    })
    .await;
    match res {
        Ok(Ok(val)) => Json(val).into_response(),
        Ok(Err(e)) => json_error(StatusCode::SERVICE_UNAVAILABLE, e),
        Err(e) => json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize, Default)]
struct DeleteCameraQuery {
    #[serde(default)]
    delete_exports: bool,
}

async fn delete_camera(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(camera_name): AxumPath<String>,
    Query(q): Query<DeleteCameraQuery>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if !cfg.cameras.contains_key(&camera_name) {
        return json_error(StatusCode::NOT_FOUND, "Camera not found");
    }

    let config_file = frigate_config::types::find_config_file(&cfg.config_dir);
    let updated =
        match frigate_config::yaml_edit::delete_camera_from_config(&config_file, &camera_name) {
            Ok(c) => c,
            Err(e) => return json_error(StatusCode::BAD_REQUEST, e),
        };

    let mut counts = Map::new();
    if let Ok(db) = state.db() {
        let _ = db.query(|conn| {
            let ev = conn.execute("DELETE FROM event WHERE camera = ?1", [&camera_name])?;
            let rec = conn.execute("DELETE FROM recordings WHERE camera = ?1", [&camera_name])?;
            let rev = conn.execute(
                "DELETE FROM reviewsegment WHERE camera = ?1",
                [&camera_name],
            )?;
            let prev = conn.execute("DELETE FROM previews WHERE camera = ?1", [&camera_name])?;
            let tl = conn.execute("DELETE FROM timeline WHERE camera = ?1", [&camera_name])?;
            let reg = conn.execute("DELETE FROM regions WHERE camera = ?1", [&camera_name])?;
            counts.insert("events".to_string(), json!(ev));
            counts.insert("recordings".to_string(), json!(rec));
            counts.insert("review_segments".to_string(), json!(rev));
            counts.insert("previews".to_string(), json!(prev));
            counts.insert("timeline".to_string(), json!(tl));
            counts.insert("regions".to_string(), json!(reg));
            if q.delete_exports {
                let exp = conn.execute("DELETE FROM export WHERE camera = ?1", [&camera_name])?;
                counts.insert("exports".to_string(), json!(exp));
            }
            Ok(())
        });
    }

    state
        .dispatcher
        .runtime_state
        .read()
        .unwrap()
        .clear_camera(&camera_name);
    state.swap_frigate_config(updated);

    Json(json!({
        "success": true,
        "message": format!("Camera '{camera_name}' deleted."),
        "cleanup": Value::Object(counts),
    }))
    .into_response()
}

#[derive(Deserialize)]
struct FeatureValueBody {
    value: String,
}

const VALID_FEATURES: &[&str] = &[
    "enabled",
    "detect",
    "motion",
    "recordings",
    "snapshots",
    "audio",
    "audio_transcription",
    "notifications",
    "review_alerts",
    "review_detections",
    "object_descriptions",
    "review_descriptions",
    "improve_contrast",
    "ptz_autotracker",
    "birdseye",
    "birdseye_modes",
    "motion_contour_area",
    "motion_threshold",
    "motion_mask",
    "object_mask",
    "zone",
    "profile",
];

async fn set_camera_feature(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath((camera_name, feature)): AxumPath<(String, String)>,
    Json(body): Json<FeatureValueBody>,
) -> Response {
    set_feature_inner(&state, &headers, &camera_name, &feature, None, &body.value)
}

async fn set_camera_feature_sub(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath((camera_name, feature, sub_command)): AxumPath<(String, String, String)>,
    Json(body): Json<FeatureValueBody>,
) -> Response {
    set_feature_inner(
        &state,
        &headers,
        &camera_name,
        &feature,
        Some(&sub_command),
        &body.value,
    )
}

fn set_feature_inner(
    state: &ApiState,
    headers: &HeaderMap,
    camera_name: &str,
    feature: &str,
    sub_command: Option<&str>,
    value: &str,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(headers, &cfg, &["admin"]) {
        return resp;
    }
    if !VALID_FEATURES.contains(&feature) {
        return json_error(
            StatusCode::BAD_REQUEST,
            format!("Unknown feature: {feature}"),
        );
    }
    if feature == "profile" {
        if camera_name != "*" {
            return json_error(
                StatusCode::BAD_REQUEST,
                "Profile feature requires camera_name '*'",
            );
        }
        state
            .dispatcher
            .receive_inbound("profile/set", json!(value));
        return Json(json!({ "success": true })).into_response();
    }

    if camera_name != "*" && !cfg.cameras.contains_key(camera_name) {
        return json_error(StatusCode::NOT_FOUND, "Camera not found");
    }

    let needs_sub = matches!(feature, "motion_mask" | "object_mask" | "zone");
    if needs_sub && sub_command.is_none() {
        return json_error(
            StatusCode::BAD_REQUEST,
            format!("Feature '{feature}' requires a sub_command"),
        );
    }

    let topic = if let Some(sub) = sub_command {
        format!("{camera_name}/{feature}/{sub}/set")
    } else if camera_name == "*" {
        format!("{feature}/set")
    } else {
        format!("{camera_name}/{feature}/set")
    };
    state.dispatcher.receive_inbound(&topic, json!(value));
    Json(json!({ "success": true })).into_response()
}
