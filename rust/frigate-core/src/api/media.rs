use std::collections::HashSet;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use axum::body::Body;
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::header::{CACHE_CONTROL, CONTENT_DISPOSITION, CONTENT_TYPE};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get};
use axum::{Json, Router};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64_STD;
use bytes::Bytes;
use image::codecs::jpeg::JpegEncoder;
use image::{DynamicImage, GenericImage, GenericImageView, ImageFormat, Rgb, RgbImage};
use percent_encoding::percent_decode_str;
use rusqlite::params;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::io::AsyncReadExt;

use super::app::resolve_timezone;
use super::auth::{random_hex, require_authenticated, require_camera_access, require_role};
use super::coverage::{Coverage, plan_clip};
use super::state::{ApiState, json_error, json_ok, now_ts};

pub fn router() -> Router<ApiState> {
    Router::new()
        // VOD routes (shared {p1}/{p2} param names for Axum matchit compatibility)
        .route("/vod/event/{event_id}", get(vod_event))
        .route(
            "/vod/clip/{camera_name}/start/{start_ts}/end/{end_ts}",
            get(vod_clip),
        )
        .route("/vod/{p1}/start/{start_ts}/end/{end_ts}", get(vod_ts))
        .route(
            "/vod/{p1}/{p2}/start/{start_ts}/end/{end_ts}",
            get(vod_stream_ts),
        )
        .route("/vod/{p1}/{p2}/{hour}/{camera_name}", get(vod_hour_local))
        .route(
            "/vod/{p1}/{p2}/{hour}/{camera_name}/{tz_name}",
            get(vod_hour_tz),
        )
        .route("/events/{p1}/snapshot.jpg", get(event_snapshot))
        .route(
            "/events/{p1}/snapshot-clean.webp",
            get(event_snapshot_clean),
        )
        .route("/events/{p1}/thumbnail.jpg", get(event_thumbnail_jpg))
        .route("/events/{p1}/thumbnail.jpeg", get(event_thumbnail_jpeg))
        .route("/events/{p1}/thumbnail.png", get(event_thumbnail_png))
        .route("/events/{p1}/thumbnail.webp", get(event_thumbnail_webp))
        .route("/events/{p1}/clip.mp4", get(event_clip))
        .route("/events/{p1}/preview.gif", get(event_preview_gif))
        .route("/review/{review_id}/clip.mp4", get(review_clip))
        .route("/review/{review_id}/preview", get(review_preview))
        .route("/preview/{p1}/thumbnail.jpg", get(preview_thumbnail))
        .route("/preview/{p1}/thumbnail.webp", get(preview_thumbnail))
        .route("/{camera_name}/ptz/info", get(camera_ptz_info))
        .route("/{camera_name}/latest.jpg", get(latest_frame_jpg))
        .route("/{camera_name}/latest.jpeg", get(latest_frame_jpeg))
        .route("/{camera_name}/latest.png", get(latest_frame_png))
        .route("/{camera_name}/latest.webp", get(latest_frame_webp))
        .route("/{camera_name}/grid.jpg", get(camera_grid))
        .route("/{camera_name}/region_grid", delete(clear_region_grid))
        .route(
            "/{camera_name}/recordings/{frame_time}/snapshot.jpg",
            get(recording_snapshot_jpg),
        )
        .route(
            "/{camera_name}/recordings/{frame_time}/snapshot.png",
            get(recording_snapshot_png),
        )
        .route(
            "/{camera_name}/start/{start_ts}/end/{end_ts}/clip.mp4",
            get(recording_clip),
        )
        .route(
            "/{camera_name}/start/{start_ts}/end/{end_ts}/preview.gif",
            get(preview_gif),
        )
        .route(
            "/{camera_name}/start/{start_ts}/end/{end_ts}/preview.mp4",
            get(preview_mp4),
        )
        .route(
            "/{camera_name}/{label}/best.jpg",
            get(latest_label_thumbnail),
        )
        .route(
            "/{camera_name}/{label}/thumbnail.jpg",
            get(latest_label_thumbnail),
        )
        .route("/{camera_name}/{label}/clip.mp4", get(latest_label_clip))
        .route(
            "/{camera_name}/{label}/snapshot.jpg",
            get(latest_label_snapshot),
        )
        .route("/{camera_name}", get(mjpeg_feed))
}

fn encode_image(
    img: &DynamicImage,
    ext: &str,
    quality: u8,
) -> Result<(Vec<u8>, &'static str), String> {
    let mut buf = Cursor::new(Vec::new());
    match ext.to_ascii_lowercase().as_str() {
        "jpg" | "jpeg" => {
            let rgb = img.to_rgb8();
            let mut enc = JpegEncoder::new_with_quality(&mut buf, quality.clamp(1, 100));
            enc.encode_image(&rgb).map_err(|e| e.to_string())?;
            Ok((buf.into_inner(), "image/jpeg"))
        }
        "png" => {
            img.write_to(&mut buf, ImageFormat::Png)
                .map_err(|e| e.to_string())?;
            Ok((buf.into_inner(), "image/png"))
        }
        "webp" => {
            img.write_to(&mut buf, ImageFormat::WebP)
                .map_err(|e| e.to_string())?;
            Ok((buf.into_inner(), "image/webp"))
        }
        other => Err(format!("Unsupported image extension: {other}")),
    }
}

fn black_jpeg(width: u32, height: u32) -> Vec<u8> {
    let img = DynamicImage::ImageRgb8(RgbImage::from_pixel(width, height, Rgb([0, 0, 0])));
    encode_image(&img, "jpg", 70)
        .map(|(b, _)| b)
        .unwrap_or_default()
}

fn image_response(bytes: Vec<u8>, mime: &'static str, cache_control: &str) -> Response {
    let mut resp = (StatusCode::OK, bytes).into_response();
    resp.headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static(mime));
    if let Ok(hv) = HeaderValue::from_str(cache_control) {
        resp.headers_mut().insert(CACHE_CONTROL, hv);
    }
    resp
}

fn sanitize_filename(name: &str) -> Option<String> {
    if name.is_empty()
        || name.len() > 1000
        || name.contains('/')
        || name.contains('\\')
        || name.contains("..")
        || name.contains('\0')
    {
        return None;
    }
    Some(name.to_string())
}

#[derive(Deserialize, Default)]
struct VodQuery {
    #[serde(default)]
    force_discontinuity: bool,
}

#[derive(Deserialize, Default)]
struct PaddingQuery {
    #[serde(default)]
    padding: i64,
}

fn build_vod_response(
    state: &ApiState,
    camera_name: &str,
    start_ts: f64,
    end_ts: f64,
    force_discontinuity: bool,
    stream_preference: Option<&str>,
) -> Response {
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    let cov = match db.query(|conn| Coverage::load(conn, camera_name, start_ts, end_ts)) {
        Ok(c) => c,
        Err(e) => return json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    let spans = cov.build_spans(&cov.null_audio_glitches(), stream_preference);
    let needs_audio = cov.sequence_needs_audio(&spans);

    let mut durations = Vec::new();
    let mut clips: Vec<Map<String, Value>> = Vec::new();
    let mut video_codecs = HashSet::new();
    let mut audio_presence = HashSet::new();
    let mut audio_params = HashSet::new();
    let mut span_streams = HashSet::new();
    for span in &spans {
        let row = cov.row(span.is_main, span.row);
        let plan = plan_clip(row, span.start, span.end, needs_audio);
        if plan.skipped {
            continue;
        }
        let mut clip = Map::new();
        clip.insert("type".to_string(), json!("source"));
        clip.insert("path".to_string(), json!(row.path));
        if let Some(cf) = plan.clip_from_ms {
            clip.insert("clipFrom".to_string(), json!(cf));
        }
        match plan.key_frame_durations {
            Some(gaps) => {
                if plan.first_key_frame_offset_ms > 0 {
                    clip.insert(
                        "firstKeyFrameOffset".to_string(),
                        json!(plan.first_key_frame_offset_ms),
                    );
                }
                clip.insert("keyFrameDurations".to_string(), json!(gaps));
            }
            None => {
                clip.insert("keyFrameDurations".to_string(), json!([plan.duration_ms]));
            }
        }
        clips.push(clip);
        durations.push(plan.duration_ms);
        span_streams.insert(span.is_main);
        if let Some(vc) = &row.video_codec {
            video_codecs.insert(vc.clone());
        }
        let audio = row.has_audio != Some(false);
        audio_presence.insert(audio);
        if audio && (row.audio_codec.is_some() || row.audio_rate.is_some()) {
            audio_params.insert((row.audio_codec.clone(), row.audio_rate));
        }
    }

    if audio_presence.len() > 1 {
        for clip in &mut clips {
            clip.insert("tracks".to_string(), json!("v"));
        }
    }
    let use_discontinuity =
        video_codecs.len() > 1 || audio_params.len() > 1 || span_streams.len() > 1;

    if clips.is_empty() {
        error!("No recordings found for {camera_name} during the requested time range");
        return json_error(StatusCode::NOT_FOUND, "No recordings found.");
    }

    let mut content = json!({
        "cache": now_ts() - 3600.0 > start_ts,
        "discontinuity": force_discontinuity || use_discontinuity,
        "consistentSequenceMediaInfo": true,
        "durations": durations,
        "sequences": [{ "clips": clips }],
    });
    if use_discontinuity {
        content["initialClipIndex"] = json!(1);
    }
    Json(content).into_response()
}

async fn vod_ts(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath((camera_name, start_ts, end_ts)): AxumPath<(String, f64, f64)>,
    Query(q): Query<VodQuery>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(&headers, &cfg, &camera_name) {
        return resp;
    }
    build_vod_response(
        &state,
        &camera_name,
        start_ts,
        end_ts,
        q.force_discontinuity,
        None,
    )
}

async fn vod_clip(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath((camera_name, start_ts, end_ts)): AxumPath<(String, f64, f64)>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(&headers, &cfg, &camera_name) {
        return resp;
    }
    build_vod_response(&state, &camera_name, start_ts, end_ts, true, None)
}

async fn vod_stream_ts(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath((camera_name, stream, start_ts, end_ts)): AxumPath<(String, String, f64, f64)>,
    Query(q): Query<VodQuery>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(&headers, &cfg, &camera_name) {
        return resp;
    }
    if !matches!(stream.as_str(), "main" | "sub") {
        return json_error(StatusCode::BAD_REQUEST, "Invalid stream type");
    }
    build_vod_response(
        &state,
        &camera_name,
        start_ts,
        end_ts,
        q.force_discontinuity,
        Some(&stream),
    )
}

async fn vod_hour_local(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath((year_month, day, hour, camera_name)): AxumPath<(String, i8, i8, String)>,
) -> Response {
    vod_hour_inner(
        &state,
        &headers,
        &year_month,
        day,
        hour,
        &camera_name,
        "UTC",
    )
}

async fn vod_hour_tz(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath((year_month, day, hour, camera_name, tz_name)): AxumPath<(
        String,
        i8,
        i8,
        String,
        String,
    )>,
) -> Response {
    vod_hour_inner(
        &state,
        &headers,
        &year_month,
        day,
        hour,
        &camera_name,
        &tz_name.replace(',', "/"),
    )
}

fn vod_hour_inner(
    state: &ApiState,
    headers: &HeaderMap,
    year_month: &str,
    day: i8,
    hour: i8,
    camera_name: &str,
    tz_name: &str,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(headers, &cfg, camera_name) {
        return resp;
    }
    let Some((y_s, m_s)) = year_month.split_once('-') else {
        return json_error(StatusCode::BAD_REQUEST, "Invalid year_month");
    };
    let (Ok(year), Ok(month)) = (y_s.parse::<i16>(), m_s.parse::<i8>()) else {
        return json_error(StatusCode::BAD_REQUEST, "Invalid year_month");
    };
    let tz = resolve_timezone(tz_name);
    let Ok(dt) = jiff::civil::DateTime::new(year, month, day, hour, 0, 0, 0) else {
        return json_error(StatusCode::BAD_REQUEST, "Invalid date");
    };
    let Ok(zdt) = dt.to_zoned_datetime(tz) else {
        return json_error(StatusCode::BAD_REQUEST, "Invalid zoned date");
    };
    let start_ts = zdt.timestamp().as_second() as f64;
    let end_ts = start_ts + 3599.999;
    build_vod_response(state, camera_name, start_ts, end_ts, false, None)
}

async fn vod_event(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(event_id): AxumPath<String>,
    Query(q): Query<PaddingQuery>,
) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    let found = db
        .query(|conn| {
            conn.query_row(
                "SELECT camera, start_time, end_time FROM event WHERE id = ?1",
                params![event_id],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, f64>(1)?,
                        r.get::<_, Option<f64>>(2)?,
                    ))
                },
            )
            .ok()
            .map_or(Ok(None), |v| Ok(Some(v)))
        })
        .ok()
        .flatten();

    let Some((cam, start_time, end_time)) = found else {
        return json_error(StatusCode::NOT_FOUND, "Event not found");
    };
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(&headers, &cfg, &cam) {
        return resp;
    }
    let pad = q.padding.max(0) as f64;
    let end = end_time.unwrap_or_else(now_ts) + pad;
    let resp = build_vod_response(&state, &cam, start_time - pad, end, false, None);
    if resp.status() == StatusCode::NOT_FOUND && now_ts() - start_time > 300.0 {
        let _ = db.query(|conn| {
            conn.execute(
                "UPDATE event SET has_clip = 0 WHERE id = ?1",
                params![event_id],
            )?;
            Ok(())
        });
    }
    resp
}

#[derive(Deserialize, Default)]
struct SnapshotQuery {
    download: Option<bool>,
    timestamp: Option<u8>,
    bbox: Option<u8>,
    crop: Option<u8>,
    height: Option<u32>,
    quality: Option<u8>,
}

async fn event_snapshot_inner(
    state: &ApiState,
    headers: &HeaderMap,
    event_id: &str,
    q: SnapshotQuery,
) -> Response {
    let (state, headers, event_id) = (state.clone(), headers.clone(), event_id.to_string());
    tokio::task::spawn_blocking(move || event_snapshot_blocking(&state, &headers, &event_id, q))
        .await
        .unwrap_or_else(|_| json_error(StatusCode::INTERNAL_SERVER_ERROR, "Snapshot failed"))
}

fn live_event_image(request: &Value) -> Option<(Vec<u8>, Value)> {
    let (reply, payload) =
        crate::enrichment_rpc::call(request, std::time::Duration::from_secs(5)).ok()?;
    (reply.get("found").and_then(Value::as_bool) == Some(true) && !payload.is_empty())
        .then_some((payload, reply))
}

fn snapshot_response(
    jpeg: Vec<u8>,
    frame_time: f64,
    cache_ctrl: &str,
    event_id: &str,
    download: bool,
) -> Response {
    let mut resp = image_response(jpeg, "image/jpeg", cache_ctrl);
    if let Ok(hv) = HeaderValue::from_str(&format!("{frame_time}")) {
        resp.headers_mut().insert("x-frame-time", hv);
    }
    if download
        && let Ok(hv) =
            HeaderValue::from_str(&format!("attachment; filename=snapshot-{event_id}.jpg"))
    {
        resp.headers_mut().insert(CONTENT_DISPOSITION, hv);
    }
    resp
}

async fn event_snapshot(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(event_id): AxumPath<String>,
    Query(q): Query<SnapshotQuery>,
) -> Response {
    event_snapshot_inner(&state, &headers, &event_id, q).await
}

fn event_snapshot_blocking(
    state: &ApiState,
    headers: &HeaderMap,
    event_id: &str,
    q: SnapshotQuery,
) -> Response {
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    let found = db
        .query(|conn| {
            conn.query_row(
                "SELECT camera, end_time, start_time FROM event WHERE id = ?1",
                params![event_id],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, Option<f64>>(1)?,
                        r.get::<_, f64>(2)?,
                    ))
                },
            )
            .ok()
            .map_or(Ok(None), |v| Ok(Some(v)))
        })
        .ok()
        .flatten();

    let Some((cam, end_time, start_time)) = found else {
        return json_error(StatusCode::NOT_FOUND, "Event not found");
    };
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(headers, &cfg, &cam) {
        return resp;
    }

    let candidates = [
        cfg.clips_dir.join(format!("{cam}-{event_id}.jpg")),
        cfg.clips_dir.join(format!("{cam}-{event_id}-clean.webp")),
        cfg.clips_dir.join(format!("{cam}-{event_id}-clean.png")),
    ];
    let raw = candidates.iter().find_map(|p| std::fs::read(p).ok());
    let Some(bytes) = raw else {
        if end_time.is_none()
            && let Some((jpeg, reply)) = live_event_image(&json!({
                "op": "state_event_snapshot",
                "event_id": event_id,
                "ext": "jpg",
                "timestamp": q.timestamp.unwrap_or(0) != 0,
                "bounding_box": q.bbox.unwrap_or(0) != 0,
                "crop": q.crop.unwrap_or(0) != 0,
                "height": q.height,
                "quality": q.quality.unwrap_or(70),
            }))
        {
            let frame_time = reply
                .get("frame_time")
                .and_then(Value::as_f64)
                .unwrap_or(start_time);
            return snapshot_response(
                jpeg,
                frame_time,
                "no-store",
                event_id,
                q.download.unwrap_or(false),
            );
        }
        return json_error(StatusCode::NOT_FOUND, "Snapshot not found");
    };

    let quality = q.quality.unwrap_or_else(|| {
        cfg.cameras
            .get(&cam)
            .map(|c| c.snapshots_quality)
            .unwrap_or(70)
    });
    let jpeg_bytes = if q.height.is_some() || !bytes.starts_with(&[0xFF, 0xD8]) {
        match image::load_from_memory(&bytes) {
            Ok(mut img) => {
                if let Some(h) = q.height.filter(|h| *h > 0) {
                    let (ow, oh) = img.dimensions();
                    if oh > 0 {
                        let nw = ((ow as f64) * (h as f64) / (oh as f64)).round().max(1.0) as u32;
                        img = img.resize_exact(nw, h, image::imageops::FilterType::Triangle);
                    }
                }
                encode_image(&img, "jpg", quality)
                    .map(|(b, _)| b)
                    .unwrap_or(bytes)
            }
            Err(_) => bytes,
        }
    } else {
        bytes
    };

    let cache_ctrl = if end_time.is_some() {
        "private, max-age=31536000"
    } else {
        "no-store"
    };
    snapshot_response(
        jpeg_bytes,
        start_time,
        cache_ctrl,
        event_id,
        q.download.unwrap_or(false),
    )
}

#[derive(Deserialize, Default)]
struct DownloadQuery {
    download: Option<bool>,
}

async fn event_snapshot_clean(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(event_id): AxumPath<String>,
    Query(q): Query<DownloadQuery>,
) -> Response {
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    let found = db
        .query(|conn| {
            conn.query_row(
                "SELECT camera, end_time FROM event WHERE id = ?1",
                params![event_id],
                |r| Ok((r.get::<_, String>(0)?, r.get::<_, Option<f64>>(1)?)),
            )
            .ok()
            .map_or(Ok(None), |v| Ok(Some(v)))
        })
        .ok()
        .flatten();

    let Some((cam, end_time)) = found else {
        return json_error(StatusCode::NOT_FOUND, "Event not found");
    };
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(&headers, &cfg, &cam) {
        return resp;
    }

    let webp_path = cfg.clips_dir.join(format!("{cam}-{event_id}-clean.webp"));
    let png_path = cfg.clips_dir.join(format!("{cam}-{event_id}-clean.png"));

    let webp_bytes = if let Ok(b) = std::fs::read(&webp_path) {
        b
    } else if let Ok(png_b) = std::fs::read(&png_path) {
        match image::load_from_memory(&png_b).and_then(|img| {
            let mut buf = Cursor::new(Vec::new());
            img.write_to(&mut buf, ImageFormat::WebP)?;
            Ok(buf.into_inner())
        }) {
            Ok(b) => b,
            Err(_) => {
                return json_error(StatusCode::BAD_REQUEST, "Failed to decode clean snapshot");
            }
        }
    } else {
        return json_error(StatusCode::NOT_FOUND, "Clean snapshot not found");
    };

    let cache_ctrl = if end_time.is_some() {
        "private, max-age=31536000"
    } else {
        "no-cache"
    };
    let mut resp = image_response(webp_bytes, "image/webp", cache_ctrl);
    if q.download.unwrap_or(false)
        && let Ok(hv) = HeaderValue::from_str(&format!(
            "attachment; filename=snapshot-{event_id}-clean.webp"
        ))
    {
        resp.headers_mut().insert(CONTENT_DISPOSITION, hv);
    }
    resp
}

#[derive(Deserialize)]
struct ThumbnailQuery {
    #[serde(default = "default_thumb_cache")]
    max_cache_age: u64,
    #[serde(default = "default_ios")]
    format: String,
}

fn default_thumb_cache() -> u64 {
    2592000
}

fn default_ios() -> String {
    "ios".to_string()
}

async fn event_thumbnail_jpg(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(event_id): AxumPath<String>,
    Query(q): Query<ThumbnailQuery>,
) -> Response {
    event_thumbnail_inner(
        &state,
        &headers,
        &event_id,
        "jpg",
        q.max_cache_age,
        &q.format,
    )
    .await
}

async fn event_thumbnail_jpeg(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(event_id): AxumPath<String>,
    Query(q): Query<ThumbnailQuery>,
) -> Response {
    event_thumbnail_inner(
        &state,
        &headers,
        &event_id,
        "jpeg",
        q.max_cache_age,
        &q.format,
    )
    .await
}

async fn event_thumbnail_png(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(event_id): AxumPath<String>,
    Query(q): Query<ThumbnailQuery>,
) -> Response {
    event_thumbnail_inner(
        &state,
        &headers,
        &event_id,
        "png",
        q.max_cache_age,
        &q.format,
    )
    .await
}

async fn event_thumbnail_webp(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(event_id): AxumPath<String>,
    Query(q): Query<ThumbnailQuery>,
) -> Response {
    event_thumbnail_inner(
        &state,
        &headers,
        &event_id,
        "webp",
        q.max_cache_age,
        &q.format,
    )
    .await
}

async fn event_thumbnail_inner(
    state: &ApiState,
    headers: &HeaderMap,
    event_id: &str,
    extension: &str,
    max_cache_age: u64,
    format: &str,
) -> Response {
    let (state, headers) = (state.clone(), headers.clone());
    let (event_id, extension, format) = (
        event_id.to_string(),
        extension.to_string(),
        format.to_string(),
    );
    tokio::task::spawn_blocking(move || {
        event_thumbnail_blocking(
            &state,
            &headers,
            &event_id,
            &extension,
            max_cache_age,
            &format,
        )
    })
    .await
    .unwrap_or_else(|_| json_error(StatusCode::INTERNAL_SERVER_ERROR, "Thumbnail failed"))
}

fn event_thumbnail_blocking(
    state: &ApiState,
    headers: &HeaderMap,
    event_id: &str,
    extension: &str,
    max_cache_age: u64,
    format: &str,
) -> Response {
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    let found = db
        .query(|conn| {
            conn.query_row(
                "SELECT camera, end_time, thumbnail FROM event WHERE id = ?1",
                params![event_id],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, Option<f64>>(1)?,
                        r.get::<_, Option<String>>(2)?,
                    ))
                },
            )
            .ok()
            .map_or(Ok(None), |v| Ok(Some(v)))
        })
        .ok()
        .flatten();

    let Some((cam, end_time, db_thumb_b64)) = found else {
        return json_error(StatusCode::NOT_FOUND, "Event not found");
    };
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(headers, &cfg, &cam) {
        return resp;
    }

    let disk_path = cfg.thumb_dir.join(&cam).join(format!("{event_id}.webp"));
    let raw_bytes = std::fs::read(&disk_path).ok().or_else(|| {
        db_thumb_b64
            .as_deref()
            .filter(|s| !s.is_empty())
            .and_then(|s| B64_STD.decode(s).ok())
    });
    let raw_bytes = raw_bytes.or_else(|| {
        end_time.is_none().then_some(())?;
        live_event_image(&json!({
            "op": "state_event_thumbnail",
            "event_id": event_id,
            "ext": "webp",
        }))
        .map(|(bytes, _)| bytes)
    });

    let Some(raw) = raw_bytes else {
        return json_error(StatusCode::NOT_FOUND, "Thumbnail not found");
    };

    let Ok(mut img) = image::load_from_memory(&raw) else {
        return json_error(StatusCode::NOT_FOUND, "Thumbnail could not be decoded");
    };

    if format == "android" {
        let rgb = img.to_rgb8();
        let (w, h) = rgb.dimensions();
        let pad = w / 2;
        let mut canvas = RgbImage::from_pixel(w + pad * 2, h, Rgb([0, 0, 0]));
        let _ = canvas.copy_from(&rgb, pad, 0);
        img = DynamicImage::ImageRgb8(canvas);
    }

    let quality = if extension.eq_ignore_ascii_case("webp") {
        60
    } else {
        70
    };
    let Ok((encoded, mime)) = encode_image(&img, extension, quality) else {
        return json_error(StatusCode::BAD_REQUEST, "Unsupported extension");
    };

    let cache_ctrl = if end_time.is_some() {
        format!("private, max-age={max_cache_age}")
    } else {
        "no-store".to_string()
    };
    image_response(encoded, mime, &cache_ctrl)
}

struct RecordingRow {
    path: String,
    start_time: f64,
    end_time: f64,
}

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn prepare_clip_playlist(
    state: &ApiState,
    camera_name: &str,
    start_ts: f64,
    end_ts: f64,
) -> Result<(PathBuf, String), Response> {
    let db = state.db()?;
    let fetch = |stream_type: &str| -> Vec<RecordingRow> {
        db.query(|conn| {
            let mut stmt = conn.prepare(
                "SELECT path, start_time, end_time, duration
                 FROM recordings
                 WHERE camera = ?1
                   AND COALESCE(stream_type, 'main') = ?2
                   AND start_time < ?4
                   AND end_time > ?3
                   AND duration > 0
                 ORDER BY start_time ASC",
            )?;
            let rows =
                stmt.query_map(params![camera_name, stream_type, start_ts, end_ts], |r| {
                    Ok(RecordingRow {
                        path: r.get(0)?,
                        start_time: r.get(1)?,
                        end_time: r.get(2)?,
                    })
                })?;
            Ok(rows.filter_map(|r| r.ok()).collect())
        })
        .unwrap_or_default()
    };

    let mut recs = fetch("main");
    if recs.is_empty() {
        recs = fetch("sub");
    }
    recs.retain(|r| Path::new(&r.path).exists());
    if recs.is_empty() {
        return Err(json_error(
            StatusCode::BAD_REQUEST,
            "No recordings found for the specified time range",
        ));
    }

    let cfg = state.cfg();
    let playlist_path =
        cfg.cache_dir
            .join(format!("playlist_{}_{}.txt", camera_name, random_hex(6)));
    let mut playlist = String::new();
    for (i, r) in recs.iter().enumerate() {
        let escaped = r.path.replace('\'', "'\\''");
        playlist.push_str(&format!("file '{escaped}'\n"));
        if i == 0 && start_ts > r.start_time {
            playlist.push_str(&format!("inpoint {:.3}\n", start_ts - r.start_time));
        }
        if i + 1 == recs.len() && end_ts < r.end_time {
            playlist.push_str(&format!("outpoint {:.3}\n", end_ts - r.start_time));
        }
    }
    let _ = std::fs::create_dir_all(&cfg.cache_dir);
    if std::fs::write(&playlist_path, &playlist).is_err() {
        return Err(json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Failed to write clip playlist",
        ));
    }

    Ok((playlist_path, cfg.ffmpeg_path))
}

async fn stream_clip_ffmpeg(
    state: &ApiState,
    camera_name: &str,
    start_ts: f64,
    end_ts: f64,
) -> Response {
    let st = state.clone();
    let cam = camera_name.to_string();
    let (playlist_path, ffmpeg_path) = match tokio::task::spawn_blocking(move || {
        prepare_clip_playlist(&st, &cam, start_ts, end_ts)
    })
    .await
    {
        Ok(Ok(v)) => v,
        Ok(Err(resp)) => return resp,
        Err(_) => return json_error(StatusCode::INTERNAL_SERVER_ERROR, "Clip task failed"),
    };

    let guard = TempFileGuard(playlist_path.clone());
    let mut child = match tokio::process::Command::new(&ffmpeg_path)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
        ])
        .arg(&playlist_path)
        .args([
            "-c",
            "copy",
            "-movflags",
            "frag_keyframe+empty_moov",
            "-f",
            "mp4",
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
    {
        Ok(c) => c,
        Err(_) => return json_error(StatusCode::INTERNAL_SERVER_ERROR, "Failed to generate clip"),
    };

    let Some(mut stdout) = child.stdout.take() else {
        return json_error(StatusCode::INTERNAL_SERVER_ERROR, "Failed to generate clip");
    };

    // Read the first chunk before committing HTTP 200 so immediate ffmpeg
    // failures still return 500 instead of an empty 200 stream.
    let mut first_buf = vec![0u8; 64 * 1024];
    let first_n = match stdout.read(&mut first_buf).await {
        Ok(n) if n > 0 => n,
        _ => {
            let _ = child.wait().await;
            return json_error(StatusCode::INTERNAL_SERVER_ERROR, "Failed to generate clip");
        }
    };
    first_buf.truncate(first_n);
    let first_chunk = Bytes::from(first_buf);

    let stream = futures::stream::unfold(
        (Some(first_chunk), stdout, child, guard),
        |(mut pending, mut stdout, mut child, guard)| async move {
            if let Some(chunk) = pending.take() {
                return Some((
                    Ok::<Bytes, std::io::Error>(chunk),
                    (None, stdout, child, guard),
                ));
            }
            let mut buf = vec![0u8; 64 * 1024];
            match stdout.read(&mut buf).await {
                Ok(0) => {
                    let _ = child.wait().await;
                    None
                }
                Ok(n) => {
                    buf.truncate(n);
                    Some((Ok(Bytes::from(buf)), (None, stdout, child, guard)))
                }
                Err(e) => {
                    let _ = child.kill().await;
                    Some((Err(e), (None, stdout, child, guard)))
                }
            }
        },
    );

    let mut resp = (StatusCode::OK, Body::from_stream(stream)).into_response();
    resp.headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static("video/mp4"));
    resp
}

async fn recording_clip(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath((camera_name, start_ts, end_ts)): AxumPath<(String, f64, f64)>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(&headers, &cfg, &camera_name) {
        return resp;
    }
    stream_clip_ffmpeg(&state, &camera_name, start_ts, end_ts).await
}

async fn event_clip(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(event_id): AxumPath<String>,
    Query(q): Query<PaddingQuery>,
) -> Response {
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    let found = db
        .query(|conn| {
            conn.query_row(
                "SELECT camera, start_time, end_time, has_clip FROM event WHERE id = ?1",
                params![event_id],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, f64>(1)?,
                        r.get::<_, Option<f64>>(2)?,
                        r.get::<_, i64>(3)? != 0,
                    ))
                },
            )
            .ok()
            .map_or(Ok(None), |v| Ok(Some(v)))
        })
        .ok()
        .flatten();

    let Some((cam, start, end, has_clip)) = found else {
        return json_error(StatusCode::NOT_FOUND, "Event not found");
    };
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(&headers, &cfg, &cam) {
        return resp;
    }
    if !has_clip {
        return json_error(
            StatusCode::NOT_FOUND,
            "Clip is not available for this event",
        );
    }
    let pad = q.padding.max(0) as f64;
    let end_ts = end.unwrap_or_else(now_ts) + pad;
    stream_clip_ffmpeg(&state, &cam, start - pad, end_ts).await
}

async fn review_clip(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(review_id): AxumPath<String>,
    Query(q): Query<PaddingQuery>,
) -> Response {
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    let found = db
        .query(|conn| {
            conn.query_row(
                "SELECT camera, start_time, end_time FROM reviewsegment WHERE id = ?1",
                params![review_id],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, f64>(1)?,
                        r.get::<_, Option<f64>>(2)?,
                    ))
                },
            )
            .ok()
            .map_or(Ok(None), |v| Ok(Some(v)))
        })
        .ok()
        .flatten();

    let Some((cam, start, end)) = found else {
        return json_error(StatusCode::NOT_FOUND, "Review item not found");
    };
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(&headers, &cfg, &cam) {
        return resp;
    }
    let pad = q.padding.max(0) as f64;
    let end_ts = end.unwrap_or_else(now_ts) + pad;
    stream_clip_ffmpeg(&state, &cam, start - pad, end_ts).await
}

#[derive(Deserialize, Default)]
struct LatestFrameQuery {
    #[serde(default = "default_q70")]
    quality: u8,
    height: Option<u32>,
    store: Option<i64>,
}

fn default_q70() -> u8 {
    70
}

fn latest_preview_frame_path(cache_dir: &Path, camera_name: &str) -> Option<PathBuf> {
    let dir = cache_dir.join("preview_frames");
    let prefix = format!("preview_{camera_name}-");
    let mut best: Option<(String, PathBuf)> = None;
    for entry in std::fs::read_dir(&dir).ok()?.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with(&prefix)
            && name.ends_with(".webp")
            && best.as_ref().is_none_or(|(b, _)| name > *b)
        {
            best = Some((name, entry.path()));
        }
    }
    best.map(|(_, p)| p)
}

fn read_shm_i420_to_rgb(shm_name: &str, width: usize, height: usize) -> Option<Vec<u8>> {
    let expected = width.checked_mul(height)?.checked_mul(3)? / 2;
    let bytes = std::fs::read(format!("/dev/shm/{shm_name}")).ok()?;
    if bytes.len() < expected || width == 0 || height == 0 {
        return None;
    }
    let y_len = width * height;
    let uv_w = width / 2;
    let uv_len = uv_w * (height / 2);
    let y_plane = &bytes[..y_len];
    let u_plane = &bytes[y_len..y_len + uv_len];
    let v_plane = &bytes[y_len + uv_len..y_len + 2 * uv_len];

    let mut rgb = vec![0u8; y_len * 3];
    for row in 0..height {
        let uv_row = (row / 2) * uv_w;
        for col in 0..width {
            let y = y_plane[row * width + col] as f32;
            let u = u_plane[uv_row + col / 2] as f32 - 128.0;
            let v = v_plane[uv_row + col / 2] as f32 - 128.0;
            let r = (y + 1.402 * v).clamp(0.0, 255.0) as u8;
            let g = (y - 0.344136 * u - 0.714136 * v).clamp(0.0, 255.0) as u8;
            let b = (y + 1.772 * u).clamp(0.0, 255.0) as u8;
            let idx = (row * width + col) * 3;
            rgb[idx] = r;
            rgb[idx + 1] = g;
            rgb[idx + 2] = b;
        }
    }
    Some(rgb)
}

fn read_latest_camera_image(
    cfg: &crate::config::CoreConfig,
    camera_name: &str,
) -> Option<(DynamicImage, bool)> {
    if let Some(cam) = cfg.cameras.get(camera_name)
        && let (Some(w), Some(h)) = (cam.detect.width, cam.detect.height)
    {
        for shm_name in [format!("{camera_name}_latest"), camera_name.to_string()] {
            if let Some(rgb) = read_shm_i420_to_rgb(&shm_name, w as usize, h as usize)
                && let Some(buf) = RgbImage::from_raw(w, h, rgb)
            {
                return Some((DynamicImage::ImageRgb8(buf), false));
            }
        }
    }

    if let Some(p) = latest_preview_frame_path(&cfg.cache_dir, camera_name)
        && let Ok(bytes) = std::fs::read(&p)
        && let Ok(img) = image::load_from_memory(&bytes)
    {
        return Some((img, false));
    }

    const FALLBACK_CAMERA_ERROR_JPG: &[u8] = include_bytes!("../../assets/camera-error.jpg");
    if let Ok(img) = image::load_from_memory(FALLBACK_CAMERA_ERROR_JPG) {
        return Some((img, true));
    }
    None
}

async fn latest_frame_jpg(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(camera_name): AxumPath<String>,
    Query(q): Query<LatestFrameQuery>,
) -> Response {
    latest_frame_inner(&state, &headers, &camera_name, "jpg", q)
}

async fn latest_frame_jpeg(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(camera_name): AxumPath<String>,
    Query(q): Query<LatestFrameQuery>,
) -> Response {
    latest_frame_inner(&state, &headers, &camera_name, "jpeg", q)
}

async fn latest_frame_png(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(camera_name): AxumPath<String>,
    Query(q): Query<LatestFrameQuery>,
) -> Response {
    latest_frame_inner(&state, &headers, &camera_name, "png", q)
}

async fn latest_frame_webp(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(camera_name): AxumPath<String>,
    Query(q): Query<LatestFrameQuery>,
) -> Response {
    latest_frame_inner(&state, &headers, &camera_name, "webp", q)
}

fn latest_frame_inner(
    state: &ApiState,
    headers: &HeaderMap,
    camera_name: &str,
    extension: &str,
    q: LatestFrameQuery,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(headers, &cfg, camera_name) {
        return resp;
    }
    let valid_cam = cfg.cameras.contains_key(camera_name)
        || (camera_name == "birdseye" && cfg.birdseye_enabled && cfg.birdseye_restream);
    if !valid_cam {
        return json_error(StatusCode::NOT_FOUND, "Camera not found");
    }

    let Some((mut img, offline)) = read_latest_camera_image(&cfg, camera_name) else {
        return json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Unable to get valid frame from camera",
        );
    };

    if let Some(h) = q.height.filter(|h| *h > 0) {
        let (ow, oh) = img.dimensions();
        if oh > 0 {
            let nw = ((ow as f64) * (h as f64) / (oh as f64)).round().max(1.0) as u32;
            img = img.resize_exact(nw, h, image::imageops::FilterType::Triangle);
        }
    }

    let Ok((encoded, mime)) = encode_image(&img, extension, q.quality) else {
        return json_error(StatusCode::BAD_REQUEST, "Invalid image extension");
    };

    let cache_ctrl = if q.store.unwrap_or(0) != 0 {
        "private, max-age=60"
    } else {
        "no-store"
    };
    let mut resp = image_response(encoded, mime, cache_ctrl);
    if offline {
        resp.headers_mut()
            .insert("x-frigate-offline", HeaderValue::from_static("true"));
    }
    resp
}

#[derive(Deserialize, Default)]
struct RecordingSnapshotQuery {
    height: Option<u32>,
}

async fn recording_snapshot_jpg(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath((camera_name, frame_time)): AxumPath<(String, f64)>,
    Query(q): Query<RecordingSnapshotQuery>,
) -> Response {
    recording_snapshot_inner(state, headers, camera_name, frame_time, "jpg", q).await
}

async fn recording_snapshot_png(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath((camera_name, frame_time)): AxumPath<(String, f64)>,
    Query(q): Query<RecordingSnapshotQuery>,
) -> Response {
    recording_snapshot_inner(state, headers, camera_name, frame_time, "png", q).await
}

async fn recording_snapshot_inner(
    state: ApiState,
    headers: HeaderMap,
    camera_name: String,
    frame_time: f64,
    format: &str,
    q: RecordingSnapshotQuery,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(&headers, &cfg, &camera_name) {
        return resp;
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    let find_rec = |ts: f64| -> Option<(String, f64)> {
        db.query(|conn| {
            conn.query_row(
                "SELECT path, start_time FROM recordings
                 WHERE camera = ?1 AND start_time <= ?2 AND end_time >= ?2
                 ORDER BY CASE COALESCE(stream_type, 'main') WHEN 'main' THEN 0 ELSE 1 END
                 LIMIT 1",
                params![camera_name, ts],
                |r| Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?)),
            )
            .ok()
            .map_or(Ok(None), |v| Ok(Some(v)))
        })
        .ok()
        .flatten()
    };

    let Some((path, rec_start)) = find_rec(frame_time).or_else(|| find_rec(frame_time.ceil()))
    else {
        return json_error(StatusCode::NOT_FOUND, "Recording not found for timestamp");
    };
    let offset = (frame_time - rec_start).max(0.0);
    let codec = if format.eq_ignore_ascii_case("png") {
        ("png", "image/png")
    } else {
        ("mjpeg", "image/jpeg")
    };
    let height = q.height;
    let ffmpeg_path = cfg.ffmpeg_path.clone();

    let res = tokio::task::spawn_blocking(move || {
        let mut cmd = Command::new(&ffmpeg_path);
        cmd.args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            &format!("{offset:.3}"),
            "-i",
            &path,
            "-frames:v",
            "1",
        ]);
        if let Some(h) = height.filter(|h| *h > 0) {
            cmd.args(["-vf", &format!("scale=-1:{h}")]);
        }
        cmd.args(["-c:v", codec.0, "-f", "image2pipe", "pipe:1"]);
        cmd.output()
    })
    .await;

    match res {
        Ok(Ok(out)) if out.status.success() && !out.stdout.is_empty() => {
            image_response(out.stdout, codec.1, "no-store")
        }
        _ => json_error(
            StatusCode::NOT_FOUND,
            "Unable to extract snapshot from recording",
        ),
    }
}

#[derive(Deserialize, Default)]
struct MjpegQuery {
    #[serde(default = "default_mjpeg_fps")]
    fps: u64,
    #[serde(default = "default_mjpeg_height")]
    height: u32,
}

fn default_mjpeg_fps() -> u64 {
    3
}

fn default_mjpeg_height() -> u32 {
    360
}

async fn mjpeg_feed(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(camera_name): AxumPath<String>,
    Query(q): Query<MjpegQuery>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(&headers, &cfg, &camera_name) {
        return resp;
    }
    if !cfg.cameras.contains_key(&camera_name) {
        return json_error(StatusCode::NOT_FOUND, "Camera not found");
    }

    let fps = q.fps.clamp(1, 30);
    let height = q.height;
    let interval = std::time::Duration::from_millis(1000 / fps);
    let stream = futures::stream::unfold(
        (state, camera_name, interval, height),
        |(st, cam, iv, h)| async move {
            let cfg = st.cfg();
            let frame_bytes = read_latest_camera_image(&cfg, &cam)
                .and_then(|(mut img, _)| {
                    if h > 0 {
                        let (ow, oh) = img.dimensions();
                        if oh > 0 {
                            let nw =
                                ((ow as f64) * (h as f64) / (oh as f64)).round().max(1.0) as u32;
                            img = img.resize_exact(nw, h, image::imageops::FilterType::Triangle);
                        }
                    }
                    encode_image(&img, "jpg", 70).ok().map(|(b, _)| b)
                })
                .unwrap_or_else(|| black_jpeg(640, h.max(180)));

            let mut part = Vec::with_capacity(frame_bytes.len() + 64);
            part.extend_from_slice(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n");
            part.extend_from_slice(&frame_bytes);
            part.extend_from_slice(b"\r\n");
            tokio::time::sleep(iv).await;
            Some((Ok::<_, std::io::Error>(part), (st, cam, iv, h)))
        },
    );

    let mut resp = Response::new(Body::from_stream(stream));
    resp.headers_mut().insert(
        CONTENT_TYPE,
        HeaderValue::from_static("multipart/x-mixed-replace;boundary=frame"),
    );
    resp
}

async fn camera_ptz_info(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(camera_name): AxumPath<String>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(&headers, &cfg, &camera_name) {
        return resp;
    }
    if !cfg.cameras.contains_key(&camera_name) {
        return json_error(StatusCode::NOT_FOUND, "Camera not found");
    }
    let onvif = state.onvif.clone();
    let cam = camera_name.clone();
    match tokio::task::spawn_blocking(move || onvif.get_camera_info(&cam)).await {
        Ok(Ok(info)) => Json(info).into_response(),
        Ok(Err(e)) => json_error(StatusCode::NOT_FOUND, e),
        Err(e) => json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn camera_grid(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(camera_name): AxumPath<String>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(&headers, &cfg, &camera_name) {
        return resp;
    }
    if !cfg.cameras.contains_key(&camera_name) {
        return json_error(StatusCode::NOT_FOUND, "Camera not found");
    }
    let Some((img, _)) = read_latest_camera_image(&cfg, &camera_name) else {
        return json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Unable to get valid frame",
        );
    };
    let Ok((bytes, _)) = encode_image(&img, "jpg", 70) else {
        return json_error(StatusCode::INTERNAL_SERVER_ERROR, "Failed to encode grid");
    };
    image_response(bytes, "image/jpeg", "no-store")
}

async fn clear_region_grid(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(camera_name): AxumPath<String>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if !cfg.cameras.contains_key(&camera_name) {
        return json_error(StatusCode::NOT_FOUND, "Camera not found");
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    let now = now_ts();
    let _ = db.query(|conn| {
        conn.execute(
            "INSERT INTO regions (camera, grid, last_update)
             VALUES (?1, '[]', ?2)
             ON CONFLICT(camera) DO UPDATE SET grid = '[]', last_update = excluded.last_update",
            params![camera_name, now],
        )?;
        Ok(())
    });
    json_ok("Region grid cleared")
}

#[derive(Deserialize)]
struct PreviewCacheQuery {
    #[serde(default = "default_thumb_cache")]
    max_cache_age: u64,
}

fn py_float(v: f64) -> String {
    if v.is_finite() && v.fract() == 0.0 {
        format!("{v:.1}")
    } else {
        v.to_string()
    }
}

fn current_hour_start() -> f64 {
    let now = jiff::Timestamp::now();
    let local = now.to_zoned_datetime(jiff::tz::TimeZone::system());
    now.as_microsecond() as f64 / 1e6 - f64::from(local.minute()) * 60.0 - f64::from(local.second())
}

// Like upstream: past hours cut the hour's preview MP4, the current hour
// strings together the cached preview frames.
fn generate_preview_media(
    state: &ApiState,
    camera_name: &str,
    start_ts: f64,
    end_ts: f64,
    as_mp4: bool,
) -> Result<Vec<u8>, Response> {
    let cfg = state.cfg();
    let not_found = || json_error(StatusCode::NOT_FOUND, "Preview not found");
    let _ = std::fs::create_dir_all(&cfg.cache_dir);
    let tag = random_hex(6);
    let output = cfg
        .cache_dir
        .join(format!("preview_{camera_name}_{tag}.mp4"));
    let mut cmd = Command::new(&cfg.ffmpeg_path);
    cmd.args(["-hide_banner", "-loglevel", "warning", "-y"]);
    let mut playlist = None;

    if start_ts < current_hour_start() {
        let db = state.db()?;
        let preview = db
            .query(|conn| {
                conn.query_row(
                    "SELECT path, start_time FROM previews
                     WHERE camera = ?1 AND end_time >= ?2 AND start_time <= ?3
                     ORDER BY start_time ASC LIMIT 1",
                    params![camera_name, start_ts, end_ts],
                    |r| Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?)),
                )
                .map(Some)
                .or_else(|e| match e {
                    rusqlite::Error::QueryReturnedNoRows => Ok(None),
                    e => Err(e),
                })
            })
            .ok()
            .flatten();
        let Some((path, preview_start)) = preview else {
            return Err(not_found());
        };
        let diff = (start_ts - preview_start).max(0.0);
        cmd.args([
            "-ss",
            &format!("00:{}:{}", (diff / 60.0) as i64, (diff % 60.0) as i64),
            "-t",
            &py_float(end_ts - start_ts),
            "-i",
            &path,
            "-r",
            "8",
            "-vf",
            "setpts=0.12*PTS",
        ]);
    } else {
        let preview_dir = cfg.cache_dir.join("preview_frames");
        let file_start = format!("preview_{camera_name}");
        let start_file = format!("{file_start}-{}.webp", py_float(start_ts));
        let end_file = format!("{file_start}-{}.webp", py_float(end_ts));
        let files = super::preview::cached_preview_listing(&preview_dir);
        let mut list = String::new();
        let mut last = None;
        for file in files.iter().filter(|f| f.starts_with(&file_start)) {
            if *file < start_file {
                continue;
            }
            if *file > end_file {
                break;
            }
            let line = format!(
                "file '{}'\n",
                preview_dir
                    .join(file)
                    .to_string_lossy()
                    .replace('\'', "'\\''")
            );
            list.push_str(&line);
            list.push_str("duration 0.12\n");
            last = Some(line);
        }
        let Some(last) = last else {
            return Err(not_found());
        };
        list.push_str(&last);
        let path = cfg
            .cache_dir
            .join(format!("preview_pl_{camera_name}_{tag}.txt"));
        if std::fs::write(&path, list).is_err() {
            return Err(json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Failed to generate preview",
            ));
        }
        cmd.args(["-f", "concat", "-safe", "0", "-i"]).arg(&path);
        playlist = Some(path);
    }

    if as_mp4 {
        cmd.args(["-c:v", "libx264", "-movflags", "+faststart"])
            .arg(&output);
    } else {
        cmd.args(["-loop", "0", "-c:v", "gif", "-f", "gif", "-"]);
    }
    let out = cmd.stdin(Stdio::null()).output();
    if let Some(path) = playlist {
        let _ = std::fs::remove_file(path);
    }
    let bytes = match out {
        Ok(o) if o.status.success() => {
            if as_mp4 {
                std::fs::read(&output).unwrap_or_default()
            } else {
                o.stdout
            }
        }
        Ok(o) => {
            crate::error!(
                "Failed to generate preview: {}",
                String::from_utf8_lossy(&o.stderr).trim()
            );
            Vec::new()
        }
        Err(e) => {
            crate::error!("Failed to run ffmpeg for preview: {e}");
            Vec::new()
        }
    };
    let _ = std::fs::remove_file(&output);
    if bytes.is_empty() {
        return Err(json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Failed to generate preview",
        ));
    }
    Ok(bytes)
}

async fn preview_gif(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath((camera_name, start_ts, end_ts)): AxumPath<(String, f64, f64)>,
    Query(q): Query<PreviewCacheQuery>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(&headers, &cfg, &camera_name) {
        return resp;
    }
    let st = state.clone();
    let cam = camera_name.clone();
    match tokio::task::spawn_blocking(move || {
        generate_preview_media(&st, &cam, start_ts, end_ts, false)
    })
    .await
    {
        Ok(Ok(bytes)) => image_response(
            bytes,
            "image/gif",
            &format!("private, max-age={}", q.max_cache_age),
        ),
        Ok(Err(resp)) => resp,
        Err(_) => json_error(StatusCode::INTERNAL_SERVER_ERROR, "Preview task failed"),
    }
}

async fn preview_mp4(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath((camera_name, start_ts, end_ts)): AxumPath<(String, f64, f64)>,
    Query(q): Query<PreviewCacheQuery>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(&headers, &cfg, &camera_name) {
        return resp;
    }
    let st = state.clone();
    let cam = camera_name.clone();
    match tokio::task::spawn_blocking(move || {
        generate_preview_media(&st, &cam, start_ts, end_ts, true)
    })
    .await
    {
        Ok(Ok(bytes)) => {
            let mut resp = (StatusCode::OK, bytes).into_response();
            resp.headers_mut()
                .insert(CONTENT_TYPE, HeaderValue::from_static("video/mp4"));
            if let Ok(hv) = HeaderValue::from_str(&format!("private, max-age={}", q.max_cache_age))
            {
                resp.headers_mut().insert(CACHE_CONTROL, hv);
            }
            resp
        }
        Ok(Err(resp)) => resp,
        Err(_) => json_error(StatusCode::INTERNAL_SERVER_ERROR, "Preview task failed"),
    }
}

async fn event_preview_gif(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(event_id): AxumPath<String>,
) -> Response {
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    let found = db
        .query(|conn| {
            conn.query_row(
                "SELECT camera, start_time, end_time FROM event WHERE id = ?1",
                params![event_id],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, f64>(1)?,
                        r.get::<_, Option<f64>>(2)?,
                    ))
                },
            )
            .ok()
            .map_or(Ok(None), |v| Ok(Some(v)))
        })
        .ok()
        .flatten();

    let Some((cam, start, end)) = found else {
        return json_error(StatusCode::NOT_FOUND, "Event not found");
    };
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(&headers, &cfg, &cam) {
        return resp;
    }
    let dur = (end.unwrap_or_else(now_ts) - start).clamp(1.0, 20.0);
    let st = state.clone();
    match tokio::task::spawn_blocking(move || {
        generate_preview_media(&st, &cam, start, start + dur, false)
    })
    .await
    {
        Ok(Ok(bytes)) => image_response(bytes, "image/gif", "private, max-age=2592000"),
        Ok(Err(resp)) => resp,
        Err(_) => json_error(StatusCode::INTERNAL_SERVER_ERROR, "Preview task failed"),
    }
}

#[derive(Deserialize)]
struct ReviewPreviewQuery {
    #[serde(default = "default_gif")]
    format: String,
}

fn default_gif() -> String {
    "gif".to_string()
}

async fn review_preview(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(event_id): AxumPath<String>,
    Query(q): Query<ReviewPreviewQuery>,
) -> Response {
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    let found = db
        .query(|conn| {
            conn.query_row(
                "SELECT camera, start_time, end_time FROM reviewsegment WHERE id = ?1",
                params![event_id],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, f64>(1)?,
                        r.get::<_, Option<f64>>(2)?,
                    ))
                },
            )
            .ok()
            .map_or(Ok(None), |v| Ok(Some(v)))
        })
        .ok()
        .flatten();

    let Some((cam, start, end)) = found else {
        return json_error(StatusCode::NOT_FOUND, "Review item not found");
    };
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(&headers, &cfg, &cam) {
        return resp;
    }
    let as_mp4 = q.format.eq_ignore_ascii_case("mp4");
    let st = state.clone();
    let end_ts = end.map_or_else(now_ts, |e| e + 8.0);
    match tokio::task::spawn_blocking(move || {
        generate_preview_media(&st, &cam, start - 8.0, end_ts, as_mp4)
    })
    .await
    {
        Ok(Ok(bytes)) => {
            if as_mp4 {
                image_response(bytes, "video/mp4", "private, max-age=604800")
            } else {
                image_response(bytes, "image/gif", "private, max-age=2592000")
            }
        }
        Ok(Err(resp)) => resp,
        Err(_) => json_error(StatusCode::INTERNAL_SERVER_ERROR, "Preview task failed"),
    }
}

async fn preview_thumbnail(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(file_name): AxumPath<String>,
) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let Some(safe_name) = sanitize_filename(&file_name) else {
        return json_error(StatusCode::FORBIDDEN, "Invalid filename");
    };
    let Some(rest) = safe_name.strip_prefix("preview_") else {
        return json_error(StatusCode::BAD_REQUEST, "Filename must start with preview_");
    };
    let Some((cam, _)) = rest.rsplit_once('-') else {
        return json_error(StatusCode::BAD_REQUEST, "Invalid preview filename");
    };
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(&headers, &cfg, cam) {
        return resp;
    }

    let path = cfg.cache_dir.join("preview_frames").join(&safe_name);
    match std::fs::read(&path) {
        Ok(bytes) => image_response(bytes, "image/webp", "private, max-age=31536000"),
        Err(_) => json_error(StatusCode::NOT_FOUND, "Preview frame not found"),
    }
}

fn find_latest_event_for_label(
    state: &ApiState,
    camera_name: &str,
    label: &str,
    require_clip: bool,
    require_snapshot: bool,
) -> Option<String> {
    let decoded_label = percent_decode_str(label).decode_utf8_lossy().into_owned();
    let db = state.bookkeeping.db()?;
    db.query(|conn| {
        let mut clauses = vec!["camera = ?".to_string()];
        let mut vals: Vec<rusqlite::types::Value> =
            vec![rusqlite::types::Value::Text(camera_name.to_string())];
        if decoded_label != "any" {
            clauses.push("label = ?".to_string());
            vals.push(rusqlite::types::Value::Text(decoded_label));
        }
        if require_clip {
            clauses.push("has_clip = 1".to_string());
        }
        if require_snapshot {
            clauses.push("has_snapshot = 1".to_string());
        }
        let sql = format!(
            "SELECT id FROM event WHERE {} ORDER BY id DESC LIMIT 1",
            clauses.join(" AND ")
        );
        conn.query_row(&sql, rusqlite::params_from_iter(vals), |r| {
            r.get::<_, String>(0)
        })
        .ok()
        .map_or(Ok(None), |id| Ok(Some(id)))
    })
    .ok()
    .flatten()
}

async fn latest_label_thumbnail(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath((camera_name, label)): AxumPath<(String, String)>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(&headers, &cfg, &camera_name) {
        return resp;
    }
    match find_latest_event_for_label(&state, &camera_name, &label, false, false) {
        Some(eid) => event_thumbnail_inner(&state, &headers, &eid, "jpg", 60, "ios").await,
        None => image_response(black_jpeg(175, 175), "image/jpeg", "no-store"),
    }
}

async fn latest_label_snapshot(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath((camera_name, label)): AxumPath<(String, String)>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(&headers, &cfg, &camera_name) {
        return resp;
    }
    match find_latest_event_for_label(&state, &camera_name, &label, false, true) {
        Some(eid) => event_snapshot_inner(&state, &headers, &eid, SnapshotQuery::default()).await,
        None => image_response(black_jpeg(1280, 720), "image/jpeg", "no-store"),
    }
}

async fn latest_label_clip(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath((camera_name, label)): AxumPath<(String, String)>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(&headers, &cfg, &camera_name) {
        return resp;
    }
    let Some(eid) = find_latest_event_for_label(&state, &camera_name, &label, true, false) else {
        return json_error(StatusCode::NOT_FOUND, "Event not found");
    };
    event_clip(
        State(state),
        headers,
        AxumPath(eid),
        Query(PaddingQuery::default()),
    )
    .await
}
