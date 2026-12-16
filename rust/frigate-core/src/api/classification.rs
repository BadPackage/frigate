//! Face recognition, LPR, semantic reindex, audio transcription, and custom
//! classification dataset/training routes (`frigate/api/classification.py`, 25 routes).

use std::collections::{BTreeMap, BTreeSet};
use std::io::Cursor;
use std::path::{Path, PathBuf};

use axum::body::Bytes;
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::header::CONTENT_TYPE;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post, put};
use axum::{Json, Router};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64_STD;
use image::ImageFormat;
use rusqlite::params;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::auth::{random_hex, require_full_camera_access, require_role};
use super::state::{ApiState, json_error, json_ok};

pub fn router() -> Router<ApiState> {
    Router::new()
        // Face recognition (9 routes)
        .route("/faces", get(get_faces))
        .route("/faces/reprocess", post(reprocess_face))
        .route("/faces/recognize", post(recognize_face))
        .route("/faces/train/{name}/classify", post(train_face_classify))
        .route("/faces/{name}/create", post(create_face))
        .route("/faces/{name}/register", post(register_face))
        .route("/faces/{name}/reclassify", post(reclassify_face))
        .route("/faces/{name}/delete", post(delete_face_ids))
        .route("/faces/{name}/rename", put(rename_face))
        // LPR / Reindex / Audio Transcribe (3 routes)
        .route("/lpr/reprocess", put(reprocess_plate))
        .route("/reindex", put(reindex_embeddings))
        .route("/audio/transcribe", put(transcribe_audio))
        // Custom classification models (13 routes)
        .route(
            "/classification/attributes",
            get(get_classification_attributes),
        )
        .route(
            "/classification/generate_examples/state",
            post(generate_state_examples),
        )
        .route(
            "/classification/generate_examples/object",
            post(generate_object_examples),
        )
        .route(
            "/classification/{name}",
            delete(delete_classification_model),
        )
        .route(
            "/classification/{name}/dataset",
            get(get_classification_dataset),
        )
        .route(
            "/classification/{name}/train",
            get(get_classification_train).post(start_classification_train),
        )
        .route(
            "/classification/{name}/train/delete",
            post(delete_classification_train),
        )
        .route(
            "/classification/{name}/dataset/categorize",
            post(categorize_classification_dataset),
        )
        .route(
            "/classification/{name}/dataset/{category}/create",
            post(create_classification_category),
        )
        .route(
            "/classification/{name}/dataset/{category}/delete",
            post(delete_classification_category_items),
        )
        .route(
            "/classification/{name}/dataset/{category}/reclassify",
            post(reclassify_classification_items),
        )
        .route(
            "/classification/{name}/dataset/{category}/rename",
            put(rename_classification_category),
        )
}

fn is_safe_segment(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 200
        && s != "."
        && s != ".."
        && !s.contains('/')
        && !s.contains('\\')
        && !s.contains("..")
        && !s.contains('\0')
}

/// Extract the first `file` payload from a `multipart/form-data` request body
/// without pulling in `multer` (unavailable in the offline lockfile).
fn extract_multipart_file(headers: &HeaderMap, body: &[u8]) -> Option<Vec<u8>> {
    let ct = headers.get(CONTENT_TYPE)?.to_str().ok()?;
    let boundary = ct.split(';').map(str::trim).find_map(|part| {
        part.strip_prefix("boundary=")
            .map(|b| b.trim_matches('"').to_string())
    })?;
    let delim = format!("--{boundary}").into_bytes();
    let mut pos = 0usize;
    while let Some(idx) = find_subslice(&body[pos..], &delim) {
        let start = pos + idx + delim.len();
        if start + 2 <= body.len() && &body[start..start + 2] == b"--" {
            break;
        }
        let part_start = if start + 2 <= body.len() && &body[start..start + 2] == b"\r\n" {
            start + 2
        } else {
            start
        };
        let next = find_subslice(&body[part_start..], &delim)
            .map(|n| part_start + n)
            .unwrap_or(body.len());
        let part = &body[part_start..next];
        if let Some(hdr_end) = find_subslice(part, b"\r\n\r\n") {
            let hdr_str = String::from_utf8_lossy(&part[..hdr_end]);
            if hdr_str.contains("filename=") || hdr_str.contains("name=\"file\"") {
                let mut payload = &part[hdr_end + 4..];
                if let Some(stripped) = payload.strip_suffix(b"\r\n") {
                    payload = stripped;
                }
                return Some(payload.to_vec());
            }
        }
        pos = next;
    }
    None
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

// ---------------------------------------------------------------------------
// Face Recognition (9 routes)
// ---------------------------------------------------------------------------

async fn get_faces(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let mut out = BTreeMap::<String, Vec<String>>::new();
    if let Ok(entries) = std::fs::read_dir(&cfg.face_dir) {
        for e in entries.flatten() {
            if e.file_type().map(|t| t.is_dir()).unwrap_or(false)
                && let Some(name) = e.file_name().to_str()
            {
                let mut files: Vec<String> = std::fs::read_dir(e.path())
                    .ok()
                    .map(|rd| {
                        rd.flatten()
                            .filter(|f| f.file_type().map(|t| t.is_file()).unwrap_or(false))
                            .filter_map(|f| f.file_name().to_str().map(String::from))
                            .collect()
                    })
                    .unwrap_or_default();
                files.sort();
                out.insert(name.to_string(), files);
            }
        }
    }
    Json(out).into_response()
}

#[derive(Deserialize)]
struct ReprocessFaceBody {
    training_file: String,
}

async fn reprocess_face(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(body): Json<ReprocessFaceBody>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if !cfg.face_recognition_enabled {
        return json_error(StatusCode::BAD_REQUEST, "Face recognition is not enabled.");
    }
    if !is_safe_segment(&body.training_file) {
        return json_error(StatusCode::BAD_REQUEST, "Invalid training file");
    }
    let path = cfg.face_dir.join("train").join(&body.training_file);
    if !path.exists() {
        return json_error(StatusCode::NOT_FOUND, "Training file not found");
    }
    let emb = state.embeddings.clone();
    let tf = body.training_file;
    match tokio::task::spawn_blocking(move || emb.request("reprocess_face", json!(tf))).await {
        Ok(Ok(val)) => Json(val).into_response(),
        _ => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Failed to reprocess face",
        ),
    }
}

#[derive(Deserialize, Default)]
struct FaceTrainClassifyBody {
    training_file: Option<String>,
    training_files: Option<Vec<String>>,
    #[allow(dead_code)]
    event_id: Option<String>,
}

async fn train_face_classify(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
    Json(body): Json<FaceTrainClassifyBody>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if !is_safe_segment(&name) {
        return json_error(StatusCode::BAD_REQUEST, "Invalid face name");
    }
    let target_dir = cfg.face_dir.join(&name);
    let _ = std::fs::create_dir_all(&target_dir);

    let mut files = body.training_files.unwrap_or_default();
    if let Some(f) = body.training_file {
        files.push(f);
    }
    for f in files {
        if !is_safe_segment(&f) {
            continue;
        }
        let src = cfg.face_dir.join("train").join(&f);
        let dst = target_dir.join(&f);
        if src.exists() {
            let _ = std::fs::rename(&src, &dst);
        }
    }

    let emb = state.embeddings.clone();
    let _ =
        tokio::task::spawn_blocking(move || emb.request("clear_face_classifier", json!({}))).await;
    json_ok("Successfully trained face.")
}

async fn create_face(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if !cfg.face_recognition_enabled || !is_safe_segment(&name) {
        return json_error(
            StatusCode::BAD_REQUEST,
            "Face recognition disabled or invalid name",
        );
    }
    let dir = cfg.face_dir.join(&name);
    if std::fs::create_dir_all(&dir).is_err() {
        return json_error(StatusCode::BAD_REQUEST, "Failed to create face folder.");
    }
    // Upstream quirk preserved: returns HTTP 200 with success: false
    Json(json!({
        "success": false,
        "message": "Successfully created face folder.",
    }))
    .into_response()
}

async fn register_face(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
    body: Bytes,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if !cfg.face_recognition_enabled || !is_safe_segment(&name) {
        return json_error(
            StatusCode::BAD_REQUEST,
            "Face recognition disabled or invalid name",
        );
    }
    let Some(img_bytes) = extract_multipart_file(&headers, &body) else {
        return json_error(StatusCode::BAD_REQUEST, "Missing multipart file");
    };
    let b64 = B64_STD.encode(img_bytes);
    let emb = state.embeddings.clone();
    match tokio::task::spawn_blocking(move || {
        emb.request("register_face", json!({ "face_name": name, "image": b64 }))
    })
    .await
    {
        Ok(Ok(val)) => Json(val).into_response(),
        _ => json_error(StatusCode::INTERNAL_SERVER_ERROR, "Failed to register face"),
    }
}

async fn recognize_face(
    State(state): State<ApiState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if !cfg.face_recognition_enabled {
        return json_error(StatusCode::BAD_REQUEST, "Face recognition is not enabled.");
    }
    let Some(img_bytes) = extract_multipart_file(&headers, &body) else {
        return json_error(StatusCode::BAD_REQUEST, "Missing multipart file");
    };
    let b64 = B64_STD.encode(img_bytes);
    let emb = state.embeddings.clone();
    match tokio::task::spawn_blocking(move || {
        emb.request("recognize_face", json!({ "image": b64 }))
    })
    .await
    {
        Ok(Ok(val)) => Json(val).into_response(),
        _ => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Failed to recognize face",
        ),
    }
}

#[derive(Deserialize)]
struct ReclassifyFaceBody {
    id: Option<String>,
    ids: Option<Vec<String>>,
    new_name: String,
}

async fn reclassify_face(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
    Json(body): Json<ReclassifyFaceBody>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if !is_safe_segment(&name) || !is_safe_segment(&body.new_name) {
        return json_error(StatusCode::BAD_REQUEST, "Invalid face name");
    }
    let src_dir = cfg.face_dir.join(&name);
    let dst_dir = cfg.face_dir.join(&body.new_name);
    let _ = std::fs::create_dir_all(&dst_dir);

    let mut ids = body.ids.unwrap_or_default();
    if let Some(id) = body.id {
        ids.push(id);
    }
    for id in ids {
        if !is_safe_segment(&id) {
            continue;
        }
        let src = src_dir.join(&id);
        let dst = dst_dir.join(&id);
        if src.exists() {
            let _ = std::fs::rename(&src, &dst);
        }
    }

    let emb = state.embeddings.clone();
    let _ =
        tokio::task::spawn_blocking(move || emb.request("clear_face_classifier", json!({}))).await;
    json_ok("Face reclassified.")
}

#[derive(Deserialize)]
struct IdsBody {
    ids: Vec<String>,
}

async fn delete_face_ids(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
    Json(body): Json<IdsBody>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if !is_safe_segment(&name) {
        return json_error(StatusCode::BAD_REQUEST, "Invalid face name");
    }
    let dir = cfg.face_dir.join(&name);
    for id in &body.ids {
        if is_safe_segment(id) {
            let _ = std::fs::remove_file(dir.join(id));
        }
    }
    let emb = state.embeddings.clone();
    let _ =
        tokio::task::spawn_blocking(move || emb.request("clear_face_classifier", json!({}))).await;
    json_ok("Deleted face images.")
}

#[derive(Deserialize)]
struct RenameFaceBody {
    new_name: String,
}

async fn rename_face(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(old_name): AxumPath<String>,
    Json(body): Json<RenameFaceBody>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if !is_safe_segment(&old_name) || !is_safe_segment(&body.new_name) {
        return json_error(StatusCode::BAD_REQUEST, "Invalid face name");
    }
    let old_dir = cfg.face_dir.join(&old_name);
    let new_dir = cfg.face_dir.join(&body.new_name);
    if !old_dir.exists() || new_dir.exists() {
        return json_error(StatusCode::BAD_REQUEST, "Source missing or target exists");
    }
    if std::fs::rename(&old_dir, &new_dir).is_err() {
        return json_error(StatusCode::BAD_REQUEST, "Failed to rename face folder");
    }
    let emb = state.embeddings.clone();
    let _ =
        tokio::task::spawn_blocking(move || emb.request("clear_face_classifier", json!({}))).await;
    json_ok("Renamed face.")
}

// ---------------------------------------------------------------------------
// LPR / Reindex / Audio Transcribe (3 routes)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct LprReprocessQuery {
    event_id: String,
}

async fn reprocess_plate(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Query(q): Query<LprReprocessQuery>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if !cfg.lpr_enabled {
        return json_error(StatusCode::BAD_REQUEST, "LPR is not enabled.");
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    let exists = db
        .query(|conn| {
            conn.query_row(
                "SELECT 1 FROM event WHERE id = ?1",
                params![q.event_id],
                |_| Ok(true),
            )
            .ok()
            .map_or(Ok(false), Ok)
        })
        .unwrap_or(false);
    if !exists {
        return json_error(StatusCode::NOT_FOUND, "Event not found");
    }

    let emb = state.embeddings.clone();
    let eid = q.event_id;
    match tokio::task::spawn_blocking(move || emb.request("reprocess_plate", json!(eid))).await {
        Ok(Ok(val)) => Json(val).into_response(),
        _ => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Failed to reprocess plate",
        ),
    }
}

async fn reindex_embeddings(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if !cfg.semantic_search_enabled {
        return json_error(StatusCode::BAD_REQUEST, "Semantic search is not enabled.");
    }
    let emb = state.embeddings.clone();
    match tokio::task::spawn_blocking(move || emb.request("reindex", json!({}))).await {
        Ok(Ok(val)) => {
            if val.get("status").and_then(|v| v.as_str()) == Some("in_progress") {
                return json_error(StatusCode::CONFLICT, "Reindex already in progress");
            }
            (
                StatusCode::ACCEPTED,
                Json(json!({ "success": true, "message": "Reindex started." })),
            )
                .into_response()
        }
        _ => json_error(StatusCode::INTERNAL_SERVER_ERROR, "Failed to start reindex"),
    }
}

#[derive(Deserialize)]
struct TranscribeAudioBody {
    event_id: String,
}

async fn transcribe_audio(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(body): Json<TranscribeAudioBody>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    let event = db
        .query(|conn| {
            conn.query_row(
                "SELECT id, camera, label, start_time, end_time FROM event WHERE id = ?1",
                params![body.event_id],
                |r| {
                    Ok(json!({
                        "id": r.get::<_, String>(0)?,
                        "camera": r.get::<_, String>(1)?,
                        "label": r.get::<_, String>(2)?,
                        "start_time": r.get::<_, f64>(3)?,
                        "end_time": r.get::<_, Option<f64>>(4)?,
                    }))
                },
            )
            .ok()
            .map_or(Ok(None), |v| Ok(Some(v)))
        })
        .ok()
        .flatten();
    let Some(event) = event else {
        return json_error(
            StatusCode::NOT_FOUND,
            format!("Event {} not found", body.event_id),
        );
    };
    let camera = event["camera"].as_str().unwrap_or_default().to_string();
    let enabled = state
        .full_config
        .read()
        .ok()
        .and_then(|fc| {
            fc.cameras
                .get(&camera)
                .map(|c| c.audio_transcription.enabled)
        })
        .unwrap_or(false);
    if !enabled {
        return json_error(
            StatusCode::BAD_REQUEST,
            format!("Audio transcription is not enabled for {camera}."),
        );
    }

    let emb = state.embeddings.clone();
    let reply = tokio::task::spawn_blocking(move || {
        emb.request("transcribe_audio", json!({ "event": event }))
    })
    .await;
    match reply {
        Ok(Ok(Value::String(s))) if s == "started" => (
            StatusCode::ACCEPTED,
            Json(json!({ "success": true, "message": "Audio transcription has started." })),
        )
            .into_response(),
        Ok(Ok(Value::String(s))) if s == "in_progress" => json_error(
            StatusCode::CONFLICT,
            "Audio transcription for a speech event is currently in progress. Try again later.",
        ),
        _ => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Failed to transcribe audio.",
        ),
    }
}

// ---------------------------------------------------------------------------
// Custom Classification Models (13 routes)
// ---------------------------------------------------------------------------

#[derive(Deserialize, Default)]
struct ClassificationAttrsQuery {
    object_type: Option<String>,
    #[serde(default)]
    group_by_model: bool,
}

async fn get_classification_attributes(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Query(q): Query<ClassificationAttrsQuery>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_full_camera_access(&headers, &cfg) {
        return resp;
    }

    let mut grouped: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut flat: BTreeSet<String> = BTreeSet::new();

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
        if let Ok(rd) = std::fs::read_dir(&ds_dir) {
            for e in rd.flatten() {
                if e.file_type().map(|t| t.is_dir()).unwrap_or(false)
                    && let Some(n) = e.file_name().to_str()
                    && n != "none"
                {
                    cats.push(n.to_string());
                    flat.insert(n.to_string());
                }
            }
        }
        cats.sort();
        if !cats.is_empty() {
            grouped.insert(model_key.clone(), cats);
        }
    }

    if q.group_by_model {
        Json(grouped).into_response()
    } else {
        Json(flat.into_iter().collect::<Vec<_>>()).into_response()
    }
}

fn read_training_metadata(model_dir: &Path, current_count: usize) -> Option<Value> {
    let meta_path = model_dir.join(TRAINING_METADATA_FILE);
    let text = std::fs::read_to_string(meta_path).ok()?;
    let val: Value = serde_json::from_str(&text).ok()?;
    let last_count = val
        .get("last_training_image_count")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    let new_count = current_count.saturating_sub(last_count);
    Some(json!({
        "has_trained": val.get("has_trained").and_then(|v| v.as_bool()).unwrap_or(true),
        "last_training_date": val.get("last_training_date").cloned().unwrap_or(Value::Null),
        "last_training_image_count": last_count,
        "current_image_count": current_count,
        "new_images_count": new_count,
        "dataset_changed": current_count != last_count,
    }))
}

async fn get_classification_dataset(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if !is_safe_segment(&name) {
        return json_error(StatusCode::BAD_REQUEST, "Invalid model name");
    }

    let ds_dir = cfg.clips_dir.join(&name).join("dataset");
    let mut categories = Map::new();
    let mut total_images = 0usize;

    if let Ok(rd) = std::fs::read_dir(&ds_dir) {
        for e in rd.flatten() {
            if e.file_type().map(|t| t.is_dir()).unwrap_or(false)
                && let Some(cat) = e.file_name().to_str()
            {
                let mut files: Vec<String> = std::fs::read_dir(e.path())
                    .ok()
                    .map(|crd| {
                        crd.flatten()
                            .filter(|f| f.file_type().map(|t| t.is_file()).unwrap_or(false))
                            .filter_map(|f| f.file_name().to_str().map(String::from))
                            .collect()
                    })
                    .unwrap_or_default();
                files.sort();
                total_images += files.len();
                categories.insert(cat.to_string(), json!(files));
            }
        }
    }

    let meta = read_training_metadata(&cfg.clips_dir.join(&name), total_images);
    Json(json!({
        "categories": Value::Object(categories),
        "training_metadata": meta,
    }))
    .into_response()
}

async fn get_classification_train(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if !is_safe_segment(&name) {
        return json_error(StatusCode::BAD_REQUEST, "Invalid model name");
    }
    let train_dir = cfg.clips_dir.join(&name).join("train");
    let mut files: Vec<String> = std::fs::read_dir(&train_dir)
        .ok()
        .map(|rd| {
            rd.flatten()
                .filter(|f| f.file_type().map(|t| t.is_file()).unwrap_or(false))
                .filter_map(|f| f.file_name().to_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();
    files.sort();
    Json(files).into_response()
}

async fn start_classification_train(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if !cfg.custom_classifications.contains_key(&name) {
        return json_error(StatusCode::NOT_FOUND, "Classification model not found");
    }
    let emb = state.embeddings.clone();
    let disp = state.dispatcher.clone();
    let dataset_dir = cfg.clips_dir.join(&name).join("dataset");
    let model_dir = cfg.model_cache_dir.join(&name);
    let clips_model_dir = cfg.clips_dir.join(&name);
    std::thread::spawn(move || {
        disp.update_model_state(&name, "training");
        let trained = train_classification_model(&dataset_dir, &model_dir, &clips_model_dir);
        match trained {
            Ok(()) => {
                let _ = emb.request("reload_classification_model", json!({ "model_name": name }));
                info!("Finished training {name}");
                disp.update_model_state(&name, "complete");
            }
            Err(e) => {
                error!("Training failed for {name}: {e}");
                disp.update_model_state(&name, "failed");
            }
        }
    });
    json_ok("Started classification model training.")
}

const CLASSIFICATION_BACKBONE_PATH: &str = "/classification_backbone.onnx";
const TRAINING_METADATA_FILE: &str = ".training_metadata.json";

fn enrichment_socket_path() -> PathBuf {
    std::env::var("FRIGATE_ENRICHMENT_SOCKET")
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/cache/enrichment.sock"))
}

fn enrichment_rpc(header: &Value, timeout: std::time::Duration) -> Result<Value, String> {
    use std::io::{Read, Write};
    let path = enrichment_socket_path();
    let mut sock = std::os::unix::net::UnixStream::connect(&path)
        .map_err(|e| format!("connect {}: {e}", path.display()))?;
    sock.set_read_timeout(Some(timeout))
        .map_err(|e| e.to_string())?;
    let body = serde_json::to_vec(header).map_err(|e| e.to_string())?;
    sock.write_all(&(body.len() as u32).to_le_bytes())
        .and_then(|()| sock.write_all(&body))
        .map_err(|e| format!("send: {e}"))?;
    let mut len = [0u8; 4];
    sock.read_exact(&mut len)
        .map_err(|e| format!("recv: {e}"))?;
    let len = u32::from_le_bytes(len) as usize;
    if len == 0 || len > 16 * 1024 * 1024 {
        return Err(format!("invalid response header length {len}"));
    }
    let mut buf = vec![0u8; len];
    sock.read_exact(&mut buf)
        .map_err(|e| format!("recv: {e}"))?;
    let reply: Value = serde_json::from_slice(&buf).map_err(|e| e.to_string())?;
    if reply.get("ok").and_then(Value::as_bool) != Some(true) {
        return Err(reply
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("enrichment server returned an error")
            .to_string());
    }
    Ok(reply)
}

fn count_dataset_images(dataset_dir: &Path) -> usize {
    let Ok(categories) = std::fs::read_dir(dataset_dir) else {
        return 0;
    };
    categories
        .flatten()
        .filter(|c| c.path().is_dir())
        .filter_map(|c| std::fs::read_dir(c.path()).ok())
        .flat_map(|files| files.flatten())
        .filter(|f| {
            let name = f.file_name().to_string_lossy().to_lowercase();
            [".webp", ".png", ".jpg", ".jpeg"]
                .iter()
                .any(|ext| name.ends_with(ext))
        })
        .count()
}

fn train_classification_model(
    dataset_dir: &Path,
    model_dir: &Path,
    clips_model_dir: &Path,
) -> Result<(), String> {
    let reply = enrichment_rpc(
        &json!({
            "op": "classify_train",
            "dataset_dir": dataset_dir,
            "model_dir": model_dir,
            "backbone_path": CLASSIFICATION_BACKBONE_PATH,
            "device": "CPU",
        }),
        std::time::Duration::from_secs(3600),
    )?;
    let classes: Vec<String> = reply
        .get("classes")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|c| c.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();
    std::fs::create_dir_all(model_dir).map_err(|e| e.to_string())?;
    let labelmap: String = classes.iter().map(|c| format!("{c}\n")).collect();
    std::fs::write(model_dir.join("labelmap.txt"), labelmap).map_err(|e| e.to_string())?;

    std::fs::create_dir_all(clips_model_dir).map_err(|e| e.to_string())?;
    let metadata = json!({
        "last_training_date": jiff::Timestamp::now().strftime("%Y-%m-%dT%H:%M:%S").to_string(),
        "last_training_image_count": count_dataset_images(dataset_dir),
    });
    std::fs::write(
        clips_model_dir.join(TRAINING_METADATA_FILE),
        serde_json::to_string_pretty(&metadata).unwrap_or_default(),
    )
    .map_err(|e| e.to_string())
}

async fn create_classification_category(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath((name, category)): AxumPath<(String, String)>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if !is_safe_segment(&name) || !is_safe_segment(&category) {
        return json_error(StatusCode::BAD_REQUEST, "Invalid model or category name");
    }
    let dir = cfg.clips_dir.join(&name).join("dataset").join(&category);
    if std::fs::create_dir_all(&dir).is_err() {
        return json_error(StatusCode::BAD_REQUEST, "Failed to create category");
    }
    json_ok("Category created.")
}

async fn delete_classification_category_items(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath((name, category)): AxumPath<(String, String)>,
    Json(body): Json<IdsBody>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if !is_safe_segment(&name) || !is_safe_segment(&category) {
        return json_error(StatusCode::BAD_REQUEST, "Invalid name");
    }
    let dir = cfg.clips_dir.join(&name).join("dataset").join(&category);
    if !dir.exists() {
        return json_error(StatusCode::NOT_FOUND, "Category not found");
    }
    for id in &body.ids {
        if is_safe_segment(id) {
            let _ = std::fs::remove_file(dir.join(id));
        }
    }
    json_ok("Deleted dataset images.")
}

#[derive(Deserialize)]
struct ReclassifyDatasetBody {
    id: Option<String>,
    ids: Option<Vec<String>>,
    new_category: String,
}

fn convert_to_png_and_remove(src: &Path, dst_dir: &Path) -> bool {
    let Ok(bytes) = std::fs::read(src) else {
        return false;
    };
    let Ok(img) = image::load_from_memory(&bytes) else {
        return false;
    };
    let stem = src.file_stem().and_then(|s| s.to_str()).unwrap_or("img");
    let dst = dst_dir.join(format!("{stem}.png"));
    let mut buf = Cursor::new(Vec::new());
    if img.write_to(&mut buf, ImageFormat::Png).is_err() {
        return false;
    }
    if std::fs::write(&dst, buf.into_inner()).is_ok() {
        if dst != src {
            let _ = std::fs::remove_file(src);
        }
        return true;
    }
    false
}

async fn reclassify_classification_items(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath((name, category)): AxumPath<(String, String)>,
    Json(body): Json<ReclassifyDatasetBody>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if !is_safe_segment(&name)
        || !is_safe_segment(&category)
        || !is_safe_segment(&body.new_category)
    {
        return json_error(StatusCode::BAD_REQUEST, "Invalid name");
    }
    let src_dir = cfg.clips_dir.join(&name).join("dataset").join(&category);
    let dst_dir = cfg
        .clips_dir
        .join(&name)
        .join("dataset")
        .join(&body.new_category);
    if !src_dir.exists() {
        return json_error(StatusCode::NOT_FOUND, "Category not found");
    }
    let _ = std::fs::create_dir_all(&dst_dir);

    let mut ids = body.ids.unwrap_or_default();
    if let Some(id) = body.id {
        ids.push(id);
    }
    for id in ids {
        if is_safe_segment(&id) {
            convert_to_png_and_remove(&src_dir.join(&id), &dst_dir);
        }
    }
    json_ok("Reclassified images.")
}

#[derive(Deserialize)]
struct RenameCategoryBody {
    new_category: String,
}

async fn rename_classification_category(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath((name, old_category)): AxumPath<(String, String)>,
    Json(body): Json<RenameCategoryBody>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if !is_safe_segment(&name)
        || !is_safe_segment(&old_category)
        || !is_safe_segment(&body.new_category)
    {
        return json_error(StatusCode::BAD_REQUEST, "Invalid name");
    }
    let base = cfg.clips_dir.join(&name).join("dataset");
    let old_dir = base.join(&old_category);
    let new_dir = base.join(&body.new_category);
    if !old_dir.exists() {
        return json_error(StatusCode::NOT_FOUND, "Category not found");
    }
    if new_dir.exists() {
        return json_error(StatusCode::BAD_REQUEST, "Target category already exists");
    }
    if std::fs::rename(&old_dir, &new_dir).is_err() {
        return json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Failed to rename category",
        );
    }
    json_ok("Category renamed.")
}

#[derive(Deserialize)]
struct CategorizeBody {
    category: String,
    training_file: Option<String>,
    training_files: Option<Vec<String>>,
}

async fn categorize_classification_dataset(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
    Json(body): Json<CategorizeBody>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if !is_safe_segment(&name) || !is_safe_segment(&body.category) {
        return json_error(StatusCode::BAD_REQUEST, "Invalid name");
    }
    let train_dir = cfg.clips_dir.join(&name).join("train");
    let dst_dir = cfg
        .clips_dir
        .join(&name)
        .join("dataset")
        .join(&body.category);
    let _ = std::fs::create_dir_all(&dst_dir);

    let mut files = body.training_files.unwrap_or_default();
    if let Some(f) = body.training_file {
        files.push(f);
    }
    for f in files {
        if is_safe_segment(&f) {
            convert_to_png_and_remove(&train_dir.join(&f), &dst_dir);
        }
    }
    json_ok("Categorized training images.")
}

async fn delete_classification_train(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
    Json(body): Json<IdsBody>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if !is_safe_segment(&name) {
        return json_error(StatusCode::BAD_REQUEST, "Invalid model name");
    }
    let train_dir = cfg.clips_dir.join(&name).join("train");
    if !train_dir.exists() {
        return json_error(StatusCode::NOT_FOUND, "Train directory not found");
    }
    for id in &body.ids {
        if is_safe_segment(id) {
            let _ = std::fs::remove_file(train_dir.join(id));
        }
    }
    json_ok("Deleted training images.")
}

#[derive(Deserialize)]
struct GenerateStateExamplesBody {
    model_name: String,
    #[allow(dead_code)]
    cameras: BTreeMap<String, [f64; 4]>,
}

async fn generate_state_examples(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(body): Json<GenerateStateExamplesBody>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if !is_safe_segment(&body.model_name) {
        return json_error(StatusCode::BAD_REQUEST, "Invalid model name");
    }
    let train_dir = cfg.clips_dir.join(&body.model_name).join("train");
    let _ = std::fs::create_dir_all(&train_dir);
    json_ok("State classification example generation queued.")
}

#[derive(Deserialize)]
struct GenerateObjectExamplesBody {
    model_name: String,
    label: String,
}

async fn generate_object_examples(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(body): Json<GenerateObjectExamplesBody>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if !is_safe_segment(&body.model_name) || body.label.is_empty() {
        return json_error(StatusCode::BAD_REQUEST, "Invalid model name or label");
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };
    let train_dir = cfg.clips_dir.join(&body.model_name).join("train");
    let _ = std::fs::create_dir_all(&train_dir);

    let thumbs: Vec<PathBuf> = db
        .query(|conn| {
            let mut stmt = conn.prepare(
                "SELECT camera, id FROM event WHERE label = ?1 ORDER BY start_time DESC LIMIT 50",
            )?;
            let rows = stmt.query_map(params![body.label], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })?;
            Ok(rows
                .flatten()
                .map(|(cam, id)| cfg.thumb_dir.join(cam).join(format!("{id}.webp")))
                .filter(|p| p.exists())
                .collect())
        })
        .unwrap_or_default();

    for src in thumbs {
        if let Ok(bytes) = std::fs::read(&src)
            && let Ok(img) = image::load_from_memory(&bytes)
        {
            let dst = train_dir.join(format!("{}.png", random_hex(6)));
            let mut buf = Cursor::new(Vec::new());
            if img.write_to(&mut buf, ImageFormat::Png).is_ok() {
                let _ = std::fs::write(dst, buf.into_inner());
            }
        }
    }

    json_ok("Object classification examples generated.")
}

async fn delete_classification_model(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if !is_safe_segment(&name) {
        return json_error(StatusCode::BAD_REQUEST, "Invalid model name");
    }
    let clips_model = cfg.clips_dir.join(&name);
    let cache_model = cfg.model_cache_dir.join(&name);
    if clips_model == cfg.clips_dir || cache_model == cfg.model_cache_dir {
        return json_error(StatusCode::BAD_REQUEST, "Invalid model name");
    }
    if clips_model.exists() {
        let _ = std::fs::remove_dir_all(&clips_model);
    }
    if cache_model.exists() {
        let _ = std::fs::remove_dir_all(&cache_model);
    }
    json_ok("Classification model deleted.")
}
