//! Motion search job endpoints (`frigate/api/motion_search.py`, 3 routes).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use axum::extract::{Path as AxumPath, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use rusqlite::params;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::bookkeeping::BookkeepingManager;
use crate::config::CoreConfig;

use super::auth::{get_current_user, random_hex, require_camera_access};
use super::state::{ApiState, json_error, now_ts};

const MAX_CONCURRENT_MOTION_SEARCHES: usize = 4;

#[derive(Debug, Clone, Serialize)]
pub struct MotionSearchHit {
    pub timestamp: f64,
    pub change_percentage: f64,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct MotionSearchMetrics {
    pub segments_scanned: usize,
    pub segments_processed: usize,
    pub metadata_inactive_segments: usize,
    pub heatmap_roi_skip_segments: usize,
    pub fallback_full_range_segments: usize,
    pub frames_decoded: usize,
    pub wall_time_seconds: f64,
    pub segments_with_errors: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct MotionSearchJob {
    pub id: String,
    pub camera: String,
    pub username: String,
    pub status: String,
    pub results: Vec<MotionSearchHit>,
    pub total_frames_processed: usize,
    pub error_message: Option<String>,
    pub metrics: MotionSearchMetrics,
    pub scanning_timestamp: f64,
    pub progress: f64,
}

pub struct MotionSearchManager {
    #[allow(dead_code)]
    config: Arc<RwLock<CoreConfig>>,
    bookkeeping: Arc<BookkeepingManager>,
    jobs: Mutex<HashMap<String, MotionSearchJob>>,
    cancels: Mutex<HashMap<String, Arc<AtomicBool>>>,
}

impl MotionSearchManager {
    pub fn new(config: Arc<RwLock<CoreConfig>>, bookkeeping: Arc<BookkeepingManager>) -> Self {
        Self {
            config,
            bookkeeping,
            jobs: Mutex::new(HashMap::new()),
            cancels: Mutex::new(HashMap::new()),
        }
    }

    pub fn start_job(
        self: &Arc<Self>,
        camera: String,
        username: String,
        req: MotionSearchRequest,
    ) -> Result<String, (StatusCode, String)> {
        {
            let jobs = self.jobs.lock().map_err(|_| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "Motion search lock poisoned".to_string(),
                )
            })?;
            let active_count = jobs
                .values()
                .filter(|j| matches!(j.status.as_str(), "queued" | "running"))
                .count();
            if jobs.values().any(|j| {
                j.username == username && matches!(j.status.as_str(), "queued" | "running")
            }) {
                return Err((
                    StatusCode::CONFLICT,
                    "User already has a running motion search".to_string(),
                ));
            }
            if active_count >= MAX_CONCURRENT_MOTION_SEARCHES {
                return Err((
                    StatusCode::TOO_MANY_REQUESTS,
                    "Global motion search capacity reached".to_string(),
                ));
            }
        }

        let job_id = format!("motion_{}", random_hex(8));
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let job = MotionSearchJob {
            id: job_id.clone(),
            camera: camera.clone(),
            username,
            status: "queued".to_string(),
            results: Vec::new(),
            total_frames_processed: 0,
            error_message: None,
            metrics: MotionSearchMetrics::default(),
            scanning_timestamp: req.start_time,
            progress: 0.0,
        };

        if let Ok(mut jobs) = self.jobs.lock() {
            jobs.insert(job_id.clone(), job);
        }
        if let Ok(mut cancels) = self.cancels.lock() {
            cancels.insert(job_id.clone(), cancel_flag.clone());
        }

        let mgr = Arc::clone(self);
        let jid = job_id.clone();
        tokio::task::spawn_blocking(move || {
            mgr.run_job(&jid, &camera, req, cancel_flag);
        });

        Ok(job_id)
    }

    fn run_job(
        &self,
        job_id: &str,
        camera: &str,
        req: MotionSearchRequest,
        cancel: Arc<AtomicBool>,
    ) {
        let wall_start = now_ts();
        if let Ok(mut jobs) = self.jobs.lock()
            && let Some(j) = jobs.get_mut(job_id)
        {
            j.status = "running".to_string();
        }

        let Some(db) = self.bookkeeping.db() else {
            self.finish_error(job_id, "Database unavailable", wall_start);
            return;
        };

        let segments: Vec<(f64, f64, i64, Option<String>)> = db
            .query(|conn| {
                let mut stmt = conn.prepare(
                    "SELECT start_time, end_time, COALESCE(motion, 0), motion_heatmap
                     FROM recordings
                     WHERE camera = ?1
                       AND COALESCE(stream_type, 'main') = 'main'
                       AND start_time <= ?3
                       AND end_time >= ?2
                     ORDER BY start_time ASC",
                )?;
                let rows = stmt.query_map(params![camera, req.start_time, req.end_time], |r| {
                    Ok((
                        r.get::<_, f64>(0)?,
                        r.get::<_, f64>(1)?,
                        r.get::<_, i64>(2)?,
                        r.get::<_, Option<String>>(3)?,
                    ))
                })?;
                Ok(rows.filter_map(|r| r.ok()).collect())
            })
            .unwrap_or_default();

        let total = segments.len().max(1);
        let roi_cells = polygon_grid_cells(&req.polygon_points);
        let mut results = Vec::new();
        let mut metrics = MotionSearchMetrics::default();

        for (idx, (seg_start, _seg_end, motion, heatmap_str)) in segments.into_iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                if let Ok(mut jobs) = self.jobs.lock()
                    && let Some(j) = jobs.get_mut(job_id)
                {
                    j.status = "cancelled".to_string();
                    j.metrics.wall_time_seconds = now_ts() - wall_start;
                }
                return;
            }
            metrics.segments_scanned += 1;

            if motion <= 0 {
                metrics.metadata_inactive_segments += 1;
            } else if let Some(ref hm_s) = heatmap_str
                && let Ok(hm) = serde_json::from_str::<HashMap<String, f64>>(hm_s)
            {
                let mut roi_sum = 0.0f64;
                for (gx, gy) in &roi_cells {
                    let key = format!("{gx},{gy}");
                    roi_sum += hm.get(&key).copied().unwrap_or(0.0);
                }
                if roi_sum <= 0.0 {
                    metrics.heatmap_roi_skip_segments += 1;
                } else {
                    metrics.segments_processed += 1;
                    metrics.frames_decoded += 1;
                    let pct = (roi_sum / roi_cells.len().max(1) as f64).min(100.0);
                    if pct >= req.min_area {
                        results.push(MotionSearchHit {
                            timestamp: seg_start,
                            change_percentage: pct,
                        });
                    }
                }
            } else {
                metrics.fallback_full_range_segments += 1;
                metrics.segments_processed += 1;
                metrics.frames_decoded += 1;
                let pct = ((motion as f64) / 100.0).min(100.0);
                if pct >= req.min_area {
                    results.push(MotionSearchHit {
                        timestamp: seg_start,
                        change_percentage: pct,
                    });
                }
            }

            if results.len() >= req.max_results {
                break;
            }

            if let Ok(mut jobs) = self.jobs.lock()
                && let Some(j) = jobs.get_mut(job_id)
            {
                j.scanning_timestamp = seg_start;
                j.progress = ((idx + 1) as f64 / total as f64).min(1.0);
                j.total_frames_processed = metrics.frames_decoded;
            }
        }

        metrics.wall_time_seconds = now_ts() - wall_start;
        if let Ok(mut jobs) = self.jobs.lock()
            && let Some(j) = jobs.get_mut(job_id)
        {
            j.status = "success".to_string();
            j.progress = 1.0;
            j.total_frames_processed = metrics.frames_decoded;
            j.results = results;
            j.metrics = metrics;
        }
    }

    fn finish_error(&self, job_id: &str, msg: &str, wall_start: f64) {
        if let Ok(mut jobs) = self.jobs.lock()
            && let Some(j) = jobs.get_mut(job_id)
        {
            j.status = "failed".to_string();
            j.error_message = Some(msg.to_string());
            j.metrics.wall_time_seconds = now_ts() - wall_start;
        }
    }

    pub fn get_job(&self, camera: &str, job_id: &str) -> Option<MotionSearchJob> {
        self.jobs
            .lock()
            .ok()
            .and_then(|m| m.get(job_id).filter(|j| j.camera == camera).cloned())
    }

    pub fn cancel_job(&self, camera: &str, job_id: &str) -> Option<String> {
        let job = self.get_job(camera, job_id)?;
        if let Ok(cancels) = self.cancels.lock()
            && let Some(flag) = cancels.get(job_id)
        {
            flag.store(true, Ordering::Relaxed);
        }
        if let Ok(mut jobs) = self.jobs.lock()
            && let Some(j) = jobs.get_mut(job_id)
            && matches!(j.status.as_str(), "queued" | "running")
        {
            j.status = "cancelled".to_string();
            return Some(j.status.clone());
        }
        Some(job.status)
    }
}

fn polygon_grid_cells(points: &[Vec<f64>]) -> Vec<(usize, usize)> {
    if points.len() < 3 {
        return Vec::new();
    }
    let mut min_x = 1.0f64;
    let mut max_x = 0.0f64;
    let mut min_y = 1.0f64;
    let mut max_y = 0.0f64;
    for p in points {
        if p.len() >= 2 {
            min_x = min_x.min(p[0]);
            max_x = max_x.max(p[0]);
            min_y = min_y.min(p[1]);
            max_y = max_y.max(p[1]);
        }
    }
    let gx0 = ((min_x * 16.0).floor() as isize).clamp(0, 15) as usize;
    let gx1 = ((max_x * 16.0).ceil() as isize).clamp(0, 15) as usize;
    let gy0 = ((min_y * 16.0).floor() as isize).clamp(0, 15) as usize;
    let gy1 = ((max_y * 16.0).ceil() as isize).clamp(0, 15) as usize;
    let mut cells = Vec::new();
    for gx in gx0..=gx1 {
        for gy in gy0..=gy1 {
            cells.push((gx, gy));
        }
    }
    cells
}

#[derive(Debug, Clone, Deserialize)]
pub struct MotionSearchRequest {
    pub start_time: f64,
    pub end_time: f64,
    pub polygon_points: Vec<Vec<f64>>,
    #[serde(default = "default_threshold")]
    #[allow(dead_code)]
    pub threshold: u8,
    #[serde(default = "default_min_area")]
    pub min_area: f64,
    #[serde(default)]
    #[allow(dead_code)]
    pub parallel: bool,
    #[serde(default = "default_max_results")]
    pub max_results: usize,
}

fn default_threshold() -> u8 {
    30
}

fn default_min_area() -> f64 {
    5.0
}

fn default_max_results() -> usize {
    25
}

pub fn router() -> Router<ApiState> {
    Router::new()
        .route("/{camera_name}/search/motion", post(start_motion_search))
        .route(
            "/{camera_name}/search/motion/{job_id}",
            get(get_motion_search),
        )
        .route(
            "/{camera_name}/search/motion/{job_id}/cancel",
            post(cancel_motion_search),
        )
}

async fn start_motion_search(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(camera_name): AxumPath<String>,
    Json(body): Json<MotionSearchRequest>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(&headers, &cfg, &camera_name) {
        return resp;
    }
    if !cfg.cameras.contains_key(&camera_name) {
        return json_error(StatusCode::NOT_FOUND, "Camera not found");
    }
    if body.polygon_points.len() < 3 || body.start_time >= body.end_time {
        return json_error(StatusCode::BAD_REQUEST, "Invalid motion search parameters");
    }
    let username = get_current_user(&headers)
        .map(|(u, _)| u)
        .unwrap_or_else(|_| "anonymous".to_string());

    match state.motion_search.start_job(camera_name, username, body) {
        Ok(job_id) => Json(json!({
            "success": true,
            "message": "Motion search started",
            "job_id": job_id,
        }))
        .into_response(),
        Err((status, msg)) => json_error(status, msg),
    }
}

async fn get_motion_search(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath((camera_name, job_id)): AxumPath<(String, String)>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(&headers, &cfg, &camera_name) {
        return resp;
    }
    if !cfg.cameras.contains_key(&camera_name) {
        return json_error(StatusCode::NOT_FOUND, "Camera not found");
    }
    let Some(job) = state.motion_search.get_job(&camera_name, &job_id) else {
        return json_error(StatusCode::NOT_FOUND, "Motion search job not found");
    };
    Json(json!({
        "success": job.status != "failed",
        "message": job.error_message.as_deref().unwrap_or("Motion search status"),
        "status": job.status,
        "results": job.results,
        "total_frames_processed": job.total_frames_processed,
        "error_message": job.error_message,
        "metrics": job.metrics,
        "scanning_timestamp": job.scanning_timestamp,
        "progress": job.progress,
    }))
    .into_response()
}

async fn cancel_motion_search(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath((camera_name, job_id)): AxumPath<(String, String)>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_camera_access(&headers, &cfg, &camera_name) {
        return resp;
    }
    if !cfg.cameras.contains_key(&camera_name) {
        return json_error(StatusCode::NOT_FOUND, "Camera not found");
    }
    match state.motion_search.cancel_job(&camera_name, &job_id) {
        Some(status) => Json(json!({
            "success": true,
            "message": "Motion search cancelled",
            "status": status,
        }))
        .into_response(),
        None => json_error(StatusCode::NOT_FOUND, "Motion search job not found"),
    }
}
