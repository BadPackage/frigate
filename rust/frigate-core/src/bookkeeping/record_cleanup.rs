//! `RecordingCleanup`: expires old `reviewsegment`, `recordings` (`main` and
//! `sub`), and `previews` rows and files, prunes stale temp clips/previews,
//! removes empty directories, and checkpoints large SQLite WAL files.

use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::{Duration, SystemTime};

use rusqlite::params;

use crate::config::{CameraCoreConfig, CoreConfig};
use crate::db::{CoreDb, now_unix_f64};
use crate::guard::StopSignal;

const TMP_MAX_AGE_SECS: f64 = 3600.0;
const DELETE_CHUNK: usize = 500;

/// Truncate file to 0 bytes before unlinking so disk blocks free immediately
/// even if another process holds an open descriptor.
pub fn clear_and_unlink(path: &Path, missing_ok: bool) -> bool {
    if !path.exists() {
        return missing_ok;
    }
    if let Ok(f) = OpenOptions::new().write(true).open(path) {
        let _ = f.set_len(0);
    }
    match fs::remove_file(path) {
        Ok(()) => true,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => missing_ok,
        Err(e) => {
            crate::warning!("Failed removing {}: {e}", path.display());
            false
        }
    }
}

/// Iteratively `rmdir` empty directories walking up parents, stopping at `root`.
pub fn remove_empty_directories(root: &Path, candidates: &HashSet<PathBuf>) {
    for dir in candidates {
        let mut curr = dir.as_path();
        while curr != root && curr.starts_with(root) {
            if fs::remove_dir(curr).is_err() {
                break;
            }
            match curr.parent() {
                Some(p) => curr = p,
                None => break,
            }
        }
    }
}

struct ReviewSpan {
    start_time: f64,
    end_time: Option<f64>,
    severity: String,
}

pub struct RecordingCleanup {
    config: Arc<RwLock<CoreConfig>>,
    db: CoreDb,
}

impl RecordingCleanup {
    pub fn new(config: Arc<RwLock<CoreConfig>>, db: CoreDb) -> Self {
        Self { config, db }
    }

    pub fn run(self, stop: StopSignal) {
        if self.config.read().unwrap().safe_mode {
            crate::info!("Safe mode enabled, skipping recording cleanup");
            return;
        }

        let mut counter: u64 = 0;
        while !stop.wait_timeout(Duration::from_secs(60)) {
            let cfg = self.config.read().unwrap().clone();
            self.clean_tmp_previews(&cfg.cache_dir);

            let interval = cfg.record_retention.expire_interval.max(1);
            if counter.is_multiple_of(interval) {
                self.clean_tmp_clips(&cfg.clips_dir);
                let maybe_empty = self.expire_recordings(&cfg, now_unix_f64());
                remove_empty_directories(&cfg.record_dir, &maybe_empty);
                self.db.truncate_wal_if_large();
            }
            counter = counter.wrapping_add(1);
        }
    }

    pub fn clean_tmp_previews(&self, cache_dir: &Path) {
        clean_old_files_recursive(cache_dir, "preview_", ".mp4", TMP_MAX_AGE_SECS);
    }

    pub fn clean_tmp_clips(&self, clips_dir: &Path) {
        clean_old_files_recursive(&clips_dir.join("cache"), "clip_", ".mp4", TMP_MAX_AGE_SECS);
    }

    pub fn expire_recordings(&self, cfg: &CoreConfig, now: f64) -> HashSet<PathBuf> {
        let mut maybe_empty = HashSet::new();

        // 1. Deleted cameras sweep via index-skip distinct camera scan
        let global_days = cfg
            .record_retention
            .continuous_days
            .max(cfg.record_retention.motion_days)
            .max(cfg.record_retention.effective_alert_days())
            .max(cfg.record_retention.effective_detection_days());
        let global_expire = now - global_days * 86_400.0;
        let db_cameras = self.list_distinct_recording_cameras();
        for cam in db_cameras {
            if cfg.cameras.contains_key(&cam) {
                continue;
            }
            let rows: Vec<(String, String)> = {
                let conn = self.db.lock();
                conn.prepare("SELECT id, path FROM recordings WHERE camera = ?1 AND end_time < ?2")
                    .and_then(|mut s| {
                        Ok(s.query_map(params![&cam, global_expire], |r| {
                            Ok((r.get(0)?, r.get(1)?))
                        })?
                        .flatten()
                        .collect())
                    })
                    .unwrap_or_default()
            };
            let mut ids = Vec::with_capacity(rows.len());
            for (id, path_str) in rows {
                let p = PathBuf::from(&path_str);
                clear_and_unlink(&p, true);
                if let Some(parent) = p.parent() {
                    maybe_empty.insert(parent.to_path_buf());
                }
                ids.push(id);
            }
            self.batch_delete_by_id("recordings", "id", &ids);
        }

        // 2. Per configured camera
        for (cam_name, cam_cfg) in &cfg.cameras {
            // Step A: expire review segments
            self.expire_review_segments(cam_name, cam_cfg, now, &mut maybe_empty);

            // Step B: cutoffs
            let ret = &cam_cfg.record_retention;
            let cont_expire = now - ret.continuous_days * 86_400.0;
            let mot_expire = now - ret.motion_days.max(ret.continuous_days) * 86_400.0;
            let sub_cont_expire = now - ret.sub.continuous_days * 86_400.0;
            let sub_mot_expire = now - ret.sub.motion_days.max(ret.sub.continuous_days) * 86_400.0;

            // Step C: candidate reviews for both main & sub passes
            let max_cont = cont_expire.max(sub_cont_expire);
            let reviews: Vec<ReviewSpan> = {
                let conn = self.db.lock();
                conn.prepare(
                    "SELECT start_time, end_time, severity FROM reviewsegment
                     WHERE camera = ?1 AND start_time < ?2
                     ORDER BY start_time ASC",
                )
                .and_then(|mut s| {
                    Ok(s.query_map(params![cam_name, max_cont], |r| {
                        Ok(ReviewSpan {
                            start_time: r.get(0)?,
                            end_time: r.get(1)?,
                            severity: r.get(2)?,
                        })
                    })?
                    .flatten()
                    .collect())
                })
                .unwrap_or_default()
            };

            // Step D: expire main, then sub recordings
            let main_kept = self.expire_camera_stream(
                cam_name,
                cam_cfg,
                "main",
                now,
                cont_expire,
                mot_expire,
                ret.alerts.days,
                ret.detections.days,
                &ret.alerts.mode,
                &ret.detections.mode,
                &reviews,
                &mut maybe_empty,
            );
            let sub_kept = self.expire_camera_stream(
                cam_name,
                cam_cfg,
                "sub",
                now,
                sub_cont_expire,
                sub_mot_expire,
                ret.sub.alerts.days,
                ret.sub.detections.days,
                &ret.sub.alerts.mode,
                &ret.sub.detections.mode,
                &reviews,
                &mut maybe_empty,
            );

            // Step E: expire previews
            let mut kept_all = main_kept;
            kept_all.extend(sub_kept);
            kept_all.sort_by(|a, b| a.0.total_cmp(&b.0));
            self.expire_camera_previews(
                cam_name,
                cont_expire.min(sub_cont_expire),
                mot_expire.min(sub_mot_expire),
                &kept_all,
                &mut maybe_empty,
            );
        }

        maybe_empty
    }

    fn list_distinct_recording_cameras(&self) -> Vec<String> {
        let conn = self.db.lock();
        let mut cameras = Vec::new();
        let mut last: Option<String> = None;
        loop {
            let next: Option<String> = match &last {
                None => conn
                    .query_row(
                        "SELECT camera FROM recordings ORDER BY camera ASC LIMIT 1",
                        [],
                        |r| r.get(0),
                    )
                    .ok(),
                Some(prev) => conn
                    .query_row(
                        "SELECT camera FROM recordings WHERE camera > ?1 ORDER BY camera ASC LIMIT 1",
                        [prev],
                        |r| r.get(0),
                    )
                    .ok(),
            };
            match next {
                Some(c) => {
                    last = Some(c.clone());
                    cameras.push(c);
                }
                None => break,
            }
        }
        cameras
    }

    fn expire_review_segments(
        &self,
        cam_name: &str,
        cam_cfg: &CameraCoreConfig,
        now: f64,
        maybe_empty: &mut HashSet<PathBuf>,
    ) {
        let alert_expire = now - cam_cfg.record_retention.effective_alert_days() * 86_400.0;
        let det_expire = now - cam_cfg.record_retention.effective_detection_days() * 86_400.0;

        let expired: Vec<(String, String)> = {
            let conn = self.db.lock();
            conn.prepare(
                "SELECT id, thumb_path FROM reviewsegment
                 WHERE camera = ?1
                   AND ((severity = 'alert' AND end_time < ?2)
                     OR (severity = 'detection' AND end_time < ?3))",
            )
            .and_then(|mut s| {
                Ok(
                    s.query_map(params![cam_name, alert_expire, det_expire], |r| {
                        Ok((r.get(0)?, r.get(1)?))
                    })?
                    .flatten()
                    .collect(),
                )
            })
            .unwrap_or_default()
        };

        let mut ids = Vec::with_capacity(expired.len());
        for (id, thumb) in expired {
            if !thumb.is_empty() {
                let p = PathBuf::from(&thumb);
                let _ = fs::remove_file(&p);
                if let Some(parent) = p.parent() {
                    maybe_empty.insert(parent.to_path_buf());
                }
            }
            ids.push(id);
        }

        self.batch_delete_by_id("userreviewstatus", "review_segment_id", &ids);
        self.batch_delete_by_id("reviewsegment", "id", &ids);
    }

    #[allow(clippy::too_many_arguments)]
    fn expire_camera_stream(
        &self,
        cam_name: &str,
        cam_cfg: &CameraCoreConfig,
        stream_type: &str,
        now: f64,
        cont_expire: f64,
        mot_expire: f64,
        alerts_days: f64,
        det_days: f64,
        alerts_mode: &str,
        det_mode: &str,
        all_reviews: &[ReviewSpan],
        maybe_empty: &mut HashSet<PathBuf>,
    ) -> Vec<(f64, f64)> {
        let alert_cutoff = now - alerts_days * 86_400.0;
        let det_cutoff = now - det_days * 86_400.0;
        let filtered_reviews: Vec<&ReviewSpan> = all_reviews
            .iter()
            .filter(|r| match r.end_time {
                None => true,
                Some(et) => {
                    if r.severity == "alert" {
                        et >= alert_cutoff
                    } else {
                        et >= det_cutoff
                    }
                }
            })
            .collect();

        let max_expire = cont_expire.max(mot_expire);
        let candidates: Vec<(String, f64, f64, String, i64, i64, i64)> = {
            let conn = self.db.lock();
            conn.prepare(
                "SELECT id, start_time, end_time, path,
                        COALESCE(objects, 0), COALESCE(motion, 0), COALESCE(dBFS, 0)
                 FROM recordings
                 WHERE camera = ?1 AND stream_type = ?2
                   AND start_time < ?3
                   AND ((end_time < ?4 AND COALESCE(motion, 0) = 0 AND COALESCE(dBFS, 0) = 0)
                        OR end_time < ?5)
                 ORDER BY start_time ASC",
            )
            .and_then(|mut s| {
                Ok(s.query_map(
                    params![cam_name, stream_type, max_expire, cont_expire, mot_expire],
                    |r| {
                        Ok((
                            r.get(0)?,
                            r.get(1)?,
                            r.get(2)?,
                            r.get(3)?,
                            r.get(4)?,
                            r.get(5)?,
                            r.get(6)?,
                        ))
                    },
                )?
                .flatten()
                .collect())
            })
            .unwrap_or_default()
        };

        let ret = &cam_cfg.record_retention;
        let max_pre = ret.event_pre_capture();
        let mut review_start = 0usize;
        let mut deleted_ids: Vec<String> = Vec::new();
        let mut kept: Vec<(f64, f64)> = Vec::new();

        for (id, rec_start, rec_end, path_str, objects, motion, dbfs) in candidates {
            let mut modes: Vec<&str> = Vec::new();
            for (idx, rev) in filtered_reviews.iter().enumerate().skip(review_start) {
                if rev.start_time - max_pre > rec_end {
                    break;
                }
                if rev.start_time - ret.pre_capture_for(&rev.severity) > rec_end {
                    continue;
                }
                let overlaps_end = match rev.end_time {
                    None => true,
                    Some(et) => et + ret.post_capture_for(&rev.severity) >= rec_start,
                };
                if overlaps_end {
                    let m = if rev.severity == "alert" {
                        alerts_mode
                    } else {
                        det_mode
                    };
                    if !modes.contains(&m) {
                        modes.push(m);
                    }
                } else if modes.is_empty() {
                    review_start = idx;
                }
            }

            let keep = modes.iter().any(|m| match *m {
                "all" => true,
                "motion" => motion != 0 || objects != 0 || dbfs != 0,
                "active_objects" => objects != 0,
                _ => false,
            });

            if keep {
                kept.push((rec_start, rec_end));
            } else {
                let p = PathBuf::from(&path_str);
                clear_and_unlink(&p, true);
                if let Some(parent) = p.parent() {
                    maybe_empty.insert(parent.to_path_buf());
                }
                deleted_ids.push(id);
            }
        }

        self.batch_delete_by_id("recordings", "id", &deleted_ids);
        kept
    }

    fn expire_camera_previews(
        &self,
        cam_name: &str,
        min_cont_expire: f64,
        min_mot_expire: f64,
        kept_recordings: &[(f64, f64)],
        maybe_empty: &mut HashSet<PathBuf>,
    ) {
        let previews: Vec<(String, f64, f64, String)> = {
            let conn = self.db.lock();
            conn.prepare(
                "SELECT id, start_time, end_time, path FROM previews
                 WHERE camera = ?1 AND end_time < ?2 AND end_time < ?3
                 ORDER BY start_time ASC",
            )
            .and_then(|mut s| {
                Ok(
                    s.query_map(params![cam_name, min_cont_expire, min_mot_expire], |r| {
                        Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
                    })?
                    .flatten()
                    .collect(),
                )
            })
            .unwrap_or_default()
        };

        let mut rec_idx = 0usize;
        let mut deleted_ids = Vec::new();
        for (id, p_start, p_end, path_str) in previews {
            while rec_idx < kept_recordings.len() && kept_recordings[rec_idx].1 < p_start {
                rec_idx += 1;
            }
            let keep = kept_recordings
                .get(rec_idx)
                .is_some_and(|(r_start, r_end)| *r_start <= p_end && *r_end >= p_start);
            if !keep {
                let p = PathBuf::from(&path_str);
                clear_and_unlink(&p, true);
                if let Some(parent) = p.parent() {
                    maybe_empty.insert(parent.to_path_buf());
                }
                deleted_ids.push(id);
            }
        }

        self.batch_delete_by_id("previews", "id", &deleted_ids);
    }

    fn batch_delete_by_id(&self, table: &str, col: &str, ids: &[String]) {
        if ids.is_empty() {
            return;
        }
        let conn = self.db.lock();
        for chunk in ids.chunks(DELETE_CHUNK) {
            let placeholders = vec!["?"; chunk.len()].join(",");
            let sql = format!("DELETE FROM {table} WHERE {col} IN ({placeholders})");
            let params_vec: Vec<&dyn rusqlite::ToSql> =
                chunk.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
            let _ = conn.execute(&sql, params_vec.as_slice());
        }
    }
}

fn clean_old_files_recursive(root: &Path, prefix: &str, suffix: &str, max_age_s: f64) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    let now = SystemTime::now();
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            clean_old_files_recursive(&p, prefix, suffix, max_age_s);
        } else if let Some(name) = p.file_name().and_then(|s| s.to_str())
            && name.starts_with(prefix)
            && name.ends_with(suffix)
            && let Ok(meta) = fs::metadata(&p)
            && let Ok(modified) = meta.modified()
            && let Ok(age) = now.duration_since(modified)
            && age.as_secs_f64() > max_age_s
        {
            clear_and_unlink(&p, true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expires_recordings_respecting_overlapping_alert_review_and_previews() {
        let dir = std::env::temp_dir().join(format!("frigate-rec-clean-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let rec_dir = dir.join("recordings/2026-01-01/00/front");
        fs::create_dir_all(&rec_dir).unwrap();

        let db = CoreDb::open_in_memory().unwrap();
        let mut cfg = CoreConfig {
            record_dir: dir.join("recordings"),
            ..Default::default()
        };
        let mut cam = CameraCoreConfig::default();
        cam.record_retention.continuous_days = 1.0;
        cam.record_retention.motion_days = 1.0;
        cam.record_retention.alerts.days = 10.0;
        cam.record_retention.alerts.mode = "motion".to_string();
        cfg.cameras.insert("front".to_string(), cam);

        let now = 1_700_000_000.0;
        let three_days_ago = now - 3.0 * 86_400.0;
        let f_keep = rec_dir.join("00.00.mp4");
        let f_drop = rec_dir.join("00.10.mp4");
        fs::write(&f_keep, b"video").unwrap();
        fs::write(&f_drop, b"video").unwrap();

        {
            let conn = db.lock();
            // Review alert covering [t, t+10] (within 10d alert retention)
            conn.execute(
                "INSERT INTO reviewsegment (id, camera, start_time, end_time, severity, thumb_path, data)
                 VALUES ('r1', 'front', ?1, ?2, 'alert', '', '{}')",
                params![three_days_ago, three_days_ago + 10.0],
            )
            .unwrap();
            // Recording 1: overlaps alert and has motion -> KEPT
            conn.execute(
                "INSERT INTO recordings (id, camera, stream_type, path, start_time, end_time, duration, motion, objects, segment_size)
                 VALUES ('rec1', 'front', 'main', ?1, ?2, ?3, 10.0, 5, 1, 1.0)",
                params![f_keep.to_string_lossy(), three_days_ago, three_days_ago + 10.0],
            )
            .unwrap();
            // Recording 2: far outside alert window -> DROPPED
            conn.execute(
                "INSERT INTO recordings (id, camera, stream_type, path, start_time, end_time, duration, motion, objects, segment_size)
                 VALUES ('rec2', 'front', 'main', ?1, ?2, ?3, 10.0, 0, 0, 1.0)",
                params![
                    f_drop.to_string_lossy(),
                    three_days_ago - 1000.0,
                    three_days_ago - 990.0
                ],
            )
            .unwrap();
        }

        let cleanup = RecordingCleanup::new(Arc::new(RwLock::new(cfg.clone())), db.clone());
        let empty = cleanup.expire_recordings(&cfg, now);
        remove_empty_directories(&cfg.record_dir, &empty);

        assert!(f_keep.exists());
        assert!(!f_drop.exists());
        let remaining: Vec<String> = db
            .lock()
            .prepare("SELECT id FROM recordings")
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .flatten()
            .collect();
        assert_eq!(remaining, vec!["rec1"]);

        let _ = fs::remove_dir_all(&dir);
    }
}
