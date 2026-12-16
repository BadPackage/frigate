//! `EventCleanup`: expires event clips, snapshots, thumbnails, timeline rows,
//! and sqlite-vec embeddings according to per-camera / per-label retention rules.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use crate::config::CoreConfig;
use crate::db::{CoreDb, now_unix_f64};
use crate::guard::StopSignal;

const CLEANUP_INTERVAL_SECS: u64 = 300;
const CHUNK_SIZE: usize = 50;
const LABEL_CACHE_TTL_SECS: u64 = 86_400;

pub fn delete_event_snapshot(clips_dir: &Path, camera: &str, event_id: &str) {
    let candidates = [
        clips_dir.join(format!("{camera}-{event_id}.jpg")),
        clips_dir.join(format!("{camera}-{event_id}-clean.webp")),
        clips_dir.join(format!("{camera}-{event_id}-clean.png")),
    ];
    for p in candidates {
        if let Err(e) = fs::remove_file(&p)
            && e.kind() != std::io::ErrorKind::NotFound
        {
            crate::warning!("Failed removing snapshot {}: {e}", p.display());
        }
    }
}

pub fn delete_event_thumbnail(
    thumb_dir: &Path,
    camera: &str,
    event_id: &str,
    legacy_db_thumb: Option<&str>,
) {
    if legacy_db_thumb.is_some_and(|s| !s.is_empty()) {
        return;
    }
    let path = thumb_dir.join(camera).join(format!("{event_id}.webp"));
    if let Err(e) = fs::remove_file(&path)
        && e.kind() != std::io::ErrorKind::NotFound
    {
        crate::warning!("Failed removing thumbnail {}: {e}", path.display());
    }
}

pub struct EventCleanup {
    config: Arc<RwLock<CoreConfig>>,
    db: CoreDb,
    camera_keys: HashSet<String>,
    removed_camera_labels: Option<Vec<String>>,
    camera_labels: HashMap<String, (Instant, Vec<String>)>,
}

impl EventCleanup {
    pub fn new(config: Arc<RwLock<CoreConfig>>, db: CoreDb) -> Self {
        let keys = config.read().unwrap().cameras.keys().cloned().collect();
        Self {
            config,
            db,
            camera_keys: keys,
            removed_camera_labels: None,
            camera_labels: HashMap::new(),
        }
    }

    pub fn run(mut self, stop: StopSignal) {
        if self.config.read().unwrap().safe_mode {
            crate::info!("Safe mode enabled, skipping event cleanup");
            return;
        }
        while !stop.wait_timeout(Duration::from_secs(CLEANUP_INTERVAL_SECS)) {
            if let Err(e) = self.expire_events(now_unix_f64()) {
                crate::error!("EventCleanup cycle failed: {e}");
            }
        }
    }

    fn refresh_camera_keys(&mut self, cfg: &CoreConfig) {
        let current: HashSet<String> = cfg.cameras.keys().cloned().collect();
        if current != self.camera_keys {
            self.camera_keys = current;
            self.removed_camera_labels = None;
        }
    }

    fn get_removed_camera_labels(&mut self) -> Vec<String> {
        if let Some(ref cached) = self.removed_camera_labels {
            return cached.clone();
        }
        let labels = self.query_distinct_labels_not_in(&self.camera_keys);
        self.removed_camera_labels = Some(labels.clone());
        labels
    }

    fn get_camera_labels(&mut self, camera: &str) -> Vec<String> {
        if let Some((fetched_at, labels)) = self.camera_labels.get(camera)
            && fetched_at.elapsed().as_secs() < LABEL_CACHE_TTL_SECS
        {
            return labels.clone();
        }
        let conn = self.db.lock();
        let labels: Vec<String> = conn
            .prepare("SELECT DISTINCT label FROM event WHERE camera = ?1")
            .and_then(|mut stmt| {
                let rows = stmt.query_map([camera], |r| r.get::<_, String>(0))?;
                Ok(rows.flatten().collect())
            })
            .unwrap_or_default();
        self.camera_labels
            .insert(camera.to_string(), (Instant::now(), labels.clone()));
        labels
    }

    fn query_distinct_labels_not_in(&self, keys: &HashSet<String>) -> Vec<String> {
        let conn = self.db.lock();
        if keys.is_empty() {
            return conn
                .prepare("SELECT DISTINCT label FROM event")
                .and_then(|mut s| Ok(s.query_map([], |r| r.get(0))?.flatten().collect()))
                .unwrap_or_default();
        }
        let key_vec: Vec<&String> = keys.iter().collect();
        let placeholders = vec!["?"; key_vec.len()].join(",");
        let sql = format!("SELECT DISTINCT label FROM event WHERE camera NOT IN ({placeholders})");
        let params_vec: Vec<&dyn rusqlite::ToSql> =
            key_vec.iter().map(|s| *s as &dyn rusqlite::ToSql).collect();
        conn.prepare(&sql)
            .and_then(|mut s| {
                Ok(s.query_map(params_vec.as_slice(), |r| r.get(0))?
                    .flatten()
                    .collect())
            })
            .unwrap_or_default()
    }

    pub fn expire_events(&mut self, now: f64) -> Result<(), String> {
        let cfg = self.config.read().unwrap().clone();
        self.refresh_camera_keys(&cfg);

        // Step A: expire clips
        let expired_clip_ids = self.expire_clips(&cfg, now)?;

        // Step B: delete timeline rows for expired configured-camera clips
        if !expired_clip_ids.is_empty() {
            let conn = self.db.lock();
            for chunk in expired_clip_ids.chunks(500) {
                let placeholders = vec!["?"; chunk.len()].join(",");
                let sql = format!("DELETE FROM timeline WHERE source_id IN ({placeholders})");
                let params_vec: Vec<&dyn rusqlite::ToSql> =
                    chunk.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
                let _ = conn.execute(&sql, params_vec.as_slice());
            }
        }

        // Step C: expire snapshots
        self.expire_snapshots(&cfg, now)?;

        // Step D: drop dead events (has_clip = 0 AND has_snapshot = 0)
        let dead_events: Vec<(String, String, Option<String>)> = {
            let conn = self.db.lock();
            let mut stmt = conn
                .prepare(
                    "SELECT id, camera, thumbnail FROM event
                     WHERE has_clip = 0 AND has_snapshot = 0",
                )
                .map_err(|e| format!("select dead events: {e}"))?;
            let rows = stmt
                .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
                .map_err(|e| format!("query dead events: {e}"))?;
            rows.flatten().collect()
        };

        let mut dead_ids = Vec::with_capacity(dead_events.len());
        for (id, camera, thumb) in &dead_events {
            delete_event_thumbnail(&cfg.thumb_dir, camera, id, thumb.as_deref());
            dead_ids.push(id.clone());
        }

        for chunk in dead_ids.chunks(CHUNK_SIZE) {
            let placeholders = vec!["?"; chunk.len()].join(",");
            let params_vec: Vec<&dyn rusqlite::ToSql> =
                chunk.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
            {
                let conn = self.db.lock();
                let _ = conn.execute(
                    &format!("DELETE FROM event WHERE id IN ({placeholders})"),
                    params_vec.as_slice(),
                );
                let _ = conn.execute(
                    &format!("DELETE FROM timeline WHERE source_id IN ({placeholders})"),
                    params_vec.as_slice(),
                );
            }
            self.db.delete_embeddings("vec_descriptions", chunk);
            self.db.delete_embeddings("vec_thumbnails", chunk);
        }

        Ok(())
    }

    fn expire_clips(&self, cfg: &CoreConfig, now: f64) -> Result<Vec<String>, String> {
        // 1. Unlisted / removed cameras (uses start_time)
        let global_days = cfg
            .record_retention
            .effective_alert_days()
            .max(cfg.record_retention.effective_detection_days());
        let global_cutoff = now - global_days * 86_400.0;

        let unlisted_ids: Vec<String> = {
            let conn = self.db.lock();
            if self.camera_keys.is_empty() {
                let mut stmt = conn
                    .prepare("SELECT id FROM event WHERE start_time < ?1 AND has_clip = 1")
                    .map_err(|e| e.to_string())?;
                stmt.query_map([global_cutoff], |r| r.get(0))
                    .map_err(|e| e.to_string())?
                    .flatten()
                    .collect()
            } else {
                let key_vec: Vec<&String> = self.camera_keys.iter().collect();
                let placeholders = (0..key_vec.len())
                    .map(|i| format!("?{}", i + 1))
                    .collect::<Vec<_>>()
                    .join(",");
                let ts_idx = key_vec.len() + 1;
                let sql = format!(
                    "SELECT id FROM event
                     WHERE camera NOT IN ({placeholders}) AND start_time < ?{ts_idx} AND has_clip = 1"
                );
                let mut params_vec: Vec<&dyn rusqlite::ToSql> =
                    key_vec.iter().map(|s| *s as &dyn rusqlite::ToSql).collect();
                params_vec.push(&global_cutoff);
                let mut stmt = conn.prepare(&sql).map_err(|e| e.to_string())?;
                stmt.query_map(params_vec.as_slice(), |r| r.get(0))
                    .map_err(|e| e.to_string())?
                    .flatten()
                    .collect()
            }
        };
        self.clear_has_clip(&unlisted_ids)?;

        // 2. Configured cameras (uses end_time + max_severity)
        let mut expired_configured = Vec::new();
        for (name, cam) in &cfg.cameras {
            let alert_cutoff = now - cam.record_retention.effective_alert_days() * 86_400.0;
            let det_cutoff = now - cam.record_retention.effective_detection_days() * 86_400.0;

            let ids: Vec<String> = {
                let conn = self.db.lock();
                let mut stmt = conn
                    .prepare(
                        "SELECT id FROM event
                         WHERE camera = ?1 AND has_clip = 1
                           AND (
                             ((json_extract(data, '$.max_severity') != 'detection'
                               OR json_extract(data, '$.max_severity') IS NULL)
                              AND end_time < ?2)
                             OR
                             (json_extract(data, '$.max_severity') = 'detection'
                              AND end_time < ?3)
                           )",
                    )
                    .map_err(|e| e.to_string())?;
                stmt.query_map(rusqlite::params![name, alert_cutoff, det_cutoff], |r| {
                    r.get(0)
                })
                .map_err(|e| e.to_string())?
                .flatten()
                .collect()
            };
            expired_configured.extend(ids);
        }

        self.clear_has_clip(&expired_configured)?;
        Ok(expired_configured)
    }

    fn clear_has_clip(&self, ids: &[String]) -> Result<(), String> {
        if ids.is_empty() {
            return Ok(());
        }
        let conn = self.db.lock();
        for chunk in ids.chunks(CHUNK_SIZE) {
            let placeholders = vec!["?"; chunk.len()].join(",");
            let sql = format!("UPDATE event SET has_clip = 0 WHERE id IN ({placeholders})");
            let params_vec: Vec<&dyn rusqlite::ToSql> =
                chunk.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
            conn.execute(&sql, params_vec.as_slice())
                .map_err(|e| format!("clear has_clip: {e}"))?;
        }
        Ok(())
    }

    fn expire_snapshots(&mut self, cfg: &CoreConfig, now: f64) -> Result<(), String> {
        let mut to_clear: Vec<String> = Vec::new();

        // 1. Unlisted cameras
        let removed_labels = self.get_removed_camera_labels();
        for label in &removed_labels {
            let days = cfg.snapshots_retain.days_for_label(label);
            let cutoff = now - days * 86_400.0;
            let rows: Vec<(String, String)> = {
                let conn = self.db.lock();
                if self.camera_keys.is_empty() {
                    let mut stmt = conn
                        .prepare(
                            "SELECT id, camera FROM event
                             WHERE start_time < ?1 AND label = ?2 AND has_snapshot = 1",
                        )
                        .map_err(|e| e.to_string())?;
                    stmt.query_map(rusqlite::params![cutoff, label], |r| {
                        Ok((r.get(0)?, r.get(1)?))
                    })
                    .map_err(|e| e.to_string())?
                    .flatten()
                    .collect()
                } else {
                    let key_vec: Vec<&String> = self.camera_keys.iter().collect();
                    let placeholders = (0..key_vec.len())
                        .map(|i| format!("?{}", i + 1))
                        .collect::<Vec<_>>()
                        .join(",");
                    let c_idx = key_vec.len() + 1;
                    let l_idx = key_vec.len() + 2;
                    let sql = format!(
                        "SELECT id, camera FROM event
                         WHERE camera NOT IN ({placeholders})
                           AND start_time < ?{c_idx} AND label = ?{l_idx} AND has_snapshot = 1"
                    );
                    let mut params_vec: Vec<&dyn rusqlite::ToSql> =
                        key_vec.iter().map(|s| *s as &dyn rusqlite::ToSql).collect();
                    params_vec.push(&cutoff);
                    params_vec.push(label);
                    let mut stmt = conn.prepare(&sql).map_err(|e| e.to_string())?;
                    stmt.query_map(params_vec.as_slice(), |r| Ok((r.get(0)?, r.get(1)?)))
                        .map_err(|e| e.to_string())?
                        .flatten()
                        .collect()
                }
            };
            for (id, camera) in rows {
                delete_event_snapshot(&cfg.clips_dir, &camera, &id);
                to_clear.push(id);
            }
        }

        // 2. Configured cameras
        let cam_names: Vec<String> = cfg.cameras.keys().cloned().collect();
        for name in cam_names {
            let Some(cam) = cfg.cameras.get(&name) else {
                continue;
            };
            let labels = self.get_camera_labels(&name);
            for label in &labels {
                let days = cam.snapshots_retain.days_for_label(label);
                let cutoff = now - days * 86_400.0;
                let ids: Vec<String> = {
                    let conn = self.db.lock();
                    let mut stmt = conn
                        .prepare(
                            "SELECT id FROM event
                             WHERE camera = ?1 AND start_time < ?2 AND label = ?3 AND has_snapshot = 1",
                        )
                        .map_err(|e| e.to_string())?;
                    stmt.query_map(rusqlite::params![&name, cutoff, label], |r| r.get(0))
                        .map_err(|e| e.to_string())?
                        .flatten()
                        .collect()
                };
                for id in ids {
                    delete_event_snapshot(&cfg.clips_dir, &name, &id);
                    to_clear.push(id);
                }
            }
        }

        if !to_clear.is_empty() {
            let conn = self.db.lock();
            for chunk in to_clear.chunks(CHUNK_SIZE) {
                let placeholders = vec!["?"; chunk.len()].join(",");
                let sql = format!("UPDATE event SET has_snapshot = 0 WHERE id IN ({placeholders})");
                let params_vec: Vec<&dyn rusqlite::ToSql> =
                    chunk.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
                conn.execute(&sql, params_vec.as_slice())
                    .map_err(|e| format!("clear has_snapshot: {e}"))?;
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::CameraCoreConfig;
    use serde_json::json;

    #[test]
    fn expires_alert_vs_detection_clips_and_deletes_snapshot_and_thumb_files() {
        let dir = std::env::temp_dir().join(format!("frigate-ev-clean-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let clips = dir.join("clips");
        let thumbs = clips.join("thumbs");
        fs::create_dir_all(thumbs.join("front")).unwrap();

        let db = CoreDb::open_in_memory().unwrap();
        let mut cfg = CoreConfig {
            clips_dir: clips.clone(),
            thumb_dir: thumbs.clone(),
            ..Default::default()
        };
        let mut cam = CameraCoreConfig::default();
        cam.record_retention.alerts.days = 10.0;
        cam.record_retention.detections.days = 2.0;
        cam.snapshots_retain.default = 2.0;
        cfg.cameras.insert("front".to_string(), cam);

        let now = 1_700_000_000.0;
        let five_days_ago = now - 5.0 * 86_400.0;

        // Create files on disk for detection event (expired at 2d)
        fs::write(clips.join("front-det1.jpg"), b"jpg").unwrap();
        fs::write(clips.join("front-det1-clean.webp"), b"webp").unwrap();
        fs::write(thumbs.join("front").join("det1.webp"), b"thumb").unwrap();

        {
            let conn = db.lock();
            // Detection event: 5 days old -> both clip & snapshot expire, row deleted
            conn.execute(
                "INSERT INTO event (id, label, camera, start_time, end_time, zones, has_clip, has_snapshot, data)
                 VALUES ('det1', 'person', 'front', ?1, ?2, '[]', 1, 1, ?3)",
                rusqlite::params![
                    five_days_ago,
                    five_days_ago + 10.0,
                    json!({"max_severity": "detection"}).to_string()
                ],
            )
            .unwrap();
            // Alert event: 5 days old -> snapshot expires (2d), clip stays (10d), row survives
            conn.execute(
                "INSERT INTO event (id, label, camera, start_time, end_time, zones, has_clip, has_snapshot, data)
                 VALUES ('alrt1', 'person', 'front', ?1, ?2, '[]', 1, 1, ?3)",
                rusqlite::params![
                    five_days_ago,
                    five_days_ago + 10.0,
                    json!({"max_severity": "alert"}).to_string()
                ],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO timeline (timestamp, camera, source, source_id, class_type, data)
                 VALUES (?1, 'front', 'tracked_object', 'det1', 'visible', '{}')",
                [five_days_ago],
            )
            .unwrap();
        }

        let mut cleanup = EventCleanup::new(Arc::new(RwLock::new(cfg)), db.clone());
        cleanup.expire_events(now).unwrap();

        // det1 fully deleted + files removed + timeline removed
        assert!(!clips.join("front-det1.jpg").exists());
        assert!(!clips.join("front-det1-clean.webp").exists());
        assert!(!thumbs.join("front").join("det1.webp").exists());
        let det_exists: i64 = db
            .lock()
            .query_row("SELECT COUNT(*) FROM event WHERE id = 'det1'", [], |r| {
                r.get(0)
            })
            .unwrap();
        assert_eq!(det_exists, 0);
        let tl_count: i64 = db
            .lock()
            .query_row(
                "SELECT COUNT(*) FROM timeline WHERE source_id = 'det1'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(tl_count, 0);

        // alrt1 still exists with has_clip = 1, has_snapshot = 0
        let (has_clip, has_snap): (bool, bool) = db
            .lock()
            .query_row(
                "SELECT has_clip, has_snapshot FROM event WHERE id = 'alrt1'",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        assert!(has_clip);
        assert!(!has_snap);

        let _ = fs::remove_dir_all(&dir);
    }
}
