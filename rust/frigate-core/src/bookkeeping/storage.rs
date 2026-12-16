//! `StorageMaintainer`: computes per-camera / per-stream recording bandwidth
//! and disk usage, and performs emergency oldest-first recording cleanup when
//! free disk space drops below 1 hour of expected bandwidth.

use std::collections::HashMap;
use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use rusqlite::params;
use serde_json::{Map, Value, json};

use crate::bookkeeping::record_cleanup::clear_and_unlink;
use crate::config::CoreConfig;
use crate::db::CoreDb;
use crate::guard::StopSignal;

const MAX_CALCULATED_BANDWIDTH: f64 = 10_000.0; // MiB/hr
const BANDWIDTH_SAMPLE_TARGET: i64 = 50;
const MAINTAIN_INTERVAL_SECS: u64 = 300;

#[derive(Debug, Clone)]
pub struct CameraBandwidthStats {
    pub needs_refresh: bool,
    pub bandwidth: f64,
    pub bandwidth_by_stream: HashMap<String, f64>,
}

impl Default for CameraBandwidthStats {
    fn default() -> Self {
        Self {
            needs_refresh: true,
            bandwidth: 0.0,
            bandwidth_by_stream: HashMap::new(),
        }
    }
}

pub struct StorageMaintainer {
    config: Arc<RwLock<CoreConfig>>,
    db: CoreDb,
    camera_stats: Arc<RwLock<HashMap<String, CameraBandwidthStats>>>,
    retention_unmet: Arc<AtomicBool>,
}

impl StorageMaintainer {
    pub fn new(config: Arc<RwLock<CoreConfig>>, db: CoreDb) -> Arc<Self> {
        Arc::new(Self {
            config,
            db,
            camera_stats: Arc::new(RwLock::new(HashMap::new())),
            retention_unmet: Arc::new(AtomicBool::new(false)),
        })
    }

    pub fn retention_unmet(&self) -> bool {
        self.retention_unmet.load(Ordering::Relaxed)
    }

    pub fn mark_all_needs_refresh(&self) {
        let mut stats = self.camera_stats.write().unwrap();
        for entry in stats.values_mut() {
            entry.needs_refresh = true;
        }
    }

    pub fn run(self: Arc<Self>, stop: StopSignal) {
        if self.config.read().unwrap().safe_mode {
            crate::info!("Safe mode enabled, skipping storage maintenance");
            return;
        }

        self.calculate_camera_bandwidth();
        while !stop.wait_timeout(Duration::from_secs(MAINTAIN_INTERVAL_SECS)) {
            self.maintain_once();
        }
    }

    pub fn maintain_once(&self) {
        self.calculate_camera_bandwidth();
        if self.check_storage_needs_cleanup() {
            self.reduce_storage_consumption();
        } else {
            self.retention_unmet.store(false, Ordering::Relaxed);
        }
    }

    pub fn calculate_camera_bandwidth(&self) {
        let cfg = self.config.read().unwrap().clone();
        let mut stats = self.camera_stats.write().unwrap();

        for (cam_name, cam_cfg) in &cfg.cameras {
            if cam_name.starts_with("_replay_") {
                continue;
            }
            let needs_refresh = stats.get(cam_name).map(|s| s.needs_refresh).unwrap_or(true);
            if !needs_refresh {
                continue;
            }

            let mut by_stream: HashMap<String, f64> = HashMap::new();
            let conn = self.db.lock();
            for st in ["main", "sub"] {
                let mut avg_mb_per_s: Option<f64> = None;
                for limit in [100i64, 1000i64] {
                    let res: Option<f64> = conn
                        .query_row(
                            "SELECT AVG(bw) FROM (
                               SELECT CASE WHEN segment_size > 0 AND (end_time - start_time) > 0
                                      THEN segment_size / (end_time - start_time)
                                      ELSE NULL END AS bw
                               FROM recordings
                               WHERE camera = ?1 AND stream_type = ?2
                               ORDER BY start_time DESC LIMIT ?3
                             )",
                            params![cam_name, st, limit],
                            |r| r.get(0),
                        )
                        .ok()
                        .flatten();
                    if res.is_some() {
                        avg_mb_per_s = res;
                        break;
                    }
                }
                if let Some(avg) = avg_mb_per_s {
                    by_stream.insert(st.to_string(), round2(avg * 3600.0));
                }
            }

            let mut total = round2(by_stream.values().sum::<f64>());
            if total > MAX_CALCULATED_BANDWIDTH {
                crate::warning!(
                    "{cam_name} exceeded maximum bandwidth {MAX_CALCULATED_BANDWIDTH} MB/hr ({total}), clamping"
                );
                let scale = MAX_CALCULATED_BANDWIDTH / total;
                for v in by_stream.values_mut() {
                    *v = round2(*v * scale);
                }
                total = MAX_CALCULATED_BANDWIDTH;
            }

            // Check if any active stream has fewer than 50 non-zero samples
            let mut active_streams = Vec::new();
            if cam_cfg.record.enabled {
                active_streams.push("main");
                if cam_cfg.record_retention.sub.enabled {
                    active_streams.push("sub");
                }
            }
            let still_needs_refresh = active_streams.iter().any(|st| {
                let cnt: i64 = conn
                    .query_row(
                        "SELECT COUNT(*) FROM (
                           SELECT id FROM recordings
                           WHERE camera = ?1 AND stream_type = ?2 AND segment_size > 0
                           LIMIT ?3
                         )",
                        params![cam_name, st, BANDWIDTH_SAMPLE_TARGET],
                        |r| r.get(0),
                    )
                    .unwrap_or(0);
                cnt < BANDWIDTH_SAMPLE_TARGET
            });

            stats.insert(
                cam_name.clone(),
                CameraBandwidthStats {
                    needs_refresh: still_needs_refresh,
                    bandwidth: total,
                    bandwidth_by_stream: by_stream,
                },
            );
        }
    }

    /// Disk usage summary per camera matching `StorageMaintainer.calculate_camera_usages`.
    pub fn calculate_camera_usages(&self) -> Value {
        let cfg = self.config.read().unwrap().clone();
        let stats = self.camera_stats.read().unwrap();
        let conn = self.db.lock();

        let mut result = Map::new();
        for cam_name in cfg.cameras.keys() {
            if cam_name.starts_with("_replay_") {
                continue;
            }
            let rows: Vec<(String, f64)> = conn
                .prepare(
                    "SELECT stream_type, SUM(segment_size) FROM recordings
                     WHERE camera = ?1 AND segment_size != 0
                     GROUP BY stream_type",
                )
                .and_then(|mut s| {
                    Ok(s.query_map([cam_name], |r| Ok((r.get(0)?, r.get(1)?)))?
                        .flatten()
                        .collect())
                })
                .unwrap_or_default();

            let cam_bw = stats.get(cam_name);
            let total_bw = cam_bw.map(|s| s.bandwidth).unwrap_or(0.0);
            let mut total_usage = 0.0;
            let mut streams = Map::new();
            for (st, usage) in rows {
                if usage <= 0.0 {
                    continue;
                }
                total_usage += usage;
                let st_bw = cam_bw
                    .and_then(|s| s.bandwidth_by_stream.get(&st).copied())
                    .map(|v| json!(v))
                    .unwrap_or(Value::Null);
                streams.insert(
                    st,
                    json!({
                        "usage": round2(usage),
                        "bandwidth": st_bw,
                    }),
                );
            }

            result.insert(
                cam_name.clone(),
                json!({
                    "usage": round2(total_usage),
                    "bandwidth": total_bw,
                    "streams": streams,
                }),
            );
        }

        Value::Object(result)
    }

    pub fn expected_hourly_bandwidth(&self) -> f64 {
        let cfg = self.config.read().unwrap();
        let stats = self.camera_stats.read().unwrap();
        let mut total = 0.0;
        for (cam_name, cam_cfg) in &cfg.cameras {
            if !cam_cfg.record.enabled {
                continue;
            }
            if let Some(s) = stats.get(cam_name) {
                total += s.bandwidth_by_stream.get("main").copied().unwrap_or(0.0);
                if cam_cfg.record_retention.sub.enabled {
                    total += s.bandwidth_by_stream.get("sub").copied().unwrap_or(0.0);
                }
            }
        }
        round2(total)
    }

    pub fn check_storage_needs_cleanup(&self) -> bool {
        let record_dir = self.config.read().unwrap().record_dir.clone();
        let Some(free_mb) = free_space_mb(&record_dir) else {
            return false;
        };
        free_mb < self.expected_hourly_bandwidth()
    }

    pub fn reduce_storage_consumption(&self) {
        let hourly_bw = self.expected_hourly_bandwidth();
        if hourly_bw <= 0.0 {
            return;
        }

        let rows: Vec<(String, String, f64, f64, f64, String)> = {
            let conn = self.db.lock();
            conn.prepare(
                "SELECT id, camera, start_time, end_time, segment_size, path
                 FROM recordings ORDER BY start_time ASC",
            )
            .and_then(|mut s| {
                Ok(s.query_map([], |r| {
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        r.get(3)?,
                        r.get(4)?,
                        r.get(5)?,
                    ))
                })?
                .flatten()
                .collect())
            })
            .unwrap_or_default()
        };

        let mut deleted_size = 0.0;
        let mut deleted_ids: Vec<String> = Vec::new();
        let mut cam_ranges: HashMap<String, (f64, f64)> = HashMap::new();

        for (id, camera, start_time, end_time, seg_size, path_str) in rows {
            if deleted_size > hourly_bw {
                break;
            }
            let p = PathBuf::from(&path_str);
            if !clear_and_unlink(&p, false) {
                continue;
            }
            deleted_size += seg_size;
            deleted_ids.push(id);
            cam_ranges
                .entry(camera)
                .and_modify(|(min_s, max_e)| {
                    *min_s = min_s.min(start_time);
                    *max_e = max_e.max(end_time);
                })
                .or_insert((start_time, end_time));
        }

        if deleted_size < hourly_bw {
            crate::error!(
                "Could not clear enough storage ({deleted_size:.1} MB < {hourly_bw:.1} MB/hr)"
            );
            self.retention_unmet.store(true, Ordering::Relaxed);
        } else {
            crate::info!(
                "Cleared {deleted_size:.1} MB of oldest recordings to relieve low storage"
            );
            self.retention_unmet.store(false, Ordering::Relaxed);
        }

        if deleted_ids.is_empty() {
            return;
        }

        let conn = self.db.lock();
        // Update Event.has_clip = 0 for overlapping events
        let mut event_ids: Vec<String> = Vec::new();
        for (cam, (min_start, max_end)) in cam_ranges {
            if let Ok(mut stmt) = conn.prepare(
                "SELECT id FROM event
                 WHERE camera = ?1 AND has_clip = 1 AND start_time < ?2 AND end_time > ?3",
            ) && let Ok(found) =
                stmt.query_map(params![cam, max_end, min_start], |r| r.get::<_, String>(0))
            {
                event_ids.extend(found.flatten());
            }
        }
        for chunk in event_ids.chunks(500) {
            let placeholders = vec!["?"; chunk.len()].join(",");
            let sql = format!("UPDATE event SET has_clip = 0 WHERE id IN ({placeholders})");
            let params_vec: Vec<&dyn rusqlite::ToSql> =
                chunk.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
            let _ = conn.execute(&sql, params_vec.as_slice());
        }

        for chunk in deleted_ids.chunks(500) {
            let placeholders = vec!["?"; chunk.len()].join(",");
            let sql = format!("DELETE FROM recordings WHERE id IN ({placeholders})");
            let params_vec: Vec<&dyn rusqlite::ToSql> =
                chunk.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
            let _ = conn.execute(&sql, params_vec.as_slice());
        }
    }
}

pub fn free_space_mb(path: &Path) -> Option<f64> {
    let c_path = CString::new(path.to_string_lossy().as_bytes()).ok()?;
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::statvfs(c_path.as_ptr(), &mut stat) };
    if rc != 0 {
        return None;
    }
    let bytes = (stat.f_bavail as f64) * (stat.f_frsize as f64);
    Some((bytes / 1_048_576.0 * 10.0).round() / 10.0)
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::CameraCoreConfig;

    #[test]
    fn calculates_bandwidth_clamps_and_reduces_storage_updating_events() {
        let dir = std::env::temp_dir().join(format!("frigate-storage-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let db = CoreDb::open_in_memory().unwrap();
        let mut cfg = CoreConfig {
            record_dir: dir.clone(),
            ..Default::default()
        };
        let mut cam = CameraCoreConfig::default();
        cam.record.enabled = true;
        cfg.cameras.insert("front".to_string(), cam);

        let f1 = dir.join("seg1.mp4");
        let f2 = dir.join("seg2.mp4");
        std::fs::write(&f1, b"abc").unwrap();
        std::fs::write(&f2, b"def").unwrap();

        {
            let conn = db.lock();
            // 10 MB over 10s = 1 MB/s = 3600 MB/hr
            conn.execute(
                "INSERT INTO recordings (id, camera, stream_type, path, start_time, end_time, duration, segment_size)
                 VALUES ('r1', 'front', 'main', ?1, 100.0, 110.0, 10.0, 10.0)",
                [f1.to_string_lossy()],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO recordings (id, camera, stream_type, path, start_time, end_time, duration, segment_size)
                 VALUES ('r2', 'front', 'main', ?1, 110.0, 120.0, 10.0, 4000.0)",
                [f2.to_string_lossy()],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO event (id, label, camera, start_time, end_time, zones, has_clip, has_snapshot, data)
                 VALUES ('e1', 'person', 'front', 102.0, 108.0, '[]', 1, 0, '{}')",
                [],
            )
            .unwrap();
        }

        let maint = StorageMaintainer::new(Arc::new(RwLock::new(cfg)), db.clone());
        maint.calculate_camera_bandwidth();
        // Avg bw = (1 + 400)/2 * 3600 = 721800 -> clamped to 10000.0
        assert_eq!(maint.expected_hourly_bandwidth(), 10_000.0);

        let usages = maint.calculate_camera_usages();
        assert_eq!(usages["front"]["usage"], json!(4010.0));
        assert_eq!(usages["front"]["bandwidth"], json!(10_000.0));

        maint.reduce_storage_consumption();
        assert!(maint.retention_unmet()); // 4010 < 10000
        assert!(!f1.exists());
        assert!(!f2.exists());

        let has_clip: bool = db
            .lock()
            .query_row("SELECT has_clip FROM event WHERE id = 'e1'", [], |r| {
                r.get(0)
            })
            .unwrap();
        assert!(!has_clip);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
