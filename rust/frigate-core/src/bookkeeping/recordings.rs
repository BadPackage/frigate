//! `RecordingMaintainer`: validates and moves cached `.mp4` segments from
//! `/tmp/cache` into `/media/frigate/recordings`, computes motion/object/dBFS
//! stats and 16x16 motion heatmaps, enforces `main`/`sub` retention, chains
//! segment start times, and inserts `recordings` rows.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use rusqlite::params;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::config::{CameraCoreConfig, CoreConfig};
use crate::db::{CoreDb, generate_frigate_id, now_unix_f64};
use crate::guard::StopSignal;

const MAX_SEGMENT_DURATION: f64 = 600.0;
const MAX_SEGMENTS_IN_CACHE: usize = 6;
const REPORT_GRACE_S: f64 = 10.0;
const STALE_RECORDINGS_INFO_TTL: f64 = 7200.0;
const SEGMENT_CHAIN_TOLERANCE_S: f64 = 1.0;
const SEGMENT_CHAIN_DRIFT_LIMIT_S: f64 = 0.5;
const MAX_SEGMENT_REPORTS: usize = 2000;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SegmentReport {
    pub name: String,
    #[serde(default = "default_main")]
    pub stream_type: String,
    pub start: f64,
    pub duration: f64,
    #[serde(default)]
    pub video_codec: Option<String>,
    #[serde(default)]
    pub audio_codec: Option<String>,
    #[serde(default)]
    pub audio_rate: Option<i64>,
    #[serde(default)]
    pub audio_duration: Option<f64>,
    #[serde(default)]
    pub keyframes: Option<Vec<i64>>,
}

fn default_main() -> String {
    "main".to_string()
}

/// Thread-safe bounded LRU store of `SEGMENT` reports pushed from `StreamServer`.
#[derive(Default)]
pub struct SegmentReportStore {
    inner: Mutex<SegmentReportLru>,
}

#[derive(Default)]
struct SegmentReportLru {
    map: HashMap<String, SegmentReport>,
    order: VecDeque<String>,
    has_ever_received: bool,
}

impl SegmentReportStore {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn push(&self, report: SegmentReport) {
        let mut guard = self.inner.lock().unwrap();
        guard.has_ever_received = true;
        let key = report.name.clone();
        if !guard.map.contains_key(&key) {
            guard.order.push_back(key.clone());
        }
        guard.map.insert(key, report);
        while guard.map.len() > MAX_SEGMENT_REPORTS {
            if let Some(oldest) = guard.order.pop_front() {
                guard.map.remove(&oldest);
            } else {
                break;
            }
        }
    }

    pub fn take(&self, basename: &str) -> Option<SegmentReport> {
        let mut guard = self.inner.lock().unwrap();
        let report = guard.map.remove(basename)?;
        if let Some(pos) = guard.order.iter().position(|k| k == basename) {
            guard.order.remove(pos);
        }
        Some(report)
    }

    pub fn is_active(&self) -> bool {
        self.inner.lock().unwrap().has_ever_received
    }
}

#[derive(Debug, Clone)]
struct ObjectFrameInfo {
    frame_time: f64,
    active_objects: i64,
    motion_boxes: Vec<[f64; 4]>,
    region_count: i64,
}

#[derive(Debug, Clone)]
struct AudioFrameInfo {
    frame_time: f64,
    dbfs: i64,
    audio_detections: i64,
}

#[derive(Debug, Clone)]
struct CachedSegmentMeta {
    start_time: f64,
    end_time: f64,
    duration: f64,
    faststart: bool,
    has_audio: Option<bool>,
    audio_rate: Option<i64>,
    audio_codec: Option<String>,
    video_codec: Option<String>,
    keyframes: Option<String>,
    audio_duration: Option<f64>,
}

#[derive(Debug, Clone)]
struct ReviewWindow {
    start_time: f64,
    end_time: Option<f64>,
    severity: String,
}

#[derive(Debug, Clone)]
pub struct RecordingRowInput {
    pub id: String,
    pub camera: String,
    pub stream_type: String,
    pub path: String,
    pub start_time: f64,
    pub end_time: f64,
    pub duration: f64,
    pub motion: i64,
    pub objects: i64,
    pub regions: i64,
    pub dbfs: i64,
    pub segment_size: f64,
    pub motion_heatmap: Option<String>,
    pub has_audio: Option<bool>,
    pub audio_rate: Option<i64>,
    pub audio_codec: Option<String>,
    pub video_codec: Option<String>,
    pub keyframes: Option<String>,
    pub audio_duration: Option<f64>,
}

/// Insert a batch of recording rows with per-row fallback on unique path conflicts.
pub fn insert_many_recordings(db: &CoreDb, rows: &[RecordingRowInput]) {
    if rows.is_empty() {
        return;
    }
    let mut conn = db.lock();
    let batch_res = (|| -> Result<(), rusqlite::Error> {
        let tx = conn.transaction()?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO recordings
                 (id, camera, stream_type, path, start_time, end_time, duration,
                  motion, objects, regions, dBFS, segment_size, motion_heatmap,
                  has_audio, audio_rate, audio_codec, video_codec, keyframes, audio_duration)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19)",
            )?;
            for r in rows {
                stmt.execute(params![
                    r.id,
                    r.camera,
                    r.stream_type,
                    r.path,
                    r.start_time,
                    r.end_time,
                    r.duration,
                    r.motion,
                    r.objects,
                    r.regions,
                    r.dbfs,
                    r.segment_size,
                    r.motion_heatmap,
                    r.has_audio,
                    r.audio_rate,
                    r.audio_codec,
                    r.video_codec,
                    r.keyframes,
                    r.audio_duration,
                ])?;
            }
        }
        tx.commit()
    })();

    if batch_res.is_ok() {
        return;
    }

    crate::warning!("Batch recording insert failed, inserting rows individually");
    for r in rows {
        if let Err(e) = conn.execute(
            "INSERT INTO recordings
             (id, camera, stream_type, path, start_time, end_time, duration,
              motion, objects, regions, dBFS, segment_size, motion_heatmap,
              has_audio, audio_rate, audio_codec, video_codec, keyframes, audio_duration)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19)",
            params![
                r.id,
                r.camera,
                r.stream_type,
                r.path,
                r.start_time,
                r.end_time,
                r.duration,
                r.motion,
                r.objects,
                r.regions,
                r.dbfs,
                r.segment_size,
                r.motion_heatmap,
                r.has_audio,
                r.audio_rate,
                r.audio_codec,
                r.video_codec,
                r.keyframes,
                r.audio_duration,
            ],
        ) {
            crate::warning!("Skipping recording that is already stored ({}): {e}", r.path);
        }
    }
}

/// Parse `{camera}@{YYYYmmddHHMMSS+zzzz}.mp4` or `{camera}@sub@{YYYYmmddHHMMSS+zzzz}.mp4`.
pub fn parse_cache_filename(filename: &str) -> Option<(String, String, f64)> {
    let stem = filename.strip_suffix(".mp4")?;
    if stem.starts_with("preview_") {
        return None;
    }
    let (prefix, ts_str) = stem.rsplit_once('@')?;
    let (camera, stream_type) = match prefix.strip_suffix("@sub") {
        Some(cam) => (cam.to_string(), "sub".to_string()),
        None => (prefix.to_string(), "main".to_string()),
    };
    if camera.is_empty() {
        return None;
    }
    let ts = parse_cache_timestamp(ts_str)?;
    Some((camera, stream_type, ts))
}

/// Parse `%Y%m%d%H%M%S%z` (e.g. `20260417150000+0000` or `-0500`) into UTC epoch seconds.
pub fn parse_cache_timestamp(s: &str) -> Option<f64> {
    if s.len() != 19 {
        return None;
    }
    let year: i32 = s[0..4].parse().ok()?;
    let mon: i32 = s[4..6].parse().ok()?;
    let day: i32 = s[6..8].parse().ok()?;
    let hour: i32 = s[8..10].parse().ok()?;
    let min: i32 = s[10..12].parse().ok()?;
    let sec: i32 = s[12..14].parse().ok()?;
    let sign = match &s[14..15] {
        "+" => 1i64,
        "-" => -1i64,
        _ => return None,
    };
    let tz_h: i64 = s[15..17].parse().ok()?;
    let tz_m: i64 = s[17..19].parse().ok()?;

    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    tm.tm_year = year - 1900;
    tm.tm_mon = mon - 1;
    tm.tm_mday = day;
    tm.tm_hour = hour;
    tm.tm_min = min;
    tm.tm_sec = sec;
    let local_as_utc = unsafe { libc::timegm(&mut tm) } as i64;
    let offset_secs = sign * (tz_h * 3600 + tz_m * 60);
    Some((local_as_utc - offset_secs) as f64)
}

fn format_utc_recording_path(
    record_dir: &Path,
    camera: &str,
    stream_type: &str,
    utc_ts: f64,
) -> PathBuf {
    let secs = utc_ts.floor() as libc::time_t;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    unsafe {
        libc::gmtime_r(&secs, &mut tm);
    }
    let dir_cam = if stream_type == "sub" {
        format!("{camera}@sub")
    } else {
        camera.to_string()
    };
    record_dir
        .join(format!(
            "{:04}-{:02}-{:02}",
            tm.tm_year + 1900,
            tm.tm_mon + 1,
            tm.tm_mday
        ))
        .join(format!("{:02}", tm.tm_hour))
        .join(dir_cam)
        .join(format!("{:02}.{:02}.mp4", tm.tm_min, tm.tm_sec))
}

fn format_iso_utc(ts: f64) -> String {
    let secs = ts.floor() as libc::time_t;
    let micros = ((ts - ts.floor()).max(0.0) * 1_000_000.0) as u32;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    unsafe {
        libc::gmtime_r(&secs, &mut tm);
    }
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}.{:06}Z",
        tm.tm_year + 1900,
        tm.tm_mon + 1,
        tm.tm_mday,
        tm.tm_hour,
        tm.tm_min,
        tm.tm_sec,
        micros
    )
}

/// Compute 16x16 sparse motion heatmap matching `frigate/record/maintainer.py`.
pub fn compute_motion_heatmap(boxes: &[[f64; 4]], width: u32, height: u32) -> Option<String> {
    if boxes.is_empty() || width == 0 || height == 0 {
        return None;
    }
    let w = width as f64;
    let h = height as f64;
    let mut grid = [0u16; 256];
    for b in boxes {
        let gx1 = (((b[0] / w) * 16.0).floor() as i32).clamp(0, 15) as usize;
        let gy1 = (((b[1] / h) * 16.0).floor() as i32).clamp(0, 15) as usize;
        let gx2 = (((b[2] / w) * 16.0).floor() as i32).clamp(0, 15) as usize;
        let gy2 = (((b[3] / h) * 16.0).floor() as i32).clamp(0, 15) as usize;
        for y in gy1..=gy2 {
            for x in gx1..=gx2 {
                let idx = y * 16 + x;
                grid[idx] = grid[idx].saturating_add(1).min(255);
            }
        }
    }
    let mut map = serde_json::Map::new();
    for (idx, val) in grid.iter().enumerate() {
        if *val > 0 {
            map.insert(idx.to_string(), json!(*val));
        }
    }
    if map.is_empty() {
        None
    } else {
        Some(Value::Object(map).to_string())
    }
}

pub fn should_discard_segment(
    mode: &str,
    motion_count: i64,
    active_objects: i64,
    avg_dbfs: i64,
) -> bool {
    match mode {
        "all" => false,
        "motion" => !(motion_count > 0 || avg_dbfs != 0 || active_objects > 0),
        "active_objects" => active_objects <= 0,
        _ => true,
    }
}

type RecordingPubSink = Box<dyn Fn(&str, Value) + Send>;
type GroupedSegments = BTreeMap<(String, String), Vec<(f64, PathBuf, String)>>;

struct ProbeResult {
    duration: f64,
    vcodec: Option<String>,
    acodec: Option<String>,
    arate: Option<i64>,
}

pub struct RecordingMaintainer {
    config: Arc<RwLock<CoreConfig>>,
    db: CoreDb,
    reports: Arc<SegmentReportStore>,
    object_info: HashMap<String, VecDeque<ObjectFrameInfo>>,
    audio_info: HashMap<String, VecDeque<AudioFrameInfo>>,
    end_time_cache: HashMap<PathBuf, CachedSegmentMeta>,
    last_segment_end: HashMap<(String, String), f64>,
    unexpected_files_logged: HashSet<String>,
    pub_sink: Option<RecordingPubSink>,
}

impl RecordingMaintainer {
    pub fn new(
        config: Arc<RwLock<CoreConfig>>,
        db: CoreDb,
        reports: Arc<SegmentReportStore>,
    ) -> Self {
        Self {
            config,
            db,
            reports,
            object_info: HashMap::new(),
            audio_info: HashMap::new(),
            end_time_cache: HashMap::new(),
            last_segment_end: HashMap::new(),
            unexpected_files_logged: HashSet::new(),
            pub_sink: None,
        }
    }

    pub fn set_pub_sink(&mut self, sink: impl Fn(&str, Value) + Send + 'static) {
        self.pub_sink = Some(Box::new(sink));
    }

    pub fn run(mut self, stop: StopSignal) {
        let (proxy_sub, proxy_pub) = {
            let cfg = self.config.read().unwrap();
            (cfg.ipc.proxy_sub.clone(), cfg.ipc.proxy_pub.clone())
        };

        let ctx = zmq::Context::new();
        let sub = ctx.socket(zmq::SUB).expect("recordings detection SUB");
        let _ = sub.set_linger(0);
        let _ = sub.set_rcvtimeo(0);
        let _ = sub.set_subscribe(b"detection/");
        let _ = sub.connect(&proxy_sub);

        let pub_rec = ctx.socket(zmq::PUB).expect("recordings PUB");
        let _ = pub_rec.set_linger(0);
        let _ = pub_rec.connect(&proxy_pub);
        let pub_arc = Arc::new(Mutex::new(pub_rec));
        let pub_clone = pub_arc.clone();
        self.set_pub_sink(move |sub_topic, payload| {
            let msg = format!("recordings/{sub_topic} {payload}");
            if let Ok(sock) = pub_clone.lock() {
                let _ = sock.send(&msg, 0);
            }
        });

        while !stop.is_stopped() {
            let tick_start = Instant::now();
            self.drain_detection_socket(&sub);
            self.move_files(false);

            let elapsed = tick_start.elapsed();
            let sleep_dur = Duration::from_secs(5).saturating_sub(elapsed);
            if stop.wait_timeout(sleep_dur) {
                break;
            }
        }

        // Shutdown flush: drain final frames and flush all cached segments without deferral
        self.drain_detection_socket(&sub);
        self.move_files(true);
    }

    fn drain_detection_socket(&mut self, sub: &zmq::Socket) {
        while let Ok(Ok(raw)) = sub.recv_string(zmq::DONTWAIT) {
            if let Some((topic, body)) = raw.split_once(' ')
                && let Ok(payload) = serde_json::from_str::<Value>(body)
            {
                self.ingest_detection(topic, &payload);
            }
        }
    }

    pub fn ingest_detection(&mut self, topic: &str, payload: &Value) {
        let sub_topic = topic.strip_prefix("detection/").unwrap_or(topic);
        let Some(arr) = payload.as_array() else {
            return;
        };
        let Some(camera) = arr.first().and_then(Value::as_str) else {
            return;
        };
        let record_enabled = self
            .config
            .read()
            .unwrap()
            .cameras
            .get(camera)
            .is_some_and(|c| c.record.enabled);
        if !record_enabled {
            return;
        }

        match sub_topic {
            "video" if arr.len() >= 6 => {
                let frame_time = arr[2].as_f64().unwrap_or(0.0);
                let active_objects = arr[3]
                    .as_array()
                    .map(|objs| {
                        objs.iter()
                            .filter(|o| {
                                !o.get("false_positive")
                                    .and_then(Value::as_bool)
                                    .unwrap_or(false)
                                    && o.get("motionless_count")
                                        .and_then(Value::as_i64)
                                        .unwrap_or(0)
                                        == 0
                            })
                            .count() as i64
                    })
                    .unwrap_or(0);
                let motion_boxes: Vec<[f64; 4]> = arr[4]
                    .as_array()
                    .map(|mbs| {
                        mbs.iter()
                            .filter_map(Value::as_array)
                            .filter(|a| a.len() >= 4)
                            .filter_map(|a| {
                                Some([
                                    a[0].as_f64()?,
                                    a[1].as_f64()?,
                                    a[2].as_f64()?,
                                    a[3].as_f64()?,
                                ])
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                let region_count = arr[5].as_array().map(|a| a.len() as i64).unwrap_or(0);

                self.object_info
                    .entry(camera.to_string())
                    .or_default()
                    .push_back(ObjectFrameInfo {
                        frame_time,
                        active_objects,
                        motion_boxes,
                        region_count,
                    });
            }
            "audio" if arr.len() >= 4 => {
                let frame_time = arr[1].as_f64().unwrap_or(0.0);
                let dbfs = arr[2].as_f64().unwrap_or(0.0).round() as i64;
                let audio_detections = arr[3].as_array().map(|a| a.len() as i64).unwrap_or(0);
                self.audio_info
                    .entry(camera.to_string())
                    .or_default()
                    .push_back(AudioFrameInfo {
                        frame_time,
                        dbfs,
                        audio_detections,
                    });
            }
            _ => {}
        }
    }

    fn emit_recording_signal(&self, sub_topic: &str, payload: Value) {
        if let Some(sink) = &self.pub_sink {
            sink(sub_topic, payload);
        }
    }

    pub fn move_files(&mut self, flushing: bool) {
        let cfg = self.config.read().unwrap().clone();
        let Ok(entries) = fs::read_dir(&cfg.cache_dir) else {
            return;
        };

        let mut grouped: GroupedSegments = BTreeMap::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(name) = path
                .file_name()
                .and_then(|s| s.to_str())
                .map(ToString::to_string)
            else {
                continue;
            };
            if !name.ends_with(".mp4") || name.starts_with("preview_") {
                continue;
            }
            match parse_cache_filename(&name) {
                Some((cam, st, ts)) => {
                    grouped.entry((cam, st)).or_default().push((ts, path, name));
                }
                None => {
                    if self.unexpected_files_logged.insert(name.clone()) {
                        crate::warning!("Skipping unexpected cache file: {name}");
                    }
                }
            }
        }

        // Publish recordings/latest for present and missing enabled streams
        for ((cam, st), list) in &mut grouped {
            list.sort_by(|a, b| a.0.total_cmp(&b.0));
            if let Some((latest_ts, latest_path, _)) = list.last() {
                self.emit_recording_signal(
                    "latest",
                    json!([cam, st, *latest_ts, latest_path.to_string_lossy()]),
                );
            }
        }
        for (cam, cam_cfg) in &cfg.cameras {
            if !cam_cfg.enabled || !cam_cfg.record.enabled {
                continue;
            }
            if !grouped.contains_key(&(cam.clone(), "main".to_string())) {
                self.emit_recording_signal(
                    "latest",
                    json!([cam, "main", Value::Null, Value::Null]),
                );
            }
            if cam_cfg.record_retention.sub.enabled
                && !grouped.contains_key(&(cam.clone(), "sub".to_string()))
            {
                self.emit_recording_signal("latest", json!([cam, "sub", Value::Null, Value::Null]));
            }
        }

        // Compute min_start per camera across both main and sub streams before popping frame info
        let mut min_start_per_camera: HashMap<String, f64> = HashMap::new();
        for ((cam, _), list) in &grouped {
            if let Some((first_ts, _, _)) = list.first() {
                min_start_per_camera
                    .entry(cam.clone())
                    .and_modify(|m| *m = m.min(*first_ts))
                    .or_insert(*first_ts);
            }
        }

        // Trim frame buffers older than min_start_per_camera
        for (cam, min_ts) in &min_start_per_camera {
            if let Some(q) = self.object_info.get_mut(cam) {
                while q.front().is_some_and(|f| f.frame_time < *min_ts) {
                    q.pop_front();
                }
            }
            if let Some(q) = self.audio_info.get_mut(cam) {
                while q.front().is_some_and(|f| f.frame_time < *min_ts) {
                    q.pop_front();
                }
            }
        }

        // Expire stale frame info for cameras without cached segments
        let stale_cutoff = now_unix_f64() - STALE_RECORDINGS_INFO_TTL;
        for (cam, q) in &mut self.object_info {
            if !min_start_per_camera.contains_key(cam) {
                while q.front().is_some_and(|f| f.frame_time < stale_cutoff) {
                    q.pop_front();
                }
            }
        }
        for (cam, q) in &mut self.audio_info {
            if !min_start_per_camera.contains_key(cam) {
                while q.front().is_some_and(|f| f.frame_time < stale_cutoff) {
                    q.pop_front();
                }
            }
        }

        // Fetch candidate reviews per camera once (shared across main & sub)
        let mut reviews_by_cam: HashMap<String, Vec<ReviewWindow>> = HashMap::new();
        for (cam, min_ts) in &min_start_per_camera {
            if let Some(cam_cfg) = cfg.cameras.get(cam) {
                let cutoff = *min_ts - cam_cfg.record_retention.event_post_capture();
                reviews_by_cam.insert(cam.clone(), self.query_reviews(cam, cutoff));
            }
        }

        let mut rows_to_insert: Vec<RecordingRowInput> = Vec::new();

        for ((cam, st), mut segments) in grouped {
            let Some(cam_cfg) = cfg.cameras.get(&cam) else {
                for (_, path, _) in segments {
                    self.drop_segment(&path);
                }
                continue;
            };

            let most_recent_frame_time = self
                .object_info
                .get(&cam)
                .and_then(|q| q.back())
                .map(|f| f.frame_time)
                .unwrap_or(0.0);

            // Cache overflow pruning
            let processed_count = segments
                .iter()
                .filter(|(ts, _, _)| *ts < most_recent_frame_time)
                .count();
            if processed_count > MAX_SEGMENTS_IN_CACHE {
                crate::warning!(
                    "Unable to keep up with recording segments in cache for {cam} ({st}). Keeping the {MAX_SEGMENTS_IN_CACHE} most recent segments."
                );
                let drop_n = segments.len().saturating_sub(MAX_SEGMENTS_IN_CACHE);
                for (_, path, _) in segments.drain(..drop_n) {
                    self.drop_segment(&path);
                }
            } else {
                let unprocessed_count = segments.len().saturating_sub(processed_count);
                if unprocessed_count > MAX_SEGMENTS_IN_CACHE {
                    crate::warning!(
                        "Too many unprocessed recording segments in cache for {cam} ({st}). Dropping oldest segments."
                    );
                    let drop_n = segments.len().saturating_sub(MAX_SEGMENTS_IN_CACHE);
                    for (_, path, _) in segments.drain(..drop_n) {
                        self.drop_segment(&path);
                    }
                }
            }

            if st == "main" {
                let oldest = if cam_cfg.record.enabled {
                    segments.first().map(|(ts, _, _)| *ts)
                } else {
                    None
                };
                self.emit_recording_signal("saved", json!([cam, "main", oldest, Value::Null]));
            }

            if !cam_cfg.record.enabled {
                for (_, path, _) in segments {
                    self.drop_segment(&path);
                }
                continue;
            }

            let reviews = reviews_by_cam.get(&cam).map(Vec::as_slice).unwrap_or(&[]);

            for (filename_ts, cache_path, basename) in segments {
                let Some(meta) = self.resolve_segment_meta(
                    &cam,
                    &st,
                    filename_ts,
                    &cache_path,
                    &basename,
                    flushing,
                ) else {
                    continue;
                };

                // Defer until detection catches up unless flushing at shutdown
                if !flushing && most_recent_frame_time < meta.end_time {
                    continue;
                }

                // Compute stats over [start_time, end_time]
                let (motion_count, active_objects, region_count, avg_dbfs, heatmap) =
                    self.compute_segment_stats(&cam, cam_cfg, meta.start_time, meta.end_time);

                // Evaluate retention
                let keep = self.evaluate_retention(
                    cam_cfg,
                    &st,
                    meta.start_time,
                    meta.end_time,
                    motion_count,
                    active_objects,
                    avg_dbfs,
                    reviews,
                );

                match keep {
                    RetentionDecision::Keep => {
                        if let Some(row) = self.move_segment(
                            &cfg.record_dir,
                            &cam,
                            &st,
                            filename_ts,
                            &cache_path,
                            &meta,
                            motion_count,
                            active_objects,
                            region_count,
                            avg_dbfs,
                            heatmap,
                        ) {
                            rows_to_insert.push(row);
                        }
                    }
                    RetentionDecision::DiscardNow => {
                        self.drop_segment(&cache_path);
                    }
                    RetentionDecision::Defer => {
                        let pre_cap = cam_cfg.record_retention.event_pre_capture();
                        if flushing || meta.end_time < most_recent_frame_time - pre_cap {
                            self.drop_segment(&cache_path);
                        }
                    }
                }
            }
        }

        if !rows_to_insert.is_empty() {
            insert_many_recordings(&self.db, &rows_to_insert);
        }
    }

    fn query_reviews(&self, camera: &str, min_end_time: f64) -> Vec<ReviewWindow> {
        let conn = self.db.lock();
        let Ok(mut stmt) = conn.prepare(
            "SELECT start_time, end_time, severity FROM reviewsegment
             WHERE camera = ?1 AND (end_time IS NULL OR end_time >= ?2)
             ORDER BY start_time ASC",
        ) else {
            return Vec::new();
        };
        let Ok(rows) = stmt.query_map(params![camera, min_end_time], |r| {
            Ok(ReviewWindow {
                start_time: r.get(0)?,
                end_time: r.get(1)?,
                severity: r.get(2)?,
            })
        }) else {
            return Vec::new();
        };
        rows.flatten().collect()
    }

    fn resolve_segment_meta(
        &mut self,
        camera: &str,
        stream_type: &str,
        filename_ts: f64,
        cache_path: &Path,
        basename: &str,
        flushing: bool,
    ) -> Option<CachedSegmentMeta> {
        if let Some(cached) = self.end_time_cache.get(cache_path) {
            return Some(cached.clone());
        }

        let report = self.reports.take(basename);
        if report.is_none() && !flushing && self.reports.is_active() {
            let age = fs::metadata(cache_path)
                .and_then(|m| m.modified())
                .ok()
                .and_then(|mt| SystemTime::now().duration_since(mt).ok())
                .map(|d| d.as_secs_f64())
                .unwrap_or(REPORT_GRACE_S);
            if age < REPORT_GRACE_S {
                return None;
            }
        }

        let (
            duration,
            measured_start,
            faststart,
            has_audio,
            audio_rate,
            audio_codec,
            video_codec,
            keyframes,
            audio_duration,
        ) = if let Some(r) = report {
            let kf = r.keyframes.as_ref().map(|k| json!(k).to_string());
            let has_aud = Some(r.audio_codec.is_some());
            (
                r.duration,
                Some(r.start),
                true,
                has_aud,
                r.audio_rate,
                r.audio_codec,
                r.video_codec,
                kf,
                r.audio_duration,
            )
        } else {
            let ffprobe_path = self.config.read().unwrap().ffprobe_path.clone();
            let Some(probed) = probe_video_ffprobe(cache_path, &ffprobe_path) else {
                self.emit_recording_signal(
                    "invalid",
                    json!([
                        camera,
                        stream_type,
                        filename_ts,
                        cache_path.to_string_lossy()
                    ]),
                );
                self.drop_segment(cache_path);
                return None;
            };
            let dur = probed.duration;
            let vcodec = probed.vcodec;
            let acodec = probed.acodec;
            let arate = probed.arate;
            let mtime = fs::metadata(cache_path)
                .and_then(|m| m.modified())
                .ok()
                .and_then(|mt| mt.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_secs_f64());
            let measured = mtime.and_then(|mt| {
                let cand = mt - dur;
                let delta = cand - filename_ts;
                if (0.0..SEGMENT_CHAIN_TOLERANCE_S).contains(&delta) {
                    Some(cand)
                } else {
                    None
                }
            });
            let has_aud = Some(acodec.is_some());
            (
                dur, measured, false, has_aud, arate, acodec, vcodec, None, None,
            )
        };

        if !(duration > 0.0 && duration < MAX_SEGMENT_DURATION) {
            self.emit_recording_signal(
                "invalid",
                json!([
                    camera,
                    stream_type,
                    filename_ts,
                    cache_path.to_string_lossy()
                ]),
            );
            self.drop_segment(cache_path);
            return None;
        }

        self.emit_recording_signal(
            "valid",
            json!([
                camera,
                stream_type,
                filename_ts,
                cache_path.to_string_lossy()
            ]),
        );

        let start_time =
            self.resolve_chained_start(camera, stream_type, filename_ts, measured_start, duration);
        let end_time = start_time + duration;

        let meta = CachedSegmentMeta {
            start_time,
            end_time,
            duration,
            faststart,
            has_audio,
            audio_rate,
            audio_codec,
            video_codec,
            keyframes,
            audio_duration,
        };
        self.end_time_cache
            .insert(cache_path.to_path_buf(), meta.clone());
        Some(meta)
    }

    fn resolve_chained_start(
        &mut self,
        camera: &str,
        stream_type: &str,
        filename_ts: f64,
        measured: Option<f64>,
        duration: f64,
    ) -> f64 {
        let key = (camera.to_string(), stream_type.to_string());
        let last_end = if let Some(&cached) = self.last_segment_end.get(&key) {
            cached
        } else {
            let db_max: f64 = self
                .db
                .lock()
                .query_row(
                    "SELECT COALESCE(MAX(end_time), 0.0) FROM recordings
                     WHERE camera = ?1 AND stream_type = ?2",
                    params![camera, stream_type],
                    |r| r.get(0),
                )
                .unwrap_or(0.0);
            self.last_segment_end.insert(key.clone(), db_max);
            db_max
        };

        let resolved = match measured {
            Some(m) => {
                if last_end > 0.0 && (last_end - m).abs() < SEGMENT_CHAIN_DRIFT_LIMIT_S {
                    last_end
                } else {
                    m
                }
            }
            None => {
                let delta = last_end - filename_ts;
                if last_end > 0.0 && (0.0..SEGMENT_CHAIN_TOLERANCE_S).contains(&delta) {
                    last_end
                } else {
                    filename_ts
                }
            }
        };

        self.last_segment_end.insert(key, resolved + duration);
        resolved
    }

    fn compute_segment_stats(
        &self,
        camera: &str,
        cam_cfg: &CameraCoreConfig,
        start_time: f64,
        end_time: f64,
    ) -> (i64, i64, i64, i64, Option<String>) {
        let mut motion_count = 0i64;
        let mut active_objects = 0i64;
        let mut region_count = 0i64;
        let mut all_motion_boxes: Vec<[f64; 4]> = Vec::new();

        if let Some(q) = self.object_info.get(camera) {
            for f in q {
                if f.frame_time >= start_time && f.frame_time <= end_time {
                    active_objects += f.active_objects;
                    motion_count += f.motion_boxes.len() as i64;
                    region_count += f.region_count;
                    all_motion_boxes.extend_from_slice(&f.motion_boxes);
                }
            }
        }

        let mut dbfs_sum = 0i64;
        let mut dbfs_cnt = 0i64;
        if let Some(q) = self.audio_info.get(camera) {
            for a in q {
                if a.frame_time >= start_time && a.frame_time <= end_time {
                    active_objects += a.audio_detections;
                    dbfs_sum += a.dbfs;
                    dbfs_cnt += 1;
                }
            }
        }
        let avg_dbfs = if dbfs_cnt == 0 {
            0
        } else {
            ((dbfs_sum as f64) / (dbfs_cnt as f64)).round() as i64
        };

        let heatmap = match (cam_cfg.detect.width, cam_cfg.detect.height) {
            (Some(w), Some(h)) => compute_motion_heatmap(&all_motion_boxes, w, h),
            _ => None,
        };

        (
            motion_count,
            active_objects,
            region_count,
            avg_dbfs,
            heatmap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_retention(
        &self,
        cam_cfg: &CameraCoreConfig,
        stream_type: &str,
        start_time: f64,
        end_time: f64,
        motion_count: i64,
        active_objects: i64,
        avg_dbfs: i64,
        reviews: &[ReviewWindow],
    ) -> RetentionDecision {
        let ret = &cam_cfg.record_retention;
        let (cont_days, mot_days, alert_mode, det_mode) = if stream_type == "sub" {
            (
                ret.sub.continuous_days,
                ret.sub.motion_days,
                ret.sub.alerts.mode.as_str(),
                ret.sub.detections.mode.as_str(),
            )
        } else {
            (
                ret.continuous_days,
                ret.motion_days,
                ret.alerts.mode.as_str(),
                ret.detections.mode.as_str(),
            )
        };

        if cont_days > 0.0 && !should_discard_segment("all", motion_count, active_objects, avg_dbfs)
        {
            return RetentionDecision::Keep;
        }
        if mot_days > 0.0
            && !should_discard_segment("motion", motion_count, active_objects, avg_dbfs)
        {
            return RetentionDecision::Keep;
        }

        let mut modes: Vec<&str> = Vec::new();
        let max_pre = ret.event_pre_capture();
        for rev in reviews {
            if rev.start_time - max_pre > end_time {
                break;
            }
            if rev.start_time - ret.pre_capture_for(&rev.severity) > end_time {
                continue;
            }
            let overlaps_end = match rev.end_time {
                None => true,
                Some(et) => et + ret.post_capture_for(&rev.severity) >= start_time,
            };
            if overlaps_end {
                let m = if rev.severity == "alert" {
                    alert_mode
                } else {
                    det_mode
                };
                if !modes.contains(&m) {
                    modes.push(m);
                }
            }
        }

        if !modes.is_empty() {
            if modes
                .iter()
                .any(|m| !should_discard_segment(m, motion_count, active_objects, avg_dbfs))
            {
                RetentionDecision::Keep
            } else {
                RetentionDecision::DiscardNow
            }
        } else {
            RetentionDecision::Defer
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn move_segment(
        &mut self,
        record_dir: &Path,
        camera: &str,
        stream_type: &str,
        filename_ts: f64,
        cache_path: &Path,
        meta: &CachedSegmentMeta,
        motion_count: i64,
        active_objects: i64,
        region_count: i64,
        avg_dbfs: i64,
        heatmap: Option<String>,
    ) -> Option<RecordingRowInput> {
        let dest = format_utc_recording_path(record_dir, camera, stream_type, filename_ts);
        if let Some(parent) = dest.parent() {
            if let Err(e) = fs::create_dir_all(parent) {
                crate::warning!("Failed creating recording dir {}: {e}", parent.display());
                return None;
            }
            // Align newly created date/hour/camera directory levels with the runtime user.
            let mut cur = Some(parent);
            while let Some(dir) = cur {
                if dir == record_dir {
                    break;
                }
                crate::ownership::chown_to_runtime(dir);
                cur = dir.parent();
            }
        }
        if dest.exists() {
            self.drop_segment(cache_path);
            return None;
        }

        if meta.faststart {
            let fname = dest
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("seg.mp4");
            let tmp = dest.with_file_name(format!(".{fname}"));
            if let Err(e) = fs::copy(cache_path, &tmp) {
                let _ = fs::remove_file(&tmp);
                crate::warning!("Failed copying segment to {}: {e}", tmp.display());
                return None;
            }
            if let Err(e) = fs::rename(&tmp, &dest) {
                let _ = fs::remove_file(&tmp);
                crate::warning!("Failed renaming segment to {}: {e}", dest.display());
                return None;
            }
            crate::ownership::chown_to_runtime(&dest);
        } else {
            let ffmpeg_path = self.config.read().unwrap().ffmpeg_path.clone();
            let status = Command::new(&ffmpeg_path)
                .args([
                    "-hide_banner",
                    "-y",
                    "-i",
                    &cache_path.to_string_lossy(),
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    "-metadata",
                    &format!("creation_time={}", format_iso_utc(meta.start_time)),
                    &dest.to_string_lossy(),
                ])
                .output();
            match status {
                Ok(out) if out.status.success() => {
                    crate::ownership::chown_to_runtime(&dest);
                }
                _ => {
                    let _ = fs::remove_file(&dest);
                    return None;
                }
            }
        }

        let size_bytes = fs::metadata(&dest).map(|m| m.len()).unwrap_or(0);
        let segment_size = ((size_bytes as f64 / 1_048_576.0) * 100.0).round() / 100.0;

        self.drop_segment(cache_path);

        Some(RecordingRowInput {
            id: generate_frigate_id(meta.start_time),
            camera: camera.to_string(),
            stream_type: stream_type.to_string(),
            path: dest.to_string_lossy().to_string(),
            start_time: meta.start_time,
            end_time: meta.end_time,
            duration: meta.duration,
            motion: motion_count,
            objects: active_objects,
            regions: region_count,
            dbfs: avg_dbfs,
            segment_size,
            motion_heatmap: heatmap,
            has_audio: meta.has_audio,
            audio_rate: meta.audio_rate,
            audio_codec: meta.audio_codec.clone(),
            video_codec: meta.video_codec.clone(),
            keyframes: meta.keyframes.clone(),
            audio_duration: meta.audio_duration,
        })
    }

    fn drop_segment(&mut self, cache_path: &Path) {
        let _ = fs::remove_file(cache_path);
        self.end_time_cache.remove(cache_path);
    }
}

enum RetentionDecision {
    Keep,
    DiscardNow,
    Defer,
}

fn probe_video_ffprobe(path: &Path, ffprobe_path: &str) -> Option<ProbeResult> {
    let out = Command::new(ffprobe_path)
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,codec_name,sample_rate",
            "-of",
            "json",
            &path.to_string_lossy(),
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let val: Value = serde_json::from_slice(&out.stdout).ok()?;
    let duration: f64 = val
        .get("format")
        .and_then(|f| f.get("duration"))
        .and_then(|d| {
            d.as_str()
                .and_then(|s| s.parse().ok())
                .or_else(|| d.as_f64())
        })?;

    let mut vcodec = None;
    let mut acodec = None;
    let mut arate = None;
    if let Some(streams) = val.get("streams").and_then(Value::as_array) {
        for s in streams {
            match s.get("codec_type").and_then(Value::as_str) {
                Some("video") if vcodec.is_none() => {
                    vcodec = s
                        .get("codec_name")
                        .and_then(Value::as_str)
                        .map(String::from);
                }
                Some("audio") if acodec.is_none() => {
                    acodec = s
                        .get("codec_name")
                        .and_then(Value::as_str)
                        .map(String::from);
                    arate = s.get("sample_rate").and_then(|r| {
                        r.as_str()
                            .and_then(|v| v.parse().ok())
                            .or_else(|| r.as_i64())
                    });
                }
                _ => {}
            }
        }
    }
    vcodec.as_ref()?;
    Some(ProbeResult {
        duration,
        vcodec,
        acodec,
        arate,
    })
}

#[cfg(test)]
mod tests {

    #[test]
    fn segment_reports_do_not_accumulate_after_take() {
        let store = SegmentReportStore::new();
        for i in 0..5000 {
            let name = format!("seg{i}.mp4");
            store.push(
                serde_json::from_value(
                    serde_json::json!({"name": name, "start": 0.0, "duration": 10.0}),
                )
                .unwrap(),
            );
            assert!(store.take(&name).is_some());
        }
        let guard = store.inner.lock().unwrap();
        assert!(guard.map.is_empty());
        assert!(guard.order.is_empty());
    }
    use super::*;

    #[test]
    fn parses_main_and_sub_cache_filenames() {
        let (cam, st, ts) = parse_cache_filename("front_door@20260417150000+0000.mp4").unwrap();
        assert_eq!(cam, "front_door");
        assert_eq!(st, "main");
        assert_eq!(ts, 1_776_438_000.0);

        let (cam2, st2, ts2) =
            parse_cache_filename("front_door@sub@20260417150000+0000.mp4").unwrap();
        assert_eq!(cam2, "front_door");
        assert_eq!(st2, "sub");
        assert_eq!(ts2, 1_776_438_000.0);

        assert!(parse_cache_filename("preview_front_123.mp4").is_none());
    }

    #[test]
    fn moves_faststart_reported_segment_and_chains_starts() {
        let dir = std::env::temp_dir().join(format!("frigate-rec-maint-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let cache = dir.join("cache");
        let rec = dir.join("recordings");
        fs::create_dir_all(&cache).unwrap();

        let db = CoreDb::open_in_memory().unwrap();
        let reports = SegmentReportStore::new();

        let mut cfg = CoreConfig {
            cache_dir: cache.clone(),
            record_dir: rec.clone(),
            ..Default::default()
        };
        let mut cam = CameraCoreConfig::default();
        cam.record.enabled = true;
        cam.detect.width = Some(160);
        cam.detect.height = Some(160);
        cam.record_retention.continuous_days = 1.0;
        cfg.cameras.insert("front".to_string(), cam);

        let name1 = "front@20260417150000+0000.mp4";
        let name2 = "front@20260417150010+0000.mp4";
        fs::write(cache.join(name1), vec![0u8; 4096]).unwrap();
        fs::write(cache.join(name2), vec![0u8; 4096]).unwrap();

        reports.push(SegmentReport {
            name: name1.to_string(),
            stream_type: "main".to_string(),
            start: 1_776_438_000.2,
            duration: 10.0,
            video_codec: Some("h264".to_string()),
            audio_codec: Some("aac".to_string()),
            audio_rate: Some(16000),
            audio_duration: Some(9.95),
            keyframes: Some(vec![0, 5000]),
        });
        // Within 0.5s drift of 1_776_438_010.2 -> should snap to 1_776_438_010.2!
        reports.push(SegmentReport {
            name: name2.to_string(),
            stream_type: "main".to_string(),
            start: 1_776_438_010.3,
            duration: 10.0,
            video_codec: Some("h264".to_string()),
            audio_codec: None,
            audio_rate: None,
            audio_duration: None,
            keyframes: Some(vec![0]),
        });

        let mut maint = RecordingMaintainer::new(Arc::new(RwLock::new(cfg)), db.clone(), reports);
        maint.ingest_detection(
            "detection/video",
            &json!(["front", "", 1_776_438_005.0, [], [[10, 10, 20, 20]], []]),
        );
        maint.move_files(true);

        let rows: Vec<(f64, f64, i64, Option<String>)> = db
            .lock()
            .prepare(
                "SELECT start_time, end_time, motion, motion_heatmap FROM recordings ORDER BY start_time ASC",
            )
            .unwrap()
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(rows.len(), 2);
        assert!((rows[0].0 - 1_776_438_000.2).abs() < 1e-6);
        assert!((rows[1].0 - 1_776_438_010.2).abs() < 1e-6); // Chained seamlessly!
        assert_eq!(rows[0].2, 1);
        assert!(rows[0].3.is_some());

        assert!(rec.join("2026-04-17/15/front/00.00.mp4").exists());
        assert!(rec.join("2026-04-17/15/front/00.10.mp4").exists());

        let _ = fs::remove_dir_all(&dir);
    }
}
