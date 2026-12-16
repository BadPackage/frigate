//! `StatsEmitter`: collects system, process, storage, SHM, GPU, detector,
//! stream, and embeddings stats every 15s into an 80-point ring buffer and
//! publishes `"stats"` to MQTT/WebSocket every `mqtt.stats_interval` seconds.

use std::collections::{HashMap, VecDeque};
use std::ffi::CString;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use memmap2::Mmap;
use serde_json::{Map, Value, json};

use crate::bookkeeping::storage::StorageMaintainer;
use crate::config::CoreConfig;
use crate::db::now_unix_f64;
use crate::dispatcher::CoreDispatcher;
use crate::guard::StopSignal;

const FREQUENCY_STATS_POINTS_SECS: u64 = 15;
const MAX_STATS_POINTS: usize = 80;
const VERSION_REFRESH_SECS: u64 = 86_400;
const HARDWARE_ERROR_COOLDOWN_SECS: u64 = 3600;

#[derive(Debug, Default, Clone)]
pub struct GenAiStatsCache {
    pub review_description_speed: f64,
    pub review_description_dps: f64,
    pub object_description_speed: f64,
    pub object_description_dps: f64,
}

#[derive(Default)]
struct ProcCpuSample {
    total_jiffies: u64,
    sampled_at: Option<Instant>,
}

struct StatsInner {
    latest: Value,
    history: VecDeque<Value>,
    latest_version: String,
    last_version_check: Option<Instant>,
    nvidia_cooldown_until: Option<Instant>,
    amd_cooldown_until: Option<Instant>,
    proc_samples: HashMap<u32, ProcCpuSample>,
    prev_sys_cpu: Option<(u64, u64)>, // (busy, total)
    reconnect_history: HashMap<String, VecDeque<(Instant, u64)>>,
    stall_history: HashMap<String, VecDeque<Instant>>,
    genai: GenAiStatsCache,
}

pub struct StatsEmitter {
    config: Arc<RwLock<CoreConfig>>,
    dispatcher: Arc<CoreDispatcher>,
    storage: Arc<StorageMaintainer>,
    started_at: Instant,
    inner: Mutex<StatsInner>,
}

impl StatsEmitter {
    pub fn new(
        config: Arc<RwLock<CoreConfig>>,
        dispatcher: Arc<CoreDispatcher>,
        storage: Arc<StorageMaintainer>,
    ) -> Arc<Self> {
        let initial_version = if config.read().unwrap().telemetry.version_check {
            "unknown".to_string()
        } else {
            "disabled".to_string()
        };
        let emitter = Arc::new(Self {
            config,
            dispatcher,
            storage,
            started_at: Instant::now(),
            inner: Mutex::new(StatsInner {
                latest: json!({}),
                history: VecDeque::with_capacity(MAX_STATS_POINTS),
                latest_version: initial_version,
                last_version_check: None,
                nvidia_cooldown_until: None,
                amd_cooldown_until: None,
                proc_samples: HashMap::new(),
                prev_sys_cpu: None,
                reconnect_history: HashMap::new(),
                stall_history: HashMap::new(),
                genai: GenAiStatsCache::default(),
            }),
        });
        let snap = emitter.collect_snapshot();
        emitter.inner.lock().unwrap().latest = snap;
        emitter
    }

    pub fn update_genai_stats(&self, stats: GenAiStatsCache) {
        self.inner.lock().unwrap().genai = stats;
    }

    pub fn get_latest_stats(&self) -> Value {
        let guard = self.inner.lock().unwrap();
        if guard.latest.as_object().is_some_and(|m| !m.is_empty()) {
            return guard.latest.clone();
        }
        drop(guard);
        self.collect_snapshot()
    }

    /// Filter history snapshots by optional comma-separated dot-notation keys,
    /// matching `StatsEmitter.get_stats_history(keys)`.
    pub fn get_stats_history(&self, keys: Option<&[String]>) -> Vec<Value> {
        let guard = self.inner.lock().unwrap();
        let Some(keys) = keys.filter(|k| !k.is_empty()) else {
            return guard.history.iter().cloned().collect();
        };
        guard
            .history
            .iter()
            .map(|snap| filter_snapshot_keys(snap, keys))
            .collect()
    }

    pub fn run(self: Arc<Self>, stop: StopSignal) {
        // Initial 10s delay before version check & loop (matches Python StatsEmitter)
        if stop.wait_timeout(Duration::from_secs(10)) {
            return;
        }
        self.maybe_refresh_latest_version();

        let mut counter: u64 = 0;
        loop {
            self.maybe_refresh_latest_version();
            let snap = self.collect_snapshot();
            {
                let mut guard = self.inner.lock().unwrap();
                guard.latest = snap.clone();
                if guard.history.len() >= MAX_STATS_POINTS {
                    guard.history.pop_front();
                }
                guard.history.push_back(snap.clone());
            }

            let stats_interval = self.config.read().unwrap().mqtt.stats_interval.max(15);
            let every_n = (stats_interval / FREQUENCY_STATS_POINTS_SECS).max(1);
            if counter.is_multiple_of(every_n) {
                self.dispatcher.publish(
                    "stats",
                    Value::String(snap.to_string()),
                    false,
                    false,
                    false,
                );
            }
            counter = counter.wrapping_add(1);

            if stop.wait_timeout(Duration::from_secs(FREQUENCY_STATS_POINTS_SECS)) {
                break;
            }
        }
    }

    fn maybe_refresh_latest_version(&self) {
        let enabled = self.config.read().unwrap().telemetry.version_check;
        if !enabled {
            self.inner.lock().unwrap().latest_version = "disabled".to_string();
            return;
        }
        let due = {
            let guard = self.inner.lock().unwrap();
            guard
                .last_version_check
                .is_none_or(|t| t.elapsed().as_secs() >= VERSION_REFRESH_SECS)
        };
        if !due {
            return;
        }
        self.inner.lock().unwrap().last_version_check = Some(Instant::now());

        let agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(10)))
            .build()
            .new_agent();
        if let Ok(mut resp) = agent
            .get("https://api.github.com/repos/blakeblackshear/frigate/releases/latest")
            .header("User-Agent", "Frigate-NVR")
            .call()
            && let Ok(text) = resp.body_mut().read_to_string()
            && let Ok(val) = serde_json::from_str::<Value>(&text)
            && let Some(tag) = val.get("tag_name").and_then(Value::as_str)
        {
            let cleaned = tag.strip_prefix('v').unwrap_or(tag).to_string();
            self.inner.lock().unwrap().latest_version = cleaned;
        }
    }

    pub fn collect_snapshot(&self) -> Value {
        let cfg = self.config.read().unwrap().clone();
        let now_wall = now_unix_f64();
        let now_mono = read_monotonic_secs();

        // Read SHM files published by frigate-stream and frigate-detector
        let stream_json: Option<Value> = fs::read_to_string("/dev/shm/frigate_stream.json")
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok());
        let det_cams_json: Option<Value> =
            fs::read_to_string("/dev/shm/frigate_detector_cameras.json")
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok());
        let emb_json: Option<Value> =
            fs::read_to_string("/dev/shm/frigate_detector_embeddings.json")
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok());

        let stream_pid = stream_json
            .as_ref()
            .and_then(|v| v.get("pid").and_then(Value::as_u64));
        let det_pid = det_cams_json
            .as_ref()
            .and_then(|v| v.get("pid").and_then(Value::as_u64));

        // Collect /proc CPU/mem stats
        let (cpu_usages, stream_server_proc) = {
            let mut guard = self.inner.lock().unwrap();
            collect_proc_stats(&mut guard)
        };

        // Cameras section
        let mut cameras_out = Map::new();
        let mut total_cam_fps = 0.0;
        let mut total_proc_fps = 0.0;
        let mut total_skip_fps = 0.0;
        let mut total_drop_fps = 0.0;
        let mut total_det_fps = 0.0;

        {
            let mut guard = self.inner.lock().unwrap();
            let one_hour_ago = Instant::now()
                .checked_sub(Duration::from_secs(3600))
                .unwrap_or_else(Instant::now);

            for (cam_name, cam_cfg) in &cfg.cameras {
                let s_cam = stream_json
                    .as_ref()
                    .and_then(|v| v.get("cameras"))
                    .and_then(|c| c.get(cam_name));
                let s_stream = stream_json
                    .as_ref()
                    .and_then(|v| v.get("streams"))
                    .and_then(|c| c.get(cam_name));
                let d_cam = det_cams_json
                    .as_ref()
                    .and_then(|v| v.get("cameras"))
                    .and_then(|c| c.get(cam_name));

                let detect_online = s_cam
                    .and_then(|c| c.get("detect_online").and_then(Value::as_bool))
                    .unwrap_or(false);
                let last_frame = s_cam
                    .and_then(|c| c.get("last_frame").and_then(Value::as_f64))
                    .unwrap_or(0.0);
                let raw_cam_fps = s_cam
                    .and_then(|c| c.get("camera_fps").and_then(Value::as_f64))
                    .unwrap_or(0.0);
                let camera_fps =
                    if detect_online && (last_frame == 0.0 || now_wall - last_frame <= 20.0) {
                        round1(raw_cam_fps)
                    } else {
                        0.0
                    };
                let skipped_fps = round1(
                    s_cam
                        .and_then(|c| c.get("skipped_fps").and_then(Value::as_f64))
                        .unwrap_or(0.0),
                );
                let process_fps = round1(
                    d_cam
                        .and_then(|c| c.get("process_fps").and_then(Value::as_f64))
                        .unwrap_or(0.0),
                );
                let detection_fps = round1(
                    d_cam
                        .and_then(|c| c.get("detection_fps").and_then(Value::as_f64))
                        .unwrap_or(0.0),
                );
                let dropped_fps = round1(
                    d_cam
                        .and_then(|c| c.get("dropped_fps").and_then(Value::as_f64))
                        .unwrap_or(0.0),
                );
                let skipped_pct = if cam_cfg.enabled && camera_fps > 0.0 {
                    round1(skipped_fps / camera_fps * 100.0)
                } else {
                    0.0
                };
                let dropped_pct = if cam_cfg.enabled && camera_fps > 0.0 {
                    round1(dropped_fps / camera_fps * 100.0)
                } else {
                    0.0
                };

                // Track reconnects & stalls over rolling 1h window
                let cur_reconnects = s_stream
                    .and_then(|s| s.get("reconnects").and_then(Value::as_u64))
                    .unwrap_or(0);
                let rec_q = guard.reconnect_history.entry(cam_name.clone()).or_default();
                rec_q.push_back((Instant::now(), cur_reconnects));
                while rec_q.front().is_some_and(|(t, _)| *t < one_hour_ago) {
                    rec_q.pop_front();
                }
                let reconnects_last_hour = rec_q
                    .front()
                    .map(|(_, first)| cur_reconnects.saturating_sub(*first))
                    .unwrap_or(0);

                let det_frame = d_cam
                    .and_then(|c| c.get("detection_frame").and_then(Value::as_f64))
                    .unwrap_or(0.0);
                let stall_q = guard.stall_history.entry(cam_name.clone()).or_default();
                if det_frame > 0.0 {
                    let threshold = (2.0 / camera_fps.max(0.1)).max(2.0);
                    if now_wall - det_frame > threshold {
                        stall_q.push_back(Instant::now());
                    }
                }
                while stall_q.front().is_some_and(|t| *t < one_hour_ago) {
                    stall_q.pop_front();
                }
                let stalls_last_hour = stall_q.len() as u64;

                let expected_fps = cam_cfg.detect.fps;
                let quality = classify_connection_quality(
                    camera_fps,
                    expected_fps as f64,
                    reconnects_last_hour,
                    stalls_last_hour,
                );

                let ffmpeg_cpu = s_cam
                    .and_then(|c| c.get("cpu").and_then(Value::as_f64))
                    .map(|v| format!("{:.1}", round1(v)));
                let detect_cpu = d_cam
                    .and_then(|c| c.get("cpu").and_then(Value::as_f64))
                    .map(|v| format!("{:.1}", round1(v)));

                total_cam_fps += camera_fps;
                total_proc_fps += process_fps;
                total_skip_fps += skipped_fps;
                total_drop_fps += dropped_fps;
                total_det_fps += detection_fps;

                cameras_out.insert(
                    cam_name.clone(),
                    json!({
                        "camera_fps": camera_fps,
                        "process_fps": process_fps,
                        "skipped_fps": skipped_fps,
                        "skipped_pct": skipped_pct,
                        "dropped_fps": dropped_fps,
                        "dropped_pct": dropped_pct,
                        "detection_fps": detection_fps,
                        "detection_enabled": cam_cfg.detect_enabled,
                        "pid": det_pid,
                        "detect_cpu": detect_cpu,
                        "capture_pid": Value::Null,
                        "ffmpeg_pid": stream_pid,
                        "ffmpeg_cpu": ffmpeg_cpu,
                        "audio_rms": round1(s_cam.and_then(|c| c.get("audio_rms").and_then(Value::as_f64)).unwrap_or(0.0)),
                        "audio_dBFS": round1(s_cam.and_then(|c| c.get("audio_dBFS").and_then(Value::as_f64)).unwrap_or(0.0)),
                        "connection_quality": quality,
                        "expected_fps": expected_fps,
                        "reconnects_last_hour": reconnects_last_hour,
                        "stalls_last_hour": stalls_last_hour,
                        "capture_cpu": Value::Null,
                    }),
                );
            }
        }

        // Detectors section (from /dev/shm/frigate_detector_<idx>)
        let mut detectors_out = Map::new();
        for det in &cfg.detectors {
            let (det_start, inf_ms) = read_detector_shm(det.index, now_wall, now_mono);
            let pid_str = det_pid.map(|p| p.to_string());
            let det_cpu = pid_str
                .as_deref()
                .and_then(|p| cpu_usages.get(p))
                .and_then(|u| u.get("cpu").cloned());
            let det_mem = pid_str
                .as_deref()
                .and_then(|p| cpu_usages.get(p))
                .and_then(|u| u.get("mem").cloned());
            detectors_out.insert(
                det.name.clone(),
                json!({
                    "inference_speed": inf_ms,
                    "detection_start": det_start,
                    "pid": det_pid,
                    "cpu": det_cpu,
                    "mem": det_mem,
                }),
            );
        }

        // Embeddings section
        let genai = self.inner.lock().unwrap().genai.clone();
        let embeddings_out = build_embeddings_stats(&cfg, emb_json.as_ref(), &genai);

        // GPU usages (with 1h error cooldown)
        let gpu_usages = {
            let mut guard = self.inner.lock().unwrap();
            collect_gpu_stats(&cfg, &mut guard)
        };

        // Service section (storage, SHM requirements, version, uptime)
        let storage_out = collect_storage_stats(&cfg);
        let latest_version = self.inner.lock().unwrap().latest_version.clone();

        let mut root = Map::new();
        root.insert("cameras".to_string(), Value::Object(cameras_out));
        root.insert("detectors".to_string(), Value::Object(detectors_out));
        root.insert("camera_fps".to_string(), json!(round1(total_cam_fps)));
        root.insert("process_fps".to_string(), json!(round1(total_proc_fps)));
        root.insert("skipped_fps".to_string(), json!(round1(total_skip_fps)));
        root.insert("dropped_fps".to_string(), json!(round1(total_drop_fps)));
        root.insert("detection_fps".to_string(), json!(round1(total_det_fps)));
        if !embeddings_out.is_empty() {
            root.insert("embeddings".to_string(), Value::Object(embeddings_out));
        }
        if !gpu_usages.is_empty() {
            root.insert("gpu_usages".to_string(), Value::Object(gpu_usages));
        }
        if !cpu_usages.is_empty() {
            root.insert("cpu_usages".to_string(), Value::Object(cpu_usages));
        }
        root.insert(
            "service".to_string(),
            json!({
                "uptime": self.started_at.elapsed().as_secs(),
                "version": cfg.version,
                "latest_version": latest_version,
                "storage": storage_out,
                "last_updated": now_wall as i64,
                "retention_unmet": self.storage.retention_unmet(),
            }),
        );
        if let Some(ss) = stream_server_proc {
            root.insert("processes".to_string(), json!({"stream_server": ss}));
        }

        Value::Object(root)
    }
}

fn read_monotonic_secs() -> f64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe {
        libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts);
    }
    ts.tv_sec as f64 + (ts.tv_nsec as f64) / 1e9
}

fn read_detector_shm(index: usize, now_wall: f64, now_mono: f64) -> (f64, f64) {
    let path = format!("/dev/shm/frigate_detector_{index}");
    let Ok(file) = fs::File::open(&path) else {
        return (0.0, 0.0);
    };
    let Ok(mmap) = (unsafe { Mmap::map(&file) }) else {
        return (0.0, 0.0);
    };
    if mmap.len() < 16 {
        return (0.0, 0.0);
    }
    let mono_start = f64::from_le_bytes(mmap[0..8].try_into().unwrap());
    let avg_secs = f64::from_le_bytes(mmap[8..16].try_into().unwrap());
    let det_start = if mono_start > 0.0 {
        (now_wall - (now_mono - mono_start)).max(0.0)
    } else {
        0.0
    };
    let inf_ms = ((avg_secs * 1000.0) * 100.0).round() / 100.0;
    (det_start, inf_ms)
}

fn classify_connection_quality(
    current_fps: f64,
    expected_fps: f64,
    reconnects: u64,
    stalls: u64,
) -> &'static str {
    if current_fps < 0.1 {
        return "unusable";
    }
    if reconnects == 0 && current_fps >= 0.9 * expected_fps && stalls < 5 {
        return "excellent";
    }
    if reconnects <= 2 && current_fps >= 0.6 * expected_fps {
        return "fair";
    }
    if reconnects > 10 || current_fps < 1.0 || stalls > 100 {
        return "unusable";
    }
    "poor"
}

fn build_embeddings_stats(
    cfg: &CoreConfig,
    emb: Option<&Value>,
    genai: &GenAiStatsCache,
) -> Map<String, Value> {
    let mut out = Map::new();
    if let Some(e) = emb {
        let get_f = |k: &str| e.get(k).and_then(Value::as_f64).unwrap_or(0.0);
        if cfg.semantic_search_enabled {
            out.insert(
                "image_embedding_speed".to_string(),
                json!(round2(get_f("image_embedding_speed") * 1000.0)),
            );
            out.insert(
                "image_embedding".to_string(),
                json!(round2(get_f("image_embedding"))),
            );
            out.insert(
                "text_embedding_speed".to_string(),
                json!(round2(get_f("text_embedding_speed") * 1000.0)),
            );
            out.insert(
                "text_embedding".to_string(),
                json!(round2(get_f("text_embedding"))),
            );
        }
        if cfg.face_recognition_enabled {
            out.insert(
                "face_recognition_speed".to_string(),
                json!(round2(get_f("face_recognition_speed") * 1000.0)),
            );
            out.insert(
                "face_recognition".to_string(),
                json!(round2(get_f("face_recognition"))),
            );
        }
        if cfg.lpr_enabled {
            out.insert(
                "plate_recognition_speed".to_string(),
                json!(round2(get_f("plate_recognition_speed") * 1000.0)),
            );
            out.insert(
                "plate_recognition".to_string(),
                json!(round2(get_f("plate_recognition"))),
            );
            if cfg.lpr_dedicated {
                out.insert(
                    "yolov9_plate_detection_speed".to_string(),
                    json!(round2(get_f("yolov9_plate_detection_speed") * 1000.0)),
                );
                out.insert(
                    "yolov9_plate_detection".to_string(),
                    json!(round2(get_f("yolov9_plate_detection"))),
                );
            }
        }
        if let Some(devices) = e.get("devices").filter(|v| v.is_object()) {
            out.insert("devices".to_string(), devices.clone());
        }
    }
    if genai.review_description_speed > 0.0 || genai.review_description_dps > 0.0 {
        out.insert(
            "review_description_speed".to_string(),
            json!(round2(genai.review_description_speed * 1000.0)),
        );
        out.insert(
            "review_description_events_per_second".to_string(),
            json!(round2(genai.review_description_dps)),
        );
    }
    if genai.object_description_speed > 0.0 || genai.object_description_dps > 0.0 {
        out.insert(
            "object_description_speed".to_string(),
            json!(round2(genai.object_description_speed * 1000.0)),
        );
        out.insert(
            "object_description_events_per_second".to_string(),
            json!(round2(genai.object_description_dps)),
        );
    }
    out
}

fn collect_storage_stats(cfg: &CoreConfig) -> Value {
    let mut out = Map::new();
    let mounts = [
        cfg.record_dir.clone(),
        cfg.clips_dir.clone(),
        cfg.cache_dir.clone(),
        std::path::PathBuf::from("/dev/shm"),
    ];
    let mount_types = read_mount_types();

    for path in mounts {
        let key = path.to_string_lossy().to_string();
        if let Some((total, used, free)) = statvfs_mb(&path) {
            let mtype = find_mount_type(&key, &mount_types);
            let mut entry = Map::new();
            entry.insert("total".to_string(), json!(total));
            entry.insert("used".to_string(), json!(used));
            entry.insert("free".to_string(), json!(free));
            entry.insert("mount_type".to_string(), json!(mtype));

            if key == "/dev/shm" {
                let (avail, cam_frame_mb, frame_cnt, min_shm) =
                    calculate_shm_requirements(cfg, total);
                entry.insert("available".to_string(), json!(avail));
                entry.insert("camera_frame_size".to_string(), json!(cam_frame_mb));
                entry.insert("shm_frame_count".to_string(), json!(frame_cnt));
                entry.insert("min_shm".to_string(), json!(min_shm));
            }
            out.insert(key, Value::Object(entry));
        }
    }
    Value::Object(out)
}

pub fn calculate_shm_requirements(cfg: &CoreConfig, total_mb: f64) -> (f64, f64, i64, i64) {
    let min_req_shm = 50.0 + if cfg.birdseye_restream { 8.0 } else { 0.0 };
    let mut cam_total = 0.0;
    for cam in cfg.cameras.values() {
        if !cam.enabled_in_config {
            continue;
        }
        if let (Some(w), Some(h)) = (cam.detect.width, cam.detect.height) {
            cam_total += round1(((w as f64) * (h as f64) * 1.5 + 270_480.0) / 1_048_576.0);
        }
    }
    cam_total += 2.0 * round1((1280.0 * 720.0 * 1.5 + 270_480.0) / 1_048_576.0);
    cam_total = round1(cam_total);
    let available = round1((total_mb - min_req_shm).max(0.0));
    let max_frames: i64 = std::env::var("SHM_MAX_FRAMES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(50);
    let frame_count = if cam_total > 0.0 {
        ((available / cam_total) as i64).min(max_frames)
    } else {
        max_frames
    };
    let min_shm = (min_req_shm + cam_total * 20.0).round() as i64;
    (available, cam_total, frame_count, min_shm)
}

fn statvfs_mb(path: &Path) -> Option<(f64, f64, f64)> {
    let c_path = CString::new(path.to_string_lossy().as_bytes()).ok()?;
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(c_path.as_ptr(), &mut st) } != 0 {
        return None;
    }
    let fr = st.f_frsize as f64;
    let total = round1((st.f_blocks as f64) * fr / 1_048_576.0);
    let free = round1((st.f_bavail as f64) * fr / 1_048_576.0);
    let used = round1(((st.f_blocks.saturating_sub(st.f_bfree)) as f64) * fr / 1_048_576.0);
    Some((total, used, free))
}

fn read_mount_types() -> Vec<(String, String)> {
    let Ok(raw) = fs::read_to_string("/proc/mounts") else {
        return Vec::new();
    };
    let mut mounts: Vec<(String, String)> = raw
        .lines()
        .filter_map(|line| {
            let mut it = line.split_whitespace();
            let _dev = it.next()?;
            let mp = it.next()?;
            let fstype = it.next()?;
            Some((mp.to_string(), fstype.to_string()))
        })
        .collect();
    mounts.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
    mounts
}

fn find_mount_type(path: &str, mounts: &[(String, String)]) -> String {
    for (mp, fstype) in mounts {
        if path == mp || (mp == "/" || path.starts_with(&format!("{mp}/"))) {
            return fstype.clone();
        }
    }
    "unknown".to_string()
}

fn collect_proc_stats(inner: &mut StatsInner) -> (Map<String, Value>, Option<Value>) {
    let mut usages = Map::new();
    let mut stream_server: Option<Value> = None;

    let sys_cpu_pct = read_system_cpu_pct(&mut inner.prev_sys_cpu);
    let (mem_total_kb, mem_used_pct) = read_system_memory();
    usages.insert(
        "frigate.full_system".to_string(),
        json!({
            "cpu": format!("{:.1}", round1(sys_cpu_pct)),
            "mem": format!("{:.1}", round1(mem_used_pct)),
        }),
    );

    let uptime_secs = fs::read_to_string("/proc/uptime")
        .ok()
        .and_then(|s| {
            s.split_whitespace()
                .next()
                .and_then(|v| v.parse::<f64>().ok())
        })
        .unwrap_or(1.0);
    let clk_tck = unsafe { libc::sysconf(libc::_SC_CLK_TCK) }.max(1) as f64;
    let page_kb = (unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as f64) / 1024.0;
    let mem_limit_kb = read_cgroup_mem_limit_kb().unwrap_or(mem_total_kb).max(1.0);

    let Ok(entries) = fs::read_dir("/proc") else {
        return (usages, stream_server);
    };
    let now = Instant::now();
    let mut seen_pids = Vec::new();

    for entry in entries.flatten() {
        let Some(pid) = entry
            .file_name()
            .to_str()
            .and_then(|s| s.parse::<u32>().ok())
        else {
            continue;
        };
        let Ok(raw_cmd) = fs::read(format!("/proc/{pid}/cmdline")) else {
            continue;
        };
        if raw_cmd.is_empty() {
            continue;
        }
        let argv: Vec<String> = raw_cmd
            .split(|b| *b == 0)
            .filter(|s| !s.is_empty())
            .map(|s| String::from_utf8_lossy(s).to_string())
            .collect();
        let cmdline = argv.join(" ");
        let matches = [
            "ffmpeg",
            "frigate-stream",
            "frigate.",
            "frigate-detector",
            "frigate-core",
            "python3",
        ]
        .iter()
        .any(|needle| cmdline.contains(needle));
        if !matches {
            continue;
        }
        seen_pids.push(pid);

        let Ok(stat_raw) = fs::read_to_string(format!("/proc/{pid}/stat")) else {
            continue;
        };
        let Some(rparen) = stat_raw.rfind(')') else {
            continue;
        };
        let fields: Vec<&str> = stat_raw[rparen + 2..].split_whitespace().collect();
        if fields.len() < 20 {
            continue;
        }
        let utime: u64 = fields[11].parse().unwrap_or(0);
        let stime: u64 = fields[12].parse().unwrap_or(0);
        let starttime: u64 = fields[19].parse().unwrap_or(0);
        let total_jiffies = utime.saturating_add(stime);

        let sample = inner.proc_samples.entry(pid).or_default();
        let instant_cpu = match sample.sampled_at {
            Some(prev_t) => {
                let dt = now.duration_since(prev_t).as_secs_f64();
                if dt > 0.01 {
                    let dj = total_jiffies.saturating_sub(sample.total_jiffies) as f64;
                    round1((dj / clk_tck / dt) * 100.0)
                } else {
                    0.0
                }
            }
            None => 0.0,
        };
        sample.total_jiffies = total_jiffies;
        sample.sampled_at = Some(now);

        let proc_elapsed = (uptime_secs - (starttime as f64) / clk_tck).max(1.0);
        let avg_cpu = (((total_jiffies as f64) / clk_tck) * 100.0 / proc_elapsed) as u64;

        let mem_pct = fs::read_to_string(format!("/proc/{pid}/statm"))
            .ok()
            .and_then(|s| {
                s.split_whitespace()
                    .nth(1)
                    .and_then(|v| v.parse::<f64>().ok())
            })
            .map(|rss_pages| round1((rss_pages * page_kb) / mem_limit_kb * 100.0))
            .unwrap_or(0.0);

        let cpu_str = format!("{:.1}", instant_cpu);
        let mem_str = format!("{:.1}", mem_pct);

        if argv.first().is_some_and(|a| a.ends_with("/frigate-stream"))
            && (argv.get(1).map(String::as_str) == Some("session") || stream_server.is_none())
        {
            stream_server = Some(json!({
                "pid": pid,
                "cpu": cpu_str,
                "mem": mem_str,
            }));
        }

        usages.insert(
            pid.to_string(),
            json!({
                "cpu": cpu_str,
                "cpu_average": avg_cpu.to_string(),
                "mem": mem_str,
                "cmdline": redact_credentials(&cmdline),
            }),
        );
    }

    inner.proc_samples.retain(|pid, _| seen_pids.contains(pid));
    (usages, stream_server)
}

fn read_system_cpu_pct(prev: &mut Option<(u64, u64)>) -> f64 {
    let Ok(raw) = fs::read_to_string("/proc/stat") else {
        return 0.0;
    };
    let Some(first) = raw.lines().next() else {
        return 0.0;
    };
    let nums: Vec<u64> = first
        .split_whitespace()
        .skip(1)
        .filter_map(|s| s.parse().ok())
        .collect();
    if nums.len() < 4 {
        return 0.0;
    }
    let idle = nums[3] + nums.get(4).copied().unwrap_or(0);
    let total: u64 = nums.iter().sum();
    let busy = total.saturating_sub(idle);
    let pct = match *prev {
        Some((pb, pt)) if total > pt => {
            ((busy.saturating_sub(pb)) as f64 / (total - pt) as f64) * 100.0
        }
        _ => 0.0,
    };
    *prev = Some((busy, total));
    pct
}

fn read_system_memory() -> (f64, f64) {
    let Ok(raw) = fs::read_to_string("/proc/meminfo") else {
        return (1.0, 0.0);
    };
    let mut total = 0.0f64;
    let mut avail = 0.0f64;
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.0);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.0);
        }
    }
    if total <= 0.0 {
        return (1.0, 0.0);
    }
    let used_pct = ((total - avail).max(0.0) / total) * 100.0;
    (total, used_pct)
}

fn read_cgroup_mem_limit_kb() -> Option<f64> {
    let raw = fs::read_to_string("/sys/fs/cgroup/memory.max").ok()?;
    let trimmed = raw.trim();
    if trimmed == "max" {
        return None;
    }
    let bytes: f64 = trimmed.parse().ok()?;
    Some(bytes / 1024.0)
}

fn redact_credentials(cmdline: &str) -> String {
    // Replace user:pass@ in URLs inside cmdline
    let mut out = String::with_capacity(cmdline.len());
    let mut rest = cmdline;
    while let Some(scheme_pos) = rest.find("://") {
        let prefix_end = scheme_pos + 3;
        out.push_str(&rest[..prefix_end]);
        rest = &rest[prefix_end..];
        let token_end = rest.find(char::is_whitespace).unwrap_or(rest.len());
        let token = &rest[..token_end];
        if let Some(at_pos) = token.find('@') {
            out.push_str("*:*@");
            out.push_str(&token[at_pos + 1..]);
        } else {
            out.push_str(token);
        }
        rest = &rest[token_end..];
    }
    out.push_str(rest);
    out
}

fn collect_gpu_stats(cfg: &CoreConfig, inner: &mut StatsInner) -> Map<String, Value> {
    let mut out = Map::new();
    if !cfg.telemetry.gpu_demanded {
        return out;
    }
    let now = Instant::now();

    // NVIDIA via nvidia-smi if /dev/nvidia0 exists and not in cooldown
    if Path::new("/dev/nvidia0").exists() && inner.nvidia_cooldown_until.is_none_or(|t| now >= t) {
        match Command::new("nvidia-smi")
            .args([
                "--query-gpu=name,utilization.gpu,utilization.memory,utilization.encoder,utilization.decoder,temperature.gpu",
                "--format=csv,noheader,nounits",
            ])
            .output()
        {
            Ok(res) if res.status.success() => {
                let text = String::from_utf8_lossy(&res.stdout);
                for (idx, line) in text.lines().enumerate() {
                    let cols: Vec<&str> = line.split(',').map(str::trim).collect();
                    if cols.len() >= 6 {
                        let name = if idx == 0 {
                            cols[0].to_string()
                        } else {
                            format!("{} ({idx})", cols[0])
                        };
                        out.insert(
                            name,
                            json!({
                                "vendor": "nvidia",
                                "gpu": format!("{}%", cols[1]),
                                "mem": format!("{}%", cols[2]),
                                "enc": format!("{}%", cols[3]),
                                "dec": format!("{}%", cols[4]),
                                "temp": cols[5],
                            }),
                        );
                    }
                }
            }
            _ => {
                inner.nvidia_cooldown_until =
                    Some(now + Duration::from_secs(HARDWARE_ERROR_COOLDOWN_SECS));
            }
        }
    }

    // AMD via radeontop if enabled and /dev/dri/renderD128 exists
    if cfg.telemetry.amd_gpu_stats
        && out.is_empty()
        && Path::new("/dev/dri/renderD128").exists()
        && inner.amd_cooldown_until.is_none_or(|t| now >= t)
    {
        match Command::new("radeontop")
            .args(["-d", "-", "-l", "1"])
            .output()
        {
            Ok(res) if res.status.success() => {
                let text = String::from_utf8_lossy(&res.stdout);
                if let Some(line) = text.lines().last() {
                    let gpu_pct = extract_radeontop_field(line, "gpu ");
                    let vram_pct = extract_radeontop_field(line, "vram ");
                    if let (Some(g), Some(m)) = (gpu_pct, vram_pct) {
                        out.insert(
                            "amd-vaapi".to_string(),
                            json!({
                                "vendor": "amd",
                                "gpu": format!("{g}%"),
                                "mem": format!("{m}%"),
                            }),
                        );
                    }
                }
            }
            _ => {
                inner.amd_cooldown_until =
                    Some(now + Duration::from_secs(HARDWARE_ERROR_COOLDOWN_SECS));
            }
        }
    }

    out
}

fn extract_radeontop_field(line: &str, key: &str) -> Option<String> {
    let idx = line.find(key)?;
    let rest = &line[idx + key.len()..];
    let pct = rest.split('%').next()?.trim();
    Some(pct.to_string())
}

/// Filter a stats snapshot by dot-notation keys, matching `StatsEmitter.get_stats_history`.
pub fn filter_snapshot_keys(snap: &Value, keys: &[String]) -> Value {
    let Some(root) = snap.as_object() else {
        return json!({});
    };
    let mut out = Map::new();
    for key in keys {
        if let Some((top, sub)) = key.split_once('.') {
            let Some(top_obj) = root.get(top).and_then(Value::as_object) else {
                continue;
            };
            let target = out
                .entry(top.to_string())
                .or_insert_with(|| Value::Object(Map::new()));
            let Some(target_map) = target.as_object_mut() else {
                continue;
            };

            if let Some(direct) = top_obj.get(sub) {
                if !direct.is_null() {
                    target_map.insert(sub.to_string(), direct.clone());
                }
            } else {
                // Dict-of-dicts pattern like `cameras.camera_fps`
                for (item_name, item_val) in top_obj {
                    if let Some(sub_val) = item_val.get(sub)
                        && !sub_val.is_null()
                    {
                        let item_entry = target_map
                            .entry(item_name.clone())
                            .or_insert_with(|| Value::Object(Map::new()));
                        if let Some(im) = item_entry.as_object_mut() {
                            im.insert(sub.to_string(), sub_val.clone());
                        }
                    }
                }
            }
        } else if let Some(val) = root.get(key) {
            out.insert(key.clone(), val.clone());
        }
    }
    Value::Object(out)
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_snapshot_keys_handles_flat_and_nested_dict_keys() {
        let snap = json!({
            "cameras": {
                "front": {"camera_fps": 5.0, "process_fps": 4.9},
                "back": {"camera_fps": 10.0, "process_fps": null}
            },
            "service": {"last_updated": 12345, "uptime": 99}
        });
        let filtered = filter_snapshot_keys(
            &snap,
            &[
                "cameras.camera_fps".to_string(),
                "cameras.process_fps".to_string(),
                "service.last_updated".to_string(),
            ],
        );
        assert_eq!(filtered["cameras"]["front"]["camera_fps"], json!(5.0));
        assert_eq!(filtered["cameras"]["front"]["process_fps"], json!(4.9));
        assert_eq!(filtered["cameras"]["back"]["camera_fps"], json!(10.0));
        assert!(filtered["cameras"]["back"].get("process_fps").is_none());
        assert_eq!(filtered["service"]["last_updated"], json!(12345));
        assert!(filtered["service"].get("uptime").is_none());
    }

    #[test]
    fn redacts_rtsp_credentials_in_cmdline() {
        assert_eq!(
            redact_credentials("ffmpeg -i rtsp://user:secret@10.0.0.5/stream1 -f mp4"),
            "ffmpeg -i rtsp://*:*@10.0.0.5/stream1 -f mp4"
        );
    }
}
