//! Supervision of the `frigate-detector` child process (port of
//! `frigate/object_detection/base.py:InferenceServer` + `frigate/video/detect.py`).
//!
//! Speaks line-delimited JSON over `stdin` (`ServerConfig` first line, then
//! `Command` lines such as `camera`, `remove_camera`, and `region_grid`), reads
//! `<LEVEL> <message>` log lines from `stdout`/`stderr`, monitors
//! `/dev/shm/frigate_detector_<idx>` for stalled inference, and restarts with
//! crash-loop protection (max 5 restarts in 60s).

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::OpenOptions;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use frigate_config::types::ModelEntryConfig;
use frigate_config::{CameraConfig, FrigateConfig};
use memmap2::MmapMut;
use serde_json::{Map, Value, json};

use crate::config::CoreConfig;
use crate::db::CoreDb;
use crate::supervision::stream::detect_onnxruntime_library;

const MAX_RESTARTS: usize = 5;
const RESTART_WINDOW: Duration = Duration::from_secs(60);
const RECOVERY_TIMEOUT: Duration = Duration::from_secs(30);
const STOP_TIMEOUT: Duration = Duration::from_secs(5);
const DEFAULT_SCENE: &str = "default";
const DEFAULT_YOLOX_PATH: &str = "/yolox_nano.onnx";
const DEFAULT_YOLOX_LABELMAP: &str = "/labelmap/coco-80.txt";
const REGION_GRID_SIZE: usize = 8;

/// Resolved model parameters matching Python's `ModelConfig` + `DEFAULT_MODEL`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedModel {
    pub scene: String,
    pub path: String,
    pub labelmap_path: String,
    pub width: usize,
    pub height: usize,
    pub input_tensor: String,
    pub input_pixel_format: String,
    pub input_dtype: String,
    pub model_type: String,
    pub labelmap_overrides: BTreeMap<i32, String>,
    pub attributes_map: BTreeMap<String, Vec<String>>,
}

/// One configured detector runner inside `frigate-detector`.
#[derive(Clone, Debug)]
pub struct RunnerPlan {
    pub name: String,
    pub scene: String,
    pub device: String,
    pub index: usize,
    pub model: ResolvedModel,
}

fn default_attributes_map() -> BTreeMap<String, Vec<String>> {
    let mut map = BTreeMap::new();
    map.insert(
        "person".to_string(),
        vec!["face".to_string(), "amazon".to_string()],
    );
    map.insert(
        "car".to_string(),
        vec![
            "amazon".to_string(),
            "an_post".to_string(),
            "canada_post".to_string(),
            "dhl".to_string(),
            "dpd".to_string(),
            "fedex".to_string(),
            "gls".to_string(),
            "license_plate".to_string(),
            "nzpost".to_string(),
            "postnl".to_string(),
            "postnord".to_string(),
            "purolator".to_string(),
            "royal_mail".to_string(),
            "ups".to_string(),
            "usps".to_string(),
        ],
    );
    map
}

fn opt_str_or_extra(
    opt: &Option<String>,
    extra: &BTreeMap<String, Value>,
    key: &str,
) -> Option<String> {
    opt.clone().filter(|s| !s.trim().is_empty()).or_else(|| {
        extra
            .get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
    })
}

/// Resolve a `ModelEntryConfig` using Frigate's defaults:
/// - If no `path` is set, apply the bundled YOLOX nano defaults (`416x416`,
///   `nchw`, `bgr`, `float_denorm`, `yolox`, `/yolox_nano.onnx`).
/// - If a custom `path` is set, apply `ModelConfig` defaults (`320x320`,
///   `nhwc`, `rgb`, `int`, `ssd`) while honoring every user-specified setting.
pub fn resolve_model_spec(entry: Option<&ModelEntryConfig>) -> ResolvedModel {
    let empty = ModelEntryConfig::default();
    let m = entry.unwrap_or(&empty);
    let scene = m
        .scene
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_SCENE)
        .to_string();

    let custom_path = m
        .path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from);
    let is_default_yolox = custom_path.is_none();

    let path = custom_path.unwrap_or_else(|| DEFAULT_YOLOX_PATH.to_string());
    let labelmap_path = opt_str_or_extra(&m.labelmap_path, &m.extra, "labelmap_path")
        .unwrap_or_else(|| {
            if is_default_yolox {
                DEFAULT_YOLOX_LABELMAP.to_string()
            } else {
                "/labelmap.txt".to_string()
            }
        });
    let width = m.width.unwrap_or(if is_default_yolox { 416 } else { 320 }) as usize;
    let height = m.height.unwrap_or(if is_default_yolox { 416 } else { 320 }) as usize;
    let input_tensor = opt_str_or_extra(&m.input_tensor, &m.extra, "input_tensor")
        .unwrap_or_else(|| if is_default_yolox { "nchw" } else { "nhwc" }.to_string());
    let input_pixel_format =
        opt_str_or_extra(&m.input_pixel_format, &m.extra, "input_pixel_format")
            .unwrap_or_else(|| if is_default_yolox { "bgr" } else { "rgb" }.to_string());
    let input_dtype =
        opt_str_or_extra(&m.input_dtype, &m.extra, "input_dtype").unwrap_or_else(|| {
            if is_default_yolox {
                "float_denorm"
            } else {
                "int"
            }
            .to_string()
        });
    let model_type = opt_str_or_extra(&m.model_type, &m.extra, "model_type")
        .unwrap_or_else(|| if is_default_yolox { "yolox" } else { "ssd" }.to_string());

    let attributes_map = if m.attributes_map.is_empty() {
        default_attributes_map()
    } else {
        m.attributes_map.clone()
    };

    ResolvedModel {
        scene,
        path,
        labelmap_path,
        width,
        height,
        input_tensor,
        input_pixel_format,
        input_dtype,
        model_type,
        labelmap_overrides: m.labelmap.clone(),
        attributes_map,
    }
}

fn parse_device_target(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some((_det, dev)) = trimmed.split_once(':') {
        let d = dev.trim();
        if d.is_empty() {
            "AUTO".to_string()
        } else {
            d.to_string()
        }
    } else if trimmed.eq_ignore_ascii_case("onnx") || trimmed.is_empty() {
        "AUTO".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Build the ordered list of detector runners from `FrigateConfig::models`.
pub fn plan_detector_runners(cfg: &FrigateConfig) -> Vec<RunnerPlan> {
    let mut raw_pairs: Vec<(String, ResolvedModel)> = Vec::new();
    if cfg.models.is_empty() {
        raw_pairs.push(("onnx".to_string(), resolve_model_spec(None)));
    } else {
        for entry in &cfg.models {
            let model = resolve_model_spec(Some(entry));
            let devs = if entry.devices.is_empty() {
                vec!["onnx".to_string()]
            } else {
                entry.devices.clone()
            };
            for dev in devs {
                raw_pairs.push((dev, model.clone()));
            }
        }
    }

    let mut seen: HashMap<String, usize> = HashMap::new();
    raw_pairs
        .into_iter()
        .enumerate()
        .map(|(index, (raw_dev, model))| {
            let count = seen.entry(raw_dev.clone()).or_insert(0);
            *count += 1;
            let name = if *count == 1 {
                raw_dev.clone()
            } else {
                format!("{raw_dev}#{count}")
            };
            let scene = model.scene.clone();
            RunnerPlan {
                name,
                scene,
                device: parse_device_target(&raw_dev),
                index,
                model,
            }
        })
        .collect()
}

struct ChildState {
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    restart_requested: bool,
}

pub struct InferenceSupervisor {
    binary: PathBuf,
    server_config: Mutex<Value>,
    runners: Vec<RunnerPlan>,
    cameras: Mutex<BTreeMap<String, Value>>,
    camera_runners: Mutex<HashMap<String, String>>,
    runner_stats_paths: Vec<PathBuf>,
    state: Arc<Mutex<ChildState>>,
    stop: Arc<AtomicBool>,
    alive: Arc<AtomicBool>,
    generation: Arc<AtomicU64>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl InferenceSupervisor {
    pub fn new(binary: PathBuf, server_config: Value, runners: Vec<RunnerPlan>) -> Arc<Self> {
        let mut stats_paths = Vec::with_capacity(runners.len());
        for idx in 0..runners.len() {
            let p = PathBuf::from(format!("/dev/shm/frigate_detector_{idx}"));
            let _ = ensure_stats_shm(&p);
            stats_paths.push(p);
        }

        Arc::new(Self {
            binary,
            server_config: Mutex::new(server_config),
            runners,
            cameras: Mutex::new(BTreeMap::new()),
            camera_runners: Mutex::new(HashMap::new()),
            runner_stats_paths: stats_paths,
            state: Arc::new(Mutex::new(ChildState {
                child: None,
                stdin: None,
                restart_requested: false,
            })),
            stop: Arc::new(AtomicBool::new(false)),
            alive: Arc::new(AtomicBool::new(true)),
            generation: Arc::new(AtomicU64::new(0)),
            thread: Mutex::new(None),
        })
    }

    pub fn is_alive(&self) -> bool {
        self.alive.load(Ordering::Acquire)
    }

    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    pub fn runner_stats_paths(&self) -> &[PathBuf] {
        &self.runner_stats_paths
    }

    pub fn runners(&self) -> &[RunnerPlan] {
        &self.runners
    }

    /// Assign or retrieve the least-loaded runner matching a camera's scene.
    pub fn runner_for_camera(&self, cam_name: &str, scene: Option<&str>) -> Option<&RunnerPlan> {
        let target_scene = scene
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_SCENE);

        let mut assignments = self.camera_runners.lock().unwrap();
        if let Some(existing_name) = assignments.get(cam_name)
            && let Some(plan) = self
                .runners
                .iter()
                .find(|r| r.name == *existing_name && r.scene == target_scene)
        {
            return Some(plan);
        }

        let mut candidates: Vec<&RunnerPlan> = self
            .runners
            .iter()
            .filter(|r| r.scene == target_scene)
            .collect();
        if candidates.is_empty() {
            candidates = self.runners.iter().collect();
        }
        let chosen = candidates.into_iter().min_by_key(|r| {
            assignments
                .values()
                .filter(|assigned| assigned.as_str() == r.name.as_str())
                .count()
        })?;
        assignments.insert(cam_name.to_string(), chosen.name.clone());
        Some(chosen)
    }

    /// Read `(detection_start, avg_inference_speed)` from `/dev/shm/frigate_detector_<idx>`.
    pub fn read_runner_stats(&self, idx: usize) -> Option<(f64, f64)> {
        let path = self.runner_stats_paths.get(idx)?;
        let bytes = std::fs::read(path).ok()?;
        if bytes.len() < 16 {
            return None;
        }
        let start = f64::from_le_bytes(bytes[0..8].try_into().ok()?);
        let avg = f64::from_le_bytes(bytes[8..16].try_into().ok()?);
        Some((start, avg))
    }

    fn write_stdin_json(&self, cmd: &Value) {
        if let Ok(mut st) = self.state.lock()
            && let Some(ref mut stdin) = st.stdin
            && let Ok(line) = serde_json::to_string(cmd)
        {
            let _ = writeln!(stdin, "{line}");
            let _ = stdin.flush();
        }
    }

    /// Register or update a camera on `frigate-detector`, caching the latest
    /// `Command::Camera` for automatic replay on detector restart.
    pub fn track_camera(&self, cam_name: &str, command: Value) {
        if let Ok(mut cams) = self.cameras.lock() {
            cams.insert(cam_name.to_string(), command.clone());
        }
        self.write_stdin_json(&command);
    }

    /// Send a `Command::RegionGrid` update and update the cached camera command.
    pub fn set_region_grid(&self, cam_name: &str, grid: Value) {
        if let Ok(mut cams) = self.cameras.lock()
            && let Some(cmd) = cams.get_mut(cam_name)
        {
            cmd["region_grid"] = grid.clone();
        }
        self.write_stdin_json(&json!({
            "command": "region_grid",
            "name": cam_name,
            "grid": grid,
        }));
    }

    /// Stop tracking a camera on `frigate-detector`.
    pub fn untrack_camera(&self, cam_name: &str) {
        if let Ok(mut cams) = self.cameras.lock() {
            cams.remove(cam_name);
        }
        if let Ok(mut assigned) = self.camera_runners.lock() {
            assigned.remove(cam_name);
        }
        self.write_stdin_json(&json!({
            "command": "remove_camera",
            "name": cam_name,
        }));
    }

    /// Send an arbitrary JSON command line to `frigate-detector`.
    pub fn send_command(&self, cmd: Value) {
        self.write_stdin_json(&cmd);
    }

    /// Build and push the latest `Command::Camera` for a camera.
    pub fn sync_camera(
        &self,
        cam_name: &str,
        full_cfg: &FrigateConfig,
        core_cfg: &CoreConfig,
        db: Option<&CoreDb>,
        refresh: bool,
    ) {
        let Some(cam) = full_cfg.cameras.get(cam_name) else {
            self.untrack_camera(cam_name);
            return;
        };
        let Some(runner) = self.runner_for_camera(cam_name, cam.detect.scene.as_deref()) else {
            return;
        };
        let existing_grid = self.cameras.lock().ok().and_then(|cams| {
            cams.get(cam_name)
                .and_then(|c| c.get("region_grid").cloned())
        });
        let grid = existing_grid.unwrap_or_else(|| load_region_grid(db, cam_name));
        let cmd = build_camera_setup_command(
            cam_name,
            cam,
            full_cfg,
            core_cfg,
            &runner.name,
            &runner.model,
            grid,
            refresh,
        );
        self.track_camera(cam_name, cmd);
    }

    pub fn start(self: &Arc<Self>) {
        let sup = Arc::clone(self);
        let handle = thread::Builder::new()
            .name("inference_supervisor".to_string())
            .spawn(move || sup.supervise_loop())
            .ok();
        if let Ok(mut t) = self.thread.lock() {
            *t = handle;
        }
    }

    fn reset_detection_starts(&self) {
        for p in &self.runner_stats_paths {
            let _ = reset_detection_start(p);
        }
    }

    /// Called by `FrigateWatchdog` when a runner's `detection_start` is stale (> 10s).
    pub fn recover_if_stalled(&self, idx: usize, expected_gen: u64) {
        let deadline = Instant::now() + RECOVERY_TIMEOUT;
        while Instant::now() < deadline && !self.stop.load(Ordering::Acquire) {
            if self.generation() != expected_gen {
                return;
            }
            if let Some((start, _)) = self.read_runner_stats(idx)
                && start == 0.0
            {
                return;
            }
            thread::sleep(Duration::from_millis(500));
        }

        if self.generation() != expected_gen || self.stop.load(Ordering::Acquire) {
            return;
        }

        warning!("frigate-detector runner {idx} did not recover within 30s; restarting");
        if let Ok(mut st) = self.state.lock() {
            st.restart_requested = true;
            st.stdin = None;
            if let Some(ref mut child) = st.child {
                let _ = child.kill();
            }
        }
        self.reset_detection_starts();
    }

    fn supervise_loop(self: Arc<Self>) {
        let mut restarts: VecDeque<Instant> = VecDeque::new();

        while !self.stop.load(Ordering::Acquire) {
            self.reset_detection_starts();
            let mut cmd = Command::new(&self.binary);
            cmd.stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            if let Some(ort_lib) = detect_onnxruntime_library() {
                cmd.env("ORT_DYLIB_PATH", ort_lib);
            }

            let mut child = match cmd.spawn() {
                Ok(c) => c,
                Err(e) => {
                    error!("Failed to spawn {}: {e}", self.binary.display());
                    if !record_restart(&mut restarts) {
                        error!("frigate-detector exceeded crash loop limit; stopping supervisor");
                        self.alive.store(false, Ordering::Release);
                        return;
                    }
                    thread::sleep(Duration::from_secs(1));
                    continue;
                }
            };

            let mut stdin = child.stdin.take();
            let stdout = child.stdout.take();
            let stderr = child.stderr.take();

            // Write initial ServerConfig + replay all active camera commands
            if let Some(ref mut sin) = stdin {
                if let Ok(cfg) = self.server_config.lock()
                    && let Ok(line) = serde_json::to_string(&*cfg)
                {
                    let _ = writeln!(sin, "{line}");
                }
                if let Ok(cams) = self.cameras.lock() {
                    for c in cams.values() {
                        if let Ok(line) = serde_json::to_string(c) {
                            let _ = writeln!(sin, "{line}");
                        }
                    }
                }
                let _ = sin.flush();
            }

            let cur_gen = self.generation.fetch_add(1, Ordering::AcqRel) + 1;
            info!("frigate-detector started (generation {cur_gen})");

            if let Ok(mut st) = self.state.lock() {
                st.child = Some(child);
                st.stdin = stdin;
                st.restart_requested = false;
            }

            // Drain stderr on a helper thread so pipes never block
            let err_handle = stderr.map(|se| {
                thread::spawn(move || {
                    for line in BufReader::new(se).lines().map_while(Result::ok) {
                        log_detector_line(&line);
                    }
                })
            });

            if let Some(so) = stdout {
                for line in BufReader::new(so).lines().map_while(Result::ok) {
                    log_detector_line(&line);
                }
            }
            if let Some(eh) = err_handle {
                let _ = eh.join();
            }

            let (exit_status, was_requested) = {
                let mut st = self.state.lock().unwrap();
                st.stdin = None;
                let status = st.child.as_mut().and_then(|c| c.wait().ok());
                st.child = None;
                let req = st.restart_requested;
                st.restart_requested = false;
                (status, req)
            };

            if self.stop.load(Ordering::Acquire) {
                break;
            }

            warning!("frigate-detector exited: {exit_status:?}");
            if !was_requested && !record_restart(&mut restarts) {
                error!("frigate-detector exceeded {MAX_RESTARTS} restarts in 60s");
                self.alive.store(false, Ordering::Release);
                return;
            }
            thread::sleep(Duration::from_secs(1));
        }
    }

    pub fn stop(&self) {
        self.stop.store(true, Ordering::Release);
        {
            if let Ok(mut st) = self.state.lock() {
                // Closing stdin sends EOF for clean shutdown
                st.stdin = None;
            }
        }
        let deadline = Instant::now() + STOP_TIMEOUT;
        while Instant::now() < deadline {
            let done = self
                .state
                .lock()
                .ok()
                .map(|st| st.child.is_none())
                .unwrap_or(true);
            if done {
                break;
            }
            thread::sleep(Duration::from_millis(100));
        }
        if let Ok(mut st) = self.state.lock()
            && let Some(ref mut child) = st.child
        {
            let _ = child.kill();
            let _ = child.wait();
            st.child = None;
        }
        if let Ok(mut t) = self.thread.lock()
            && let Some(h) = t.take()
        {
            let _ = h.join();
        }
        for p in &self.runner_stats_paths {
            let _ = std::fs::remove_file(p);
        }
        let _ = std::fs::remove_file("/dev/shm/frigate_detector_cameras.json");
        let _ = std::fs::remove_file("/dev/shm/frigate_detector_embeddings.json");
        let _ = std::fs::remove_file("/tmp/cache/enrichment.sock");
    }
}

fn record_restart(restarts: &mut VecDeque<Instant>) -> bool {
    let now = Instant::now();
    while let Some(front) = restarts.front() {
        if now.duration_since(*front) > RESTART_WINDOW {
            restarts.pop_front();
        } else {
            break;
        }
    }
    restarts.push_back(now);
    restarts.len() <= MAX_RESTARTS
}

fn ensure_stats_shm(path: &PathBuf) -> std::io::Result<()> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)?;
    if file.metadata()?.len() < 16 {
        file.set_len(16)?;
    }
    Ok(())
}

fn reset_detection_start(path: &PathBuf) -> std::io::Result<()> {
    ensure_stats_shm(path)?;
    let file = OpenOptions::new().read(true).write(true).open(path)?;
    let mut mmap = unsafe { MmapMut::map_mut(&file)? };
    mmap[0..8].copy_from_slice(&0.0f64.to_le_bytes());
    Ok(())
}

fn log_detector_line(line: &str) {
    let (level, msg) = line.split_once(' ').unwrap_or(("INFO", line));
    match level {
        "ERROR" => error!("[detector] {msg}"),
        "WARNING" | "WARN" => warning!("[detector] {msg}"),
        "DEBUG" => debug!("[detector] {msg}"),
        "INFO" => info!("[detector] {msg}"),
        _ => info!("[detector] {line}"),
    }
}

// ---------------------------------------------------------------------------
// Polygon parsing & RLE mask rasterization for frigate-detector
// ---------------------------------------------------------------------------

/// Parse a Frigate coordinate spec (comma-separated string or array of numbers)
/// into pixel-space `[x, y]` polygon vertices.
fn parse_polygon_points(coords: &Value, width: usize, height: usize) -> Vec<[f64; 2]> {
    let nums: Vec<f64> = match coords {
        Value::String(s) => s
            .split(',')
            .filter_map(|p| p.trim().parse::<f64>().ok())
            .collect(),
        Value::Array(arr) => arr.iter().filter_map(Value::as_f64).collect(),
        _ => Vec::new(),
    };
    if nums.len() < 6 || !nums.len().is_multiple_of(2) {
        return Vec::new();
    }
    let normalized = nums.iter().all(|&v| (0.0..=1.0).contains(&v));
    let (sx, sy) = if normalized {
        (width as f64, height as f64)
    } else {
        (1.0, 1.0)
    };
    nums.as_chunks::<2>()
        .0
        .iter()
        .map(|c| [c[0] * sx, c[1] * sy])
        .collect()
}

/// Rasterize one or more polygons into an alternating run-length mask
/// (starting with unset pixels, matching `frigate-detector/src/track/mod.rs:Mask`).
fn rasterize_polygons_rle(polygons: &[Vec<[f64; 2]>], width: usize, height: usize) -> Vec<usize> {
    let total = width * height;
    if total == 0 {
        return vec![0];
    }
    if polygons.is_empty() {
        return vec![total];
    }

    let mut mask = vec![false; total];
    for poly in polygons {
        if poly.len() < 3 {
            continue;
        }
        let min_y = poly
            .iter()
            .map(|p| p[1])
            .fold(f64::INFINITY, f64::min)
            .floor()
            .max(0.0) as usize;
        let max_y = (poly
            .iter()
            .map(|p| p[1])
            .fold(f64::NEG_INFINITY, f64::max)
            .ceil() as usize)
            .min(height.saturating_sub(1));

        let mut intersections = Vec::new();
        for y in min_y..=max_y {
            let fy = y as f64 + 0.5;
            intersections.clear();
            for i in 0..poly.len() {
                let a = poly[i];
                let b = poly[(i + 1) % poly.len()];
                if (a[1] <= fy && b[1] > fy) || (b[1] <= fy && a[1] > fy) {
                    let t = (fy - a[1]) / (b[1] - a[1]);
                    intersections.push(a[0] + t * (b[0] - a[0]));
                }
            }
            intersections.sort_by(|a, b| a.total_cmp(b));
            for pair in intersections.as_chunks::<2>().0 {
                let x0 = pair[0].floor().max(0.0) as usize;
                let x1 = (pair[1].ceil().max(0.0) as usize).min(width);
                if x0 < x1 {
                    let row_start = y * width;
                    for x in x0..x1 {
                        mask[row_start + x] = true;
                    }
                }
            }
        }
    }

    let mut runs = Vec::new();
    let mut current = false;
    let mut count = 0usize;
    for px in mask {
        if px == current {
            count += 1;
        } else {
            runs.push(count);
            current = px;
            count = 1;
        }
    }
    runs.push(count);
    runs
}

/// Load a model labelmap file (`idx label` per line, or one label per line)
/// merged with explicit config overrides.
fn load_merged_labelmap(model: &ResolvedModel) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let path = Path::new(&model.labelmap_path);
    if let Ok(text) = std::fs::read_to_string(path) {
        for (line_idx, raw_line) in text.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            if let Some((idx_str, label)) = line.split_once(char::is_whitespace)
                && let Ok(idx) = idx_str.parse::<i32>()
            {
                out.insert(idx.to_string(), label.trim().to_string());
            } else {
                out.insert(line_idx.to_string(), line.to_string());
            }
        }
    }
    for (idx, label) in &model.labelmap_overrides {
        out.insert(idx.to_string(), label.clone());
    }
    out
}

/// Create an empty 8x8 region grid matching `frigate-detector/src/track/regions.rs`.
pub fn create_empty_region_grid() -> Value {
    let col: Vec<Value> = (0..REGION_GRID_SIZE)
        .map(|_| json!({ "sizes": [] }))
        .collect();
    let grid: Vec<Value> = (0..REGION_GRID_SIZE)
        .map(|_| Value::Array(col.clone()))
        .collect();
    Value::Array(grid)
}

/// Load persisted `regions.grid` from SQLite for `cam_name`, or return an empty 8x8 grid.
pub fn load_region_grid(db: Option<&CoreDb>, cam_name: &str) -> Value {
    let Some(db) = db else {
        return create_empty_region_grid();
    };
    let loaded: Option<Value> = db
        .query(|conn| {
            let raw: Option<String> = conn
                .query_row(
                    "SELECT grid FROM regions WHERE camera = ?1",
                    rusqlite::params![cam_name],
                    |r| r.get(0),
                )
                .ok();
            Ok(raw.and_then(|s| serde_json::from_str::<Value>(&s).ok()))
        })
        .ok()
        .flatten();
    match loaded {
        Some(Value::Array(cols)) if cols.len() == REGION_GRID_SIZE => Value::Array(cols),
        _ => create_empty_region_grid(),
    }
}

/// Build the `ServerConfig.embeddings` JSON object for `frigate-detector`,
/// matching `rust/frigate-detector/src/maintainer/config.rs:EmbeddingsMaintainerConfig`.
pub fn build_embeddings_config(cfg: &FrigateConfig, core_cfg: &CoreConfig) -> Value {
    let fr = &cfg.face_recognition;
    let lpr = &cfg.lpr;

    let bird = cfg
        .classification
        .custom
        .get("bird")
        .or_else(|| cfg.extra.get("classification").and_then(|c| c.get("bird")));
    let bird_enabled = bird
        .and_then(|b| b.get("enabled"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let bird_threshold = bird
        .and_then(|b| b.get("threshold"))
        .and_then(Value::as_f64)
        .unwrap_or(0.9);

    let mut custom_classification = Map::new();
    for (name, v) in &cfg.classification.custom {
        if let Some(obj) = v.as_object() {
            let mut m = obj.clone();
            m.entry("name".to_string()).or_insert_with(|| json!(name));
            custom_classification.insert(name.clone(), Value::Object(m));
        }
    }

    let audio_enabled = cfg
        .cameras
        .values()
        .any(|c| c.enabled && c.audio_transcription.enabled);
    let at_model = cfg
        .audio_transcription
        .extra
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("sherpa");
    let at_use_genai = cfg.genai.contains_key(at_model);

    let mut cameras = Map::new();
    for (name, cam) in &cfg.cameras {
        let mut triggers = Map::new();
        for (tname, trig) in &cam.semantic_search.triggers {
            triggers.insert(
                tname.clone(),
                json!({
                    "type": if trig.trigger_type.is_empty() { "description" } else { &trig.trigger_type },
                    "data": trig.data,
                    "threshold": trig.threshold,
                    "enabled": trig.enabled,
                    "actions": trig.actions,
                    "friendly_name": trig.friendly_name,
                }),
            );
        }
        cameras.insert(
            name.clone(),
            json!({
                "name": name,
                "enabled": cam.enabled,
                "camera_type": cam.camera_type,
                "detect_width": cam.detect.width.unwrap_or(1280),
                "detect_height": cam.detect.height.unwrap_or(720),
                "objects_track": cam.objects.track,
                "face_enabled": cam.face_recognition.enabled,
                "face_min_area": cam.face_recognition.extra.get("min_area").and_then(Value::as_i64).unwrap_or(500),
                "lpr_enabled": cam.lpr.enabled,
                "lpr_min_area": cam.lpr.extra.get("min_area").and_then(Value::as_i64).unwrap_or(1000),
                "lpr_enhancement": cam.lpr.extra.get("enhancement").and_then(Value::as_u64).unwrap_or(0),
                "lpr_expire_time": cam.lpr.extra.get("expire_time").and_then(Value::as_f64).unwrap_or(20.0),
                "audio_transcription_enabled": cam.audio_transcription.enabled,
                "triggers": Value::Object(triggers),
            }),
        );
    }

    let known_plates = lpr
        .extra
        .get("known_plates")
        .cloned()
        .unwrap_or_else(|| json!({}));
    let replace_rules = lpr
        .extra
        .get("replace_rules")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|r| {
                    let pat = r.get("pattern")?.as_str()?;
                    let rep = r.get("replacement")?.as_str()?;
                    Some(json!([pat, rep]))
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();

    json!({
        "db_path": core_cfg.database_path,
        "config_dir": core_cfg.config_dir,
        "model_cache_dir": core_cfg.model_cache_dir,
        "clips_dir": core_cfg.clips_dir,
        "cache_dir": core_cfg.cache_dir,
        "shm_dir": "/dev/shm",
        "stats_path": "/dev/shm/frigate_detector_embeddings.json",
        "classification_backbone_path": "/classification_backbone.onnx",
        "ffmpeg_path": core_cfg.ffmpeg_path,
        "proxy_pub_endpoint": core_cfg.ipc.proxy_pub,
        "proxy_sub_endpoint": core_cfg.ipc.proxy_sub,
        "comms_endpoint": core_cfg.ipc.core_comms,
        "embeddings_endpoint": core_cfg.embeddings_endpoint,
        "semantic_search": {
            "enabled": cfg.semantic_search.enabled,
            "reindex": cfg.semantic_search.reindex,
            "model": cfg.semantic_search.model.clone().unwrap_or_else(|| "jinav1".to_string()),
            "model_size": cfg.semantic_search.model_size.clone().unwrap_or_else(|| "small".to_string()),
            "device": "AUTO",
        },
        "face_recognition": {
            "enabled": fr.enabled,
            "model_size": fr.model_size.clone().unwrap_or_else(|| "small".to_string()),
            "device": fr.extra.get("device").and_then(Value::as_str),
            "detection_threshold": fr.extra.get("detection_threshold").and_then(Value::as_f64).unwrap_or(0.7),
            "recognition_threshold": fr.extra.get("recognition_threshold").and_then(Value::as_f64).unwrap_or(0.9),
            "unknown_score": fr.extra.get("unknown_score").and_then(Value::as_f64).unwrap_or(0.8),
            "min_area": fr.extra.get("min_area").and_then(Value::as_i64).unwrap_or(500),
            "blur_confidence_filter": fr.extra.get("blur_confidence_filter").and_then(Value::as_bool).unwrap_or(true),
            "save_attempts": fr.extra.get("save_attempts").and_then(Value::as_u64).unwrap_or(100),
            "min_faces": fr.extra.get("min_faces").and_then(Value::as_u64).unwrap_or(1),
        },
        "lpr": {
            "enabled": lpr.enabled,
            "model_size": lpr.extra.get("model_size").and_then(Value::as_str).unwrap_or("small"),
            "device": lpr.extra.get("device").and_then(Value::as_str).unwrap_or("AUTO"),
            "detection_threshold": lpr.extra.get("detection_threshold").and_then(Value::as_f64).unwrap_or(0.7),
            "recognition_threshold": lpr.extra.get("recognition_threshold").and_then(Value::as_f64).unwrap_or(0.9),
            "min_area": lpr.extra.get("min_area").and_then(Value::as_i64).unwrap_or(1000),
            "min_plate_length": lpr.extra.get("min_plate_length").and_then(Value::as_u64).unwrap_or(4),
            "format": lpr.extra.get("format").and_then(Value::as_str),
            "match_distance": lpr.extra.get("match_distance").and_then(Value::as_u64).unwrap_or(1),
            "known_plates": known_plates,
            "replace_rules": replace_rules,
            "enhancement": lpr.extra.get("enhancement").and_then(Value::as_u64).unwrap_or(0),
            "expire_time": lpr.extra.get("expire_time").and_then(Value::as_f64).unwrap_or(20.0),
            "debug_save_plates": lpr.extra.get("debug_save_plates").and_then(Value::as_bool).unwrap_or(false),
        },
        "bird_classification": {
            "enabled": bird_enabled,
            "threshold": bird_threshold,
            "model_path": "/bird_model.onnx",
            "labelmap_path": "/birdmap.txt",
        },
        "custom_classification": Value::Object(custom_classification),
        "audio_transcription": {
            "enabled": audio_enabled,
            "model_size": cfg.audio_transcription.extra.get("model_size").and_then(Value::as_str).unwrap_or("small"),
            "device": cfg.audio_transcription.extra.get("device").and_then(Value::as_str).unwrap_or("AUTO"),
            "language": cfg.audio_transcription.language.clone().unwrap_or_else(|| "en".to_string()),
            "use_genai": at_use_genai,
        },
        "cameras": Value::Object(cameras),
    })
}

/// Build a `Command::Camera` JSON payload for `frigate-detector` matching
/// `rust/frigate-detector/src/host.rs:CameraSetup`.
#[allow(clippy::too_many_arguments)]
pub fn build_camera_setup_command(
    cam_name: &str,
    cam: &CameraConfig,
    full_cfg: &FrigateConfig,
    core_cfg: &CoreConfig,
    runner_name: &str,
    model: &ResolvedModel,
    region_grid: Value,
    refresh: bool,
) -> Value {
    let width = cam.detect.width.unwrap_or(1280).max(1) as usize;
    let height = cam.detect.height.unwrap_or(720).max(1) as usize;
    let fps = cam.detect.fps.max(1) as i64;
    let min_initialized = cam
        .detect
        .extra
        .get("min_initialized")
        .and_then(Value::as_i64)
        .unwrap_or((fps / 2).max(1));
    let max_disappeared = cam
        .detect
        .extra
        .get("max_disappeared")
        .and_then(Value::as_i64)
        .unwrap_or(fps * 5);
    let stationary_interval = cam
        .detect
        .stationary
        .interval
        .map(|v| v as i64)
        .unwrap_or(fps * 10);
    let stationary_threshold = cam
        .detect
        .stationary
        .threshold
        .map(|v| v as i64)
        .unwrap_or(fps * 10);

    let motion_frame_height = cam
        .motion
        .extra
        .get("frame_height")
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .unwrap_or(100)
        .min(height)
        .max(1);
    let motion_frame_width = (motion_frame_height * width / height).max(1);

    let motion_polys_full: Vec<Vec<[f64; 2]>> = cam
        .motion
        .mask
        .values()
        .filter(|m| m.enabled)
        .map(|m| parse_polygon_points(&m.coordinates, width, height))
        .filter(|p| p.len() >= 3)
        .collect();
    let motion_polys_scaled: Vec<Vec<[f64; 2]>> = cam
        .motion
        .mask
        .values()
        .filter(|m| m.enabled)
        .map(|m| parse_polygon_points(&m.coordinates, motion_frame_width, motion_frame_height))
        .filter(|p| p.len() >= 3)
        .collect();

    let motion_mask_rle = rasterize_polygons_rle(
        &motion_polys_scaled,
        motion_frame_width,
        motion_frame_height,
    );
    let full_motion_mask_rle = rasterize_polygons_rle(&motion_polys_full, width, height);

    let global_obj_polys: Vec<Vec<[f64; 2]>> = cam
        .objects
        .mask
        .values()
        .filter(|m| m.enabled)
        .map(|m| parse_polygon_points(&m.coordinates, width, height))
        .filter(|p| p.len() >= 3)
        .collect();

    let mut filters_json = Map::new();
    let mut object_thresholds = Map::new();
    for (label, f) in &cam.objects.filters {
        let mut polys = global_obj_polys.clone();
        for m in f.mask.values().filter(|m| m.enabled) {
            let p = parse_polygon_points(&m.coordinates, width, height);
            if p.len() >= 3 {
                polys.push(p);
            }
        }
        let mask_val = if polys.is_empty() {
            Value::Null
        } else {
            json!(rasterize_polygons_rle(&polys, width, height))
        };
        let min_ratio = f
            .extra
            .get("min_ratio")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let max_ratio = f
            .extra
            .get("max_ratio")
            .and_then(Value::as_f64)
            .unwrap_or(24_000_000.0);
        filters_json.insert(
            label.clone(),
            json!({
                "min_area": f.min_area.unwrap_or(0.0) as i64,
                "max_area": f.max_area.unwrap_or(24_000_000.0) as i64,
                "min_score": f.min_score.unwrap_or(0.5),
                "min_ratio": min_ratio,
                "max_ratio": max_ratio,
                "mask": mask_val,
            }),
        );
        object_thresholds.insert(label.clone(), json!(f.threshold.unwrap_or(0.7)));
    }

    let mut attributes_map = model.attributes_map.clone();
    let mut all_attrs: Vec<String> = attributes_map
        .values()
        .flat_map(|v| v.iter().cloned())
        .collect();
    all_attrs.sort();
    all_attrs.dedup();
    if cam.camera_type == "lpr" {
        for vals in attributes_map.values_mut() {
            vals.retain(|a| a != "license_plate");
        }
        all_attrs.retain(|a| a != "license_plate");
    }

    let non_logo_attributes = vec!["face".to_string(), "license_plate".to_string()];
    let all_attribute_logos: Vec<String> = all_attrs
        .iter()
        .filter(|a| !non_logo_attributes.contains(a))
        .cloned()
        .collect();
    let lp_objects: Vec<String> = model
        .attributes_map
        .iter()
        .filter(|(_, attrs)| attrs.iter().any(|a| a == "license_plate"))
        .map(|(label, _)| label.clone())
        .collect();

    let mut zones_json = Map::new();
    for (zname, z) in &cam.zones {
        let contour: Vec<[i64; 2]> = parse_polygon_points(&z.coordinates, width, height)
            .into_iter()
            .map(|p| [p[0].round() as i64, p[1].round() as i64])
            .collect();
        let z_filters = z.extra.get("filters").cloned().unwrap_or_else(|| json!({}));
        let z_distances = z
            .extra
            .get("distances")
            .cloned()
            .unwrap_or_else(|| json!([]));
        let z_speed = z
            .extra
            .get("speed_threshold")
            .cloned()
            .unwrap_or(Value::Null);
        let z_color = z
            .extra
            .get("color")
            .cloned()
            .unwrap_or_else(|| json!([0, 0, 255]));
        zones_json.insert(
            zname.clone(),
            json!({
                "contour": contour,
                "enabled": z.enabled,
                "inertia": z.inertia.unwrap_or(3) as i64,
                "loitering_time": z.loitering_time.unwrap_or(0.0),
                "objects": z.objects,
                "filters": z_filters,
                "distances": z_distances,
                "speed_threshold": z_speed,
                "color": z_color,
            }),
        );
    }

    let autotracking = &cam.onvif.autotracking;
    let zooming = autotracking.zooming.as_deref().unwrap_or("disabled");
    let zoom_factor = autotracking
        .extra
        .get("zoom_factor")
        .and_then(Value::as_f64)
        .unwrap_or(0.3);
    let movement_weights: Vec<f64> = autotracking
        .extra
        .get("movement_weights")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_f64).collect())
        .unwrap_or_default();

    let pre_capture = cam
        .record
        .alerts
        .pre_capture
        .max(cam.record.detections.pre_capture);

    let mqtt_enabled = cam
        .mqtt
        .get("enabled")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let mqtt_timestamp = cam
        .mqtt
        .get("timestamp")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let mqtt_bbox = cam
        .mqtt
        .get("bounding_box")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let mqtt_crop = cam
        .mqtt
        .get("crop")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let mqtt_height = cam
        .mqtt
        .get("height")
        .and_then(Value::as_u64)
        .unwrap_or(270) as u32;
    let mqtt_quality = cam
        .mqtt
        .get("quality")
        .and_then(Value::as_u64)
        .unwrap_or(70) as u8;
    let mqtt_req_zones: Vec<String> = cam
        .mqtt
        .get("required_zones")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();

    let frame_socket = core_cfg
        .cache_dir
        .join(format!("frames_{cam_name}.sock"))
        .to_string_lossy()
        .to_string();

    let labelmap = load_merged_labelmap(model);

    let config_json = json!({
        "name": cam_name,
        "width": width,
        "height": height,
        "model_width": model.width,
        "model_height": model.height,
        "input_pixel_format": model.input_pixel_format,
        "detect_enabled": cam.detect.enabled,
        "min_initialized": min_initialized,
        "max_disappeared": max_disappeared,
        "stationary_interval": stationary_interval,
        "stationary_threshold": stationary_threshold,
        "max_frames_default": Value::Null,
        "max_frames_objects": {},
        "stationary_classifier": true,
        "track": cam.objects.track,
        "filters": Value::Object(filters_json),
        "attributes_map": attributes_map,
        "all_attributes": all_attrs,
        "motion": {
            "enabled": cam.motion.enabled,
            "threshold": cam.motion.threshold,
            "lightning_threshold": cam.motion.extra.get("lightning_threshold").and_then(Value::as_f64).unwrap_or(0.8),
            "skip_motion_threshold": cam.motion.extra.get("skip_motion_threshold").and_then(Value::as_f64),
            "improve_contrast": cam.motion.improve_contrast,
            "contour_area": Some(cam.motion.contour_area),
            "frame_alpha": cam.motion.extra.get("frame_alpha").and_then(Value::as_f64).unwrap_or(0.01),
            "frame_height": Some(motion_frame_height),
            "mask": motion_mask_rle,
        },
        "autotracking": {
            "enabled": autotracking.enabled,
            "enabled_in_config": autotracking.enabled,
            "track": autotracking.track,
            "zooming": zooming != "disabled",
            "motion_mask": full_motion_mask_rle,
        },
    });

    let state_json = json!({
        "detect_fps": cam.detect.fps as f64,
        "width": width as i64,
        "height": height as i64,
        "stationary_threshold": stationary_threshold,
        "track_labels": cam.objects.track,
        "object_thresholds": Value::Object(object_thresholds),
        "zones": Value::Object(zones_json),
        "snapshots": {
            "enabled": cam.snapshots.enabled,
            "clean_copy": cam.snapshots.clean_copy,
            "timestamp": cam.snapshots.timestamp,
            "bounding_box": cam.snapshots.bounding_box,
            "crop": cam.snapshots.crop,
            "height": cam.snapshots.height,
            "required_zones": cam.snapshots.required_zones,
            "quality": cam.snapshots.quality,
        },
        "record_enabled": cam.record.enabled,
        "record_event_pre_capture": pre_capture,
        "review": {
            "alerts": {
                "enabled": cam.review.alerts.enabled,
                "labels": cam.review.alerts.labels,
                "required_zones": cam.review.alerts.required_zones,
            },
            "detections": {
                "enabled": cam.review.detections.enabled,
                "labels": cam.review.detections.labels,
                "required_zones": cam.review.detections.required_zones,
            },
        },
        "mqtt": {
            "enabled": mqtt_enabled,
            "timestamp": mqtt_timestamp,
            "bounding_box": mqtt_bbox,
            "crop": mqtt_crop,
            "height": mqtt_height,
            "required_zones": mqtt_req_zones,
            "quality": mqtt_quality,
        },
        "motion_mqtt_off_delay": cam.motion.extra.get("mqtt_off_delay").and_then(Value::as_f64).unwrap_or(30.0),
        "motion_mask": full_motion_mask_rle,
        "timestamp_style": {
            "position": "tl",
            "format": "%m/%d/%Y %H:%M:%S",
            "color": [255, 255, 255],
            "effect": Value::Null,
            "thickness": 2,
        },
        "best_image_timeout": 60.0,
        "face_recognition_min_obj_area": if cam.face_recognition.enabled {
            cam.face_recognition.extra.get("min_area").and_then(Value::as_i64).unwrap_or(500) * 6
        } else {
            0
        },
        "lpr_min_obj_area": if cam.lpr.enabled && !cam.objects.track.iter().any(|l| l == "license_plate") {
            cam.lpr.extra.get("min_area").and_then(Value::as_i64).unwrap_or(1000) * 20
        } else {
            0
        },
        "lp_objects": lp_objects,
        "colormap": {},
        "all_attributes": all_attrs,
        "all_attribute_logos": all_attribute_logos,
        "non_logo_attributes": non_logo_attributes,
        "attributes_map": model.attributes_map,
        "unit_system": full_cfg.ui.unit_system.as_deref().unwrap_or("metric"),
        "clips_dir": core_cfg.clips_dir,
        "thumb_dir": core_cfg.thumb_dir,
        "is_replay": cam_name.starts_with("_replay_"),
        "autotracking": {
            "enabled": autotracking.enabled,
            "enabled_in_config": autotracking.enabled,
            "required_zones": autotracking.required_zones,
            "track": autotracking.track,
            "zooming": zooming,
            "zoom_factor": zoom_factor,
            "movement_weights": movement_weights,
        },
    });

    json!({
        "command": "camera",
        "name": cam_name,
        "runner": runner_name,
        "enabled": cam.enabled,
        "region_grid": region_grid,
        "frame_socket": frame_socket,
        "ptz_path": Value::Null,
        "labelmap": labelmap,
        "refresh": refresh,
        "config": config_json,
        "state": state_json,
    })
}

/// Build the full `ServerConfig` JSON sent as line 1 to `frigate-detector`.
pub fn build_detector_server_config(
    cfg: &FrigateConfig,
    core_cfg: &CoreConfig,
    shm_dir: &str,
    cache_dir: &str,
) -> (Value, Vec<RunnerPlan>) {
    let plans = plan_detector_runners(cfg);
    let runners: Vec<Value> = plans
        .iter()
        .map(|plan| {
            json!({
                "name": plan.name,
                "path": plan.model.path,
                "model_type": plan.model.model_type,
                "width": plan.model.width,
                "height": plan.model.height,
                "input_tensor": plan.model.input_tensor,
                "input_dtype": plan.model.input_dtype,
                "device": plan.device,
                "stats_path": format!("/dev/shm/frigate_detector_{}", plan.index),
            })
        })
        .collect();

    let tensorrt_fp16 = std::env::var("USE_FP16")
        .map(|v| v.eq_ignore_ascii_case("true") || v == "1")
        .unwrap_or(false);
    let migraphx_library = std::env::var("MIGRAPHX_DYLIB_PATH")
        .ok()
        .filter(|p| !p.is_empty() && Path::new(p).exists());
    let enrichment_socket = std::env::var("FRIGATE_ENRICHMENT_SOCKET")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "/tmp/cache/enrichment.sock".to_string());

    let server_cfg = json!({
        "runners": runners,
        "output_endpoint": "ipc:///tmp/cache/tracked_objects",
        "shm_dir": shm_dir,
        "cache_dir": cache_dir,
        "camera_stats_path": "/dev/shm/frigate_detector_cameras.json",
        "enrichment_socket": enrichment_socket,
        "embeddings": build_embeddings_config(cfg, core_cfg),
        "tensorrt_fp16": tensorrt_fp16,
        "migraphx_library": migraphx_library,
        "state_ipc": {
            "proxy_pub": core_cfg.ipc.proxy_pub,
            "proxy_sub": core_cfg.ipc.proxy_sub,
            "comms": core_cfg.ipc.core_comms,
        }
    });
    (server_cfg, plans)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_model_without_path_uses_yolox_nano() {
        let m = resolve_model_spec(None);
        assert_eq!(m.path, "/yolox_nano.onnx");
        assert_eq!(m.model_type, "yolox");
        assert_eq!(m.width, 416);
        assert_eq!(m.height, 416);
        assert_eq!(m.input_tensor, "nchw");
        assert_eq!(m.input_pixel_format, "bgr");
        assert_eq!(m.input_dtype, "float_denorm");
    }

    #[test]
    fn custom_model_honors_user_settings_and_defaults_to_ssd() {
        let custom = ModelEntryConfig {
            path: Some("/models/custom.onnx".to_string()),
            width: Some(640),
            height: Some(640),
            input_tensor: Some("nchw".to_string()),
            input_dtype: Some("float".to_string()),
            ..Default::default()
        };
        let m = resolve_model_spec(Some(&custom));
        assert_eq!(m.path, "/models/custom.onnx");
        assert_eq!(m.model_type, "ssd");
        assert_eq!(m.width, 640);
        assert_eq!(m.height, 640);
        assert_eq!(m.input_tensor, "nchw");
        assert_eq!(m.input_dtype, "float");
    }

    #[test]
    fn rasterizes_polygon_mask_into_valid_rle() {
        let polys = vec![vec![[1.0, 1.0], [3.0, 1.0], [3.0, 3.0], [1.0, 3.0]]];
        let rle = rasterize_polygons_rle(&polys, 4, 4);
        assert_eq!(rle.iter().sum::<usize>(), 16);
        assert!(rle.len() > 1);
    }

    #[test]
    fn server_config_includes_embeddings_and_camera_setup_has_region_grid() {
        let yaml = r#"
cameras:
  front:
    enabled: true
    detect:
      width: 1280
      height: 720
      fps: 5
    zones:
      yard:
        coordinates: "0.1,0.1,0.9,0.1,0.9,0.9,0.1,0.9"
"#;
        let cfg = FrigateConfig::parse_yaml(yaml).unwrap();
        let core = crate::supervision::core_config_from_frigate(&cfg, Path::new("/config"));
        let (server_cfg, plans) =
            build_detector_server_config(&cfg, &core, "/dev/shm", "/config/model_cache");
        assert_eq!(plans.len(), 1);
        assert_eq!(server_cfg["runners"][0]["path"], json!("/yolox_nano.onnx"));
        assert!(server_cfg["embeddings"].is_object());
        assert_eq!(
            server_cfg["embeddings"]["cameras"]["front"]["detect_width"],
            json!(1280)
        );

        let cmd = build_camera_setup_command(
            "front",
            &cfg.cameras["front"],
            &cfg,
            &core,
            &plans[0].name,
            &plans[0].model,
            create_empty_region_grid(),
            false,
        );
        assert_eq!(cmd["command"], json!("camera"));
        assert_eq!(cmd["name"], json!("front"));
        assert_eq!(cmd["region_grid"].as_array().unwrap().len(), 8);
        assert_eq!(cmd["config"]["width"], json!(1280));
        assert!(cmd["state"]["zones"]["yard"].is_object());

        frigate_detector::config::ServerConfig::from_json(&server_cfg.to_string()).unwrap();
        serde_json::from_value::<frigate_detector::host::Command>(cmd).unwrap();
    }
}
