//! Supervision of the `frigate-detector` child process (port of
//! `frigate/object_detection/base.py:InferenceServer`).
//!
//! Speaks line-delimited JSON over `stdin` (`ServerConfig` first line, then
//! `Command` lines), reads `<LEVEL> <message>` log lines from `stdout`/`stderr`,
//! monitors `/dev/shm/frigate_detector_<idx>` for stalled inference, and
//! restarts with crash-loop protection (max 5 restarts in 60s).

use std::collections::VecDeque;
use std::fs::OpenOptions;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use memmap2::MmapMut;
use serde_json::{Value, json};

const MAX_RESTARTS: usize = 5;
const RESTART_WINDOW: Duration = Duration::from_secs(60);
const RECOVERY_TIMEOUT: Duration = Duration::from_secs(30);
const STOP_TIMEOUT: Duration = Duration::from_secs(5);

struct ChildState {
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    restart_requested: bool,
}

pub struct InferenceSupervisor {
    binary: PathBuf,
    server_config: Mutex<Value>,
    cached_commands: Mutex<Vec<Value>>,
    runner_stats_paths: Vec<PathBuf>,
    state: Arc<Mutex<ChildState>>,
    stop: Arc<AtomicBool>,
    alive: Arc<AtomicBool>,
    generation: Arc<AtomicU64>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl InferenceSupervisor {
    pub fn new(binary: PathBuf, server_config: Value, runner_count: usize) -> Arc<Self> {
        let mut stats_paths = Vec::with_capacity(runner_count);
        for idx in 0..runner_count {
            let p = PathBuf::from(format!("/dev/shm/frigate_detector_{idx}"));
            let _ = ensure_stats_shm(&p);
            stats_paths.push(p);
        }

        Arc::new(Self {
            binary,
            server_config: Mutex::new(server_config),
            cached_commands: Mutex::new(Vec::new()),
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

    /// Send a JSON command line to `frigate-detector` and cache replayable commands.
    pub fn send_command(&self, cmd: Value, cache_for_replay: bool) {
        if cache_for_replay && let Ok(mut cached) = self.cached_commands.lock() {
            cached.push(cmd.clone());
        }
        if let Ok(mut st) = self.state.lock()
            && let Some(ref mut stdin) = st.stdin
            && let Ok(line) = serde_json::to_string(&cmd)
        {
            let _ = writeln!(stdin, "{line}");
            let _ = stdin.flush();
        }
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

            // Write initial ServerConfig + replay cached commands
            if let Some(ref mut sin) = stdin {
                if let Ok(cfg) = self.server_config.lock()
                    && let Ok(line) = serde_json::to_string(&*cfg)
                {
                    let _ = writeln!(sin, "{line}");
                }
                if let Ok(cached) = self.cached_commands.lock() {
                    for c in cached.iter() {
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

/// Build the minimal default `ServerConfig` JSON sent as line 1 to `frigate-detector`.
pub fn build_detector_server_config(
    cfg: &frigate_config::FrigateConfig,
    shm_dir: &str,
    cache_dir: &str,
) -> (Value, usize) {
    let mut runners = Vec::new();
    let mut idx = 0usize;
    for model in &cfg.models {
        let devs = if model.devices.is_empty() {
            vec!["onnx:CPU".to_string()]
        } else {
            model.devices.clone()
        };
        for dev in devs {
            runners.push(json!({
                "name": format!("detector_{idx}"),
                "path": model.path.clone().unwrap_or_default(),
                "model_type": model.model_type.clone().unwrap_or_else(|| "yolo-generic".to_string()),
                "width": model.width.unwrap_or(320),
                "height": model.height.unwrap_or(320),
                "input_tensor": "nhwc",
                "input_dtype": "int",
                "device": dev,
                "stats_path": format!("/dev/shm/frigate_detector_{idx}"),
            }));
            idx += 1;
        }
    }
    if runners.is_empty() {
        runners.push(json!({
            "name": "detector_0",
            "path": "",
            "model_type": "yolo-generic",
            "width": 320,
            "height": 320,
            "input_tensor": "nhwc",
            "input_dtype": "int",
            "device": "onnx:CPU",
            "stats_path": "/dev/shm/frigate_detector_0",
        }));
        idx = 1;
    }

    let server_cfg = json!({
        "runners": runners,
        "output_endpoint": "ipc:///tmp/cache/tracked_objects",
        "shm_dir": shm_dir,
        "cache_dir": cache_dir,
        "camera_stats_path": "/dev/shm/frigate_detector_cameras.json",
        "enrichment_socket": "/tmp/cache/enrichment.sock",
        "tensorrt_fp16": false,
        "state_ipc": {
            "proxy_pub": "ipc:///tmp/cache/proxy_pub",
            "proxy_sub": "ipc:///tmp/cache/proxy_sub",
            "comms": "ipc:///tmp/cache/core_comms",
        }
    });
    (server_cfg, idx)
}
