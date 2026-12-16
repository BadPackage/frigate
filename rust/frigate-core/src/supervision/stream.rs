//! Supervision of the `frigate-stream session` connection over
//! `/tmp/frigate-stream/control.sock` (port of `frigate/video/stream_server.py`).
//!
//! Sends startup `Config` JSON + subsequent `Command` JSON lines, parses
//! `SEGMENT <json>` lines directly into `BookkeepingManager::reports()`, and
//! performs clean half-close (`SHUT_WR`) shutdown with 25s drain timeout.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Write};
use std::net::Shutdown;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::bookkeeping::recordings::{SegmentReport, SegmentReportStore};

const MAX_RESTARTS: usize = 5;
const RESTART_WINDOW: Duration = Duration::from_secs(60);
const STOP_TIMEOUT: Duration = Duration::from_secs(25);

pub struct StreamSupervisor {
    socket_path: PathBuf,
    startup_config: Mutex<Value>,
    cached_commands: Mutex<Vec<Value>>,
    reports: Arc<SegmentReportStore>,
    writer: Mutex<Option<UnixStream>>,
    stop: Arc<AtomicBool>,
    connected: Arc<AtomicBool>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl StreamSupervisor {
    pub fn new(
        socket_path: PathBuf,
        startup_config: Value,
        reports: Arc<SegmentReportStore>,
    ) -> Arc<Self> {
        Arc::new(Self {
            socket_path,
            startup_config: Mutex::new(startup_config),
            cached_commands: Mutex::new(Vec::new()),
            reports,
            writer: Mutex::new(None),
            stop: Arc::new(AtomicBool::new(false)),
            connected: Arc::new(AtomicBool::new(false)),
            thread: Mutex::new(None),
        })
    }

    pub fn is_connected(&self) -> bool {
        self.connected.load(Ordering::Acquire)
    }

    pub fn send_command(&self, cmd: Value, cache_for_replay: bool) {
        if cache_for_replay && let Ok(mut cached) = self.cached_commands.lock() {
            cached.push(cmd.clone());
        }
        if let Ok(mut guard) = self.writer.lock()
            && let Some(ref mut stream) = *guard
            && let Ok(line) = serde_json::to_string(&cmd)
        {
            let _ = writeln!(stream, "{line}");
            let _ = stream.flush();
        }
    }

    pub fn reconnect_stream(&self, stream_name: &str) {
        self.send_command(
            json!({ "command": "reconnect", "name": stream_name }),
            false,
        );
    }

    pub fn start(self: &Arc<Self>) {
        let sup = Arc::clone(self);
        let handle = thread::Builder::new()
            .name("stream_supervisor".to_string())
            .spawn(move || sup.supervise_loop())
            .ok();
        if let Ok(mut t) = self.thread.lock() {
            *t = handle;
        }
    }

    fn supervise_loop(self: Arc<Self>) {
        let mut restarts: VecDeque<Instant> = VecDeque::new();
        let mut wait_start: Option<Instant> = None;

        while !self.stop.load(Ordering::Acquire) {
            let stream = match UnixStream::connect(&self.socket_path) {
                Ok(s) => {
                    wait_start = None;
                    s
                }
                Err(_) => {
                    let started = wait_start.get_or_insert_with(Instant::now);
                    if started.elapsed() > Duration::from_secs(30) {
                        error!(
                            "Still waiting for frigate-stream control socket {}",
                            self.socket_path.display()
                        );
                        wait_start = Some(Instant::now());
                    }
                    thread::sleep(Duration::from_secs(1));
                    continue;
                }
            };

            let Ok(mut writer_clone) = stream.try_clone() else {
                thread::sleep(Duration::from_secs(1));
                continue;
            };

            // Send initial startup config + replayed commands
            if let Ok(cfg) = self.startup_config.lock()
                && let Ok(line) = serde_json::to_string(&*cfg)
            {
                let _ = writeln!(writer_clone, "{line}");
            }
            if let Ok(cached) = self.cached_commands.lock() {
                for c in cached.iter() {
                    if let Ok(line) = serde_json::to_string(c) {
                        let _ = writeln!(writer_clone, "{line}");
                    }
                }
            }
            let _ = writer_clone.flush();

            if let Ok(mut w) = self.writer.lock() {
                *w = Some(writer_clone);
            }
            self.connected.store(true, Ordering::Release);
            info!(
                "Connected to frigate-stream session via {}",
                self.socket_path.display()
            );

            let reader = BufReader::new(stream);
            for line in reader.lines().map_while(Result::ok) {
                if let Some(json_str) = line.strip_prefix("SEGMENT ") {
                    if let Ok(report) = serde_json::from_str::<SegmentReport>(json_str) {
                        self.reports.push(report);
                    }
                } else {
                    log_stream_line(&line);
                }
            }

            self.connected.store(false, Ordering::Release);
            if let Ok(mut w) = self.writer.lock() {
                *w = None;
            }

            if self.stop.load(Ordering::Acquire) {
                break;
            }

            warning!("frigate-stream session disconnected");
            let now = Instant::now();
            while let Some(front) = restarts.front() {
                if now.duration_since(*front) > RESTART_WINDOW {
                    restarts.pop_front();
                } else {
                    break;
                }
            }
            restarts.push_back(now);
            if restarts.len() > MAX_RESTARTS {
                error!("frigate-stream exceeded {MAX_RESTARTS} disconnects in 60s");
                return;
            }
            thread::sleep(Duration::from_secs(1));
        }
    }

    /// Graceful half-close (`SHUT_WR`) so `frigate-stream session` finishes
    /// active segments and emits final `SEGMENT` reports before exit.
    pub fn stop(&self) {
        self.stop.store(true, Ordering::Release);
        if let Ok(w) = self.writer.lock()
            && let Some(ref stream) = *w
        {
            let _ = stream.shutdown(Shutdown::Write);
        }

        let deadline = Instant::now() + STOP_TIMEOUT;
        while Instant::now() < deadline && self.connected.load(Ordering::Acquire) {
            thread::sleep(Duration::from_millis(100));
        }

        if let Ok(mut w) = self.writer.lock()
            && let Some(stream) = w.take()
        {
            let _ = stream.shutdown(Shutdown::Both);
        }
        if let Ok(mut t) = self.thread.lock()
            && let Some(h) = t.take()
        {
            let _ = h.join();
        }
    }
}

fn log_stream_line(line: &str) {
    let (level, msg) = line.split_once(' ').unwrap_or(("DEBUG", line));
    match level {
        "ERROR" => error!("[stream] {msg}"),
        "WARNING" | "WARN" => warning!("[stream] {msg}"),
        "INFO" => info!("[stream] {msg}"),
        "DEBUG" => debug!("[stream] {msg}"),
        _ => debug!("[stream] {line}"),
    }
}

/// Build the startup `Config` JSON sent as line 1 to `frigate-stream session`.
pub fn build_stream_startup_config(
    cfg: &frigate_config::FrigateConfig,
    session_id: &str,
    cache_dir: &str,
    clips_dir: &str,
) -> Value {
    let mut streams = serde_json::Map::new();
    for (name, v) in &cfg.restream.streams {
        let srcs = match v {
            Value::String(s) => vec![json!(s)],
            Value::Array(arr) => arr.clone(),
            _ => Vec::new(),
        };
        streams.insert(name.clone(), Value::Array(srcs));
    }

    let mut cameras = serde_json::Map::new();
    for (name, cam) in &cfg.cameras {
        if !cam.enabled {
            continue;
        }
        let detect_src = cam
            .ffmpeg
            .inputs
            .iter()
            .find(|i| i.roles.iter().any(|r| r == "detect"))
            .map(|i| i.path.clone())
            .unwrap_or_default();
        let record_src = cam
            .ffmpeg
            .inputs
            .iter()
            .find(|i| i.roles.iter().any(|r| r == "record"))
            .map(|i| i.path.clone());
        cameras.insert(
            name.clone(),
            json!({
                "enabled": cam.enabled,
                "detect": {
                    "source": detect_src,
                    "width": cam.detect.width.unwrap_or(1280),
                    "height": cam.detect.height.unwrap_or(720),
                    "fps": cam.detect.fps,
                },
                "record": {
                    "enabled": cam.record.enabled,
                    "source": record_src,
                },
            }),
        );
    }

    json!({
        "api_listen": "127.0.0.1:1984",
        "ffmpeg_path": "ffmpeg",
        "ffmpeg_hardware": "none",
        "shm_dir": "/dev/shm",
        "cache_dir": cache_dir,
        "stats_path": "/dev/shm/frigate_stream.json",
        "session": session_id,
        "debug": false,
        "retry_interval": 10.0,
        "streams": Value::Object(streams),
        "cameras": Value::Object(cameras),
        "output": {
            "clips_dir": clips_dir,
        },
    })
}
