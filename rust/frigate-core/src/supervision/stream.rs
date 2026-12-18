//! The stream session sends `SEGMENT` reports over `/tmp/frigate-stream/control.sock`.
//! On shutdown, half-close the socket and allow 25 seconds to drain final reports.

use std::collections::{BTreeMap, VecDeque};
use std::io::{BufRead, BufReader, Write};
use std::net::Shutdown;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use frigate_config::{CameraConfig, FrigateConfig, resolve_ffmpeg_path_for_service};
use serde_json::{Map, Value, json};

use crate::bookkeeping::recordings::{SegmentReport, SegmentReportStore};
use crate::config::CoreIpcConfig;

const MAX_RESTARTS: usize = 5;
const RESTART_WINDOW: Duration = Duration::from_secs(60);
const STOP_TIMEOUT: Duration = Duration::from_secs(25);
const DEFAULT_DETECT_SLOTS: usize = 8;
const INTERNAL_STREAM_PREFIX: &str = "_frigate_";
const RESTREAM_PORT: u16 = 8554;

pub struct StreamSupervisor {
    socket_path: PathBuf,
    startup_config: Mutex<Value>,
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

    pub fn send_command(&self, cmd: Value) {
        if let Ok(mut guard) = self.writer.lock()
            && let Some(ref mut stream) = *guard
            && let Ok(line) = serde_json::to_string(&cmd)
        {
            let _ = writeln!(stream, "{line}");
            let _ = stream.flush();
        }
    }

    pub fn reconnect_stream(&self, stream_name: &str) {
        self.send_command(json!({ "command": "reconnect", "name": stream_name }));
    }

    /// Push a live camera config + internal streams + output config update to
    /// `frigate-stream session`, updating the stored startup config so any
    /// reconnect replays the latest state.
    pub fn sync_camera(&self, cfg: &FrigateConfig, cam_name: &str, clips_dir: &str) {
        let streams = build_configured_streams(cfg);
        if let Some(cam) = cfg.cameras.get(cam_name) {
            if !cam.ffmpeg.inputs.is_empty() {
                let (cam_json, internal_streams) =
                    build_camera_server_config(cam_name, cam, &streams);
                for (sname, srcs) in &internal_streams {
                    if let Ok(mut sc) = self.startup_config.lock()
                        && let Some(map) = sc.get_mut("streams").and_then(Value::as_object_mut)
                    {
                        map.insert(sname.clone(), json!(srcs));
                    }
                    self.send_command(json!({
                        "command": "stream",
                        "name": sname,
                        "sources": srcs,
                    }));
                }
                if let Ok(mut sc) = self.startup_config.lock()
                    && let Some(cams) = sc.get_mut("cameras").and_then(Value::as_object_mut)
                {
                    cams.insert(cam_name.to_string(), cam_json.clone());
                }
                self.send_command(json!({
                    "command": "camera",
                    "name": cam_name,
                    "config": cam_json,
                }));
            }
        } else {
            if let Ok(mut sc) = self.startup_config.lock()
                && let Some(cams) = sc.get_mut("cameras").and_then(Value::as_object_mut)
            {
                cams.remove(cam_name);
            }
            self.send_command(json!({
                "command": "remove_camera",
                "name": cam_name,
            }));
        }

        let output_json = build_output_config(cfg, clips_dir);
        if let Ok(mut sc) = self.startup_config.lock() {
            sc["output"] = output_json.clone();
        }
        self.send_command(json!({
            "command": "output",
            "config": output_json,
        }));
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

            if let Ok(cfg) = self.startup_config.lock()
                && let Ok(line) = serde_json::to_string(&*cfg)
            {
                let _ = writeln!(writer_clone, "{line}");
                let _ = writer_clone.flush();
            }

            if let Ok(mut w) = self.writer.lock() {
                *w = Some(writer_clone);
            }
            self.connected.store(true, Ordering::Release);
            info!("Connected to frigate-stream control socket");

            let reader = BufReader::new(stream);
            for line in reader.lines().map_while(Result::ok) {
                if let Some(json_str) = line.strip_prefix("SEGMENT ") {
                    match serde_json::from_str::<SegmentReport>(json_str) {
                        Ok(report) => self.reports.push(report),
                        Err(e) => warning!("Failed parsing stream SEGMENT report: {e}"),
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

            warning!("frigate-stream session disconnected; reconnecting");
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
                error!("frigate-stream session exceeded {MAX_RESTARTS} disconnects in 60s");
                thread::sleep(Duration::from_secs(5));
            } else {
                thread::sleep(Duration::from_secs(1));
            }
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
        "ERROR" => error!(target: "frigate.stream", "{msg}"),
        "WARNING" | "WARN" => warning!(target: "frigate.stream", "{msg}"),
        "INFO" => info!(target: "frigate.stream", "{msg}"),
        "DEBUG" => debug!(target: "frigate.stream", "{msg}"),
        _ => debug!(target: "frigate.stream", "{line}"),
    }
}

fn arg_list(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::String(s)) => s.split_whitespace().map(String::from).collect(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|x| x.as_str().map(String::from))
            .collect(),
        _ => Vec::new(),
    }
}

fn has_nvidia_gpu() -> bool {
    if let Ok(mut entries) = std::fs::read_dir("/proc/driver/nvidia/gpus")
        && entries.next().is_some()
    {
        return true;
    }
    Path::new("/dev/nvidia0").exists()
}

fn auto_detect_hwaccel() -> &'static str {
    if has_nvidia_gpu() {
        "cuda"
    } else if Path::new("/dev/dri/renderD128").exists() {
        "vaapi"
    } else {
        "none"
    }
}

fn hwaccel_from_parts(parts: &[String]) -> &'static str {
    let joined = parts.join(" ");
    if joined.contains("-hwaccel cuda") {
        "cuda"
    } else if joined.contains("-hwaccel vaapi") {
        "vaapi"
    } else {
        "none"
    }
}

fn hwaccel_for_with(v: Option<&Value>, auto_detect: impl FnOnce() -> &'static str) -> &'static str {
    match v {
        None | Some(Value::Null) => auto_detect(),
        Some(Value::String(preset)) => match preset.trim() {
            "" | "auto" | "preset-auto" => auto_detect(),
            "none" | "preset-none" => "none",
            "preset-nvidia"
            | "preset-nvidia-h264"
            | "preset-nvidia-h265"
            | "preset-nvidia-mjpeg" => "cuda",
            "preset-vaapi" => "vaapi",
            _ => hwaccel_from_parts(&arg_list(v)),
        },
        // Explicit empty array (`hwaccel_args: []`) disables hwaccel.
        Some(Value::Array(arr)) if arr.is_empty() => "none",
        Some(_) => hwaccel_from_parts(&arg_list(v)),
    }
}

pub(crate) fn hwaccel_for(v: Option<&Value>) -> &'static str {
    hwaccel_for_with(v, auto_detect_hwaccel)
}

fn hwaccel_device(v: Option<&Value>) -> Option<String> {
    let parts = arg_list(v);
    let idx = parts.iter().position(|p| p == "-hwaccel_device")?;
    parts.get(idx + 1).cloned()
}

fn record_audio_for(v: Option<&Value>) -> &'static str {
    if let Some(Value::String(preset)) = v {
        match preset.as_str() {
            "preset-record-generic" => return "none",
            "preset-record-generic-audio-aac" => return "aac",
            "preset-record-generic-audio-copy" => return "copy",
            s if s.starts_with("preset-") => return "none",
            _ => {}
        }
    }
    let parts = arg_list(v);
    if parts.is_empty() {
        // Default record preset in Frigate is preset-record-generic-audio-aac
        return "aac";
    }
    if parts.iter().any(|p| p == "-an") {
        return "none";
    }
    for flag in ["-c:a", "-acodec", "-codec:a"] {
        if let Some(idx) = parts.iter().position(|p| p == flag)
            && let Some(codec) = parts.get(idx + 1)
        {
            return if codec == "copy" { "copy" } else { "aac" };
        }
    }
    if let Some(idx) = parts.iter().position(|p| p == "-c")
        && let Some(codec) = parts.get(idx + 1)
    {
        return if codec == "copy" { "copy" } else { "none" };
    }
    "none"
}

fn restream_name(path: &str, streams: &BTreeMap<String, Vec<String>>) -> Option<String> {
    let rest = path.strip_prefix("rtsp://")?;
    let host_and_path = match rest.find('@') {
        Some(at) if rest[..at].find('/').is_none() => &rest[at + 1..],
        _ => rest,
    };
    let (authority, path_part) = host_and_path.split_once('/')?;
    let is_local = authority == format!("127.0.0.1:{RESTREAM_PORT}")
        || authority == format!("localhost:{RESTREAM_PORT}");
    if !is_local {
        return None;
    }
    let name = path_part.split(['?', '#']).next().unwrap_or("");
    if streams.contains_key(name) {
        Some(name.to_string())
    } else {
        None
    }
}

fn input_source(cam: &CameraConfig, index: usize) -> String {
    let input = &cam.ffmpeg.inputs[index];
    let path = &input.path;
    let input_args = input.input_args.as_ref().or(cam.ffmpeg.input_args.as_ref());
    let preset = input_args.and_then(Value::as_str);
    let args = arg_list(input_args).join(" ");

    if path.starts_with("rtsp://") {
        if preset == Some("preset-rtsp-udp") || args.contains("-rtsp_transport udp") {
            return format!("{path}#transport=udp");
        }
        return path.clone();
    }

    if matches!(
        preset,
        Some("preset-http-jpeg-generic" | "preset-http-mjpeg-generic")
    ) {
        return format!("ffmpeg:{path}#video=h264");
    }

    format!("ffmpeg:{path}")
}

fn build_configured_streams(cfg: &FrigateConfig) -> BTreeMap<String, Vec<String>> {
    let mut streams = BTreeMap::new();
    for (name, v) in &cfg.restream.streams {
        let srcs: Vec<String> = match v {
            Value::String(s) => vec![s.clone()],
            Value::Array(arr) => arr
                .iter()
                .filter_map(|x| x.as_str().map(String::from))
                .collect(),
            _ => Vec::new(),
        };
        if !srcs.is_empty() {
            streams.insert(name.clone(), srcs);
        }
    }
    if cfg.birdseye.restream {
        streams.insert("birdseye".to_string(), vec!["birdseye:".to_string()]);
    }
    streams
}

fn build_camera_server_config(
    cam_name: &str,
    cam: &CameraConfig,
    streams: &BTreeMap<String, Vec<String>>,
) -> (Value, BTreeMap<String, Vec<String>>) {
    let mut inputs = Vec::new();
    let mut internal = BTreeMap::new();

    for (idx, inp) in cam.ffmpeg.inputs.iter().enumerate() {
        let stream_name = match restream_name(&inp.path, streams) {
            Some(name) => name,
            None => {
                let internal_name = format!("{INTERNAL_STREAM_PREFIX}{cam_name}_{idx}");
                internal.insert(internal_name.clone(), vec![input_source(cam, idx)]);
                internal_name
            }
        };
        let roles: Vec<&str> = inp
            .roles
            .iter()
            .filter_map(|r| match r.as_str() {
                "detect" => Some("detect"),
                "record" => Some("record"),
                "record_sub" => Some("record_sub"),
                "audio" => Some("audio"),
                _ => None,
            })
            .collect();
        inputs.push(json!({
            "stream": stream_name,
            "roles": roles,
        }));
    }

    let detect_input = cam
        .ffmpeg
        .inputs
        .iter()
        .find(|i| i.roles.iter().any(|r| r == "detect"))
        .or_else(|| cam.ffmpeg.inputs.first());
    let hwaccel_args = detect_input
        .and_then(|i| i.hwaccel_args.as_ref())
        .or(cam.ffmpeg.hwaccel_args.as_ref());

    let main_audio = record_audio_for(cam.ffmpeg.output_args.get("record"));
    let mut record_obj = Map::new();
    record_obj.insert("enabled".to_string(), json!(cam.record.enabled));
    record_obj.insert(
        "main".to_string(),
        json!({
            "segment_time": 10u32,
            "audio": main_audio,
        }),
    );
    if cam.record.sub.enabled {
        let sub_args = cam
            .ffmpeg
            .output_args
            .get("record_sub")
            .or_else(|| cam.ffmpeg.output_args.get("record"));
        record_obj.insert(
            "sub".to_string(),
            json!({
                "segment_time": 10u32,
                "audio": record_audio_for(sub_args),
            }),
        );
    }

    let audio_thresholds: BTreeMap<String, f64> = cam
        .audio
        .extra
        .get("filters")
        .and_then(Value::as_object)
        .map(|m| {
            m.iter()
                .filter_map(|(k, v)| {
                    v.get("threshold")
                        .and_then(Value::as_f64)
                        .map(|t| (k.clone(), t))
                })
                .collect()
        })
        .unwrap_or_default();
    let audio_labelmap: BTreeMap<String, String> = cam
        .audio
        .labelmap
        .iter()
        .map(|(k, v)| (k.to_string(), v.clone()))
        .collect();
    let audio_threads = cam
        .audio
        .extra
        .get("num_threads")
        .and_then(Value::as_u64)
        .unwrap_or(2) as usize;

    let cam_json = json!({
        "enabled": cam.enabled,
        "inputs": inputs,
        "detect": {
            "width": cam.detect.width.unwrap_or(1280),
            "height": cam.detect.height.unwrap_or(720),
            "fps": cam.detect.fps as f64,
            "slots": DEFAULT_DETECT_SLOTS,
            "hwaccel": hwaccel_for(hwaccel_args),
            "device": hwaccel_device(hwaccel_args),
        },
        "record": Value::Object(record_obj),
        "audio": {
            "enabled": cam.audio.enabled,
            "min_volume": cam.audio.min_volume.unwrap_or(500) as f64,
            "listen": cam.audio.listen,
            "thresholds": audio_thresholds,
            "labelmap": audio_labelmap,
            "threads": audio_threads,
        },
        "transcription": cam.enabled && cam.audio_transcription.enabled && cam.audio_transcription.live_enabled,
    });
    (cam_json, internal)
}

fn normalize_birdseye_mode(mode: &str) -> &'static str {
    match mode {
        "continuous" => "continuous",
        "motion" => "motion",
        "alerts" => "alerts",
        "detections" => "detections",
        _ => "all_objects",
    }
}

fn preview_quality_params(quality: &str) -> (u32, i64, Option<i32>) {
    match quality {
        "very_low" => (45, 50_000, Some(31)),
        "low" => (55, 100_000, Some(28)),
        "high" => (80, 300_000, Some(15)),
        "very_high" => (90, 500_000, Some(10)),
        _ => (70, 200_000, Some(20)), // "medium"
    }
}

fn birdseye_logo_path() -> Option<String> {
    for candidate in [
        "/media/frigate/custom.png",
        "/opt/frigate/frigate/images/birdseye.png",
    ] {
        if Path::new(candidate).exists() {
            return Some(candidate.to_string());
        }
    }
    None
}

pub fn build_output_config(cfg: &FrigateConfig, clips_dir: &str) -> Value {
    let mut cameras = Map::new();
    for (name, cam) in &cfg.cameras {
        if name.starts_with("_replay_") {
            continue;
        }
        let width = cam.detect.width.unwrap_or(1280).max(2);
        let height = cam.detect.height.unwrap_or(720).max(2);
        let live_height = (cam.live.height.unwrap_or(720) / 2 * 2).max(2);
        let live_width =
            (((live_height as u64 * width as u64) / height as u64) as u32 / 2 * 2).max(2);
        let preview_quality = cam
            .record
            .extra
            .get("preview")
            .and_then(|p| p.get("quality"))
            .and_then(Value::as_str)
            .unwrap_or("medium");
        let (webp_q, bit_rate, qmax) = preview_quality_params(preview_quality);
        let birdseye_modes: Vec<&str> = cam
            .birdseye
            .modes
            .iter()
            .map(|m| normalize_birdseye_mode(m))
            .collect();
        cameras.insert(
            name.clone(),
            json!({
                "enabled": cam.enabled,
                "width": width,
                "height": height,
                "live_width": live_width,
                "live_height": live_height,
                "live_quality": cam.live.quality.unwrap_or(8) as i32,
                "record": cam.record.enabled,
                "preview_webp_quality": webp_q,
                "preview_bit_rate": bit_rate,
                "preview_qmax": qmax,
                "stationary_threshold": cam.detect.stationary.threshold.unwrap_or(50) as i64,
                "birdseye": cam.birdseye.enabled,
                "birdseye_modes": birdseye_modes,
                "birdseye_order": cam.birdseye.order as i64,
            }),
        );
    }

    let inactivity_threshold = cfg
        .birdseye
        .extra
        .get("inactivity_threshold")
        .and_then(Value::as_f64)
        .unwrap_or(30.0);
    let scaling_factor = cfg
        .birdseye
        .extra
        .get("layout")
        .and_then(|l| l.get("scaling_factor"))
        .and_then(Value::as_f64)
        .unwrap_or(2.0);
    let max_cameras = cfg
        .birdseye
        .extra
        .get("layout")
        .and_then(|l| l.get("max_cameras"))
        .and_then(Value::as_u64)
        .map(|v| v as usize);
    let idle_heartbeat_fps = cfg
        .birdseye
        .extra
        .get("idle_heartbeat_fps")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);

    json!({
        "clips_dir": clips_dir,
        "birdseye": {
            "enabled": cfg.birdseye.enabled,
            "restream": cfg.birdseye.restream,
            "width": cfg.birdseye.width,
            "height": cfg.birdseye.height,
            "quality": cfg.birdseye.quality as i32,
            "inactivity_threshold": inactivity_threshold,
            "scaling_factor": scaling_factor,
            "max_cameras": max_cameras,
            "idle_heartbeat_fps": idle_heartbeat_fps,
            "logo": birdseye_logo_path(),
        },
        "cameras": Value::Object(cameras),
    })
}

fn stun_server_from_webrtc(webrtc: Option<&Value>) -> String {
    let Some(servers) = webrtc
        .and_then(|w| w.get("ice_servers"))
        .and_then(Value::as_array)
    else {
        return String::new();
    };
    for server in servers {
        let Some(urls) = server.get("urls") else {
            continue;
        };
        let list: Vec<&str> = match urls {
            Value::String(s) => vec![s.as_str()],
            Value::Array(arr) => arr.iter().filter_map(Value::as_str).collect(),
            _ => Vec::new(),
        };
        for url in list {
            if let Some(rest) = url.strip_prefix("stun:") {
                let addr = rest.split('?').next().unwrap_or("");
                if !addr.is_empty() {
                    return if addr.contains(':') {
                        addr.to_string()
                    } else {
                        format!("{addr}:3478")
                    };
                }
            }
        }
    }
    String::new()
}

pub(crate) fn detect_onnxruntime_library() -> Option<String> {
    if let Ok(path) = std::env::var("ORT_DYLIB_PATH")
        && !path.is_empty()
        && Path::new(&path).exists()
    {
        return Some(path);
    }
    for dir in [
        "/usr/local/lib/onnxruntime",
        "/usr/local/lib/onnxruntime-openvino",
    ] {
        if let Ok(rd) = std::fs::read_dir(dir) {
            let mut libs: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("libonnxruntime.so"))
                })
                .collect();
            libs.sort();
            if let Some(first) = libs.first() {
                return Some(first.to_string_lossy().to_string());
            }
        }
    }
    None
}

fn build_transcription_config(cfg: &FrigateConfig, model_cache_dir: &str) -> Value {
    let any_enabled = cfg
        .cameras
        .values()
        .any(|c| c.enabled && c.audio_transcription.enabled);
    if !any_enabled {
        return Value::Null;
    }

    let language = cfg
        .audio_transcription
        .language
        .clone()
        .unwrap_or_else(|| "en".to_string());
    let device = cfg
        .audio_transcription
        .extra
        .get("device")
        .and_then(Value::as_str)
        .unwrap_or("AUTO")
        .to_string();
    let model = cfg
        .audio_transcription
        .extra
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("sherpa");
    let model_size = cfg
        .audio_transcription
        .extra
        .get("model_size")
        .and_then(Value::as_str)
        .unwrap_or("small");

    if let Some(provider) = cfg.genai.get(model) {
        return json!({
            "backend": "genai",
            "language": language,
            "device": device,
            "model_dir": model_cache_dir,
            "genai": {
                "provider": provider.provider,
                "base_url": provider.base_url,
                "api_key": provider.api_key,
                "model": provider.model,
                "timeout": 120.0,
                "provider_options": provider.provider_options,
            },
        });
    }

    if model_size == "large" {
        let enrich_sock = std::env::var("FRIGATE_ENRICHMENT_SOCKET")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "/tmp/cache/enrichment.sock".to_string());
        json!({
            "backend": "whisper",
            "language": language,
            "device": device,
            "model_dir": model_cache_dir,
            "enrichment_socket": enrich_sock,
        })
    } else {
        json!({
            "backend": "zipformer",
            "language": language,
            "device": device,
            "model_dir": model_cache_dir,
        })
    }
}

/// Build the startup `Config` JSON sent as line 1 to `frigate-stream session`,
/// matching `rust/frigate-stream/src/config.rs:Config` (`deny_unknown_fields`).
pub fn build_stream_startup_config(
    cfg: &FrigateConfig,
    ipc: &CoreIpcConfig,
    session_id: &str,
    cache_dir: &str,
    clips_dir: &str,
    model_cache_dir: &str,
) -> Value {
    let mut streams = build_configured_streams(cfg);

    let mut cameras = Map::new();
    for (name, cam) in &cfg.cameras {
        if !cam.enabled || cam.ffmpeg.inputs.is_empty() {
            continue;
        }
        let (cam_json, internal) = build_camera_server_config(name, cam, &streams);
        for (iname, srcs) in internal {
            streams.insert(iname, srcs);
        }
        cameras.insert(name.clone(), cam_json);
    }

    let rtsp = cfg.restream.rtsp.as_ref();
    let rtsp_listen = rtsp
        .and_then(|r| r.get("listen"))
        .and_then(Value::as_str)
        .unwrap_or(":8554");
    let rtsp_user = rtsp
        .and_then(|r| r.get("username"))
        .and_then(Value::as_str)
        .map(String::from);
    let rtsp_pass = rtsp
        .and_then(|r| r.get("password"))
        .and_then(Value::as_str)
        .map(String::from);

    let webrtc = cfg.restream.webrtc.as_ref();
    let webrtc_listen = webrtc
        .and_then(|w| w.get("listen"))
        .and_then(Value::as_str)
        .unwrap_or(":8555");
    let webrtc_candidates: Vec<String> = match webrtc
        .and_then(|w| w.get("candidates"))
        .and_then(Value::as_array)
    {
        Some(arr) => arr
            .iter()
            .filter_map(|v| v.as_str().map(String::from))
            .collect(),
        None => std::env::var("FRIGATE_GO2RTC_WEBRTC_CANDIDATE_INTERNAL")
            .ok()
            .filter(|s| !s.is_empty())
            .into_iter()
            .collect(),
    };

    let debug_stream = cfg.logger.default.eq_ignore_ascii_case("debug")
        || cfg
            .logger
            .logs
            .get("frigate.stream")
            .is_some_and(|l| l.eq_ignore_ascii_case("debug"));

    let retry_interval = cfg
        .ffmpeg
        .retry_interval
        .filter(|&v| v > 0.0)
        .unwrap_or(10.0);

    json!({
        "api_listen": "127.0.0.1:1984",
        "rtsp": {
            "listen": rtsp_listen,
            "username": rtsp_user,
            "password": rtsp_pass,
        },
        "webrtc": {
            "listen": webrtc_listen,
            "candidates": webrtc_candidates,
            "stun_server": stun_server_from_webrtc(webrtc),
        },
        "ffmpeg_path": resolve_ffmpeg_path_for_service(&cfg.ffmpeg.path, "ffmpeg", "http"),
        "ffmpeg_hardware": hwaccel_for(cfg.ffmpeg.hwaccel_args.as_ref()),
        "shm_dir": "/dev/shm",
        "cache_dir": cache_dir,
        "stats_path": "/dev/shm/frigate_stream.json",
        "session": session_id,
        "debug": debug_stream,
        "retry_interval": retry_interval,
        "streams": streams,
        "cameras": Value::Object(cameras),
        "ipc": {
            "requests": ipc.core_comms,
            "detections": ipc.proxy_pub,
            "subscriptions": ipc.proxy_sub,
        },
        "audio": {
            "model": "/cpu_audio_model.onnx",
            "labelmap": "/audio-labelmap.txt",
            "onnxruntime": detect_onnxruntime_library(),
        },
        "transcription": build_transcription_config(cfg, model_cache_dir),
        "output": build_output_config(cfg, clips_dir),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startup_config_matches_frigate_stream_schema_and_settings() {
        let yaml = r#"
ffmpeg:
  hwaccel_args: preset-vaapi
  retry_interval: 15
restream:
  rtsp:
    listen: ":8554"
  webrtc:
    listen: ":8555"
    candidates:
      - "192.168.1.10:8555"
  streams:
    front_hd: rtsp://cam/stream1
birdseye:
  enabled: true
  restream: true
cameras:
  front:
    enabled: true
    ffmpeg:
      inputs:
        - path: rtsp://127.0.0.1:8554/front_hd
          roles: [detect, record]
    detect:
      width: 1280
      height: 720
      fps: 5
    record:
      enabled: true
"#;
        let cfg = FrigateConfig::parse_yaml(yaml).unwrap();
        let ipc = CoreIpcConfig::default();
        let out = build_stream_startup_config(
            &cfg,
            &ipc,
            "sess1",
            "/tmp/cache",
            "/media/frigate/clips",
            "/config/model_cache",
        );

        assert_eq!(out["ffmpeg_hardware"], json!("vaapi"));
        assert_eq!(out["retry_interval"], json!(15.0));
        assert_eq!(out["rtsp"]["listen"], json!(":8554"));
        assert_eq!(out["webrtc"]["candidates"], json!(["192.168.1.10:8555"]));
        assert_eq!(out["ipc"]["requests"], json!(ipc.core_comms));
        assert_eq!(out["audio"]["model"], json!("/cpu_audio_model.onnx"));
        assert_eq!(out["streams"]["birdseye"], json!(["birdseye:"]));
        assert_eq!(out["output"]["birdseye"]["enabled"], json!(true));
        assert!(out["output"]["cameras"]["front"].is_object());

        let cam = &out["cameras"]["front"];
        assert_eq!(cam["inputs"][0]["stream"], json!("front_hd"));
        assert_eq!(cam["inputs"][0]["roles"], json!(["detect", "record"]));
        assert_eq!(cam["detect"]["slots"], json!(8));
        assert!(cam["detect"].get("source").is_none());
        assert_eq!(cam["record"]["enabled"], json!(true));
        assert!(cam["record"]["main"].is_object());
        assert!(cam["record"].get("source").is_none());

        frigate_stream::config::Config::from_json(&out.to_string()).unwrap();
    }

    #[test]
    fn hwaccel_for_preserves_empty_array_as_disabled_and_auto_detects_missing_or_auto() {
        let gpu = || "cuda";
        assert_eq!(hwaccel_for_with(None, gpu), "cuda");
        assert_eq!(hwaccel_for_with(Some(&Value::Null), gpu), "cuda");
        assert_eq!(hwaccel_for_with(Some(&json!("")), gpu), "cuda");
        assert_eq!(hwaccel_for_with(Some(&json!("auto")), gpu), "cuda");
        assert_eq!(hwaccel_for_with(Some(&json!("preset-auto")), gpu), "cuda");

        // Setup wizard saves `hwaccel_args: []` when the user chooses None.
        assert_eq!(hwaccel_for_with(Some(&json!([])), gpu), "none");
        assert_eq!(hwaccel_for_with(Some(&json!("none")), gpu), "none");
        assert_eq!(hwaccel_for_with(Some(&json!("preset-none")), gpu), "none");
        assert_eq!(
            hwaccel_for_with(Some(&json!(["-hwaccel", "vaapi"])), gpu),
            "vaapi"
        );
        assert_eq!(
            hwaccel_for_with(Some(&json!(["-threads", "2"])), gpu),
            "none"
        );
    }
}
