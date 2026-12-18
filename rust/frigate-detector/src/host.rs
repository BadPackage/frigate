//! Runs the trackers of the cameras Frigate gives this detector, each on its
//! own thread, next to the model.
//!
//! Frigate sends one JSON command per line on stdin after the detector
//! config: `camera` adds or updates a camera, `remove_camera` stops one and
//! `region_grid` replaces a camera's region grid. A camera's thread takes the
//! frames the stream server announces on the camera's socket, tracks them,
//! and pushes each frame's results to Frigate's tracked object processor
//! over ZeroMQ. Per camera stats go to a JSON file Frigate reads.

use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{ErrorKind, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use memmap2::MmapMut;
use serde::{Deserialize, Serialize};

use crate::engine::Engine;
use crate::shm::{Frames, Stats, monotonic};
use crate::state::camera_state::CameraState;
use crate::state::config::CameraStateConfig;
use crate::state::coordinator::{
    CoordinatorMsg, PtzRuntimeUpdate, StateCoordinatorHandle, StateRegistry,
};
use crate::state::ptz_math::{PtzMetricsSnapshot, PtzTrackerMath};
use crate::state::tracked_object::DetectionInput;
use crate::track::camera::{
    Camera, CameraConfig, PtzState, RegionDetection, RegionDetector, frame_name,
};
use crate::track::regions::RegionGrid;
use crate::track::tensor::{PixelFormat, tensor_input};
use crate::{error, info, warning};

/// Detections under this score end the model's list, as in Frigate.
const DETECTION_THRESHOLD: f32 = 0.4;
const OUTPUT_HIGH_WATER_MARK: i32 = 2;
const POLL_INTERVAL: Duration = Duration::from_millis(200);

#[derive(Clone, Debug, Deserialize)]
pub struct CameraSetup {
    pub name: String,
    /// Name of the detector runner assigned to this camera. May be empty when
    /// only a single runner is configured.
    #[serde(default)]
    pub runner: String,
    pub config: CameraConfig,
    #[serde(default = "enabled")]
    pub enabled: bool,
    #[serde(default)]
    pub region_grid: RegionGrid,
    pub frame_socket: PathBuf,
    #[serde(default)]
    pub ptz_path: Option<PathBuf>,
    #[serde(default)]
    pub labelmap: HashMap<String, String>,
    /// Full per-camera object state config (zones, snapshots, review, mqtt,
    /// autotracking). When present, object state runs in-process inside the
    /// camera thread instead of pushing raw frames over `output_endpoint`.
    #[serde(default)]
    pub state: Option<CameraStateConfig>,
    /// Force-end ongoing events and reset CameraState (e.g. after model change).
    #[serde(default)]
    pub refresh: bool,
}

fn enabled() -> bool {
    true
}

#[derive(Debug, Deserialize)]
#[serde(tag = "command", rename_all = "snake_case")]
pub enum Command {
    Camera(Box<CameraSetup>),
    RemoveCamera { name: String },
    RegionGrid { name: String, grid: RegionGrid },
    EmbeddingsUpdate(Box<crate::maintainer::config::MaintainerUpdate>),
    PtzRuntime(Box<PtzRuntimeUpdate>),
}

/// Events per second over the last ten seconds, as Frigate's
/// `EventsPerSecond` counts them.
#[derive(Debug)]
pub struct Eps {
    start: Instant,
    stamps: VecDeque<Instant>,
}

impl Default for Eps {
    fn default() -> Self {
        Self {
            start: Instant::now(),
            stamps: VecDeque::new(),
        }
    }
}

impl Eps {
    const WINDOW: f64 = 10.0;
    const MAX_EVENTS: usize = 1000;

    pub fn update(&mut self) {
        let now = Instant::now();
        self.stamps.push_back(now);

        if self.stamps.len() > Self::MAX_EVENTS {
            self.stamps.pop_front();
        }

        self.expire(now);
    }

    fn expire(&mut self, now: Instant) {
        while self
            .stamps
            .front()
            .is_some_and(|t| now.duration_since(*t).as_secs_f64() > Self::WINDOW)
        {
            self.stamps.pop_front();
        }
    }

    pub fn eps(&mut self) -> f64 {
        let now = Instant::now();
        self.expire(now);
        // at least a second, so a burst right after start isn't inflated
        let seconds = now
            .duration_since(self.start)
            .as_secs_f64()
            .clamp(1.0, Self::WINDOW);
        self.stamps.len() as f64 / seconds
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct CameraStats {
    pub process_fps: f64,
    pub detection_fps: f64,
    pub dropped_fps: f64,
    /// The time of the frame being tracked, which Frigate watches for stalls.
    pub detection_frame: f64,
    /// CPU use of the camera's thread, in percent of a core.
    pub cpu: f64,
}

pub type SharedStats = Arc<Mutex<HashMap<String, CameraStats>>>;

/// Keep the stats writer independent of the engine lock, even during a stall.
#[derive(Default)]
pub struct RunnerMetrics {
    samples: Mutex<VecDeque<(Duration, Duration)>>,
}

impl RunnerMetrics {
    const WINDOW: usize = 256;

    fn record(&self, inference: Duration, wait: Duration) {
        let mut samples = self.samples.lock().unwrap_or_else(|p| p.into_inner());
        if samples.len() == Self::WINDOW {
            samples.pop_front();
        }
        samples.push_back((inference, wait));
    }

    fn snapshot(&self) -> Option<serde_json::Value> {
        let (mut inference, mut wait): (Vec<_>, Vec<_>) = self
            .samples
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .copied()
            .unzip();
        let n = inference.len();
        if n == 0 {
            return None;
        }
        inference.sort_unstable();
        wait.sort_unstable();
        // Nearest rank, in milliseconds with the same precision as inference_speed.
        let percentile = |values: &[Duration], p: usize| {
            let value = values[(n * p).div_ceil(100) - 1];
            (value.as_secs_f64() * 100_000.0).round() / 100.0
        };
        Some(serde_json::json!({
            "samples": n,
            "p50_ms": percentile(&inference, 50),
            "p95_ms": percentile(&inference, 95),
            "p99_ms": percentile(&inference, 99),
            "queue_p95_ms": percentile(&wait, 95),
        }))
    }
}

/// Write one atomic snapshot with the detector PID, camera and runner stats.
pub fn write_stats(
    path: &Path,
    stats: &HashMap<String, CameraStats>,
    runners: &HashMap<String, (String, Arc<RunnerMetrics>)>,
) -> std::io::Result<()> {
    let detectors: serde_json::Map<_, _> = runners
        .iter()
        .map(|(name, (provider, metrics))| {
            (
                name.clone(),
                serde_json::json!({"provider":provider, "latency":metrics.snapshot()}),
            )
        })
        .collect();
    let body =
        serde_json::json!({ "pid": std::process::id(), "cameras": stats, "detectors": detectors });
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, body.to_string())?;
    std::fs::rename(&tmp, path)
}

fn thread_cpu() -> Duration {
    // SAFETY: rusage is plain data for getrusage to fill
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: a valid rusage for the calling thread
    unsafe { libc::getrusage(libc::RUSAGE_THREAD, &mut usage) };
    let tv = |t: libc::timeval| Duration::new(t.tv_sec as u64, t.tv_usec as u32 * 1000);
    tv(usage.ru_utime) + tv(usage.ru_stime)
}

/// A camera's PTZ metrics, shared with Frigate through a file: start, stop
/// and frame times, zoom levels as little endian f64s, then the motor
/// stopped and reset flags as a byte each.
pub struct PtzMetrics {
    map: MmapMut,
}

pub const PTZ_SIZE: usize = 64;
const PTZ_START: usize = 0;
const PTZ_STOP: usize = 8;
const PTZ_FRAME_TIME: usize = 16;
const PTZ_ZOOM_LEVEL: usize = 24;
const PTZ_MAX_ZOOM: usize = 32;
const PTZ_MIN_ZOOM: usize = 40;
const PTZ_MOTOR_STOPPED: usize = 48;
const PTZ_RESET: usize = 49;

impl PtzMetrics {
    pub fn open(path: &Path) -> Result<Self, String> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .map_err(|e| format!("can't open the PTZ metrics {}: {e}", path.display()))?;
        // SAFETY: Frigate and this process only store aligned values in it
        let map = unsafe { MmapMut::map_mut(&file) }
            .map_err(|e| format!("can't map {}: {e}", path.display()))?;

        if map.len() < PTZ_SIZE {
            return Err(format!("the PTZ metrics {} are too small", path.display()));
        }

        Ok(Self { map })
    }

    fn f64_at(&self, offset: usize) -> f64 {
        // SAFETY: an aligned offset within the map
        let bits = unsafe { std::ptr::read_volatile(self.map.as_ptr().add(offset).cast::<u64>()) };
        f64::from_bits(u64::from_le(bits))
    }

    fn flag(&self, offset: usize) -> bool {
        // SAFETY: an offset within the map
        unsafe { std::ptr::read_volatile(self.map.as_ptr().add(offset)) != 0 }
    }

    fn set_flag(&mut self, offset: usize, value: bool) {
        // SAFETY: an offset within the map
        unsafe { std::ptr::write_volatile(self.map.as_mut_ptr().add(offset), value as u8) };
    }

    pub fn read(&self) -> PtzState {
        PtzState {
            start_time: self.f64_at(PTZ_START),
            stop_time: self.f64_at(PTZ_STOP),
            motor_stopped: self.flag(PTZ_MOTOR_STOPPED),
            reset: self.flag(PTZ_RESET),
        }
    }

    pub fn read_metrics_snapshot(&self) -> PtzMetricsSnapshot {
        PtzMetricsSnapshot {
            start_time: self.f64_at(PTZ_START),
            stop_time: self.f64_at(PTZ_STOP),
            zoom_level: self.f64_at(PTZ_ZOOM_LEVEL),
            min_zoom: self.f64_at(PTZ_MIN_ZOOM),
            max_zoom: self.f64_at(PTZ_MAX_ZOOM),
        }
    }

    pub fn set_frame_time(&mut self, value: f64) {
        // SAFETY: an aligned offset within the map
        unsafe {
            std::ptr::write_volatile(
                self.map.as_mut_ptr().add(PTZ_FRAME_TIME).cast::<u64>(),
                value.to_bits().to_le(),
            )
        };
    }

    pub fn set_reset(&mut self, value: bool) {
        self.set_flag(PTZ_RESET, value);
    }
}

pub struct EngineDetector {
    metrics: Arc<RunnerMetrics>,
    engine: Arc<Mutex<(Engine, Stats)>>,
    labels: HashMap<i64, String>,
    camera: String,
    width: usize,
    height: usize,
    model_width: usize,
    model_height: usize,
    format: PixelFormat,
    warned: HashSet<i64>,
}

impl EngineDetector {
    pub fn new(
        engine: Arc<Mutex<(Engine, Stats)>>,
        metrics: Arc<RunnerMetrics>,
        setup: &CameraSetup,
    ) -> Self {
        let c = &setup.config;
        Self {
            engine,
            metrics,
            labels: setup
                .labelmap
                .iter()
                .filter_map(|(id, label)| Some((id.parse().ok()?, label.clone())))
                .collect(),
            camera: setup.name.clone(),
            width: c.width,
            height: c.height,
            model_width: c.model_width,
            model_height: c.model_height,
            format: PixelFormat::parse(&c.input_pixel_format).unwrap_or(PixelFormat::Rgb),
            warned: HashSet::new(),
        }
    }
}

impl RegionDetector for EngineDetector {
    fn detect(&mut self, frame: &[u8], region: [i64; 4]) -> Vec<RegionDetection> {
        let tensor = match tensor_input(
            frame,
            self.width,
            self.height,
            region,
            self.model_width,
            self.model_height,
            self.format,
        ) {
            Ok(t) => t,
            Err(e) => {
                error!("Failed to crop region {region:?} of {}: {e}", self.camera);
                return Vec::new();
            }
        };

        let rows = {
            let queued = Instant::now();
            let mut guard = self.engine.lock().unwrap_or_else(|p| p.into_inner());
            let wait = queued.elapsed();
            let (engine, stats) = &mut *guard;
            stats.start(monotonic());
            let started = Instant::now();

            match engine.detect(&tensor) {
                Ok(rows) => {
                    let inference = started.elapsed();
                    stats.finish(inference.as_secs_f64());
                    self.metrics.record(inference, wait);
                    rows
                }
                Err(e) => {
                    // a broken session doesn't heal; the supervisor starts a
                    // fresh detector
                    error!("Detection failed: {e}");
                    std::process::exit(1);
                }
            }
        };

        let mut out = Vec::new();

        for row in rows {
            if row[1] < DETECTION_THRESHOLD {
                break;
            }

            let class_id = row[0] as i64;

            let Some(label) = self.labels.get(&class_id) else {
                if self.warned.insert(class_id) {
                    warning!(
                        "Detector returned class id {class_id} for {}, which the labelmap does not name. Check that labelmap_path matches the model",
                        self.camera
                    );
                }
                continue;
            };

            out.push(RegionDetection {
                label: label.clone(),
                score: row[1] as f64,
                bbox: [row[2], row[3], row[4], row[5]],
            });
        }

        out
    }
}

pub type DetectorFactory =
    Arc<dyn Fn(&CameraSetup) -> Box<dyn RegionDetector + Send> + Send + Sync>;

enum Message {
    Update(Box<CameraSetup>, String, DetectorFactory),
    Grid(RegionGrid),
    PtzRuntime(PtzRuntimeUpdate),
    Stop,
}

/// Reads the frames the stream server announces for a camera: a u32 slot
/// and an f64 time, little endian, answered with a byte once tracked.
struct FrameSocket {
    path: PathBuf,
    stream: Option<UnixStream>,
    buffer: Vec<u8>,
}

impl FrameSocket {
    fn new(path: PathBuf) -> Self {
        Self {
            path,
            stream: None,
            buffer: Vec::new(),
        }
    }

    fn next(&mut self) -> Option<(u32, f64)> {
        if self.stream.is_none() {
            match UnixStream::connect(&self.path) {
                Ok(s) => {
                    let _ = s.set_read_timeout(Some(POLL_INTERVAL));
                    self.stream = Some(s);
                    self.buffer.clear();
                }
                Err(_) => {
                    // the stream server hasn't made the socket yet
                    std::thread::sleep(POLL_INTERVAL);
                    return None;
                }
            }
        }

        let stream = self.stream.as_mut().expect("connected above");

        while self.buffer.len() < 12 {
            let mut chunk = [0u8; 4096];

            match stream.read(&mut chunk) {
                Ok(0) => {
                    // the server went away; its replacement makes a new socket
                    self.stream = None;
                    return None;
                }
                Ok(n) => self.buffer.extend_from_slice(&chunk[..n]),
                Err(e)
                    if matches!(
                        e.kind(),
                        ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted
                    ) =>
                {
                    return None;
                }
                Err(_) => {
                    self.stream = None;
                    return None;
                }
            }
        }

        let slot = u32::from_le_bytes(self.buffer[..4].try_into().expect("4 bytes"));
        let time = f64::from_le_bytes(self.buffer[4..12].try_into().expect("8 bytes"));
        self.buffer.drain(..12);
        Some((slot, time))
    }

    fn done(&mut self) {
        if let Some(stream) = self.stream.as_mut()
            && stream.write_all(&[1]).is_err()
        {
            self.stream = None;
        }
    }

    /// Drop the frames announced so far, answering each.
    fn drain(&mut self) {
        let Some(stream) = self.stream.as_mut() else {
            return;
        };
        let _ = stream.set_nonblocking(true);
        let mut chunk = [0u8; 4096];

        while let Ok(n) = stream.read(&mut chunk) {
            if n == 0 {
                break;
            }

            self.buffer.extend_from_slice(&chunk[..n]);
        }

        let _ = stream.set_nonblocking(false);
        let frames = self.buffer.len() / 12;
        self.buffer.drain(..frames * 12);

        if frames > 0 && stream.write_all(&vec![1; frames]).is_err() {
            self.stream = None;
        }
    }
}

struct Worker {
    setup: CameraSetup,
    runner_name: String,
    camera: Camera,
    detector: Box<dyn RegionDetector + Send>,
    factory: DetectorFactory,
    frames: Frames,
    socket: FrameSocket,
    ptz: Option<PtzMetrics>,
    output: Option<zmq::Socket>,
    state: Option<Arc<Mutex<CameraState>>>,
    ptz_math: Option<PtzTrackerMath>,
    state_registry: Option<Arc<StateRegistry>>,
    coordinator: Option<Arc<StateCoordinatorHandle>>,
    stats: SharedStats,
    process_fps: Eps,
    dropped_fps: Eps,
    detection_fps: Eps,
    detection_frame: f64,
    enabled: bool,
}

impl Worker {
    fn open_ptz(setup: &CameraSetup) -> Option<PtzMetrics> {
        let path = setup.ptz_path.as_ref()?;

        match PtzMetrics::open(path) {
            Ok(p) => Some(p),
            Err(e) => {
                warning!("{}: {e}", setup.name);
                None
            }
        }
    }

    fn apply(&mut self, setup: CameraSetup, runner_name: String, factory: DetectorFactory) {
        if runner_name != self.runner_name
            || setup.runner != self.setup.runner
            || setup.labelmap != self.setup.labelmap
            || setup.config.input_pixel_format != self.setup.config.input_pixel_format
            || setup.config.width != self.setup.config.width
            || setup.config.height != self.setup.config.height
            || setup.config.model_width != self.setup.config.model_width
            || setup.config.model_height != self.setup.config.model_height
        {
            self.runner_name = runner_name;
            self.factory = factory;
            self.detector = (self.factory)(&setup);
        }

        if setup.ptz_path != self.setup.ptz_path {
            self.ptz = Self::open_ptz(&setup);
        }

        if !setup.enabled && self.enabled {
            self.camera.clear();
            self.socket.drain();
            if let Some(state_arc) = &self.state {
                let outputs = state_arc.lock().unwrap().force_end_all_events(true);
                let mut ptz_actions = Vec::new();
                if let Some(pm) = &mut self.ptz_math {
                    let cfg = state_arc.lock().unwrap().config.clone();
                    for oid in &outputs.autotrack_ends {
                        ptz_actions.extend(pm.end_object(&cfg, oid));
                    }
                    state_arc.lock().unwrap().autotracked_obj_id = pm.tracked_object_id.clone();
                }
                if let Some(coord) = &self.coordinator {
                    coord.send(CoordinatorMsg::ForceEnded {
                        camera: self.setup.name.clone(),
                        outputs,
                        ptz_actions,
                    });
                }
            }
        }

        if let Some(state_cfg) = setup.state.clone() {
            if setup.refresh
                && let Some(old_state) = &self.state
            {
                let outputs = old_state.lock().unwrap().force_end_all_events(true);
                old_state.lock().unwrap().shutdown();
                if let Some(coord) = &self.coordinator {
                    coord.send(CoordinatorMsg::ForceEnded {
                        camera: setup.name.clone(),
                        outputs,
                        ptz_actions: Vec::new(),
                    });
                }
                let fresh = Arc::new(Mutex::new(CameraState::new(
                    setup.name.clone(),
                    state_cfg.clone(),
                )));
                if let Some(reg) = &self.state_registry {
                    reg.insert(setup.name.clone(), fresh.clone());
                }
                self.state = Some(fresh);
            } else if let Some(existing) = &self.state {
                existing.lock().unwrap().update_config(state_cfg.clone());
            } else {
                let fresh = Arc::new(Mutex::new(CameraState::new(
                    setup.name.clone(),
                    state_cfg.clone(),
                )));
                if let Some(reg) = &self.state_registry {
                    reg.insert(setup.name.clone(), fresh.clone());
                }
                self.state = Some(fresh);
            }

            let pm = self
                .ptz_math
                .get_or_insert_with(|| PtzTrackerMath::new(state_cfg.detect_fps));
            pm.update_fps(state_cfg.detect_fps);
            pm.apply_weights_from_config(&state_cfg.autotracking.movement_weights);
            if !state_cfg.autotracking.enabled {
                pm.clear_tracking();
                if let Some(st) = &self.state {
                    st.lock().unwrap().autotracked_obj_id = None;
                }
            }

            if let Some(coord) = &self.coordinator {
                coord.send(CoordinatorMsg::CameraConfig {
                    name: setup.name.clone(),
                    config: Box::new(state_cfg),
                });
            }
        }

        self.enabled = setup.enabled;
        self.camera.update_config(setup.config.clone());
        self.setup = setup;
    }

    fn apply_ptz_runtime(&mut self, update: PtzRuntimeUpdate) {
        if let Some(pm) = &mut self.ptz_math {
            pm.runtime = update.status;
            if update.clear_tracking {
                pm.clear_tracking();
                if let Some(st) = &self.state {
                    st.lock().unwrap().autotracked_obj_id = None;
                }
            }
        }
    }

    fn track(&mut self, slot: u32, frame_time: f64) {
        let name = frame_name(&self.setup.name, slot);
        let config = &self.setup.config;
        let len = config.width * config.height * 3 / 2;
        self.detection_frame = frame_time;

        let ptz = match self.ptz.as_mut() {
            Some(p) => {
                p.set_frame_time(frame_time);
                p.read()
            }
            None => PtzState {
                motor_stopped: true,
                ..PtzState::default()
            },
        };

        let frame = match self.frames.get(&name, len) {
            Ok(f) => f,
            Err(e) => {
                warning!(
                    "{}: frame {frame_time} is not in memory store: {e}",
                    self.setup.name
                );
                return;
            }
        };

        let result = self
            .camera
            .process(frame, frame_time, &ptz, self.detector.as_mut());

        for _ in &result.regions {
            self.detection_fps.update();
        }

        if let Some(p) = self.ptz.as_mut() {
            // the estimator took the reset, or asks for one
            if ptz.reset && self.setup.config.autotracking.enabled {
                p.set_reset(false);
            }

            if self.camera.wants_ptz_reset() {
                p.set_reset(true);
            }
        }

        if let Some(state_arc) = &self.state {
            let detections: Vec<DetectionInput> = result
                .objects
                .into_iter()
                .map(|(obj, attributes)| {
                    let f = &obj.data.found;
                    DetectionInput {
                        id: obj.id,
                        label: f.label.clone(),
                        score: f.score,
                        bbox: f.bbox,
                        area: f.area,
                        ratio: f.ratio,
                        region: f.region,
                        frame_time: obj.data.frame_time,
                        centroid: obj.data.centroid,
                        estimate: obj.estimate,
                        estimate_velocity: obj.estimate_velocity,
                        start_time: obj.start_time,
                        motionless_count: obj.motionless_count,
                        position_changes: obj.position_changes,
                        score_history: obj.score_history,
                        attributes,
                    }
                })
                .collect();

            let motion_boxes = result.motion_boxes;
            let regions = result.regions;
            let maybe_outputs = {
                let mut guard = state_arc.lock().unwrap();
                guard.update(
                    &name,
                    frame_time,
                    Some(frame),
                    detections,
                    motion_boxes.clone(),
                    regions.clone(),
                    None,
                    true,
                )
            };

            if let Some(outputs) = maybe_outputs {
                let mut ptz_actions = Vec::new();
                if let Some(pm) = &mut self.ptz_math {
                    let ptz_snap = self
                        .ptz
                        .as_ref()
                        .map(PtzMetrics::read_metrics_snapshot)
                        .unwrap_or_default();
                    let cfg = state_arc.lock().unwrap().config.clone();
                    for snap in &outputs.autotrack_updates {
                        ptz_actions.extend(pm.autotrack_object(&cfg, ptz_snap, snap));
                    }
                    for oid in &outputs.autotrack_ends {
                        ptz_actions.extend(pm.end_object(&cfg, oid));
                    }
                    state_arc.lock().unwrap().autotracked_obj_id = pm.tracked_object_id.clone();
                }

                if let Some(coord) = &self.coordinator {
                    coord.send(CoordinatorMsg::FrameOutputs {
                        camera: self.setup.name.clone(),
                        frame_name: name,
                        frame_time,
                        motion_boxes,
                        regions,
                        outputs,
                        ptz_actions,
                    });
                }
            }

            self.process_fps.update();
            return;
        }

        if let Some(output) = &self.output {
            let message = result.to_json(&self.setup.name, &name).to_string();

            match output.send(message.as_bytes(), zmq::DONTWAIT) {
                Ok(()) => self.process_fps.update(),
                Err(zmq::Error::EAGAIN) => self.dropped_fps.update(),
                Err(e) => error!("Failed to send the objects of {}: {e}", self.setup.name),
            }
        }
    }

    fn shutdown_state(&mut self) {
        if let Some(state_arc) = self.state.take() {
            state_arc.lock().unwrap().shutdown();
        }
        if let Some(reg) = &self.state_registry {
            reg.remove(&self.setup.name);
        }
        if let Some(coord) = &self.coordinator {
            coord.send(CoordinatorMsg::CameraRemoved {
                name: self.setup.name.clone(),
            });
        }
    }

    fn run(mut self, rx: Receiver<Message>) {
        let mut cpu_at = (Instant::now(), thread_cpu());
        let mut cpu = 0.0;

        loop {
            loop {
                match rx.try_recv() {
                    Ok(Message::Update(setup, runner_name, factory)) => {
                        self.apply(*setup, runner_name, factory);
                    }
                    Ok(Message::Grid(grid)) => self.camera.set_region_grid(grid),
                    Ok(Message::PtzRuntime(upd)) => self.apply_ptz_runtime(upd),
                    Ok(Message::Stop) | Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        self.shutdown_state();
                        self.stats
                            .lock()
                            .unwrap_or_else(|p| p.into_inner())
                            .remove(&self.setup.name);
                        return;
                    }
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                }
            }

            if self.enabled {
                if let Some((slot, frame_time)) = self.socket.next() {
                    self.track(slot, frame_time);
                    self.socket.done();
                }
            } else {
                match rx.recv_timeout(POLL_INTERVAL) {
                    Ok(Message::Update(setup, runner_name, factory)) => {
                        self.apply(*setup, runner_name, factory);
                    }
                    Ok(Message::Grid(grid)) => self.camera.set_region_grid(grid),
                    Ok(Message::PtzRuntime(upd)) => self.apply_ptz_runtime(upd),
                    Ok(Message::Stop) | Err(RecvTimeoutError::Disconnected) => {
                        self.shutdown_state();
                        self.stats
                            .lock()
                            .unwrap_or_else(|p| p.into_inner())
                            .remove(&self.setup.name);
                        return;
                    }
                    Err(RecvTimeoutError::Timeout) => {}
                }
            }

            let now = Instant::now();
            let elapsed = now.duration_since(cpu_at.0);

            if elapsed >= Duration::from_secs(1) {
                let used = thread_cpu();
                cpu = (used - cpu_at.1).as_secs_f64() / elapsed.as_secs_f64() * 100.0;
                cpu_at = (now, used);
            }

            let stats = CameraStats {
                process_fps: self.process_fps.eps(),
                detection_fps: self.detection_fps.eps(),
                dropped_fps: self.dropped_fps.eps(),
                detection_frame: self.detection_frame,
                cpu: (cpu * 10.0).round() / 10.0,
            };
            self.stats
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .insert(self.setup.name.clone(), stats);
        }
    }
}

pub struct Host {
    workers: HashMap<String, (Sender<Message>, JoinHandle<()>)>,
    factories: HashMap<String, DetectorFactory>,
    context: zmq::Context,
    output_endpoint: String,
    shm_dir: PathBuf,
    state_registry: Option<Arc<StateRegistry>>,
    coordinator: Option<Arc<StateCoordinatorHandle>>,
    pub stats: SharedStats,
}

impl Host {
    pub fn new(
        factories: HashMap<String, DetectorFactory>,
        output_endpoint: &str,
        shm_dir: &Path,
    ) -> Self {
        Self::with_state(factories, output_endpoint, shm_dir, None, None)
    }

    pub fn with_state(
        factories: HashMap<String, DetectorFactory>,
        output_endpoint: &str,
        shm_dir: &Path,
        state_registry: Option<Arc<StateRegistry>>,
        coordinator: Option<Arc<StateCoordinatorHandle>>,
    ) -> Self {
        Self {
            workers: HashMap::new(),
            factories,
            context: zmq::Context::new(),
            output_endpoint: output_endpoint.to_string(),
            shm_dir: shm_dir.to_path_buf(),
            state_registry,
            coordinator,
            stats: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn single(factory: DetectorFactory, output_endpoint: &str, shm_dir: &Path) -> Self {
        Self::new(
            HashMap::from([("detector".to_string(), factory)]),
            output_endpoint,
            shm_dir,
        )
    }

    fn resolve_runner(&self, runner: &str) -> Result<(String, DetectorFactory), String> {
        if !runner.is_empty() {
            return self
                .factories
                .get(runner)
                .map(|factory| (runner.to_string(), factory.clone()))
                .ok_or_else(|| format!("unknown detector runner {runner:?}"));
        }

        if self.factories.len() == 1 {
            let (name, factory) = self.factories.iter().next().expect("checked length is 1");
            return Ok((name.clone(), factory.clone()));
        }

        if self.factories.is_empty() {
            Err("no detector runners are configured".to_string())
        } else {
            Err(
                "camera command must specify a runner when multiple runners are configured"
                    .to_string(),
            )
        }
    }

    pub fn cameras(&self) -> Vec<String> {
        self.workers.keys().cloned().collect()
    }

    fn output(&self) -> Result<zmq::Socket, String> {
        let socket = self.context.socket(zmq::PUSH).map_err(|e| e.to_string())?;
        socket.set_linger(0).map_err(|e| e.to_string())?;
        socket
            .set_sndhwm(OUTPUT_HIGH_WATER_MARK)
            .map_err(|e| e.to_string())?;
        socket
            .connect(&self.output_endpoint)
            .map_err(|e| format!("can't connect to {}: {e}", self.output_endpoint))?;
        Ok(socket)
    }

    fn start(
        &mut self,
        setup: CameraSetup,
        runner_name: String,
        factory: DetectorFactory,
    ) -> Result<(), String> {
        let name = setup.name.clone();
        let output = if setup.state.is_some() {
            None
        } else {
            Some(self.output()?)
        };
        let (state, ptz_math) = if let Some(sc) = setup.state.clone() {
            let st = Arc::new(Mutex::new(CameraState::new(name.clone(), sc.clone())));
            if let Some(reg) = &self.state_registry {
                reg.insert(name.clone(), st.clone());
            }
            if let Some(coord) = &self.coordinator {
                coord.send(CoordinatorMsg::CameraConfig {
                    name: name.clone(),
                    config: Box::new(sc.clone()),
                });
            }
            let mut pm = PtzTrackerMath::new(sc.detect_fps);
            pm.apply_weights_from_config(&sc.autotracking.movement_weights);
            (Some(st), Some(pm))
        } else {
            (None, None)
        };
        let worker = Worker {
            camera: Camera::new(setup.config.clone(), setup.region_grid.clone()),
            detector: (factory)(&setup),
            runner_name,
            factory,
            frames: Frames::new(&self.shm_dir),
            socket: FrameSocket::new(setup.frame_socket.clone()),
            ptz: Worker::open_ptz(&setup),
            output,
            state,
            ptz_math,
            state_registry: self.state_registry.clone(),
            coordinator: self.coordinator.clone(),
            stats: self.stats.clone(),
            process_fps: Eps::default(),
            dropped_fps: Eps::default(),
            detection_fps: Eps::default(),
            detection_frame: 0.0,
            enabled: setup.enabled,
            setup,
        };
        let (tx, rx) = channel();
        let handle = std::thread::Builder::new()
            .name(format!("track:{name}"))
            .spawn(move || worker.run(rx))
            .map_err(|e| format!("can't start the tracker of {name}: {e}"))?;
        info!("Tracking objects for {name}");
        self.workers.insert(name, (tx, handle));
        Ok(())
    }

    fn stop(&mut self, name: &str) {
        if let Some((tx, handle)) = self.workers.remove(name) {
            let _ = tx.send(Message::Stop);
            let _ = handle.join();
            info!("Stopped tracking objects for {name}");
        }
    }

    pub fn handle(&mut self, command: Command) -> Result<(), String> {
        match command {
            Command::Camera(setup) => {
                let (runner_name, factory) = self.resolve_runner(&setup.runner)?;
                match self.workers.get(&setup.name) {
                    Some((tx, _)) => {
                        let _ = tx.send(Message::Update(setup, runner_name, factory));
                        Ok(())
                    }
                    None => self.start(*setup, runner_name, factory),
                }
            }
            Command::RemoveCamera { name } => {
                self.stop(&name);
                Ok(())
            }
            Command::RegionGrid { name, grid } => {
                if let Some((tx, _)) = self.workers.get(&name) {
                    let _ = tx.send(Message::Grid(grid));
                }

                Ok(())
            }
            Command::EmbeddingsUpdate(_) => Ok(()),
            Command::PtzRuntime(upd) => {
                if let Some((tx, _)) = self.workers.get(&upd.name) {
                    let _ = tx.send(Message::PtzRuntime(*upd));
                }
                Ok(())
            }
        }
    }

    pub fn shutdown(&mut self) {
        for name in self.cameras() {
            self.stop(&name);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::os::unix::net::UnixListener;

    use super::{Eps, FrameSocket};

    #[test]
    fn frames_split_over_writes_are_taken_and_answered() {
        let dir = std::env::temp_dir().join(format!("frigate-frames-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("frames_front.sock");
        let listener = UnixListener::bind(&path).unwrap();
        let server = std::thread::spawn(move || {
            let (mut conn, _) = listener.accept().unwrap();
            let mut first = 3u32.to_le_bytes().to_vec();
            first.extend_from_slice(&1700000000.5f64.to_le_bytes());
            let mut second = 4u32.to_le_bytes().to_vec();
            second.extend_from_slice(&1700000000.7f64.to_le_bytes());
            conn.write_all(&first[..5]).unwrap();
            conn.flush().unwrap();
            std::thread::sleep(std::time::Duration::from_millis(20));
            conn.write_all(&[&first[5..], &second[..]].concat())
                .unwrap();
            let mut acks = [0u8; 2];
            conn.read_exact(&mut acks).unwrap();
            acks
        });

        let mut socket = FrameSocket::new(path);
        let mut frames = Vec::new();

        while frames.len() < 2 {
            if let Some(frame) = socket.next() {
                frames.push(frame);
                socket.done();
            }
        }

        assert_eq!(frames, vec![(3, 1700000000.5), (4, 1700000000.7)]);
        assert_eq!(server.join().unwrap(), [1, 1]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn no_server_means_no_frame() {
        let mut socket = FrameSocket::new("/nonexistent/frames_front.sock".into());
        assert_eq!(socket.next(), None);
    }

    #[test]
    fn events_per_second_count_at_least_a_second() {
        let mut eps = Eps::default();

        for _ in 0..5 {
            eps.update();
        }

        assert_eq!(eps.eps(), 5.0);
    }

    #[test]
    fn runner_resolution_handles_single_multiple_and_empty_hosts() {
        use std::collections::HashMap;
        use std::path::Path;
        use std::sync::Arc;

        use super::{DetectorFactory, Host};
        use crate::track::camera::{RegionDetection, RegionDetector};

        struct EmptyDetector;
        impl RegionDetector for EmptyDetector {
            fn detect(&mut self, _frame: &[u8], _region: [i64; 4]) -> Vec<RegionDetection> {
                Vec::new()
            }
        }

        let make_factory = || -> DetectorFactory { Arc::new(|_| Box::new(EmptyDetector)) };

        let single = Host::new(
            HashMap::from([("gpu0".to_string(), make_factory())]),
            "ipc:///tmp/unused",
            Path::new("/tmp"),
        );
        assert_eq!(single.resolve_runner("").unwrap().0, "gpu0");
        assert_eq!(single.resolve_runner("gpu0").unwrap().0, "gpu0");
        assert!(single.resolve_runner("missing").is_err());

        let multi = Host::new(
            HashMap::from([
                ("gpu0".to_string(), make_factory()),
                ("cpu0".to_string(), make_factory()),
            ]),
            "ipc:///tmp/unused",
            Path::new("/tmp"),
        );
        assert_eq!(multi.resolve_runner("gpu0").unwrap().0, "gpu0");
        assert_eq!(multi.resolve_runner("cpu0").unwrap().0, "cpu0");
        assert!(multi.resolve_runner("").is_err());
        assert!(multi.resolve_runner("missing").is_err());

        let empty = Host::new(HashMap::new(), "ipc:///tmp/unused", Path::new("/tmp"));
        assert!(empty.resolve_runner("").is_err());
        assert!(empty.resolve_runner("gpu0").is_err());
    }
}

#[test]
fn runner_metrics_use_nearest_rank_and_discard_old_samples() {
    let metrics = RunnerMetrics::default();
    assert!(metrics.snapshot().is_none());
    for i in 1..=100 {
        metrics.record(
            Duration::from_millis(i),
            Duration::from_millis(2 * (101 - i)),
        );
    }
    assert_eq!(
        metrics.snapshot().unwrap(),
        serde_json::json!({"samples":100,"p50_ms":50.0,"p95_ms":95.0,"p99_ms":99.0,"queue_p95_ms":190.0})
    );
    for _ in 0..RunnerMetrics::WINDOW {
        metrics.record(Duration::from_micros(1230), Duration::ZERO);
    }
    let snapshot = metrics.snapshot().unwrap();
    assert_eq!(snapshot["samples"], RunnerMetrics::WINDOW);
    assert_eq!(snapshot["p99_ms"], 1.23);
    assert_eq!(snapshot["queue_p95_ms"], 0.0);
}
