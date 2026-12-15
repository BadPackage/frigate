//! The outputs drawn from the detect frames, which Frigate's Python output
//! process made: JSMpeg live views, preview frames and hourly preview
//! movies, and Birdseye with its restream.
//!
//! One thread reads the tracked objects of each detect frame from the
//! detection proxy (`detection/video`) and review updates (`review/`), and
//! reads the frame's pixels back from its shared memory slot only when an
//! output needs them.

pub mod birdseye;
pub mod frames;
pub mod jsmpeg;
pub mod preview;
pub mod ts;
pub mod video;

use std::collections::HashMap;
use std::fs::OpenOptions;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use memmap2::MmapMut;
use serde_json::Value;

use crate::config::{BirdseyeConfig, IpcConfig, OutputConfig};
use crate::hub::{Hub, Stream, lock};
use crate::ipc::Ipc;
use crate::media::{Frame, Kind, Tracks};
use crate::{debug, warning};
use birdseye::{Activity, Birdseye, RESTREAM_VIEWERS};
use frames::FrameReader;
use jsmpeg::{Jsmpeg, Picture, Settings};
use preview::Previews;
use video::{EncoderSettings, VideoEncoder, length_prefixed};

pub const BIRDSEYE: &str = "birdseye";
const OFFLINE_CHECK: Duration = Duration::from_secs(5);
const BIRDSEYE_GOP: i32 = 50;
/// Frames in a row a camera's slots may miss before that is worth a warning.
const MAX_FAILED_READS: u32 = 10;

pub struct Output {
    pub jsmpeg: Arc<Jsmpeg>,
    pending: Arc<Mutex<Option<OutputConfig>>>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    cache_dir: PathBuf,
    clips_dir: Arc<Mutex<PathBuf>>,
}

impl Output {
    pub fn start(
        config: OutputConfig,
        ipc: &IpcConfig,
        shm_dir: PathBuf,
        cache_dir: PathBuf,
        hub: Arc<Hub>,
    ) -> Self {
        let jsmpeg = Arc::new(Jsmpeg::default());
        let pending = Arc::new(Mutex::new(Some(config.clone())));
        let stop = Arc::new(AtomicBool::new(false));
        let clips_dir = Arc::new(Mutex::new(config.clips_dir.clone()));

        // frames held over in clips by the last run come back first
        Previews::move_frames(&cache_dir, &config.clips_dir, false);

        let requests = Arc::new(Ipc::start(ipc));
        let mut worker = Worker {
            jsmpeg: jsmpeg.clone(),
            pending: pending.clone(),
            stop: stop.clone(),
            ipc: requests.clone(),
            hub,
            frames: FrameReader::new(shm_dir.clone()),
            shm_dir,
            previews: Previews::new(&cache_dir, &config.clips_dir, requests),
            config: OutputConfig::default(),
            birdseye: None,
            restream: None,
            birdseye_shm: None,
            write_times: HashMap::new(),
            failed_reads: HashMap::new(),
            started: Instant::now(),
        };
        let subscriptions = ipc.subscriptions.clone();
        let thread = std::thread::Builder::new()
            .name("output".into())
            .spawn(move || worker.run(&subscriptions))
            .map_err(|e| warning!("Can't start the outputs: {e}"))
            .ok();

        Self {
            jsmpeg,
            pending,
            stop,
            thread,
            cache_dir,
            clips_dir,
        }
    }

    pub fn set_config(&self, config: OutputConfig) {
        *lock(&self.clips_dir) = config.clips_dir.clone();
        *lock(&self.pending) = Some(config);
    }

    /// Stops the outputs and holds the preview frames over in clips.
    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);

        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }

        Previews::move_frames(&self.cache_dir, &lock(&self.clips_dir), true);
    }
}

struct Restream {
    encoder: VideoEncoder,
    tracks: Option<Arc<Tracks>>,
    started: Instant,
    stream: Arc<Stream>,
}

struct Worker {
    jsmpeg: Arc<Jsmpeg>,
    pending: Arc<Mutex<Option<OutputConfig>>>,
    stop: Arc<AtomicBool>,
    ipc: Arc<Ipc>,
    hub: Arc<Hub>,
    frames: FrameReader,
    shm_dir: PathBuf,
    previews: Previews,
    config: OutputConfig,
    birdseye: Option<Birdseye>,
    restream: Option<Restream>,
    birdseye_shm: Option<MmapMut>,
    write_times: HashMap<String, f64>,
    failed_reads: HashMap<String, u32>,
    started: Instant,
}

fn unix_now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

impl Worker {
    fn monotonic(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }

    fn run(&mut self, subscriptions: &str) {
        let context = zmq::Context::new();
        let socket = match subscribe(&context, subscriptions) {
            Ok(socket) => socket,
            Err(e) => {
                warning!("Can't subscribe to detections for the outputs: {e}");
                return;
            }
        };
        let mut last_offline_check = Instant::now();

        while !self.stop.load(Ordering::Relaxed) {
            let update = lock(&self.pending).take();

            if let Some(config) = update {
                self.apply(config);
            }

            let message = socket.recv_bytes(0).ok();

            if last_offline_check.elapsed() >= OFFLINE_CHECK {
                last_offline_check = Instant::now();
                self.check_offline();
            }

            let Some(message) = message else {
                continue;
            };
            let Some(split) = message.iter().position(|b| *b == b' ') else {
                continue;
            };
            let (topic, payload) = (&message[..split], &message[split + 1..]);
            let Ok(payload) = serde_json::from_slice::<Value>(payload) else {
                continue;
            };

            if topic == b"detection/video" {
                self.video(&payload);
            } else if topic.starts_with(b"review/")
                && let Some(birdseye) = &mut self.birdseye
            {
                birdseye.review_update(&payload);
            }
        }
    }

    fn apply(&mut self, config: OutputConfig) {
        let now = unix_now();

        for (name, camera) in &config.cameras {
            if self
                .config
                .cameras
                .get(name)
                .is_some_and(|old| (old.width, old.height) != (camera.width, camera.height))
            {
                self.frames.forget(name);
            }

            self.previews.set(name, Some(camera), now);
            self.write_times.entry(name.clone()).or_insert(0.0);
        }

        let removed: Vec<String> = self
            .previews
            .cameras()
            .filter(|name| !config.cameras.contains_key(*name))
            .cloned()
            .collect();

        for name in removed {
            self.previews.set(&name, None, now);
            self.frames.forget(&name);
            self.write_times.remove(&name);
        }

        let birdseye = &config.birdseye;

        if !birdseye.enabled {
            self.birdseye = None;
            self.restream = None;
        } else if self.birdseye.as_ref().is_none_or(|b| b.config != *birdseye) {
            let mut manager = Birdseye::new(birdseye, load_logo(birdseye));

            if let Some(old) = self.birdseye.take() {
                manager.review_severity = old.review_severity;
            }

            manager.set_cameras(&config.cameras);
            self.birdseye = Some(manager);
            self.restream = None;
            self.birdseye_shm = None;
        } else if let Some(manager) = &mut self.birdseye {
            manager.set_cameras(&config.cameras);
        }

        let mut known: std::collections::HashSet<String> = config.cameras.keys().cloned().collect();

        if birdseye.enabled {
            known.insert(BIRDSEYE.to_string());
        }

        self.jsmpeg.set_known(known);
        self.config = config;
    }

    fn video(&mut self, payload: &Value) {
        let Some(camera) = payload[0].as_str() else {
            return;
        };
        let (Some(frame_name), Some(frame_time)) = (payload[1].as_str(), payload[2].as_f64())
        else {
            return;
        };
        let Some(config) = self.config.cameras.get(camera).cloned() else {
            return;
        };

        if !config.enabled {
            return;
        }

        let empty = Vec::new();
        let objects = payload[3].as_array().unwrap_or(&empty);
        let motion = payload[4].as_array().is_some_and(|m| !m.is_empty());
        let active_object =
            !preview::active_objects(objects, frame_time, config.stationary_threshold).is_empty();
        if motion || active_object {
            self.hub.note_motion(camera);
        }
        let size = config.width as usize * config.height as usize * 3 / 2;
        let birdseye_consumed = self.birdseye_consumed();
        let mut pixels: Option<Option<Arc<Vec<u8>>>> = None;
        let frames = &mut self.frames;
        let failed = self.failed_reads.entry(camera.to_string()).or_default();
        let mut read = || -> Option<Arc<Vec<u8>>> {
            pixels
                .get_or_insert_with(|| {
                    let mut buf = Vec::new();

                    if frames.read(camera, frame_name, frame_time, size, &mut buf) {
                        *failed = 0;
                        Some(Arc::new(buf))
                    } else {
                        debug!("Failed to get frame {frame_name} from SHM");
                        *failed += 1;

                        if *failed > MAX_FAILED_READS {
                            warning!(
                                "Failed to retrieve many frames for {camera} from SHM, consider increasing SHM size if this continues."
                            );
                            *failed = 0;
                        }

                        None
                    }
                })
                .clone()
        };

        self.previews
            .write_data(camera, objects, motion, frame_time, &mut read);
        self.write_times.insert(camera.to_string(), frame_time);

        if self.jsmpeg.watched(camera)
            && let Some(data) = read()
        {
            self.jsmpeg.push(
                camera,
                Picture {
                    data,
                    width: config.width as usize,
                    height: config.height as usize,
                },
                Settings {
                    width: config.live_width,
                    height: config.live_height,
                    quality: config.live_quality,
                },
            );
        }

        if birdseye_consumed {
            let activity = Activity {
                has_object: objects
                    .iter()
                    .any(|o| !o["false_positive"].as_bool().unwrap_or(false)),
                has_motion: motion,
            };
            let frame = if config.birdseye { read() } else { None };
            self.birdseye_update(camera, &activity, frame_time, frame);
        }
    }

    fn birdseye_consumed(&self) -> bool {
        self.birdseye
            .as_ref()
            .is_some_and(|b| b.config.restream || self.jsmpeg.watched(BIRDSEYE))
    }

    fn birdseye_update(
        &mut self,
        camera: &str,
        activity: &Activity,
        frame_time: f64,
        frame: Option<Arc<Vec<u8>>>,
    ) {
        let now = self.monotonic();
        let Some(birdseye) = &mut self.birdseye else {
            return;
        };
        let (send, layout_changed) = birdseye.update(camera, activity, frame_time, frame, now);

        if send {
            self.send_birdseye();

            if layout_changed && let Some(birdseye) = &self.birdseye {
                self.ipc
                    .request("update_birdseye_layout", birdseye.coordinates());
            }
        }

        self.birdseye_heartbeat();
    }

    fn birdseye_heartbeat(&mut self) {
        let now = self.monotonic();
        let Some(birdseye) = &mut self.birdseye else {
            return;
        };
        let fps = birdseye.config.idle_heartbeat_fps;

        if fps > 0.0 && birdseye.layout.is_empty() && now - birdseye.last_output_time >= 1.0 / fps {
            birdseye.last_output_time = now;
            self.send_birdseye();
        }
    }

    fn send_birdseye(&mut self) {
        let Some(birdseye) = &self.birdseye else {
            return;
        };
        let (width, height) = (birdseye.width, birdseye.height);
        let frame = Arc::new(birdseye.frame.clone());
        let restream = birdseye.config.restream;
        let quality = birdseye.config.quality;

        self.jsmpeg.push(
            BIRDSEYE,
            Picture {
                data: frame.clone(),
                width,
                height,
            },
            Settings {
                width: width as u32,
                height: height as u32,
                quality,
            },
        );

        if !restream {
            return;
        }

        // the snapshot API reads the latest canvas from shared memory
        if self.birdseye_shm.is_none() {
            self.birdseye_shm = open_shm(&self.shm_dir.join(BIRDSEYE), frame.len());
        }

        if let Some(shm) = &mut self.birdseye_shm
            && shm.len() >= frame.len()
        {
            shm[..frame.len()].copy_from_slice(&frame);
        }

        if RESTREAM_VIEWERS.load(Ordering::Relaxed) == 0 {
            self.restream = None;
            return;
        }

        if self.restream.is_none() {
            self.restream = self.start_restream(width as u32, height as u32);
        }

        let Some(restream) = &mut self.restream else {
            return;
        };
        let pts = (restream.started.elapsed().as_secs_f64() * 90000.0) as i64;

        match restream.encoder.encode(&frame, pts) {
            Ok(packets) => {
                for packet in packets {
                    publish(restream, &packet);
                }
            }
            Err(e) => {
                warning!("Birdseye restream encoding failed: {e}");
                self.restream = None;
            }
        }
    }

    fn start_restream(&self, width: u32, height: u32) -> Option<Restream> {
        let stream = self.hub.get(BIRDSEYE)?;
        let encoder = VideoEncoder::open(&EncoderSettings {
            name: c"libx264",
            width,
            height,
            rate: 90000,
            fps: Some(10),
            gop: BIRDSEYE_GOP,
            bit_rate: 0,
            qscale: None,
            qmax: None,
            global_header: true,
            options: &[
                (c"preset", c"superfast"),
                (c"tune", c"zerolatency"),
                (c"profile", c"high"),
            ],
        })
        .map_err(|e| warning!("Can't encode the Birdseye restream: {e}"))
        .ok()?;
        let track = video::h264_track(&encoder.extradata())
            .map_err(|e| warning!("Can't restream Birdseye: {e}"))
            .ok()?;
        let tracks = Arc::new(Tracks {
            session: stream.ctx().new_session(),
            video: Some(track),
            audio: None,
        });
        stream.connected("birdseye:", tracks.clone());
        debug!("Started the Birdseye restream encoder");

        Some(Restream {
            encoder,
            tracks: Some(tracks),
            started: Instant::now(),
            stream,
        })
    }

    /// Previews of disabled cameras get their black frame and their hourly
    /// movie; Birdseye drops cameras whose frames stopped.
    fn check_offline(&mut self) {
        let now = unix_now();
        let mut any_enabled = false;
        let mut stale = Vec::new();

        for (camera, last) in &self.write_times {
            let Some(config) = self.config.cameras.get(camera) else {
                continue;
            };

            if config.enabled {
                any_enabled = true;
            } else {
                self.previews.flag_offline(camera, now);
            }

            let offline = now - last;

            if offline > 1.0 && offline < 10.0 {
                stale.push((
                    camera.clone(),
                    config.width as usize,
                    config.height as usize,
                ));
            }
        }

        if self.birdseye.is_none() {
            return;
        }

        for (camera, width, height) in stale {
            let blank = Arc::new(video::blank_i420(width, height, 0));
            let still = Activity {
                has_object: false,
                has_motion: false,
            };
            self.birdseye_update(&camera, &still, now, Some(blank));
        }

        if !any_enabled && let Some(birdseye) = &mut self.birdseye {
            birdseye.clear();
            self.send_birdseye();
        }
    }
}

fn publish(restream: &Restream, packet: &video::Packet) {
    let Some(tracks) = &restream.tracks else {
        return;
    };

    restream.stream.publish(Frame {
        tracks: tracks.clone(),
        kind: Kind::Video,
        pts: packet.pts,
        cts: 0,
        key: packet.key,
        data: length_prefixed(&packet.data).into(),
        wall: unix_now(),
    });
}

fn subscribe(context: &zmq::Context, address: &str) -> Result<zmq::Socket, zmq::Error> {
    let socket = context.socket(zmq::SUB)?;
    socket.set_linger(0)?;
    socket.set_rcvtimeo(100)?;
    socket.set_subscribe(b"detection/video ")?;
    socket.set_subscribe(b"review/")?;
    socket.connect(address)?;
    Ok(socket)
}

fn open_shm(path: &Path, size: usize) -> Option<MmapMut> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .map_err(|e| warning!("Can't open {}: {e}", path.display()))
        .ok()?;

    if file.metadata().ok()?.len() < size as u64 {
        file.set_len(size as u64).ok()?;
    }

    // SAFETY: Frigate only reads the canvas from this file
    unsafe { MmapMut::map_mut(&file) }.ok()
}

fn load_logo(config: &BirdseyeConfig) -> Option<(usize, usize, Vec<u8>)> {
    let path = config.logo.as_ref()?;
    let data = std::fs::read(path)
        .map_err(|e| warning!("Unable to read the Birdseye logo {}: {e}", path.display()))
        .ok()?;

    video::decode_logo(&data)
        .map_err(|e| warning!("Unable to read the Birdseye logo {}: {e}", path.display()))
        .ok()
}
