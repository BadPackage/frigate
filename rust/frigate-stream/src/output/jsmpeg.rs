//! JSMpeg viewers: MPEG-1 in MPEG-TS over a WebSocket, one encoder per
//! camera (or Birdseye) that runs only while someone watches it, and stops
//! once nobody has for `IDLE`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TrySendError, sync_channel};
use std::time::{Duration, Instant};

use bytes::Bytes;
use tokio::sync::broadcast;

use super::ts::TsMuxer;
use super::video::{EncoderSettings, I420Scaler, Rect, VideoEncoder};
use crate::hub::lock;
use crate::{debug, warning};

const IDLE: Duration = Duration::from_secs(5);
/// Pictures waiting for a busy encoder; more are dropped.
const QUEUE: usize = 4;
/// Encoded pictures a slow viewer may fall behind by before it skips ahead.
const VIEWER_BACKLOG: usize = 64;
/// MPEG-1 only has a few frame rates; the pictures' own timing isn't kept.
const RATE: i32 = 25;
const GOP: i32 = 12;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settings {
    pub width: u32,
    pub height: u32,
    pub quality: i32,
}

pub struct Picture {
    pub data: Arc<Vec<u8>>,
    pub width: usize,
    pub height: usize,
}

struct Target {
    tx: broadcast::Sender<Bytes>,
    viewers: usize,
    last_viewer: Instant,
    worker: Option<Worker>,
}

struct Worker {
    id: u64,
    frames: SyncSender<Picture>,
    settings: Settings,
}

impl Target {
    fn new() -> Self {
        Self {
            tx: broadcast::channel(VIEWER_BACKLOG).0,
            viewers: 0,
            last_viewer: Instant::now(),
            worker: None,
        }
    }
}

#[derive(Default)]
pub struct Jsmpeg {
    targets: std::sync::Mutex<HashMap<String, Target>>,
    /// Cameras (and Birdseye) a viewer may ask for.
    known: std::sync::Mutex<HashSet<String>>,
    next_worker: std::sync::atomic::AtomicU64,
}

pub struct Viewer {
    jsmpeg: Arc<Jsmpeg>,
    name: String,
    pub rx: broadcast::Receiver<Bytes>,
}

impl Drop for Viewer {
    fn drop(&mut self) {
        let mut targets = lock(&self.jsmpeg.targets);

        if let Some(target) = targets.get_mut(&self.name) {
            target.viewers = target.viewers.saturating_sub(1);
            target.last_viewer = Instant::now();
        }
    }
}

impl Jsmpeg {
    pub fn set_known(&self, names: HashSet<String>) {
        *lock(&self.known) = names;
    }

    /// A viewer of `name`, or None if there is no such camera.
    pub fn join(self: &Arc<Self>, name: &str) -> Option<Viewer> {
        if !lock(&self.known).contains(name) {
            return None;
        }

        let mut targets = lock(&self.targets);
        let target = targets.entry(name.to_string()).or_insert_with(Target::new);
        target.viewers += 1;
        target.last_viewer = Instant::now();
        debug!("JSMpeg viewer joined {name}");

        Some(Viewer {
            jsmpeg: self.clone(),
            name: name.to_string(),
            rx: target.tx.subscribe(),
        })
    }

    pub fn watched(&self, name: &str) -> bool {
        lock(&self.targets).get(name).is_some_and(|t| t.viewers > 0)
    }

    /// Hands a picture to the encoder of `name`, starting it if a viewer
    /// waits. Never blocks: a busy encoder drops the picture.
    pub fn push(self: &Arc<Self>, name: &str, picture: Picture, settings: Settings) {
        let mut targets = lock(&self.targets);
        let Some(target) = targets.get_mut(name) else {
            return;
        };

        if target.viewers == 0 {
            return;
        }

        if target
            .worker
            .as_ref()
            .is_some_and(|w| w.settings != settings)
        {
            // the worker ends once its queue is gone
            target.worker = None;
        }

        if target.worker.is_none() {
            let (frames, pictures) = sync_channel(QUEUE);
            let id = self
                .next_worker
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let (jsmpeg, label, tx) = (self.clone(), name.to_string(), target.tx.clone());
            let started = std::thread::Builder::new()
                .name(format!("jsmpeg:{name}"))
                .spawn(move || jsmpeg.encode(&label, id, settings, pictures, tx));

            match started {
                Ok(_) => {
                    target.worker = Some(Worker {
                        id,
                        frames,
                        settings,
                    })
                }
                Err(e) => {
                    warning!("Can't start the JSMpeg encoder for {name}: {e}");
                    return;
                }
            }
        }

        if let Some(worker) = &target.worker
            && let Err(TrySendError::Disconnected(_)) = worker.frames.try_send(picture)
        {
            target.worker = None;
        }
    }

    fn encode(
        &self,
        name: &str,
        id: u64,
        settings: Settings,
        pictures: Receiver<Picture>,
        tx: broadcast::Sender<Bytes>,
    ) {
        let opened = VideoEncoder::open(&EncoderSettings {
            name: c"mpeg1video",
            width: settings.width,
            height: settings.height,
            rate: RATE,
            fps: None,
            gop: GOP,
            bit_rate: 0,
            qscale: Some(settings.quality),
            qmax: None,
            global_header: false,
            options: &[],
        });
        let mut encoder = match opened {
            Ok(encoder) => encoder,
            Err(e) => {
                warning!("Can't encode JSMpeg for {name}: {e}");
                self.stopped(name, id);
                return;
            }
        };
        debug!("Started the JSMpeg encoder for {name}");

        let (w, h) = (settings.width as usize, settings.height as usize);
        let mut scaled = vec![0u8; w * h * 3 / 2];
        let mut scaler = I420Scaler::bilinear();
        let mut muxer = TsMuxer::default();
        let mut count: i64 = 0;

        loop {
            let picture = match pictures.recv_timeout(IDLE / 4) {
                Ok(picture) => picture,
                Err(RecvTimeoutError::Timeout) => {
                    if self.idle(name, id) {
                        break;
                    }
                    continue;
                }
                Err(RecvTimeoutError::Disconnected) => break,
            };

            let input: &[u8] = if (picture.width, picture.height) == (w, h) {
                &picture.data
            } else {
                let to = Rect {
                    x: 0,
                    y: 0,
                    width: w,
                    height: h,
                };

                if let Err(e) = scaler.scale(
                    &picture.data,
                    picture.width,
                    picture.height,
                    &mut scaled,
                    w,
                    &to,
                ) {
                    debug!("JSMpeg scaling for {name} failed: {e}");
                    continue;
                }

                &scaled
            };

            match encoder.encode(input, count) {
                Ok(packets) => {
                    for packet in packets {
                        let pts = (packet.pts.max(0) as u64) * (90000 / RATE as u64);
                        let _ = tx.send(Bytes::from(muxer.picture(&packet.data, pts, packet.key)));
                    }
                }
                Err(e) => {
                    warning!("JSMpeg encoding for {name} failed: {e}");
                    break;
                }
            }

            count += 1;
        }

        self.stopped(name, id);
        debug!("Stopped the JSMpeg encoder for {name}");
    }

    /// True once nobody watched for `IDLE`; then the worker is gone.
    fn idle(&self, name: &str, id: u64) -> bool {
        let mut targets = lock(&self.targets);

        match targets.get_mut(name) {
            Some(target) if target.worker.as_ref().is_some_and(|w| w.id == id) => {
                if target.viewers > 0 || target.last_viewer.elapsed() < IDLE {
                    return false;
                }

                target.worker = None;
                true
            }
            // replaced or removed
            _ => true,
        }
    }

    fn stopped(&self, name: &str, id: u64) {
        let mut targets = lock(&self.targets);

        if let Some(target) = targets.get_mut(name)
            && target.worker.as_ref().is_some_and(|w| w.id == id)
        {
            target.worker = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture(w: usize, h: usize) -> Picture {
        Picture {
            data: Arc::new(super::super::video::blank_i420(w, h, 100)),
            width: w,
            height: h,
        }
    }

    #[test]
    fn nothing_is_encoded_without_a_viewer() {
        let jsmpeg = Arc::new(Jsmpeg::default());
        jsmpeg.set_known(["front".to_string()].into());
        let settings = Settings {
            width: 64,
            height: 36,
            quality: 8,
        };
        jsmpeg.push("front", picture(64, 36), settings);
        assert!(!jsmpeg.watched("front"));
        assert!(lock(&jsmpeg.targets).get("front").is_none());
        assert!(jsmpeg.join("back").is_none());
    }

    #[test]
    fn a_viewer_gets_transport_stream_pictures() {
        let jsmpeg = Arc::new(Jsmpeg::default());
        jsmpeg.set_known(["front".to_string()].into());
        let mut viewer = jsmpeg.join("front").unwrap();
        assert!(jsmpeg.watched("front"));
        let settings = Settings {
            width: 64,
            height: 36,
            quality: 8,
        };

        let chunk = (0..200)
            .find_map(|_| {
                jsmpeg.push("front", picture(128, 72), settings);
                std::thread::sleep(Duration::from_millis(10));
                viewer.rx.try_recv().ok()
            })
            .expect("no picture arrived");
        assert_eq!(chunk[0], 0x47);
        assert_eq!(chunk.len() % 188, 0);

        drop(viewer);
        assert!(!jsmpeg.watched("front"));
    }
}
