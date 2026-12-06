//! Frames for detection: decoded once per camera, scaled to the detect size
//! straight into Frigate's shared memory frame slots, and announced to the
//! camera's tracker process over a Unix socket.
//!
//! The socket replaces ffmpeg's pipe, the capture thread and the frame
//! queue. Each announcement is 12 bytes: the slot index (u32) and the frame
//! time (f64), little endian. The tracker answers each with one byte once it
//! took the frame, and at most `MAX_QUEUED` frames wait unanswered, as the
//! frame queue held two. A frame that arrives while the tracker is that far
//! behind is skipped without touching its slot.

use std::fs::OpenOptions;
use std::io::{ErrorKind, Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use memmap2::MmapMut;

use crate::av::{Decoder, Scaler};
use crate::config::DetectConfig;
use crate::hub::{RecvError, Stream};
use crate::media::{Frame, Kind};
use crate::stats::CameraStats;
use crate::{debug, info, warning};

const MAX_QUEUED: usize = 2;

/// How early a frame may come and still count as due, for jittery timestamps.
const SLACK: f64 = 0.01;

/// The socket the tracker of `camera` connects to.
pub fn socket_path(cache_dir: &Path, camera: &str) -> PathBuf {
    cache_dir.join(format!("frames_{camera}.sock"))
}

/// The camera's frame slots and their time ledger, created by Frigate.
struct Slots {
    frames: Vec<MmapMut>,
    times: MmapMut,
    next: usize,
}

impl Slots {
    fn open(shm_dir: &Path, camera: &str, count: usize, size: usize) -> Result<Self, String> {
        let map = |name: String, min: usize| -> Result<MmapMut, String> {
            let path = shm_dir.join(&name);
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&path)
                .map_err(|e| format!("can't open {}: {e}", path.display()))?;
            // SAFETY: Frigate's processes only read these while the ledger
            // says the slot holds a finished frame
            let map =
                unsafe { MmapMut::map_mut(&file) }.map_err(|e| format!("can't map {name}: {e}"))?;

            if map.len() < min {
                return Err(format!("{name} holds {} bytes, not {min}", map.len()));
            }

            Ok(map)
        };

        let frames = (0..count)
            .map(|i| map(format!("{camera}_frame{i}"), size))
            .collect::<Result<Vec<_>, _>>()?;
        let times = map(format!("{camera}_frame_times"), count * 8)?;

        Ok(Self {
            frames,
            times,
            next: 0,
        })
    }

    fn set_time(&mut self, slot: usize, time: f64) {
        self.times[slot * 8..slot * 8 + 8].copy_from_slice(&time.to_ne_bytes());
    }
}

/// The tracker's end of the frame socket.
struct Tracker {
    listener: UnixListener,
    stream: Option<UnixStream>,
    queued: usize,
}

impl Tracker {
    fn bind(path: &Path) -> Result<Self, String> {
        let _ = std::fs::remove_file(path);
        let listener = UnixListener::bind(path)
            .map_err(|e| format!("can't listen on {}: {e}", path.display()))?;
        listener.set_nonblocking(true).map_err(|e| e.to_string())?;
        Ok(Self {
            listener,
            stream: None,
            queued: 0,
        })
    }

    /// Takes a new tracker connection and its answers. A tracker that
    /// reconnects (it restarted) starts with nothing queued.
    fn poll(&mut self) {
        if let Ok((stream, _)) = self.listener.accept() {
            let _ = stream.set_nonblocking(true);
            debug!("Tracker connected to {:?}", self.listener.local_addr().ok());
            self.stream = Some(stream);
            self.queued = 0;
        }

        let Some(stream) = &mut self.stream else {
            return;
        };
        let mut acks = [0u8; 64];

        loop {
            match stream.read(&mut acks) {
                Ok(0) => {
                    self.stream = None;
                    return;
                }
                Ok(n) => self.queued = self.queued.saturating_sub(n),
                Err(e) if e.kind() == ErrorKind::WouldBlock => return,
                Err(_) => {
                    self.stream = None;
                    return;
                }
            }
        }
    }

    fn ready(&self) -> bool {
        self.stream.is_some() && self.queued < MAX_QUEUED
    }

    fn announce(&mut self, slot: usize, time: f64) {
        let Some(stream) = &mut self.stream else {
            return;
        };
        let mut message = [0u8; 12];
        message[..4].copy_from_slice(&(slot as u32).to_le_bytes());
        message[4..].copy_from_slice(&time.to_le_bytes());

        match stream.write_all(&message) {
            Ok(()) => self.queued += 1,
            Err(_) => self.stream = None,
        }
    }
}

/// Picks frames at the detect rate from the decoded stream by their
/// timestamps, so a camera sending more frames is thinned evenly.
struct Pacer {
    interval: f64,
    next: Option<f64>,
}

impl Pacer {
    fn new(fps: f64) -> Self {
        Self {
            interval: 1.0 / fps.max(0.1),
            next: None,
        }
    }

    fn take(&mut self, seconds: f64) -> bool {
        match self.next {
            // a jump back (new session) or far ahead restarts the schedule
            Some(next) if seconds >= next - SLACK && seconds < next + 2.0 => {
                // a slower camera doesn't build up a debt of frames to catch up
                self.next = Some((next + self.interval).max(seconds));
                true
            }
            Some(next) if seconds < next - SLACK && seconds > next - 2.0 => false,
            _ => {
                self.next = Some(seconds + self.interval);
                true
            }
        }
    }
}

pub struct Detector {
    pub camera: String,
    pub config: DetectConfig,
    pub shm_dir: PathBuf,
    pub socket: PathBuf,
}

impl Detector {
    /// Decodes for detection until `stop` is set or the stream is removed.
    pub fn run(&self, stream: Arc<Stream>, stats: &CameraStats, stop: &AtomicBool) {
        let mut tracker = match Tracker::bind(&self.socket) {
            Ok(tracker) => tracker,
            Err(e) => {
                warning!("{}: {e}", self.camera);
                return;
            }
        };
        let size = (self.config.width * self.config.height * 3 / 2) as usize;
        let mut slots: Option<Slots> = None;
        let mut sub = stream.subscribe(&format!("detect {}", self.camera));
        let mut decoder: Option<(Decoder, u64, Vec<u8>)> = None;
        let mut scaler = Scaler::new(self.config.width, self.config.height);
        let mut pacer = Pacer::new(self.config.fps);
        let mut need_key = true;

        while !stop.load(Ordering::Relaxed) {
            tracker.poll();

            let frame = match sub.recv_blocking(Duration::from_millis(500)) {
                None => {
                    stats.detect_online.store(false, Ordering::Relaxed);
                    continue;
                }
                Some(Ok(frame)) => frame,
                Some(Err(RecvError::Lagged(n))) => {
                    debug!("{}: detection fell {n} frames behind", self.camera);
                    need_key = true;
                    continue;
                }
                Some(Err(RecvError::Closed)) => break,
            };

            if frame.kind != Kind::Video {
                continue;
            }

            if slots.is_none() {
                match Slots::open(&self.shm_dir, &self.camera, self.config.slots, size) {
                    Ok(opened) => slots = Some(opened),
                    Err(e) => {
                        warning!("{}: {e}", self.camera);
                        std::thread::sleep(Duration::from_secs(1));
                        continue;
                    }
                }
            }

            let config = frame
                .track()
                .video
                .as_ref()
                .map(|v| v.extra_data().to_vec())
                .unwrap_or_default();
            let stale = decoder.as_ref().is_none_or(|(_, session, extradata)| {
                *session != frame.tracks.session || *extradata != config
            });

            if stale {
                if !frame.key {
                    continue;
                }

                match Decoder::video(
                    frame.track().codec,
                    &config,
                    self.config.hwaccel,
                    self.config.device.as_deref(),
                ) {
                    Ok((new, fallback)) => {
                        if let Some(reason) = fallback {
                            warning!("{}: {reason}", self.camera);
                        }

                        let (w, h) = frame.track().dimensions().unwrap_or_default();
                        info!(
                            "{}: decoding {w}x{h} {} {} for detection at {}x{}",
                            self.camera,
                            frame.track().codec.name(),
                            if new.is_hardware() {
                                "on the GPU"
                            } else {
                                "in software"
                            },
                            self.config.width,
                            self.config.height
                        );
                        stats
                            .hardware_decoding
                            .store(new.is_hardware(), Ordering::Relaxed);
                        decoder = Some((new, frame.tracks.session, config));
                        need_key = false;
                    }
                    Err(e) => {
                        warning!(
                            "{}: can't decode {}: {e}",
                            self.camera,
                            frame.track().codec.name()
                        );
                        std::thread::sleep(Duration::from_secs(1));
                        continue;
                    }
                }
            }

            if need_key {
                if !frame.key {
                    continue;
                }
                need_key = false;
            }

            let (dec, _, _) = decoder.as_mut().expect("set above");

            if let Err(e) = self.decode(
                dec,
                &frame,
                slots.as_mut().expect("opened above"),
                &mut scaler,
                &mut pacer,
                &mut tracker,
                stats,
            ) {
                debug!("{}: {e}", self.camera);
                need_key = true;
            }
        }

        stats.detect_online.store(false, Ordering::Relaxed);
        let _ = std::fs::remove_file(&self.socket);
    }

    #[allow(clippy::too_many_arguments)]
    fn decode(
        &self,
        decoder: &mut Decoder,
        frame: &Frame,
        slots: &mut Slots,
        scaler: &mut Scaler,
        pacer: &mut Pacer,
        tracker: &mut Tracker,
        stats: &CameraStats,
    ) -> Result<(), String> {
        decoder.send(&frame.data, frame.pts)?;
        let clock = frame.track().clock_rate as f64;

        while let Some(decoded) = decoder.receive()? {
            stats.detect_online.store(true, Ordering::Relaxed);

            if !pacer.take(decoded.pts() as f64 / clock) {
                continue;
            }

            stats.camera_fps.tick();
            tracker.poll();

            if !tracker.ready() {
                // only a busy tracker skips frames; with none connected yet
                // there is nobody to skip them for
                if tracker.stream.is_some() {
                    stats.skipped_fps.tick();
                }
                continue;
            }

            let picture = decoded.download()?;
            let slot = slots.next;
            // readers must not match the slot while it's being overwritten
            slots.set_time(slot, 0.0);
            scaler.scale(&picture, &mut slots.frames[slot])?;
            // the time the frame arrived, as the capture thread stamped it
            let time = frame.wall;
            slots.set_time(slot, time);
            tracker.announce(slot, time);
            stats.last_frame.set(time);
            slots.next = (slot + 1) % slots.frames.len();
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pacer_thins_25_fps_to_5() {
        let mut pacer = Pacer::new(5.0);
        let taken = (0..250).filter(|i| pacer.take(*i as f64 / 25.0)).count();

        assert_eq!(taken, 50);
    }

    #[test]
    fn the_pacer_takes_every_frame_of_a_slower_camera() {
        let mut pacer = Pacer::new(5.0);
        let taken = (0..30).filter(|i| pacer.take(*i as f64 / 3.0)).count();

        assert_eq!(taken, 30);
    }

    #[test]
    fn the_pacer_restarts_after_a_reconnect() {
        let mut pacer = Pacer::new(5.0);
        assert!(pacer.take(100.0));
        assert!(pacer.take(0.0));
        assert!(pacer.take(0.2));
    }
}
