//! Rates and counters the supervisor reads from the stats file.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde::Serialize;

use crate::hub::lock;

/// Events per second over the last ten seconds, like Frigate's EventsPerSecond.
#[derive(Default)]
pub struct Rate {
    times: Mutex<VecDeque<Instant>>,
}

const WINDOW: Duration = Duration::from_secs(10);

impl Rate {
    pub fn tick(&self) {
        let now = Instant::now();
        let mut times = lock(&self.times);
        times.push_back(now);

        while times.front().is_some_and(|t| now - *t > WINDOW) {
            times.pop_front();
        }
    }

    pub fn per_second(&self) -> f64 {
        let now = Instant::now();
        let mut times = lock(&self.times);

        while times.front().is_some_and(|t| now - *t > WINDOW) {
            times.pop_front();
        }

        match times.front() {
            // over the window once it's full, so the rate ramps up honestly
            Some(first) => times.len() as f64 / (now - *first).as_secs_f64().clamp(1.0, 10.0),
            None => 0.0,
        }
    }
}

/// A float shared between threads.
#[derive(Default)]
pub struct AtomicF64(AtomicU64);

impl AtomicF64 {
    pub fn set(&self, value: f64) {
        self.0.store(value.to_bits(), Ordering::Relaxed);
    }

    pub fn get(&self) -> f64 {
        f64::from_bits(self.0.load(Ordering::Relaxed))
    }
}

#[derive(Default)]
pub struct RecordStats {
    /// Unix time the last finished segment started.
    pub last_segment: AtomicF64,
    /// Unix time the segment being written started.
    pub current_segment: AtomicF64,
    pub segments: AtomicU64,
    pub writing: AtomicBool,
}

#[derive(Default)]
pub struct CameraStats {
    /// Frames decoded at the detect rate, delivered or skipped.
    pub camera_fps: Rate,
    /// Frames skipped because detection was still busy.
    pub skipped_fps: Rate,
    /// Unix time of the last frame handed to detection.
    pub last_frame: AtomicF64,
    pub detect_online: AtomicBool,
    pub hardware_decoding: AtomicBool,
    pub record_main: RecordStats,
    pub record_sub: RecordStats,
    /// Live transcription is on.
    pub transcribing: AtomicBool,
    /// Levels of the last audio chunk detection looked at.
    pub audio_rms: AtomicF64,
    pub audio_dbfs: AtomicF64,
}

#[derive(Serialize)]
pub struct RecordSnapshot {
    pub last_segment: f64,
    pub current_segment: f64,
    pub segments: u64,
    pub writing: bool,
}

impl RecordStats {
    fn snapshot(&self) -> RecordSnapshot {
        RecordSnapshot {
            last_segment: self.last_segment.get(),
            current_segment: self.current_segment.get(),
            segments: self.segments.load(Ordering::Relaxed),
            writing: self.writing.load(Ordering::Relaxed),
        }
    }
}

#[derive(Serialize)]
pub struct CameraSnapshot {
    pub camera_fps: f64,
    pub skipped_fps: f64,
    pub last_frame: f64,
    pub detect_online: bool,
    pub hardware_decoding: bool,
    pub record: RecordPair,
    pub transcribing: bool,
    pub audio_rms: f64,
    #[serde(rename = "audio_dBFS")]
    pub audio_dbfs: f64,
}

#[derive(Serialize)]
pub struct RecordPair {
    pub main: RecordSnapshot,
    pub sub: RecordSnapshot,
}

impl CameraStats {
    pub fn snapshot(&self) -> CameraSnapshot {
        CameraSnapshot {
            camera_fps: self.camera_fps.per_second(),
            skipped_fps: self.skipped_fps.per_second(),
            last_frame: self.last_frame.get(),
            detect_online: self.detect_online.load(Ordering::Relaxed),
            hardware_decoding: self.hardware_decoding.load(Ordering::Relaxed),
            record: RecordPair {
                main: self.record_main.snapshot(),
                sub: self.record_sub.snapshot(),
            },
            transcribing: self.transcribing.load(Ordering::Relaxed),
            audio_rms: self.audio_rms.get(),
            audio_dbfs: self.audio_dbfs.get(),
        }
    }
}

#[derive(Serialize)]
pub struct StreamSnapshot {
    pub online: bool,
    pub consumers: usize,
    /// Source connections in the last hour.
    pub reconnects: usize,
    pub bytes: u64,
    pub error: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rate_counts_events_per_second() {
        let rate = Rate::default();

        for _ in 0..5 {
            rate.tick();
        }

        // five events within the first second count as five per second
        assert_eq!(rate.per_second(), 5.0);
    }
}
