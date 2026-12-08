//! Rates and counters the supervisor reads from the stats file.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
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

/// CPU time a thread has used so far, in nanoseconds.
fn thread_cpu_ns(clock: libc::clockid_t) -> Option<u64> {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: ts is a valid timespec for clock_gettime to fill
    if unsafe { libc::clock_gettime(clock, &mut ts) } != 0 {
        return None;
    }

    Some(ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64)
}

/// How far back a camera's CPU use is averaged.
const CPU_WINDOW: Duration = Duration::from_secs(60);

/// CPU time of the threads working for one camera, so its usage can be told
/// apart from the rest of the stream server.
#[derive(Default)]
pub struct CpuTime {
    /// CPU clocks of the camera's live threads.
    live: Mutex<Vec<libc::clockid_t>>,
    /// CPU time of the camera's threads that have exited.
    finished_ns: AtomicU64,
    /// Samples over the last minute, as (when, total CPU time).
    samples: Mutex<VecDeque<(Instant, u64)>>,
}

/// Counts the current thread's CPU time towards a camera until dropped.
pub struct ThreadCpu {
    owner: Arc<CameraStats>,
    clock: libc::clockid_t,
}

impl CpuTime {
    fn total_ns(&self) -> u64 {
        let live: u64 = lock(&self.live)
            .iter()
            .filter_map(|clock| thread_cpu_ns(*clock))
            .sum();

        self.finished_ns.load(Ordering::Relaxed) + live
    }

    /// Percent of one core used over the last minute, or since the first
    /// sample; the stats writer calls this once a second.
    fn sample(&self) -> f64 {
        let now = Instant::now();
        let total = self.total_ns();
        let mut samples = lock(&self.samples);

        while samples
            .front()
            .is_some_and(|(then, _)| now - *then > CPU_WINDOW)
        {
            samples.pop_front();
        }

        let percent = match samples.front() {
            Some((then, before)) if now > *then => {
                let used = total.saturating_sub(*before) as f64;
                (used / (now - *then).as_nanos() as f64 * 1000.0).round() / 10.0
            }
            _ => 0.0,
        };

        samples.push_back((now, total));
        percent
    }
}

impl CameraStats {
    /// Count the calling thread's CPU time towards this camera for as long as
    /// the returned guard lives.
    pub fn track_thread(self: &Arc<Self>) -> Option<ThreadCpu> {
        let mut clock: libc::clockid_t = 0;
        // SAFETY: pthread_self is the calling thread, and clock is written on
        // success only
        if unsafe { libc::pthread_getcpuclockid(libc::pthread_self(), &mut clock) } != 0 {
            return None;
        }

        lock(&self.cpu.live).push(clock);
        Some(ThreadCpu {
            owner: self.clone(),
            clock,
        })
    }
}

impl Drop for ThreadCpu {
    fn drop(&mut self) {
        // runs on the tracked thread, whose clock is still valid here
        let used = thread_cpu_ns(libc::CLOCK_THREAD_CPUTIME_ID).unwrap_or(0);
        let cpu = &self.owner.cpu;
        let mut live = lock(&cpu.live);

        if let Some(index) = live.iter().position(|clock| *clock == self.clock) {
            live.swap_remove(index);
        }

        cpu.finished_ns.fetch_add(used, Ordering::Relaxed);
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
    /// CPU time of the camera's threads.
    pub cpu: CpuTime,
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
    /// Percent of one core the camera's threads used over the last minute.
    pub cpu: f64,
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
            cpu: self.cpu.sample(),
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

    fn spin(duration: Duration) {
        let start = Instant::now();
        let mut x = 0u64;

        while start.elapsed() < duration {
            x = std::hint::black_box(x.wrapping_add(1));
        }
    }

    #[test]
    fn a_busy_camera_thread_shows_up_in_its_cpu() {
        let stats = Arc::new(CameraStats::default());
        stats.cpu.sample();

        let worker = {
            let stats = stats.clone();
            std::thread::spawn(move || {
                let _cpu = stats.track_thread();
                spin(Duration::from_millis(200));
            })
        };
        worker.join().unwrap();

        // the thread has exited, and its time still counts
        assert!(stats.cpu.total_ns() >= 150_000_000);
        assert!(lock(&stats.cpu.live).is_empty());
        assert!(stats.cpu.sample() > 0.0);
    }

    #[test]
    fn an_idle_camera_uses_no_cpu() {
        let stats = Arc::new(CameraStats::default());
        stats.cpu.sample();
        spin(Duration::from_millis(50));

        assert_eq!(stats.cpu.sample(), 0.0);
    }
}
