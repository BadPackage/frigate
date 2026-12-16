//! Restarting supervisor wrapper for long-lived bookkeeping threads.
//!
//! Direct port of `frigate/util/thread_guard.py`: runs a worker factory inside
//! a named OS thread, catches panics and unexpected early exits, and restarts
//! with exponential backoff (resetting after a healthy run).

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

pub const INITIAL_BACKOFF_S: f64 = 1.0;
pub const MAX_BACKOFF_S: f64 = 60.0;
pub const HEALTHY_RUN_S: f64 = 60.0;

/// Interruptible stop signal shared across guarded workers.
#[derive(Clone, Default)]
pub struct StopSignal {
    inner: Arc<(Mutex<bool>, Condvar)>,
}

impl StopSignal {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn stop(&self) {
        let (lock, cv) = &*self.inner;
        let mut stopped = lock.lock().unwrap();
        *stopped = true;
        cv.notify_all();
    }

    pub fn is_stopped(&self) -> bool {
        *self.inner.0.lock().unwrap()
    }

    /// Wait up to `duration` for stop to be signaled. Returns `true` if stopped.
    pub fn wait_timeout(&self, duration: Duration) -> bool {
        let (lock, cv) = &*self.inner;
        let stopped = lock.lock().unwrap();
        if *stopped {
            return true;
        }
        let (guard, _) = cv.wait_timeout(stopped, duration).unwrap();
        *guard
    }
}

pub struct ThreadGuard {
    name: String,
    restarts: Arc<AtomicU64>,
    handle: Option<JoinHandle<()>>,
}

impl ThreadGuard {
    pub fn spawn<F>(name: impl Into<String>, stop: StopSignal, factory: F) -> Self
    where
        F: Fn(StopSignal) + Send + Sync + 'static,
    {
        Self::spawn_with_backoff(
            name,
            stop,
            INITIAL_BACKOFF_S,
            MAX_BACKOFF_S,
            HEALTHY_RUN_S,
            factory,
        )
    }

    pub fn spawn_with_backoff<F>(
        name: impl Into<String>,
        stop: StopSignal,
        initial_backoff_s: f64,
        max_backoff_s: f64,
        healthy_run_s: f64,
        factory: F,
    ) -> Self
    where
        F: Fn(StopSignal) + Send + Sync + 'static,
    {
        let name = name.into();
        let thread_name = name.clone();
        let restarts = Arc::new(AtomicU64::new(0));
        let restarts_bg = restarts.clone();

        let handle = thread::Builder::new()
            .name(thread_name.clone())
            .spawn(move || {
                let mut backoff = initial_backoff_s;
                while !stop.is_stopped() {
                    let started = Instant::now();
                    let outcome = catch_unwind(AssertUnwindSafe(|| {
                        factory(stop.clone());
                    }));

                    match outcome {
                        Err(payload) => {
                            let msg = payload
                                .downcast_ref::<&str>()
                                .copied()
                                .or_else(|| payload.downcast_ref::<String>().map(|s| s.as_str()))
                                .unwrap_or("unknown panic");
                            crate::error!("{thread_name} crashed: {msg}");
                        }
                        Ok(()) => {
                            if stop.is_stopped() {
                                break;
                            }
                            crate::error!("{thread_name} exited while Frigate is running");
                        }
                    }

                    if started.elapsed().as_secs_f64() >= healthy_run_s {
                        backoff = initial_backoff_s;
                    }

                    crate::info!("Restarting {thread_name} in {backoff:.1} seconds");
                    if stop.wait_timeout(Duration::from_secs_f64(backoff)) {
                        break;
                    }
                    restarts_bg.fetch_add(1, Ordering::Relaxed);
                    backoff = (backoff * 2.0).min(max_backoff_s);
                }
            })
            .expect("spawn guarded worker thread");

        Self {
            name,
            restarts,
            handle: Some(handle),
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn restarts(&self) -> u64 {
        self.restarts.load(Ordering::Relaxed)
    }

    pub fn join(mut self) {
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for ThreadGuard {
    fn drop(&mut self) {
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn restarts_after_panic_and_stops_cleanly() {
        let stop = StopSignal::new();
        let runs = Arc::new(AtomicUsize::new(0));
        let runs_bg = runs.clone();
        let stop_bg = stop.clone();

        let guard = ThreadGuard::spawn_with_backoff(
            "test_worker",
            stop.clone(),
            0.01,
            0.05,
            10.0,
            move |s| {
                let n = runs_bg.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    panic!("simulated crash");
                }
                if n == 1 {
                    // Unexpected early return also triggers restart
                    return;
                }
                stop_bg.stop();
                assert!(s.is_stopped());
            },
        );

        while !stop.is_stopped() {
            thread::sleep(Duration::from_millis(5));
        }
        let restarts = guard.restarts();
        guard.join();
        assert_eq!(runs.load(Ordering::SeqCst), 3);
        assert_eq!(restarts, 2);
    }

    #[test]
    fn clean_exit_when_stopped_does_not_restart() {
        let stop = StopSignal::new();
        let runs = Arc::new(AtomicUsize::new(0));
        let runs_bg = runs.clone();

        let guard = ThreadGuard::spawn_with_backoff(
            "clean_worker",
            stop.clone(),
            0.01,
            0.05,
            10.0,
            move |s| {
                runs_bg.fetch_add(1, Ordering::SeqCst);
                s.wait_timeout(Duration::from_secs(5));
            },
        );

        thread::sleep(Duration::from_millis(20));
        stop.stop();
        let restarts = guard.restarts();
        guard.join();
        assert_eq!(runs.load(Ordering::SeqCst), 1);
        assert_eq!(restarts, 0);
    }
}
