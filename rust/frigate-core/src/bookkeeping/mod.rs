//! Bookkeeping subsystem owning the 8 guarded worker threads:
//! `EventProcessor`, `TimelineProcessor`, `EventCleanup`,
//! `ReviewSegmentMaintainer`, `RecordingMaintainer`, `RecordingCleanup`,
//! `StorageMaintainer`, and `StatsEmitter`.

pub mod event_cleanup;
pub mod events;
pub mod record_cleanup;
pub mod recordings;
pub mod review;
pub mod stats;
pub mod storage;
pub mod timeline;

use std::sync::{Arc, Mutex, RwLock, mpsc};

use crate::bookkeeping::event_cleanup::EventCleanup;
use crate::bookkeeping::events::{EventProcessor, TimelineInput};
use crate::bookkeeping::record_cleanup::RecordingCleanup;
use crate::bookkeeping::recordings::{RecordingMaintainer, SegmentReportStore};
use crate::bookkeeping::review::ReviewSegmentMaintainer;
use crate::bookkeeping::stats::StatsEmitter;
use crate::bookkeeping::storage::StorageMaintainer;
use crate::bookkeeping::timeline::TimelineProcessor;
use crate::config::CoreConfig;
use crate::db::{CoreDb, now_unix_f64};
use crate::dispatcher::CoreDispatcher;
use crate::guard::{StopSignal, ThreadGuard};

struct ActiveWorkers {
    main_stop: StopSignal,
    recording_stop: StopSignal,
    event_workers: Vec<ThreadGuard>,
    recording_guard: Option<ThreadGuard>,
    maintenance_workers: Vec<ThreadGuard>,
}

/// Coordinates the database, segment report store, storage/stats services,
/// and all 8 `ThreadGuard`-supervised bookkeeping threads.
pub struct BookkeepingManager {
    config: Arc<RwLock<CoreConfig>>,
    dispatcher: Arc<CoreDispatcher>,
    db: RwLock<Option<CoreDb>>,
    reports: Arc<SegmentReportStore>,
    storage: RwLock<Option<Arc<StorageMaintainer>>>,
    stats: RwLock<Option<Arc<StatsEmitter>>>,
    workers: Mutex<Option<ActiveWorkers>>,
}

impl BookkeepingManager {
    pub fn new(config: Arc<RwLock<CoreConfig>>, dispatcher: Arc<CoreDispatcher>) -> Arc<Self> {
        Arc::new(Self {
            config,
            dispatcher,
            db: RwLock::new(None),
            reports: SegmentReportStore::new(),
            storage: RwLock::new(None),
            stats: RwLock::new(None),
            workers: Mutex::new(None),
        })
    }

    pub fn reports(&self) -> Arc<SegmentReportStore> {
        self.reports.clone()
    }

    pub fn db(&self) -> Option<CoreDb> {
        self.db.read().unwrap().clone()
    }

    pub fn storage(&self) -> Option<Arc<StorageMaintainer>> {
        self.storage.read().unwrap().clone()
    }

    pub fn stats(&self) -> Option<Arc<StatsEmitter>> {
        self.stats.read().unwrap().clone()
    }

    /// Open (or reuse) the SQLite database with all 43 migrations applied.
    pub fn ensure_db(&self, run_vacuum_check: bool) -> Result<CoreDb, String> {
        if let Some(existing) = self.db.read().unwrap().clone() {
            return Ok(existing);
        }
        let (db_path, enabled_cams) = {
            let cfg = self.config.read().unwrap();
            let cnt = cfg.cameras.values().filter(|c| c.enabled_in_config).count();
            (cfg.database_path.clone(), cnt)
        };
        let sqlite_vec = std::env::var("FRIGATE_SQLITE_VEC_PATH").ok();
        let db = CoreDb::open(
            &db_path,
            enabled_cams,
            sqlite_vec.as_deref(),
            run_vacuum_check,
        )?;
        *self.db.write().unwrap() = Some(db.clone());
        Ok(db)
    }

    /// Open DB (running migrations) and launch all 8 guarded bookkeeping workers.
    pub fn start(&self, run_vacuum_check: bool) -> Result<(), String> {
        let mut guard = self.workers.lock().unwrap();
        if guard.is_some() {
            return Ok(());
        }

        let db = self.ensure_db(run_vacuum_check)?;
        let storage = StorageMaintainer::new(self.config.clone(), db.clone());
        let stats = StatsEmitter::new(
            self.config.clone(),
            self.dispatcher.clone(),
            storage.clone(),
        );
        *self.storage.write().unwrap() = Some(storage.clone());
        *self.stats.write().unwrap() = Some(stats.clone());

        let main_stop = StopSignal::new();
        let recording_stop = StopSignal::new();

        // Shared channel between EventProcessor and TimelineProcessor; wrapped in
        // Mutex<Option<Receiver>> so TimelineProcessor owns it while running and
        // EventProcessor can recreate a fresh sender/receiver pair on restart.
        let (tl_tx, tl_rx) = mpsc::channel::<TimelineInput>();
        let tl_rx_slot = Arc::new(Mutex::new(Some(tl_rx)));

        let cfg_tl = self.config.clone();
        let db_tl = db.clone();
        let tl_guard = ThreadGuard::spawn("timeline_processor", main_stop.clone(), move |stop| {
            let rx = tl_rx_slot.lock().unwrap().take();
            if let Some(rx) = rx {
                TimelineProcessor::new(cfg_tl.clone(), db_tl.clone()).run(rx, stop);
            } else {
                stop.wait_timeout(std::time::Duration::from_secs(3600));
            }
        });

        let cfg_ev = self.config.clone();
        let db_ev = db.clone();
        let ev_guard = ThreadGuard::spawn("event_processor", main_stop.clone(), move |stop| {
            EventProcessor::new(cfg_ev.clone(), db_ev.clone(), tl_tx.clone()).run(stop);
        });

        let cfg_rev = self.config.clone();
        let db_rev = db.clone();
        let disp_rev = self.dispatcher.clone();
        let rev_guard = ThreadGuard::spawn(
            "review_segment_maintainer",
            main_stop.clone(),
            move |stop| {
                ReviewSegmentMaintainer::new(cfg_rev.clone(), db_rev.clone(), disp_rev.clone())
                    .run(stop);
            },
        );

        let cfg_rec = self.config.clone();
        let db_rec = db.clone();
        let reports_rec = self.reports.clone();
        let rec_guard = ThreadGuard::spawn(
            "recording_maintainer",
            recording_stop.clone(),
            move |stop| {
                RecordingMaintainer::new(cfg_rec.clone(), db_rec.clone(), reports_rec.clone())
                    .run(stop);
            },
        );

        let cfg_ec = self.config.clone();
        let db_ec = db.clone();
        let ec_guard = ThreadGuard::spawn("event_cleanup", main_stop.clone(), move |stop| {
            EventCleanup::new(cfg_ec.clone(), db_ec.clone()).run(stop);
        });

        let cfg_rc = self.config.clone();
        let db_rc = db.clone();
        let rc_guard = ThreadGuard::spawn("recording_cleanup", main_stop.clone(), move |stop| {
            RecordingCleanup::new(cfg_rc.clone(), db_rc.clone()).run(stop);
        });

        let st_clone = storage.clone();
        let st_guard = ThreadGuard::spawn("storage_maintainer", main_stop.clone(), move |stop| {
            st_clone.clone().run(stop);
        });

        let stats_clone = stats.clone();
        let stats_guard = ThreadGuard::spawn("stats_emitter", main_stop.clone(), move |stop| {
            stats_clone.clone().run(stop);
        });

        *guard = Some(ActiveWorkers {
            main_stop,
            recording_stop,
            event_workers: vec![ev_guard, tl_guard, rev_guard],
            recording_guard: Some(rec_guard),
            maintenance_workers: vec![ec_guard, rc_guard, st_guard, stats_guard],
        });

        crate::info!("Started all 8 guarded bookkeeping workers in frigate-core");
        Ok(())
    }

    /// Stage 1 of shutdown: stop events, timeline, review, and close open DB rows.
    /// Keeps `RecordingMaintainer` alive so `StreamServer` can finalize segments first.
    pub fn stop_before_recording_flush(&self) {
        let mut guard = self.workers.lock().unwrap();
        if let Some(active) = guard.as_mut() {
            active.main_stop.stop();
            for w in active.event_workers.drain(..) {
                w.join();
            }
        }
        if let Some(db) = self.db() {
            let _ = db.close_open_rows_on_shutdown(now_unix_f64());
        }
    }

    /// Stage 2 of shutdown: stop `RecordingMaintainer` (triggering final
    /// `move_files(flushing=true)`) and join all remaining maintenance workers.
    pub fn flush_recordings_and_stop(&self) {
        let active = self.workers.lock().unwrap().take();
        if let Some(mut active) = active {
            active.main_stop.stop();
            active.recording_stop.stop();
            for w in active.event_workers.drain(..) {
                w.join();
            }
            if let Some(rg) = active.recording_guard.take() {
                rg.join();
            }
            for w in active.maintenance_workers.drain(..) {
                w.join();
            }
        }
    }
}
