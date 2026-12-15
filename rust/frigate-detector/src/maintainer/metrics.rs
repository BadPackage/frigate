//! Embeddings & enrichment performance metrics, periodically flushed to `/dev/shm`.

use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use serde::Serialize;

use crate::embeddings::fold_runtime_devices;

struct RollingSpeed {
    avg: f64,
}

impl RollingSpeed {
    fn new() -> Self {
        Self { avg: 0.0 }
    }

    fn update(&mut self, duration_secs: f64) {
        if self.avg == 0.0 {
            self.avg = duration_secs;
        } else {
            self.avg = (self.avg * 9.0 + duration_secs) / 10.0;
        }
    }
}

struct RollingRate {
    window_secs: f64,
    timestamps: VecDeque<Instant>,
}

impl RollingRate {
    fn new(window_secs: f64) -> Self {
        Self {
            window_secs,
            timestamps: VecDeque::new(),
        }
    }

    fn tick(&mut self, count: usize) {
        let now = Instant::now();
        for _ in 0..count {
            self.timestamps.push_back(now);
        }
        self.prune(now);
    }

    fn rate(&mut self) -> f64 {
        let now = Instant::now();
        self.prune(now);
        if self.timestamps.len() < 2 {
            return 0.0;
        }
        let span = now
            .duration_since(*self.timestamps.front().unwrap())
            .as_secs_f64()
            .max(1.0);
        self.timestamps.len() as f64 / span
    }

    fn prune(&mut self, now: Instant) {
        while let Some(&front) = self.timestamps.front() {
            if now.duration_since(front).as_secs_f64() > self.window_secs {
                self.timestamps.pop_front();
            } else {
                break;
            }
        }
    }
}

struct Inner {
    image_speed: RollingSpeed,
    image_eps: RollingRate,
    text_speed: RollingSpeed,
    text_eps: RollingRate,
    face_speed: RollingSpeed,
    face_fps: RollingRate,
    alpr_speed: RollingSpeed,
    alpr_pps: RollingRate,
    yolov9_lpr_speed: RollingSpeed,
    yolov9_lpr_pps: RollingRate,
    classification_speeds: HashMap<String, RollingSpeed>,
    classification_cps: HashMap<String, RollingRate>,
    loaded_models: HashMap<String, (String, String)>,
}

#[derive(Debug, Serialize)]
pub struct EmbeddingsStatsSnapshot {
    pub image_embedding_speed: f64,
    pub image_embedding: f64,
    pub text_embedding_speed: f64,
    pub text_embedding: f64,
    pub face_recognition_speed: f64,
    pub face_recognition: f64,
    pub plate_recognition_speed: f64,
    pub plate_recognition: f64,
    pub yolov9_plate_detection_speed: f64,
    pub yolov9_plate_detection: f64,
    pub classification_speeds: HashMap<String, f64>,
    pub classification_cps: HashMap<String, f64>,
    pub devices: HashMap<String, String>,
}

pub struct MaintainerMetrics {
    inner: Mutex<Inner>,
}

impl Default for MaintainerMetrics {
    fn default() -> Self {
        Self::new()
    }
}

impl MaintainerMetrics {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(Inner {
                image_speed: RollingSpeed::new(),
                image_eps: RollingRate::new(10.0),
                text_speed: RollingSpeed::new(),
                text_eps: RollingRate::new(10.0),
                face_speed: RollingSpeed::new(),
                face_fps: RollingRate::new(10.0),
                alpr_speed: RollingSpeed::new(),
                alpr_pps: RollingRate::new(10.0),
                yolov9_lpr_speed: RollingSpeed::new(),
                yolov9_lpr_pps: RollingRate::new(10.0),
                classification_speeds: HashMap::new(),
                classification_cps: HashMap::new(),
                loaded_models: HashMap::new(),
            }),
        }
    }

    pub fn record_image_embedding(&self, duration_secs: f64, count: usize) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.image_speed.update(duration_secs);
        g.image_eps.tick(count);
    }

    pub fn record_text_embedding(&self, duration_secs: f64, count: usize) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.text_speed.update(duration_secs);
        g.text_eps.tick(count);
    }

    pub fn record_face(&self, duration_secs: f64) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.face_speed.update(duration_secs);
        g.face_fps.tick(1);
    }

    pub fn record_alpr(&self, duration_secs: f64) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.alpr_speed.update(duration_secs);
        g.alpr_pps.tick(1);
    }

    pub fn record_yolov9_lpr(&self, duration_secs: f64) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.yolov9_lpr_speed.update(duration_secs);
        g.yolov9_lpr_pps.tick(1);
    }

    pub fn record_classification(&self, model: &str, duration_secs: f64) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.classification_speeds
            .entry(model.to_string())
            .or_insert_with(RollingSpeed::new)
            .update(duration_secs);
        g.classification_cps
            .entry(model.to_string())
            .or_insert_with(|| RollingRate::new(10.0))
            .tick(1);
    }

    pub fn remove_classification(&self, model: &str) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.classification_speeds.remove(model);
        g.classification_cps.remove(model);
    }

    pub fn record_loaded_device(&self, model_path: &str, model_type: &str, device: &str) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.loaded_models.insert(
            model_path.to_string(),
            (model_type.to_string(), device.to_string()),
        );
    }

    pub fn snapshot(&self) -> EmbeddingsStatsSnapshot {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let devices = fold_runtime_devices(
            g.loaded_models
                .values()
                .map(|(mt, dev)| (mt.as_str(), dev.as_str())),
        );
        let classification_speeds = g
            .classification_speeds
            .iter()
            .map(|(k, v)| (k.clone(), v.avg))
            .collect();
        let classification_cps = g
            .classification_cps
            .iter_mut()
            .map(|(k, v)| (k.clone(), v.rate()))
            .collect();

        EmbeddingsStatsSnapshot {
            image_embedding_speed: g.image_speed.avg,
            image_embedding: g.image_eps.rate(),
            text_embedding_speed: g.text_speed.avg,
            text_embedding: g.text_eps.rate(),
            face_recognition_speed: g.face_speed.avg,
            face_recognition: g.face_fps.rate(),
            plate_recognition_speed: g.alpr_speed.avg,
            plate_recognition: g.alpr_pps.rate(),
            yolov9_plate_detection_speed: g.yolov9_lpr_speed.avg,
            yolov9_plate_detection: g.yolov9_lpr_pps.rate(),
            classification_speeds,
            classification_cps,
            devices,
        }
    }

    pub fn write_to_file(&self, path: &Path) {
        let snap = self.snapshot();
        let Ok(raw) = serde_json::to_string(&snap) else {
            return;
        };
        let tmp = path.with_extension("json.tmp");
        if std::fs::write(&tmp, raw).is_ok() {
            let _ = std::fs::rename(&tmp, path);
        }
    }
}
