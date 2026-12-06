//! A camera's audio: decoded once to 16 kHz mono 16-bit PCM, classified for
//! Frigate's audio detection, and written to whoever connects to the
//! camera's audio socket (live transcription), as ffmpeg's
//! `-f s16le -ar 16000 -ac 1` produced it.
//!
//! Detection takes the place of Frigate's Python audio process and reports
//! the same messages to the main process: the levels and the status on the
//! camera's MQTT topics, detections to recording and review, and activity
//! that starts and ends audio events.
//!
//! The stream is only read while audio detection is on or someone listens.

use std::collections::BTreeMap;
use std::io::{ErrorKind, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::json;

use crate::av::AudioDecoder;
use crate::classify::{self, CHUNK_SAMPLES};
use crate::config::{AudioConfig, AudioModelConfig, IpcConfig};
use crate::hub::{RecvError, Stream, Subscription, lock};
use crate::ipc::Ipc;
use crate::media::Kind;
use crate::model::{Model, Models};
use crate::stats::CameraStats;
use crate::{debug, error, warning};

pub const SAMPLE_RATE: u32 = 16000;

/// Topics of the main process's dispatcher (frigate.const).
const UPDATE_AUDIO_ACTIVITY: &str = "update_audio_activity";
const EXPIRE_AUDIO_ACTIVITY: &str = "expire_audio_activity";
const DETECTION_TOPIC: &str = "detection/audio";

/// Five chunks without audio and the camera's audio is offline, as the
/// Python detector's read timeout had it.
const OFFLINE_AFTER: Duration = Duration::from_millis(5 * 975);

pub fn socket_path(cache_dir: &Path, camera: &str) -> PathBuf {
    cache_dir.join(format!("audio_{camera}.sock"))
}

/// What every camera's audio detection shares: the way to the main process,
/// the classifier and the model's labels.
pub struct AudioDetector {
    ipc: Ipc,
    models: Models,
    labels: Vec<String>,
}

impl AudioDetector {
    pub fn new(ipc: &IpcConfig, model: &AudioModelConfig) -> Self {
        let labels = classify::load_labels(&model.labelmap).unwrap_or_else(|e| {
            warning!("{e}; audio labels will be unknown");
            classify::parse_labels("")
        });

        Self {
            ipc: Ipc::start(ipc),
            models: Models::new(model.onnxruntime.clone(), model.model.clone()),
            labels,
        }
    }

    /// Ends the camera's audio events and reports its audio disabled, for a
    /// camera that was turned off.
    pub fn camera_disabled(&self, camera: &str) {
        self.ipc
            .request(format!("{camera}/status/audio"), json!("disabled"));
        self.expire(camera);
    }

    /// Ends the camera's audio events.
    pub fn expire(&self, camera: &str) {
        self.ipc.request(EXPIRE_AUDIO_ACTIVITY, json!(camera));
    }
}

pub struct AudioOutput {
    pub camera: String,
    pub socket: PathBuf,
    /// The camera's audio detection settings, which change while it runs.
    pub settings: Arc<Mutex<Option<AudioConfig>>>,
    pub detector: Arc<AudioDetector>,
}

impl AudioOutput {
    pub fn run(&self, stream: Arc<Stream>, stats: &CameraStats, stop: &AtomicBool) {
        let _ = std::fs::remove_file(&self.socket);
        let listener = match UnixListener::bind(&self.socket) {
            Ok(listener) => listener,
            Err(e) => {
                warning!(
                    "{}: can't listen on {}: {e}",
                    self.camera,
                    self.socket.display()
                );
                return;
            }
        };
        let _ = listener.set_nonblocking(true);
        let mut listeners: Vec<UnixStream> = Vec::new();
        let mut sub: Option<Subscription> = None;
        let mut decoder: Option<(AudioDecoder, u64)> = None;
        let mut samples: Vec<i16> = Vec::new();
        let mut detection: Option<Detection> = None;

        while !stop.load(Ordering::Relaxed) {
            while let Ok((client, _)) = listener.accept() {
                // blocking writes with a timeout: a stuck reader is dropped
                let _ = client.set_nonblocking(false);
                let _ = client.set_write_timeout(Some(Duration::from_secs(2)));
                listeners.push(client);
            }

            stats
                .audio_listeners
                .store(listeners.len() as u64, Ordering::Relaxed);

            let settings = lock(&self.settings).clone().filter(|s| s.enabled);

            match (&detection, &settings) {
                (Some(_), None) => {
                    debug!("{}: audio detection is off, ending events", self.camera);
                    self.detector.expire(&self.camera);
                    detection = None;
                }
                (None, Some(_)) => detection = Some(Detection::new(&self.camera)),
                _ => {}
            }

            if listeners.is_empty() && detection.is_none() {
                sub = None;
                decoder = None;
                std::thread::sleep(Duration::from_millis(250));
                continue;
            }

            if let Some(detection) = &mut detection {
                detection.check_offline(&self.detector);
            }

            let sub =
                sub.get_or_insert_with(|| stream.subscribe(&format!("audio {}", self.camera)));

            let frame = match sub.recv_blocking(Duration::from_millis(250)) {
                None => continue,
                Some(Ok(frame)) => frame,
                Some(Err(RecvError::Lagged(_))) => continue,
                Some(Err(RecvError::Closed)) => break,
            };

            if frame.kind != Kind::Audio {
                continue;
            }

            let track = frame.track();

            if decoder
                .as_ref()
                .is_none_or(|(_, session)| *session != frame.tracks.session)
            {
                let extradata = track
                    .audio
                    .as_ref()
                    .map(|a| a.extra_data().to_vec())
                    .unwrap_or_default();

                match AudioDecoder::new(
                    track.codec,
                    &extradata,
                    track.clock_rate,
                    track.channels,
                    SAMPLE_RATE,
                    1,
                ) {
                    Ok(new) => decoder = Some((new, frame.tracks.session)),
                    Err(e) => {
                        warning!(
                            "{}: can't decode {} audio: {e}",
                            self.camera,
                            track.codec.name()
                        );
                        std::thread::sleep(Duration::from_secs(5));
                        continue;
                    }
                }
            }

            samples.clear();

            if let Err(e) = decoder
                .as_mut()
                .expect("set above")
                .0
                .decode(&frame.data, &mut samples)
            {
                debug!("{}: skipped undecodable audio: {e}", self.camera);
                continue;
            }

            if !listeners.is_empty() {
                let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
                listeners.retain_mut(|client| match client.write_all(&bytes) {
                    Ok(()) => true,
                    Err(e) if e.kind() == ErrorKind::Interrupted => true,
                    Err(_) => false,
                });
            }

            if let (Some(detection), Some(settings)) = (&mut detection, &settings) {
                detection.push(&samples, settings, &self.detector, stats);
            }
        }

        let _ = std::fs::remove_file(&self.socket);
    }
}

/// Audio detection on one camera while it is on.
struct Detection {
    camera: String,
    chunk: Vec<i16>,
    status: Option<&'static str>,
    last_audio: Instant,
    /// The labelmap overrides `labels` was merged with.
    labelmap: Option<BTreeMap<usize, String>>,
    labels: Vec<String>,
    model: Option<(usize, Arc<Mutex<Model>>)>,
    /// Set once a failure is logged, so it isn't logged every chunk.
    failed: bool,
}

impl Detection {
    fn new(camera: &str) -> Self {
        Self {
            camera: camera.to_string(),
            chunk: Vec::with_capacity(CHUNK_SAMPLES * 2),
            status: None,
            last_audio: Instant::now(),
            labelmap: None,
            labels: Vec::new(),
            model: None,
            failed: false,
        }
    }

    fn set_status(&mut self, status: &'static str, detector: &AudioDetector) {
        if self.status != Some(status) {
            self.status = Some(status);
            detector
                .ipc
                .request(format!("{}/status/audio", self.camera), json!(status));
        }
    }

    fn check_offline(&mut self, detector: &AudioDetector) {
        if self.last_audio.elapsed() > OFFLINE_AFTER && self.status != Some("offline") {
            debug!("{}: no audio from the camera", self.camera);
            self.chunk.clear();
            self.set_status("offline", detector);
        }
    }

    fn push(
        &mut self,
        samples: &[i16],
        settings: &AudioConfig,
        detector: &AudioDetector,
        stats: &CameraStats,
    ) {
        if samples.is_empty() {
            return;
        }

        // online only once audio arrives, which the camera may never send
        self.last_audio = Instant::now();
        self.set_status("online", detector);
        self.chunk.extend_from_slice(samples);

        while self.chunk.len() >= CHUNK_SAMPLES {
            let chunk: Vec<i16> = self.chunk.drain(..CHUNK_SAMPLES).collect();
            self.process(&chunk, settings, detector, stats);
        }
    }

    fn process(
        &mut self,
        chunk: &[i16],
        settings: &AudioConfig,
        detector: &AudioDetector,
        stats: &CameraStats,
    ) {
        let camera = self.camera.clone();
        let (rms, dbfs) = classify::levels(chunk);
        stats.audio_rms.set(rms);
        stats.audio_dbfs.set(dbfs);
        detector
            .ipc
            .request(format!("{camera}/audio/dBFS"), json!(dbfs));
        detector
            .ipc
            .request(format!("{camera}/audio/rms"), json!(rms));

        let mut found: Vec<(String, f32)> = Vec::new();

        if rms >= settings.min_volume
            && let Some(scores) = self.scores(chunk, settings, detector)
        {
            if self.labelmap.as_ref() != Some(&settings.labelmap) {
                self.labels = classify::merge_labels(&detector.labels, &settings.labelmap);
                self.labelmap = Some(settings.labelmap.clone());
            }

            let heard = classify::heard(&scores, &self.labels);

            for (label, score) in &heard {
                debug!("{camera} heard {label} with a score of {score}");
            }

            found = classify::detections(&heard, settings);
            let labels: Vec<&str> = found.iter().map(|(label, _)| label.as_str()).collect();
            detector
                .ipc
                .publish(DETECTION_TOPIC, json!([camera, now(), dbfs, labels]));
        }

        // sent for every chunk, quiet or not, so events end once their
        // sounds stop
        let detections: Vec<serde_json::Value> = found
            .iter()
            .map(|(label, score)| json!([label, f64::from(*score)]))
            .collect();
        detector.ipc.request(
            UPDATE_AUDIO_ACTIVITY,
            json!({ camera: { "detections": detections } }),
        );
    }

    fn scores(
        &mut self,
        chunk: &[i16],
        settings: &AudioConfig,
        detector: &AudioDetector,
    ) -> Option<Vec<f32>> {
        let threads = settings.threads.max(1);

        if self.model.as_ref().is_none_or(|(t, _)| *t != threads) {
            match detector.models.get(threads) {
                Ok(model) => {
                    self.model = Some((threads, model));
                    self.failed = false;
                }
                Err(e) => {
                    if !self.failed {
                        error!("{}: audio detection is unavailable: {e}", self.camera);
                        self.failed = true;
                    }

                    return None;
                }
            }
        }

        let (_, model) = self.model.as_ref().expect("set above");

        match lock(model).scores(classify::waveform(chunk)) {
            Ok(scores) => {
                self.failed = false;
                Some(scores)
            }
            Err(e) => {
                if !self.failed {
                    error!("{}: audio classification failed: {e}", self.camera);
                    self.failed = true;
                }

                None
            }
        }
    }
}

fn now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}
