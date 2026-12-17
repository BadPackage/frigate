use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use tokio::sync::watch;

use crate::audio::{AudioDetector, AudioOutput};
use crate::config::{AudioConfig, CameraConfig, Role};
use crate::detect::{self, Detector};
use crate::hub::{Hub, lock};
use crate::record::Recorder;
use crate::stats::{CameraSnapshot, CameraStats};
use crate::{info, warning};

struct Running {
    config: CameraConfig,
    stop: watch::Sender<bool>,
    threads: Vec<JoinHandle<()>>,
    stats: Arc<CameraStats>,
    audio: Arc<Mutex<Option<AudioConfig>>>,
    transcribe: Arc<AtomicBool>,
}

impl Running {
    fn detects_audio(&self) -> bool {
        self.config.enabled && self.config.audio.as_ref().is_some_and(|a| a.enabled)
    }
}

impl Running {
    fn signal_stop(&self) {
        let _ = self.stop.send(true);
    }

    fn stop(&mut self) {
        self.signal_stop();

        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

pub struct Cameras {
    hub: Arc<Hub>,
    shm_dir: PathBuf,
    cache_dir: PathBuf,
    audio: Arc<AudioDetector>,
    cameras: Mutex<BTreeMap<String, Running>>,
}

impl Cameras {
    pub fn new(
        hub: Arc<Hub>,
        shm_dir: PathBuf,
        cache_dir: PathBuf,
        audio: Arc<AudioDetector>,
    ) -> Self {
        Self {
            hub,
            shm_dir,
            cache_dir,
            audio,
            cameras: Mutex::new(BTreeMap::new()),
        }
    }

    /// Starts a camera, or restarts it with a changed config. A change to
    /// audio detection or live transcription alone is applied to the running
    /// camera.
    pub fn set(&self, name: &str, config: CameraConfig) {
        let mut cameras = lock(&self.cameras);
        let (stats, audio, transcribe) = match cameras.get_mut(name) {
            Some(running) if running.config == config => return,
            Some(running) if running.config.same_except_audio(&config) => {
                *lock(&running.audio) = config.audio.clone();
                running
                    .transcribe
                    .store(config.transcription, Ordering::Relaxed);
                running.config = config;
                return;
            }
            Some(running) => {
                running.stop();

                if running.detects_audio() && !config.enabled {
                    self.audio.camera_disabled(name);
                }

                (
                    running.stats.clone(),
                    running.audio.clone(),
                    running.transcribe.clone(),
                )
            }
            None => (
                Arc::new(CameraStats::default()),
                Arc::default(),
                Arc::default(),
            ),
        };

        self.hub.set_camera_streams(
            name,
            config
                .inputs
                .iter()
                .map(|input| input.stream.clone())
                .collect(),
        );
        *lock(&audio) = config.audio.clone();
        transcribe.store(config.transcription, Ordering::Relaxed);
        let (stop, stop_rx) = watch::channel(false);
        let threads = if config.enabled {
            self.start(name, &config, &stats, &stop_rx, &audio, &transcribe)
        } else {
            info!("{name} is disabled");
            Vec::new()
        };

        cameras.insert(
            name.to_string(),
            Running {
                config,
                stop,
                threads,
                stats,
                audio,
                transcribe,
            },
        );
    }

    pub fn remove(&self, name: &str) {
        self.hub.remove_camera_streams(name);
        if let Some(mut running) = lock(&self.cameras).remove(name) {
            running.stop();

            // its audio events would otherwise stay open
            if running.detects_audio() {
                self.audio.expire(name);
            }

            info!("Removed camera {name}");
        }
    }

    /// Stops every camera's threads, which need the runtime until they end.
    pub fn stop_all(&self) {
        let mut cameras = lock(&self.cameras);

        for running in cameras.values() {
            running.signal_stop();
        }

        for running in cameras.values_mut() {
            running.stop();
        }
    }

    pub fn snapshot(&self) -> BTreeMap<String, CameraSnapshot> {
        lock(&self.cameras)
            .iter()
            .map(|(name, running)| (name.clone(), running.stats.snapshot()))
            .collect()
    }

    fn start(
        &self,
        name: &str,
        config: &CameraConfig,
        stats: &Arc<CameraStats>,
        stop: &watch::Receiver<bool>,
        audio: &Arc<Mutex<Option<AudioConfig>>>,
        transcribe: &Arc<AtomicBool>,
    ) -> Vec<JoinHandle<()>> {
        let mut threads = Vec::new();

        let spawn =
            |label: String, role: Role, work: Box<dyn FnOnce(Arc<crate::hub::Stream>) + Send>| {
                let stream_name = config.stream_for(role)?;
                let Some(stream) = self.hub.get(stream_name) else {
                    warning!("{name}: stream {stream_name} for {role:?} doesn't exist");
                    return None;
                };
                let stats = stats.clone();
                std::thread::Builder::new()
                    .name(label)
                    .spawn(move || {
                        let _cpu = stats.track_thread();
                        work(stream)
                    })
                    .map_err(|e| warning!("{name}: can't start a thread: {e}"))
                    .ok()
            };

        {
            let detector = Detector {
                camera: name.to_string(),
                config: config.detect.clone(),
                shm_dir: self.shm_dir.clone(),
                socket: detect::socket_path(&self.cache_dir, name),
            };
            let (stats, mut stop) = (stats.clone(), stop.clone());
            threads.extend(spawn(
                format!("detect:{name}"),
                Role::Detect,
                Box::new(move |stream| detector.run(stream, &stats, &mut stop)),
            ));
        }

        if config.record.enabled {
            let recorder = Recorder {
                camera: name.to_string(),
                tag: "",
                output: config.record.main.clone(),
                dir: self.cache_dir.clone(),
            };
            let (main_stats, mut main_stop) = (stats.clone(), stop.clone());
            threads.extend(spawn(
                format!("record:{name}"),
                Role::Record,
                Box::new(move |stream| {
                    recorder.run(stream, &main_stats.record_main, &mut main_stop)
                }),
            ));

            if let Some(output) = &config.record.sub {
                let recorder = Recorder {
                    camera: name.to_string(),
                    tag: "@sub",
                    output: output.clone(),
                    dir: self.cache_dir.clone(),
                };
                let (stats, mut stop) = (stats.clone(), stop.clone());
                threads.extend(spawn(
                    format!("record_sub:{name}"),
                    Role::RecordSub,
                    Box::new(move |stream| recorder.run(stream, &stats.record_sub, &mut stop)),
                ));
            }
        }

        {
            let output = AudioOutput {
                camera: name.to_string(),
                settings: audio.clone(),
                transcribe: transcribe.clone(),
                detector: self.audio.clone(),
            };
            let (stats, mut stop) = (stats.clone(), stop.clone());
            threads.extend(spawn(
                format!("audio:{name}"),
                Role::Audio,
                Box::new(move |stream| output.run(stream, &stats, &mut stop)),
            ));
        }

        threads
    }
}
