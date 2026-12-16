//! Process supervision (`InferenceSupervisor`, `StreamSupervisor`) and
//! watchdogs (`FrigateWatchdog` + `CameraWatchdog`), plus conversion from
//! `frigate_config::FrigateConfig` into `CoreConfig` for standalone boot.

pub mod inference;
pub mod stream;

use std::collections::{BTreeMap, HashMap};
use std::fs::OpenOptions;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use frigate_config::FrigateConfig;
use serde_json::{Value, json};

use crate::api::auth::random_hex;
use crate::api::notices::NoticeRegistry;
use crate::bookkeeping::BookkeepingManager;
use crate::config::{
    AuthConfig, CameraCoreConfig, CameraInputCoreConfig, CoreConfig,
    CustomClassificationCoreConfig, DetectCameraConfig, DetectorInfoConfig, MqttConfig,
    NotificationsConfig, ProxyConfig, RecordRetainTier, RecordRetentionConfig,
    RecordSubRetentionConfig, ReviewCameraConfig, ReviewTierConfig, SnapshotsRetainConfig,
    TelemetryConfig, ToggleConfig, TriggerNotificationConfig,
};
use crate::dispatcher::CoreDispatcher;
use crate::guard::{StopSignal, ThreadGuard};

use inference::{InferenceSupervisor, build_detector_server_config, plan_detector_runners};
use stream::{StreamSupervisor, build_stream_startup_config};

const WATCHDOG_INTERVAL: Duration = Duration::from_secs(10);
const STALL_THRESHOLD_SECS: f64 = 10.0;
const NO_FRAMES_TIMEOUT_SECS: f64 = 20.0;
const DETECT_OFFLINE_GRACE_SECS: f64 = 3.0;

pub struct SupervisionManager {
    pub inference: Arc<InferenceSupervisor>,
    pub stream: Arc<StreamSupervisor>,
    stop: StopSignal,
    guards: std::sync::Mutex<Vec<ThreadGuard>>,
}

impl SupervisionManager {
    pub fn start(
        full_cfg: &FrigateConfig,
        core_cfg: Arc<RwLock<CoreConfig>>,
        dispatcher: Arc<CoreDispatcher>,
        bookkeeping: Arc<BookkeepingManager>,
        notices: Arc<NoticeRegistry>,
    ) -> Arc<Self> {
        // Pre-create per-camera /dev/shm frame slots
        precreate_camera_shm(full_cfg);

        let detector_bin = std::env::var("FRIGATE_DETECTOR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("/usr/local/bin/frigate-detector"));
        let core_snapshot = core_cfg.read().unwrap().clone();
        let cache_dir = core_snapshot.cache_dir.to_string_lossy().to_string();
        let clips_dir = core_snapshot.clips_dir.to_string_lossy().to_string();
        let model_cache = core_snapshot.model_cache_dir.to_string_lossy().to_string();

        let (det_cfg, runners) =
            build_detector_server_config(full_cfg, &core_snapshot, "/dev/shm", &model_cache);
        let inference = InferenceSupervisor::new(detector_bin, det_cfg, runners);
        let db_opt = bookkeeping.db();
        for (cam_name, cam) in &full_cfg.cameras {
            if !cam.enabled {
                continue;
            }
            inference.sync_camera(cam_name, full_cfg, &core_snapshot, db_opt.as_ref(), false);
        }
        inference.start();

        let stream_sock = std::env::var("FRIGATE_STREAM_SOCKET")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("/tmp/frigate-stream/control.sock"));
        let session_id = random_hex(16);
        let stream_cfg = build_stream_startup_config(
            full_cfg,
            &core_snapshot.ipc,
            &session_id,
            &cache_dir,
            &clips_dir,
            &model_cache,
        );
        let stream = StreamSupervisor::new(stream_sock, stream_cfg, bookkeeping.reports());
        stream.start();

        let stop = StopSignal::new();
        let mut guards = Vec::new();

        // 1. FrigateWatchdog (10s detector stall/liveness polling)
        {
            let inf = inference.clone();
            let not = notices.clone();
            guards.push(ThreadGuard::spawn(
                "frigate_watchdog",
                stop.clone(),
                move |sig| run_frigate_watchdog(inf.clone(), not.clone(), sig),
            ));
        }

        // 2. CameraWatchdog (1s stream/detect staleness polling)
        {
            let cfg_c = core_cfg.clone();
            let disp_c = dispatcher.clone();
            let strm_c = stream.clone();
            guards.push(ThreadGuard::spawn(
                "camera_watchdog",
                stop.clone(),
                move |sig| run_camera_watchdog(cfg_c.clone(), disp_c.clone(), strm_c.clone(), sig),
            ));
        }

        Arc::new(Self {
            inference,
            stream,
            stop,
            guards: std::sync::Mutex::new(guards),
        })
    }

    /// Two-stage clean shutdown matching `frigate/app.py`:
    /// 1. Stop watchdogs, 2. Stop stream session (draining final SEGMENT reports),
    /// 3. Stop detector process cleanly.
    pub fn stop_watchdogs(&self) {
        self.stop.stop();
        if let Ok(mut g) = self.guards.lock() {
            for guard in g.drain(..) {
                guard.join();
            }
        }
    }

    pub fn stop_stream(&self) {
        self.stream.stop();
    }

    pub fn stop_inference(&self) {
        self.inference.stop();
    }

    /// Push live configuration updates for a single camera to both
    /// `frigate-stream` and `frigate-detector`.
    pub fn sync_camera(
        &self,
        cam_name: &str,
        full_cfg: &FrigateConfig,
        core_cfg: &CoreConfig,
        db: Option<&crate::db::CoreDb>,
        refresh: bool,
    ) {
        let clips_dir = core_cfg.clips_dir.to_string_lossy();
        self.stream.sync_camera(full_cfg, cam_name, &clips_dir);
        self.inference
            .sync_camera(cam_name, full_cfg, core_cfg, db, refresh);
    }

    /// Push live configuration updates for all configured cameras to both
    /// `frigate-stream` and `frigate-detector`.
    pub fn sync_all_cameras(
        &self,
        full_cfg: &FrigateConfig,
        core_cfg: &CoreConfig,
        db: Option<&crate::db::CoreDb>,
        refresh: bool,
    ) {
        for cam_name in full_cfg.cameras.keys() {
            self.sync_camera(cam_name, full_cfg, core_cfg, db, refresh);
        }
    }
}

/// Reapply persisted `.runtime_state.json` toggles onto both `FrigateConfig`
/// and `CoreConfig` during startup so runtime switches survive restarts.
pub fn apply_runtime_state_to_configs(
    full_cfg: &mut FrigateConfig,
    core_cfg: &mut CoreConfig,
    saved: &BTreeMap<String, BTreeMap<String, bool>>,
) {
    for (cam_name, toggles) in saved {
        let Some(cam_full) = full_cfg.cameras.get_mut(cam_name) else {
            continue;
        };
        let Some(cam_core) = core_cfg.cameras.get_mut(cam_name) else {
            continue;
        };
        if !cam_core.enabled_in_config {
            continue;
        }
        for (topic, &val) in toggles {
            match topic.as_str() {
                "enabled" => {
                    cam_full.enabled = val;
                    cam_core.enabled = val;
                }
                "detect" => {
                    cam_full.detect.enabled = val;
                    cam_core.detect_enabled = val;
                }
                "snapshots" => {
                    cam_full.snapshots.enabled = val;
                    cam_core.snapshots_enabled = val;
                }
                "recordings" => {
                    cam_full.record.enabled = val;
                    cam_core.record.enabled = val;
                }
                "audio" => {
                    cam_full.audio.enabled = val;
                    cam_core.audio.enabled = val;
                }
                _ => {}
            }
        }
    }
    core_cfg.full_config_json = serde_json::to_value(&*full_cfg).ok();
}

fn precreate_camera_shm(cfg: &FrigateConfig) {
    for (cam_name, cam) in &cfg.cameras {
        if !cam.enabled {
            continue;
        }
        let w = cam.detect.width.unwrap_or(1280) as u64;
        let h = cam.detect.height.unwrap_or(720) as u64;
        let frame_bytes = (w * h * 3) / 2;
        let slots = 8u64;
        let times_path = PathBuf::from(format!("/dev/shm/{cam_name}_frame_times"));
        if let Ok(f) = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&times_path)
        {
            let _ = f.set_len(slots * 8);
        }
        for i in 0..slots {
            let p = PathBuf::from(format!("/dev/shm/{cam_name}_frame{i}"));
            if let Ok(f) = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(&p)
            {
                let _ = f.set_len(frame_bytes);
            }
        }
    }
}

fn monotonic_secs() -> f64 {
    #[cfg(unix)]
    unsafe {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts);
        ts.tv_sec as f64 + (ts.tv_nsec as f64 / 1_000_000_000.0)
    }
    #[cfg(not(unix))]
    {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0)
    }
}

fn run_frigate_watchdog(
    inference: Arc<InferenceSupervisor>,
    notices: Arc<NoticeRegistry>,
    stop: StopSignal,
) {
    if stop.wait_timeout(WATCHDOG_INTERVAL) {
        return;
    }

    while !stop.is_stopped() {
        if !inference.is_alive() {
            error!("InferenceSupervisor is no longer alive; requesting restart");
            notices.raise_notice(
                "detector_crashed",
                "detector_crashed",
                "error",
                None,
                "frigate-detector exceeded crash loop limit",
                None,
            );
            #[cfg(unix)]
            unsafe {
                libc::kill(libc::getpid(), libc::SIGTERM);
            }
            return;
        }

        let now_mono = monotonic_secs();
        let cur_gen = inference.generation();
        for idx in 0..inference.runner_stats_paths().len() {
            if let Some((det_start, _)) = inference.read_runner_stats(idx)
                && det_start > 0.0
                && (now_mono - det_start) > STALL_THRESHOLD_SECS
            {
                warning!(
                    "Detector runner {idx} appears stuck ({:.1}s); attempting recovery",
                    now_mono - det_start
                );
                notices.raise_notice(
                    &format!("detector_stuck:detector_{idx}"),
                    "detector_stuck",
                    "warning",
                    None,
                    &format!("Detector runner {idx} stalled"),
                    Some(&json!({ "detector": format!("detector_{idx}") })),
                );
                inference.recover_if_stalled(idx, cur_gen);
                break;
            }
        }

        if stop.wait_timeout(WATCHDOG_INTERVAL) {
            break;
        }
    }
}

#[derive(Default)]
struct CameraHealth {
    last_frame_ts: f64,
    last_frame_changed: Option<Instant>,
    offline_since: Option<Instant>,
    last_reconnect: Option<Instant>,
    last_status_published: Option<String>,
}

fn run_camera_watchdog(
    config: Arc<RwLock<CoreConfig>>,
    dispatcher: Arc<CoreDispatcher>,
    stream: Arc<StreamSupervisor>,
    stop: StopSignal,
) {
    let mut states: HashMap<String, CameraHealth> = HashMap::new();

    while !stop.wait_timeout(Duration::from_secs(1)) {
        let stats_val: Value = std::fs::read_to_string("/dev/shm/frigate_stream.json")
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or(Value::Null);
        let cam_stats = stats_val.get("cameras").and_then(Value::as_object);

        let cameras: Vec<String> = config
            .read()
            .map(|c| {
                c.cameras
                    .iter()
                    .filter(|(_, cc)| cc.enabled)
                    .map(|(n, _)| n.clone())
                    .collect()
            })
            .unwrap_or_default();

        let now = Instant::now();
        for cam in cameras {
            let health = states.entry(cam.clone()).or_default();
            let Some(cs) = cam_stats.and_then(|m| m.get(&cam)) else {
                continue;
            };

            let online = cs
                .get("detect_online")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let status_str = if !online {
                let since = health.offline_since.get_or_insert(now);
                if since.elapsed().as_secs_f64() >= DETECT_OFFLINE_GRACE_SECS {
                    "offline"
                } else {
                    "online"
                }
            } else {
                health.offline_since = None;
                "online"
            };

            if health.last_status_published.as_deref() != Some(status_str) {
                dispatcher.publish(
                    &format!("{cam}/status/detect"),
                    json!(status_str),
                    true,
                    false,
                    false,
                );
                health.last_status_published = Some(status_str.to_string());
            }

            let last_frame = cs.get("last_frame").and_then(Value::as_f64).unwrap_or(0.0);
            if last_frame != health.last_frame_ts {
                health.last_frame_ts = last_frame;
                health.last_frame_changed = Some(now);
            } else if let Some(changed_at) = health.last_frame_changed
                && changed_at.elapsed().as_secs_f64() > NO_FRAMES_TIMEOUT_SECS
                && health
                    .last_reconnect
                    .is_none_or(|lr| lr.elapsed().as_secs_f64() > 30.0)
            {
                warning!("Camera {cam} produced no frames for > 20s; reconnecting stream");
                stream.reconnect_stream(&cam);
                health.last_reconnect = Some(now);
            }
        }
    }
}

/// Convert a parsed `frigate_config::FrigateConfig` into `frigate-core`'s runtime `CoreConfig`
/// for standalone (zero-Python) boot!
pub fn core_config_from_frigate(cfg: &FrigateConfig, config_dir: &Path) -> CoreConfig {
    let mut cameras = BTreeMap::new();
    for (name, cam) in &cfg.cameras {
        let motion_masks = cam
            .motion
            .mask
            .iter()
            .map(|(k, m)| {
                (
                    k.clone(),
                    ToggleConfig {
                        enabled: m.enabled,
                        enabled_in_config: m.enabled,
                    },
                )
            })
            .collect();
        let mut object_masks = BTreeMap::new();
        for (k, m) in &cam.objects.mask {
            object_masks.insert(
                k.clone(),
                ToggleConfig {
                    enabled: m.enabled,
                    enabled_in_config: m.enabled,
                },
            );
        }
        let zones = cam
            .zones
            .iter()
            .map(|(k, z)| {
                (
                    k.clone(),
                    ToggleConfig {
                        enabled: z.enabled,
                        enabled_in_config: z.enabled,
                    },
                )
            })
            .collect();
        let triggers = cam
            .semantic_search
            .triggers
            .iter()
            .map(|(k, t)| {
                (
                    k.clone(),
                    TriggerNotificationConfig {
                        friendly_name: t.friendly_name.clone(),
                        actions: t.actions.clone(),
                    },
                )
            })
            .collect();

        cameras.insert(
            name.clone(),
            CameraCoreConfig {
                enabled: cam.enabled,
                enabled_in_config: cam.enabled,
                friendly_name: cam.friendly_name.clone(),
                detect_enabled: cam.detect.enabled,
                record: ToggleConfig {
                    enabled: cam.record.enabled,
                    enabled_in_config: cam.record.enabled,
                },
                snapshots_enabled: cam.snapshots.enabled,
                audio: ToggleConfig {
                    enabled: cam.audio.enabled,
                    enabled_in_config: cam.audio.enabled,
                },
                audio_transcription: ToggleConfig {
                    enabled: cam.audio_transcription.live_enabled,
                    enabled_in_config: cam.audio_transcription.enabled,
                },
                motion_enabled: cam.motion.enabled,
                motion_improve_contrast: cam.motion.improve_contrast,
                motion_threshold: cam.motion.threshold,
                motion_contour_area: cam.motion.contour_area,
                ptz_autotracker: ToggleConfig {
                    enabled: cam.onvif.autotracking.enabled,
                    enabled_in_config: cam.onvif.autotracking.enabled,
                },
                birdseye_enabled: cam.birdseye.enabled,
                birdseye_mode: cam
                    .birdseye
                    .modes
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "all_objects".to_string()),
                review_alerts: ToggleConfig {
                    enabled: cam.review.alerts.enabled,
                    enabled_in_config: cam.review.alerts.enabled,
                },
                review_detections: ToggleConfig {
                    enabled: cam.review.detections.enabled,
                    enabled_in_config: cam.review.detections.enabled,
                },
                object_descriptions: ToggleConfig {
                    enabled: cam.objects.genai.enabled,
                    enabled_in_config: cam.objects.genai.enabled,
                },
                review_descriptions: ToggleConfig {
                    enabled: cam.review.genai.enabled,
                    enabled_in_config: cam.review.genai.enabled,
                },
                notifications: ToggleConfig {
                    enabled: cam.notifications.enabled,
                    enabled_in_config: cam.notifications.enabled,
                },
                notifications_cooldown: cam.notifications.cooldown,
                motion_masks,
                object_masks,
                zones,
                triggers,
                detect: DetectCameraConfig {
                    width: cam.detect.width,
                    height: cam.detect.height,
                    fps: cam.detect.fps,
                    stationary_threshold: cam.detect.stationary.threshold.unwrap_or(50),
                },
                record_retention: RecordRetentionConfig {
                    continuous_days: cam.record.continuous.days,
                    motion_days: cam.record.motion.days,
                    alerts: RecordRetainTier {
                        days: cam.record.alerts.retain.days,
                        mode: cam.record.alerts.retain.mode.clone(),
                        pre_capture: cam.record.alerts.pre_capture,
                        post_capture: cam.record.alerts.post_capture,
                    },
                    detections: RecordRetainTier {
                        days: cam.record.detections.retain.days,
                        mode: cam.record.detections.retain.mode.clone(),
                        pre_capture: cam.record.detections.pre_capture,
                        post_capture: cam.record.detections.post_capture,
                    },
                    sub: RecordSubRetentionConfig {
                        enabled: cam.record.sub.enabled,
                        continuous_days: cam.record.sub.continuous.days,
                        motion_days: cam.record.sub.motion.days,
                        alerts: RecordRetainTier {
                            days: cam.record.sub.alerts.days,
                            mode: cam.record.sub.alerts.mode.clone(),
                            pre_capture: cam.record.alerts.pre_capture,
                            post_capture: cam.record.alerts.post_capture,
                        },
                        detections: RecordRetainTier {
                            days: cam.record.sub.detections.days,
                            mode: cam.record.sub.detections.mode.clone(),
                            pre_capture: cam.record.detections.pre_capture,
                            post_capture: cam.record.detections.post_capture,
                        },
                    },
                    expire_interval: cam.record.expire_interval,
                },
                review: ReviewCameraConfig {
                    alerts: ReviewTierConfig {
                        enabled: cam.review.alerts.enabled,
                        labels: cam.review.alerts.labels.clone(),
                        required_zones: cam.review.alerts.required_zones.clone(),
                        cutoff_time: cam.review.alerts.cutoff_time,
                    },
                    detections: ReviewTierConfig {
                        enabled: cam.review.detections.enabled,
                        labels: cam.review.detections.labels.clone(),
                        required_zones: cam.review.detections.required_zones.clone(),
                        cutoff_time: cam.review.detections.cutoff_time,
                    },
                },
                snapshots_retain: SnapshotsRetainConfig {
                    default: cam.snapshots.retain.default,
                    objects: cam.snapshots.retain.objects.clone(),
                },
                model_hash: None,
                model_type: None,
                detector_type: None,
                live_streams: cam.live.streams.clone(),
                ffmpeg_inputs: cam
                    .ffmpeg
                    .inputs
                    .iter()
                    .map(|i| CameraInputCoreConfig {
                        path: i.path.clone(),
                        roles: i.roles.clone(),
                    })
                    .collect(),
                snapshots_bounding_box: cam.snapshots.bounding_box,
                snapshots_crop: cam.snapshots.crop,
                snapshots_timestamp: cam.snapshots.timestamp,
                snapshots_quality: cam.snapshots.quality,
                snapshots_height: cam.snapshots.height,
                review_genai_enabled: cam.review.genai.enabled,
                object_genai_enabled: cam.objects.genai.enabled,
            },
        );
    }

    let custom_classifications = cfg
        .classification
        .custom
        .iter()
        .map(|(k, v)| {
            let enabled = v.get("enabled").and_then(Value::as_bool).unwrap_or(true);
            let objs = v
                .get("object_config")
                .and_then(|o| o.get("objects"))
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default();
            (
                k.clone(),
                CustomClassificationCoreConfig {
                    enabled,
                    name: k.clone(),
                    classification_type: "state".to_string(),
                    objects: objs,
                    threshold: v.get("threshold").and_then(Value::as_f64).unwrap_or(0.8),
                },
            )
        })
        .collect();

    let detectors = plan_detector_runners(cfg)
        .into_iter()
        .map(|plan| DetectorInfoConfig {
            name: plan.name,
            index: plan.index,
            detector_type: "onnx".to_string(),
        })
        .collect();

    let global_record_retention = RecordRetentionConfig {
        continuous_days: cfg.record.continuous.days,
        motion_days: cfg.record.motion.days,
        alerts: RecordRetainTier {
            days: cfg.record.alerts.retain.days,
            mode: cfg.record.alerts.retain.mode.clone(),
            pre_capture: cfg.record.alerts.pre_capture,
            post_capture: cfg.record.alerts.post_capture,
        },
        detections: RecordRetainTier {
            days: cfg.record.detections.retain.days,
            mode: cfg.record.detections.retain.mode.clone(),
            pre_capture: cfg.record.detections.pre_capture,
            post_capture: cfg.record.detections.post_capture,
        },
        sub: RecordSubRetentionConfig {
            enabled: cfg.record.sub.enabled,
            continuous_days: cfg.record.sub.continuous.days,
            motion_days: cfg.record.sub.motion.days,
            alerts: RecordRetainTier {
                days: cfg.record.sub.alerts.days,
                mode: cfg.record.sub.alerts.mode.clone(),
                pre_capture: cfg.record.alerts.pre_capture,
                post_capture: cfg.record.alerts.post_capture,
            },
            detections: RecordRetainTier {
                days: cfg.record.sub.detections.days,
                mode: cfg.record.sub.detections.mode.clone(),
                pre_capture: cfg.record.detections.pre_capture,
                post_capture: cfg.record.detections.post_capture,
            },
        },
        expire_interval: cfg.record.expire_interval,
    };

    let global_snapshots_retain = SnapshotsRetainConfig {
        default: cfg.snapshots.retain.default,
        objects: cfg.snapshots.retain.objects.clone(),
    };

    let ffmpeg_path = frigate_config::resolve_ffmpeg_path(&cfg.ffmpeg.path, "ffmpeg");
    let ffprobe_path = frigate_config::resolve_ffmpeg_path(&cfg.ffmpeg.path, "ffprobe");

    let ttl_secs = match cfg.notifications.ttl.as_str() {
        "1m" => 60,
        "5m" => 300,
        "15m" => 900,
        "30m" => 1800,
        "1h" => 3600,
        "6h" => 21600,
        "12h" => 43200,
        "24h" => 86400,
        _ => 0,
    };

    CoreConfig {
        ws_bind: std::env::var("FRIGATE_CORE_WS_BIND")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "127.0.0.1:5002".to_string()),
        api_bind: std::env::var("FRIGATE_CORE_API_BIND")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "127.0.0.1:5003".to_string()),
        python_api_url: std::env::var("FRIGATE_PYTHON_API_URL")
            .ok()
            .filter(|s| !s.is_empty()),
        mqtt: MqttConfig {
            enabled: cfg.mqtt.enabled,
            host: cfg.mqtt.host.clone(),
            port: cfg.mqtt.port,
            topic_prefix: cfg.mqtt.topic_prefix.clone(),
            client_id: cfg.mqtt.client_id.clone(),
            user: cfg.mqtt.user.clone(),
            password: cfg.mqtt.password.clone(),
            tls_ca_certs: cfg.mqtt.tls_ca_certs.as_ref().map(PathBuf::from),
            tls_client_cert: cfg.mqtt.tls_client_cert.as_ref().map(PathBuf::from),
            tls_client_key: cfg.mqtt.tls_client_key.as_ref().map(PathBuf::from),
            tls_insecure: cfg.mqtt.tls_insecure,
            qos: cfg.mqtt.qos,
            stats_interval: cfg.mqtt.stats_interval,
        },
        auth: AuthConfig {
            enabled: cfg.auth.enabled,
            reset_admin_password: cfg.auth.reset_admin_password,
            admin_first_time_login: false,
            cookie_name: cfg.auth.cookie_name.clone(),
            cookie_secure: cfg.auth.cookie_secure,
            session_length: cfg.auth.session_length,
            refresh_time: cfg.auth.refresh_time,
            failed_login_rate_limit: cfg.auth.failed_login_rate_limit.clone(),
            trusted_proxies: cfg.auth.trusted_proxies.clone(),
            hash_iterations: cfg.auth.hash_iterations,
            roles: cfg.auth.roles.clone(),
            proxy_separator: cfg.proxy.separator.clone(),
        },
        proxy: ProxyConfig {
            auth_secret: cfg.proxy.auth_secret.clone(),
            default_role: cfg.proxy.default_role.clone(),
            separator: cfg.proxy.separator.clone(),
            header_map_user: cfg.proxy.header_map.user.clone(),
            header_map_role: cfg.proxy.header_map.role.clone(),
            header_map_role_map: cfg.proxy.header_map.role_map.clone(),
        },
        notifications: NotificationsConfig {
            enabled: cfg.notifications.enabled,
            enabled_in_config: cfg
                .notifications
                .enabled_in_config
                .unwrap_or(cfg.notifications.enabled),
            email: cfg.notifications.email.clone(),
            cooldown: cfg.notifications.cooldown,
            ttl_seconds: ttl_secs,
            vapid_pem_path: config_dir.join("notifications.pem"),
            users: HashMap::new(),
        },
        cameras,
        active_profile: cfg.active_profile.clone(),
        runtime_state_path: config_dir.join(".runtime_state.json"),
        config_dir: config_dir.to_path_buf(),
        database_path: PathBuf::from(&cfg.database.path),
        ffmpeg_path,
        ffprobe_path,
        safe_mode: cfg.safe_mode,
        internal_port: cfg.networking.listen.internal.port().unwrap_or(5000),
        ui_timezone: cfg.ui.timezone.clone(),
        record_retention: global_record_retention,
        snapshots_retain: global_snapshots_retain,
        custom_classifications,
        detectors,
        telemetry: TelemetryConfig {
            version_check: cfg.telemetry.version_check,
            amd_gpu_stats: cfg.telemetry.stats.amd_gpu_stats,
            network_bandwidth: cfg.telemetry.stats.network_bandwidth,
            gpu_demanded: true,
        },
        birdseye_enabled: cfg.birdseye.enabled,
        birdseye_restream: cfg.birdseye.restream,
        semantic_search_enabled: cfg.semantic_search.enabled,
        face_recognition_enabled: cfg.face_recognition.enabled,
        lpr_enabled: cfg.lpr.enabled,
        lpr_dedicated: cfg.cameras.values().any(|c| c.camera_type == "lpr"),
        audio_transcription_enabled: cfg.audio_transcription.enabled,
        audio_labelmap: cfg.audio.labelmap.clone(),
        restream_streams: cfg.restream.streams.clone(),
        full_config_json: serde_json::to_value(cfg).ok(),
        config_schema_json: Some(frigate_config::generate_config_schema()),
        ..CoreConfig::default()
    }
}
