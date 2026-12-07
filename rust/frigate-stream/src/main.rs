//! `frigate-stream` reads its config as one line of JSON on stdin, then
//! commands, one per line, and runs until stdin closes.

use std::collections::BTreeMap;
use std::io::BufRead;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use frigate_stream::api::{self, Api};
use frigate_stream::audio::AudioDetector;
use frigate_stream::camera::Cameras;
use frigate_stream::config::{Command, Config, listen};
use frigate_stream::hub::{Context, Hub};
use frigate_stream::rtsp::{self, Auth};
use frigate_stream::stats::StreamSnapshot;
use frigate_stream::webrtc::WebRtc;
use frigate_stream::{error, info, log, warning};

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            error!("{e}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let mut lines = std::io::stdin().lock().lines();
    let line = lines
        .next()
        .ok_or("no config on stdin")?
        .map_err(|e| format!("can't read the config: {e}"))?;
    let config = Config::from_json(&line)?;
    drop(lines);
    log::set_debug(config.debug);
    quiet_ffmpeg(config.debug);

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .thread_name("stream")
        .build()
        .map_err(|e| format!("can't start the runtime: {e}"))?;
    let _guard = runtime.enter();

    let rtsp_auth = match (&config.rtsp.username, &config.rtsp.password) {
        (Some(user), Some(password)) if !user.is_empty() => Some((user.clone(), password.clone())),
        _ => None,
    };
    let rtsp_port = if config.rtsp.listen.is_empty() {
        None
    } else {
        config.rtsp_port()
    };
    let ctx = Arc::new(Context::new(
        runtime.handle().clone(),
        config.ffmpeg_path.clone(),
        config.ffmpeg_hardware,
        rtsp_port,
        rtsp_auth.clone(),
        Duration::from_secs_f64(config.retry_interval.max(1.0)),
    ));
    let hub = Arc::new(Hub::new(ctx));

    for (name, sources) in &config.streams {
        hub.set(name, sources.clone());
    }

    if !config.rtsp.listen.is_empty() {
        let listener = runtime
            .block_on(listen(&config.rtsp.listen))
            .map_err(|e| format!("can't listen for RTSP on {}: {e}", config.rtsp.listen))?;
        let auth = rtsp_auth.map(|(username, password)| Auth { username, password });
        info!("RTSP restream on {}", config.rtsp.listen);
        runtime.spawn(rtsp::serve(listener, hub.clone(), auth));
    }

    let webrtc = if config.webrtc.listen.is_empty() {
        None
    } else {
        match runtime.block_on(WebRtc::start(
            &config.webrtc.listen,
            &config.webrtc.candidates,
            &config.webrtc.stun_server,
        )) {
            Ok(webrtc) => Some(webrtc),
            Err(e) => {
                warning!("{e}; WebRTC is off");
                None
            }
        }
    };

    let listener = runtime
        .block_on(listen(&config.api_listen))
        .map_err(|e| format!("can't listen for the API on {}: {e}", config.api_listen))?;
    let router = api::router(Api {
        hub: hub.clone(),
        webrtc,
    });
    runtime.spawn(async move {
        if let Err(e) = axum::serve(listener, router).await {
            error!("The API stopped: {e}");
        }
    });

    let audio = Arc::new(AudioDetector::new(
        &config.ipc,
        &config.audio,
        config.transcription.clone(),
    ));
    let cameras = Arc::new(Cameras::new(
        hub.clone(),
        config.shm_dir.clone(),
        config.cache_dir.clone(),
        audio.clone(),
    ));

    for (name, camera) in &config.cameras {
        cameras.set(name, camera.clone());
    }

    if let Some(path) = config.stats_path.clone() {
        let (hub, cameras) = (hub.clone(), cameras.clone());
        runtime.spawn(async move {
            loop {
                write_stats(&path, &hub, &cameras);
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
        });
    }

    info!(
        "Stream server ready with {} streams and {} cameras",
        hub.list().len(),
        config.cameras.len()
    );

    // commands until the supervisor closes stdin
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };

        if line.trim().is_empty() {
            continue;
        }

        match serde_json::from_str::<Command>(&line) {
            Ok(Command::Camera { name, config }) => cameras.set(&name, config),
            Ok(Command::RemoveCamera { name }) => cameras.remove(&name),
            Ok(Command::Stream { name, sources }) => {
                hub.set(&name, sources);
            }
            Ok(Command::RemoveStream { name }) => {
                hub.remove(&name);
            }
            Ok(Command::Reconnect { name }) => {
                if let Some(stream) = hub.get(&name) {
                    info!("Reconnecting {name}");
                    stream.reconnect();
                }
            }
            Ok(Command::SetDebug { enabled }) => {
                log::set_debug(enabled);
                quiet_ffmpeg(enabled);
            }
            Ok(Command::Transcription { config }) => audio.transcription.set_config(config),
            Err(e) => warning!("Ignoring an invalid command: {e}"),
        }
    }

    info!("Stopping");
    // finishes the segments being written
    cameras.stop_all();
    Ok(())
}

/// FFmpeg logs to stderr, which carries this process's log lines; it only
/// gets to speak up when debugging.
fn quiet_ffmpeg(debug: bool) {
    let level = if debug {
        ffmpeg_sys_next::AV_LOG_WARNING
    } else {
        ffmpeg_sys_next::AV_LOG_QUIET
    };
    // SAFETY: setting the log level is thread safe
    unsafe { ffmpeg_sys_next::av_log_set_level(level) }
}

fn write_stats(path: &Path, hub: &Hub, cameras: &Cameras) {
    let streams: BTreeMap<String, StreamSnapshot> = hub
        .list()
        .iter()
        .map(|s| {
            let (online, reconnects, error) =
                s.with_status(|st| (st.online, st.reconnects_last_hour(), st.last_error.clone()));
            (
                s.name.clone(),
                StreamSnapshot {
                    online,
                    consumers: s.consumers().len(),
                    reconnects,
                    bytes: s.bytes.load(Ordering::Relaxed),
                    error,
                },
            )
        })
        .collect();
    let stats = serde_json::json!({
        "pid": std::process::id(),
        "cameras": cameras.snapshot(),
        "streams": streams,
    });
    let temp = path.with_extension("tmp");

    if std::fs::write(&temp, stats.to_string()).is_ok() {
        let _ = std::fs::rename(&temp, path);
    }
}
