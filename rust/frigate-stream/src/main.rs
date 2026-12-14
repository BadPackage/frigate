//! `frigate-stream serve <control socket>` is the long-running server s6
//! starts: it reads the HTTP settings as one line of JSON on stdin, serves
//! HTTP, and runs a camera session for each connection to the control
//! socket.
//!
//! `frigate-stream session` is one camera session, with the connection as
//! its stdin, stdout and stderr: it reads its config as one line of JSON,
//! then commands, one per line, and its log lines go back the same way. It
//! runs until the connection closes or it is told to stop (SIGTERM), and
//! finishes the segments being written either way. Being its own process,
//! it releases every port and child when it ends, and a crash in it leaves
//! the HTTP server up.

use std::collections::BTreeMap;
use std::io::BufRead;
use std::os::fd::OwnedFd;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::Path;
use std::process::{ExitCode, Stdio};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::time::Duration;

use frigate_stream::api::{self, Api};
use frigate_stream::audio::AudioDetector;
use frigate_stream::camera::Cameras;
use frigate_stream::config::{Command, Config, listen};
use frigate_stream::hub::{Context, Hub};
use frigate_stream::rtsp::{self, Auth};
use frigate_stream::stats::StreamSnapshot;
use frigate_stream::webrtc::WebRtc;
use frigate_stream::{error, http, info, log, warning};

const CONTROL_SOCKET: &str = "/tmp/frigate-stream/control.sock";
const SESSION_STOP: Duration = Duration::from_secs(20);

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("serve") => serve(Path::new(
            args.get(1).map_or(CONTROL_SOCKET, String::as_str),
        )),
        None | Some("session") => session(),
        Some(other) => Err(format!("unknown mode {other}; use serve or session")),
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            error!("{e}");
            ExitCode::FAILURE
        }
    }
}

fn serve(control: &Path) -> Result<(), String> {
    let mut line = String::new();
    std::io::stdin()
        .read_line(&mut line)
        .map_err(|e| format!("can't read the HTTP settings: {e}"))?;
    let settings: http::Settings =
        serde_json::from_str(&line).map_err(|e| format!("invalid HTTP settings: {e}"))?;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .thread_name("http")
        .build()
        .map_err(|e| format!("can't start the runtime: {e}"))?;

    runtime.block_on(async {
        http::start(settings).await?;
        control_loop(control).await
    })
}

struct Session {
    pid: i32,
    ended: tokio::sync::watch::Receiver<bool>,
}

impl Session {
    async fn stop(mut self) {
        if *self.ended.borrow() {
            return;
        }

        // SAFETY: signalling our own child, which is reaped only by the task
        // watching it, so the pid can't have been reused yet
        unsafe { libc::kill(self.pid, libc::SIGTERM) };

        if tokio::time::timeout(SESSION_STOP, self.ended.wait_for(|e| *e))
            .await
            .is_err()
        {
            warning!("The camera session didn't stop in time, killing it");
            // SAFETY: as above
            unsafe { libc::kill(self.pid, libc::SIGKILL) };
            let _ = self.ended.wait_for(|e| *e).await;
        }
    }
}

fn start_session(stream: tokio::net::UnixStream) -> Result<Session, String> {
    let stream = stream.into_std().map_err(|e| e.to_string())?;
    // the session reads its stdin the plain blocking way
    stream.set_nonblocking(false).map_err(|e| e.to_string())?;
    let fd = OwnedFd::from(stream);
    let (out, err) = (
        fd.try_clone().map_err(|e| e.to_string())?,
        fd.try_clone().map_err(|e| e.to_string())?,
    );
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut child = tokio::process::Command::new(exe)
        .arg("session")
        .stdin(Stdio::from(fd))
        .stdout(Stdio::from(out))
        .stderr(Stdio::from(err))
        .spawn()
        .map_err(|e| format!("can't start a camera session: {e}"))?;
    let pid = child.id().ok_or("the camera session exited at once")? as i32;
    let (ended_tx, ended) = tokio::sync::watch::channel(false);

    tokio::spawn(async move {
        match child.wait().await {
            Ok(status) if status.success() => info!("Camera session {pid} ended"),
            Ok(status) => warning!("Camera session {pid} ended with {status}"),
            Err(e) => warning!("Camera session {pid}: {e}"),
        }
        let _ = ended_tx.send(true);
    });

    info!("Camera session {pid} started");
    Ok(Session { pid, ended })
}

/// Only the user running Frigate may control the server: the socket is
/// private to the owner of its folder, which s6 prepares.
fn secure_control_socket(path: &Path) -> Result<(), String> {
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
        .map_err(|e| format!("{}: {e}", path.display()))?;

    // SAFETY: geteuid has no preconditions
    if unsafe { libc::geteuid() } == 0
        && let Some(dir) = path.parent()
    {
        let meta = std::fs::metadata(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        std::os::unix::fs::chown(path, Some(meta.uid()), Some(meta.gid()))
            .map_err(|e| format!("{}: {e}", path.display()))?;
    }

    Ok(())
}

async fn control_loop(path: &Path) -> Result<(), String> {
    let _ = std::fs::remove_file(path);
    let listener = tokio::net::UnixListener::bind(path)
        .map_err(|e| format!("can't listen on {}: {e}", path.display()))?;
    secure_control_socket(path)?;
    let mut terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        .map_err(|e| e.to_string())?;
    let mut current: Option<Session> = None;
    info!("Waiting for Frigate on {}", path.display());

    loop {
        tokio::select! {
            accepted = listener.accept() => {
                let stream = match accepted {
                    Ok((stream, _)) => stream,
                    Err(e) => {
                        warning!("Accepting a control connection failed: {e}");
                        tokio::time::sleep(Duration::from_millis(100)).await;
                        continue;
                    }
                };

                if let Some(session) = current.take() {
                    session.stop().await;
                }

                match start_session(stream) {
                    Ok(session) => current = Some(session),
                    Err(e) => error!("{e}"),
                }
            }
            _ = terminate.recv() => {
                info!("Stopping");
                if let Some(session) = current.take() {
                    session.stop().await;
                }
                let _ = std::fs::remove_file(path);
                return Ok(());
            }
        }
    }
}

enum Event {
    Command(String),
    Stop,
}

fn start_hub(
    config: &Config,
    rtsp_auth: Option<(String, String)>,
) -> Result<(tokio::runtime::Runtime, Arc<Hub>), String> {
    // Viewer packetization, encryption and audio encoding can occupy a
    // worker until the next yield. Keep camera sockets and their timers on
    // their own workers so a busy viewer cannot monopolize their executor.
    let ingest = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .thread_name("ingest")
        .build()
        .map_err(|e| format!("can't start the ingest runtime: {e}"))?;
    let rtsp_port = if config.rtsp.listen.is_empty() {
        None
    } else {
        config.rtsp_port()
    };
    let ctx = Arc::new(Context::new(
        ingest.handle().clone(),
        config.ffmpeg_path.clone(),
        config.ffmpeg_hardware,
        rtsp_port,
        rtsp_auth,
        Duration::from_secs_f64(config.retry_interval.max(1.0)),
    ));
    let hub = Arc::new(Hub::new(ctx));

    for (name, sources) in &config.streams {
        hub.set(name, sources.clone());
    }

    Ok((ingest, hub))
}

fn session() -> Result<(), String> {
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
    let (_ingest, hub) = start_hub(&config, rtsp_auth.clone())?;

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
    let mut output = frigate_stream::output::Output::start(
        config.output.clone(),
        &config.ipc,
        config.shm_dir.clone(),
        config.cache_dir.clone(),
        hub.clone(),
    );
    let router = api::router(Api {
        hub: hub.clone(),
        webrtc,
        jsmpeg: output.jsmpeg.clone(),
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
        let session = config.session.clone();
        // a plain thread: the stats wait on the cameras' lock, which is held
        // while a camera's threads are joined, and those threads need the
        // runtime's timers. A worker blocked here could be the one driving
        // them, and the join would never end
        std::thread::Builder::new()
            .name("stats".into())
            .spawn(move || {
                loop {
                    write_stats(&path, session.as_deref(), &hub, &cameras);
                    std::thread::sleep(Duration::from_secs(1));
                }
            })
            .map_err(|e| format!("can't start the stats: {e}"))?;
    }

    info!(
        "Stream server ready with {} streams and {} cameras",
        hub.list().len(),
        config.cameras.len()
    );

    let (events, heard) = mpsc::channel();
    let on_term = events.clone();
    runtime.spawn(async move {
        if let Ok(mut term) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            term.recv().await;
            let _ = on_term.send(Event::Stop);
        }
    });
    std::thread::Builder::new()
        .name("commands".into())
        .spawn(move || {
            for line in std::io::stdin().lock().lines() {
                let Ok(line) = line else { break };
                if events.send(Event::Command(line)).is_err() {
                    return;
                }
            }
            let _ = events.send(Event::Stop);
        })
        .map_err(|e| format!("can't read commands: {e}"))?;

    while let Ok(Event::Command(line)) = heard.recv() {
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
            Ok(Command::Output { config }) => output.set_config(config),
            Err(e) => warning!("Ignoring an invalid command: {e}"),
        }
    }

    info!("Stopping");
    cameras.stop_all();
    output.stop();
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

fn write_stats(path: &Path, session: Option<&str>, hub: &Hub, cameras: &Cameras) {
    let streams: BTreeMap<String, StreamSnapshot> = hub
        .list()
        .iter()
        .map(|s| {
            let (online, reconnects, error, ingest) = s.with_status(|st| {
                (
                    st.online,
                    st.reconnects_last_hour(),
                    st.last_error.clone(),
                    st.ingest,
                )
            });
            (
                s.name.clone(),
                StreamSnapshot {
                    ingest,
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
        "session": session,
        "cameras": cameras.snapshot(),
        "streams": streams,
    });
    let temp = path.with_extension("tmp");

    if std::fs::write(&temp, stats.to_string()).is_ok() {
        let _ = std::fs::rename(&temp, path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frigate_stream::media::{Frame, Kind, Tracks, unix_now};
    use frigate_stream::output::video::h264_track;

    #[test]
    fn native_rtsp_keeps_reading_while_a_viewer_is_stalled() {
        let runtime = || {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap()
        };
        let viewers = runtime();
        let _guard = viewers.enter();
        let (_ingest, hub) = start_hub(&Config::from_json("{}").unwrap(), None).unwrap();
        let camera_runtime = runtime();
        let listener = camera_runtime
            .block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))
            .unwrap();
        let addr = listener.local_addr().unwrap();
        let camera = hub.set("camera", vec![]);
        let stream = hub.set("native", vec![format!("rtsp://{addr}/camera")]);
        let server = camera_runtime.spawn(rtsp::serve(listener, hub, None));

        // One black 32x32 x264 IDR and its SPS/PPS.
        let video = h264_track(b"\0\0\x01\x67\x42\xc0\x0a\xda\x25\xb0\x11\x00\x00\x03\x00\x01\x00\x00\x03\x00\x32\x0f\x12\x26\xa0\0\0\x01\x68\xce\x0f\xc8").unwrap();
        let tracks = Arc::new(Tracks {
            session: 1,
            video: Some(video),
            audio: None,
        });
        let mut sub = stream.subscribe("detect test");
        let viewer = stream
            .subscribe("webrtc")
            .live(frigate_stream::hub::VIEWER_MAX_DELAY);
        // Drive only the mock camera and detector. Neither the viewer's
        // executor nor its subscription can make progress.
        camera_runtime.block_on(async {
            tokio::time::timeout(Duration::from_secs(10), async {
                // Advance past a 32-bit RTP wrap, waiting for each picture before
                // sending the next so buffering even one would stall the test.
                for i in 0..=5400 {
                    let pts = i * 9 * 90000;
                    camera.publish(Frame {
                        tracks: tracks.clone(),
                        kind: Kind::Video,
                        pts,
                        cts: 0,
                        key: true,
                        data: bytes::Bytes::from_static(
                            b"\0\0\0\x0c\x65\x88\x84\x3a\x26\x28\x00\x09\x02\xc9\xd7\x5e",
                        ),
                        wall: unix_now(),
                    });
                    let frame = sub.recv().await.ok().expect("native video");
                    assert_eq!(frame.pts, pts);
                }
            })
            .await
            .unwrap();
        });
        // A refresh should join the current GOP on the same connection.
        drop(viewer);
        let mut refreshed = stream.subscribe("mse");
        let latest = camera_runtime.block_on(async {
            tokio::time::timeout(Duration::from_secs(2), refreshed.recv())
                .await
                .unwrap()
                .ok()
                .expect("latest key frame")
        });
        assert_eq!(latest.pts, 5400 * 9 * 90000);
        assert_eq!(stream.connections(), 1);
        assert!(stream.with_status(|s| s.ingest.is_some()));
        server.abort();
    }
}
