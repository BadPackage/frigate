//! Single purpose Linux container init. Only this process waits for orphaned
//! children. The control plane and HTTP server each manage their own workers.
mod devices;
mod migration;
mod permissions;

use frigate_core::{error, info, warning};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::os::unix::fs::{DirBuilderExt, FileTypeExt, OpenOptionsExt};
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Command, ExitCode, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const CONTROL: &str = "/tmp/frigate-stream/control.sock";
const LOG_LIMIT: usize = 10_000_000;
const STOPPING: &str = "/dev/shm/.frigate-is-stopping";
static STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn stop(_: i32) {
    STOP.store(true, Ordering::Relaxed);
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            error!("{e}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<u8> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let dev = match args.first().map(String::as_str) {
        Some("healthcheck") => {
            if !Path::new(STOPPING).exists() {
                let mut stream = std::net::TcpStream::connect("127.0.0.1:5000")?;
                stream.set_read_timeout(Some(Duration::from_secs(3)))?;
                stream.write_all(b"GET /api/version HTTP/1.0\r\nHost: localhost\r\n\r\n")?;
                let mut status = [0; 12];
                stream.read_exact(&mut status)?;
                if !matches!(&status[9..], b"200") {
                    return Ok(1);
                }
            }
            return Ok(0);
        }
        Some("fix-ownership") => return permissions::cli(&args[1..]).map(|_| 0),
        Some("init-devices") => return permissions::Identity::load()?.devices().map(|_| 0),
        Some("dev") => true,
        Some(_) => return Err("unknown frigate-init command".into()),
        None => false,
    };
    // Caught dispositions reset to default across exec.
    unsafe {
        for sig in [libc::SIGINT, libc::SIGTERM, libc::SIGQUIT] {
            if libc::signal(sig, stop as *const () as libc::sighandler_t) == libc::SIG_ERR {
                return Err(io::Error::last_os_error().into());
            }
        }
        if libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) < 0 {
            return Err(io::Error::last_os_error().into());
        }
    }
    let _ = fs::remove_file(STOPPING);
    let identity = permissions::Identity::load()?;
    if dev {
        // The development mounts belong to the editor user.
        fs::create_dir_all("/tmp/cache")?;
    } else {
        identity.devices()?;
        migration::prepare()?;
        identity.prepare()?;
    }
    // A restart can leave the control socket in the writable container layer.
    // Only remove the known socket, never recursively delete a mounted tree.
    let control = Path::new(CONTROL).parent().unwrap();
    if fs::symlink_metadata(control).is_ok_and(|m| m.is_dir()) {
        if let Ok(meta) = fs::symlink_metadata(CONTROL)
            && meta.file_type().is_socket()
        {
            fs::remove_file(CONTROL)?;
        }
        fs::remove_dir(control)?;
    }
    fs::DirBuilder::new().mode(0o700).create(control)?;
    let logs = Path::new("/dev/shm/logs");
    if !logs.exists() {
        fs::create_dir(logs)?;
    }
    if !fs::symlink_metadata(logs)?.is_dir() {
        return Err("invalid log directory".into());
    }
    identity.control_owner()?;
    let config = frigate_config::config_dir_from_env();
    let mut settings = frigate_config::http_settings::build_http_settings(&config)?;
    if settings.as_object_mut().unwrap().remove("tls_enabled") == Some(true.into()) {
        let mounted = Path::new("/etc/letsencrypt/live/frigate");
        settings["tls"] = if ["privkey.pem", "fullchain.pem"]
            .iter()
            .all(|f| mounted.join(f).is_file())
        {
            mounted.to_str().unwrap()
        } else {
            "/config/tls"
        }
        .into();
    }
    let mut logs = vec![];
    let mut servers = vec![];
    let result = (|| {
        let Some(pid) = spawn_http(&identity, &settings, true, &mut logs, &mut servers)? else {
            return Ok(0);
        };
        let mut restart = || {
            let _ = fs::remove_file(CONTROL);
            spawn_http(&identity, &settings, false, &mut logs, &mut servers)
        };
        if dev {
            return supervise(pid, None, &mut restart);
        }
        let mut core = Command::new("/usr/local/bin/frigate-core");
        identity.configure(&mut core, "frigate");
        let (daemon, core_log) = start(core, "frigate", true)?;
        let core = daemon.id() as i32;
        let result = supervise(pid, Some(core), &mut restart);
        logs.push(core_log);
        result
    })();
    // Also cover failures between spawns.
    for mut server in servers {
        if server.try_wait().is_ok_and(|s| s.is_none()) {
            let _ = server.kill();
            let _ = server.wait();
        }
    }
    drain_logs(logs);
    result
}

fn spawn_http(
    identity: &permissions::Identity,
    settings: &serde_json::Value,
    reset: bool,
    logs: &mut Vec<LogThread>,
    servers: &mut Vec<std::process::Child>,
) -> Result<Option<i32>> {
    let mut http = Command::new("/usr/local/bin/frigate-stream");
    http.args(["serve", CONTROL]).stdin(Stdio::piped());
    identity.configure(&mut http, "http");
    let (mut server, log) = start(http, "http", reset)?;
    logs.push(log);
    let pid = server.id() as i32;
    let stdin = server.stdin.take();
    servers.push(server);
    let server = servers.last_mut().unwrap();
    writeln!(stdin.unwrap(), "{settings}")?;
    let deadline = Instant::now() + Duration::from_secs(30);
    while !fs::symlink_metadata(CONTROL).is_ok_and(|m| m.file_type().is_socket()) {
        if let Some(status) = server.try_wait()? {
            return Err(format!("HTTP exited before readiness ({status})").into());
        }
        if STOP.load(Ordering::Relaxed) {
            return Ok(None);
        }
        if Instant::now() >= deadline {
            return Err("HTTP readiness timeout".into());
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    Ok(Some(pid))
}

type LogThread = std::thread::JoinHandle<()>;

fn drain_logs(logs: Vec<LogThread>) {
    // A surviving grandchild can inherit a pipe writer. Bound the wait so
    // an open descriptor cannot prevent PID 1 from exiting indefinitely.
    let deadline = Instant::now() + Duration::from_secs(2);
    for log in logs {
        while !log.is_finished() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        if !log.is_finished() {
            warning!("Timed out draining service logs");
        } else if log.join().is_err() {
            warning!("Log reader panicked");
        }
    }
}

fn start(mut cmd: Command, name: &str, reset: bool) -> Result<(std::process::Child, LogThread)> {
    let dir = Path::new("/dev/shm/logs").join(name);
    if !dir.exists() {
        fs::create_dir(&dir)?;
    }
    if !fs::symlink_metadata(&dir)?.is_dir() {
        return Err("invalid service log directory".into());
    }
    let current = dir.join("current");
    if reset
        && let Err(e) = fs::remove_file(&current)
        && e.kind() != io::ErrorKind::NotFound
    {
        return Err(e.into());
    }
    let file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(current)?;
    let (reader, writer) = io::pipe()?;
    cmd.process_group(0)
        .stdout(writer.try_clone()?)
        .stderr(writer);
    let log = std::thread::Builder::new()
        .name(format!("{name}-log"))
        .spawn(move || {
            if let Err(e) = log_output(reader, file) {
                warning!("Log stream closed: {e}")
            }
        })?;
    info!("Starting {name}");
    let child = cmd.spawn();
    drop(cmd);
    match child {
        Ok(child) => Ok((child, log)),
        Err(e) => {
            drain_logs(vec![log]);
            Err(e.into())
        }
    }
}

fn log_output(mut reader: impl Read, mut file: File) -> io::Result<()> {
    let mut buf = [0; 8192];
    let mut len = file.metadata()?.len() as usize;
    let mut skip = false;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            return Ok(());
        }
        let _ = io::stdout().write_all(&buf[..n]);
        let mut chunk = &buf[..n];
        if len + n > LOG_LIMIT {
            file.set_len(0)?;
            len = 0;
            skip = true;
        }
        // A truncated file starts on a whole line, never inside a UTF-8 sequence.
        if skip {
            match chunk.iter().position(|&b| b == b'\n') {
                Some(i) => {
                    chunk = &chunk[i + 1..];
                    skip = false;
                }
                None => continue,
            }
        }
        if file.write_all(chunk).is_ok() {
            len += chunk.len()
        }
    }
}

// Like s6: an HTTP server that exits 0 or dies by any signal but SIGTERM
// is restarted in place, at most five times a minute.
fn transient(status: i32) -> bool {
    if libc::WIFSIGNALED(status) {
        libc::WTERMSIG(status) != libc::SIGTERM
    } else {
        libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0
    }
}

fn supervise(
    mut http: i32,
    core: Option<i32>,
    restart: &mut dyn FnMut() -> Result<Option<i32>>,
) -> Result<u8> {
    let mut running = [core.unwrap_or_default(), http];
    let mut code = 0;
    let mut deadline = None;
    let mut target = 0;
    let mut restarts: Vec<Instant> = vec![];
    loop {
        let mut status = 0;
        // The init process owns the entire wait queue, including adopted workers.
        let pid = unsafe { libc::waitpid(-1, &mut status, libc::WNOHANG) };
        if pid < 0 {
            let e = io::Error::last_os_error();
            if e.raw_os_error() == Some(libc::ECHILD) {
                return Ok(code);
            }
            if e.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(e.into());
        }
        if pid > 0 {
            if let Some(slot) = running.iter_mut().find(|p| **p == pid) {
                *slot = 0;
                if pid == http
                    && deadline.is_none()
                    && !STOP.load(Ordering::Relaxed)
                    && transient(status)
                {
                    restarts.retain(|t| t.elapsed() < Duration::from_secs(60));
                    if restarts.len() < 5 {
                        restarts.push(Instant::now());
                        warning!("HTTP exited unexpectedly (status {status}), restarting");
                        std::thread::sleep(Duration::from_secs(1));
                        match restart() {
                            Ok(Some(pid)) => {
                                http = pid;
                                running[1] = pid;
                                continue;
                            }
                            Ok(None) => continue,
                            Err(e) => error!("Restarting HTTP failed: {e}"),
                        }
                    } else {
                        error!("HTTP restarted too often, stopping");
                    }
                }
                if deadline.is_none() && code == 0 {
                    code = if libc::WIFEXITED(status) {
                        libc::WEXITSTATUS(status) as u8
                    } else {
                        128 + libc::WTERMSIG(status) as u8
                    };
                    if pid == http && code == 0 {
                        code = 1
                    }
                }
            }
            continue;
        }
        if STOP.load(Ordering::Relaxed) || running[1] == 0 || (core.is_some() && running[0] == 0) {
            let next = if running[0] != 0 {
                running[0]
            } else {
                running[1]
            };
            if next == 0 {
                return Ok(code);
            }
            if target != next {
                let _ = File::create_new(STOPPING);
                // Keep HTTP and its camera sessions available while core flushes recordings.
                unsafe { libc::kill(next, libc::SIGTERM) };
                target = next;
                deadline = Some(
                    Instant::now() + Duration::from_secs(if Some(next) == core { 120 } else { 30 }),
                );
            } else if deadline.is_some_and(|t| Instant::now() >= t) {
                unsafe { libc::kill(-next, libc::SIGKILL) };
                code = 137;
            }
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn http_restarts_only_on_unexpected_exits() {
        let exited = |code: i32| code << 8;
        assert!(transient(exited(0)));
        assert!(!transient(exited(1)));
        assert!(transient(libc::SIGKILL));
        assert!(transient(libc::SIGSEGV));
        assert!(!transient(libc::SIGTERM));
    }
    #[test]
    fn drain_preserves_final_log_line() {
        let path = std::env::temp_dir().join(format!("frigate-log-{}", rand::random::<u64>()));
        let file = File::create_new(&path).unwrap();
        let (reader, mut writer) = io::pipe().unwrap();
        let log = std::thread::spawn(move || log_output(reader, file).unwrap());
        writer.write_all(b"last line").unwrap();
        drop(writer);
        drain_logs(vec![log]);
        assert_eq!(fs::read(&path).unwrap(), b"last line");
        fs::remove_file(path).unwrap();
    }
}
