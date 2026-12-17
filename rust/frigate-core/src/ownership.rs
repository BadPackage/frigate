//! Helpers for aligning created files with the non-root runtime user
//! (`frigate`) when a service runs as root under `FRIGATE_ROOT_SERVICES`.

use std::ffi::CString;
use std::path::Path;
use std::sync::OnceLock;

const RUNTIME_USER: &str = "frigate";

static RUNTIME_IDS: OnceLock<Option<(u32, u32)>> = OnceLock::new();

/// Return `Some((uid, gid))` for the `frigate` user when running as root
/// without `FRIGATE_RUN_AS_ROOT=true`, or `None` when chown does not apply.
pub fn get_runtime_ids() -> Option<(u32, u32)> {
    *RUNTIME_IDS.get_or_init(resolve_runtime_ids)
}

fn resolve_runtime_ids() -> Option<(u32, u32)> {
    if unsafe { libc::geteuid() } != 0 {
        return None;
    }
    if std::env::var("FRIGATE_RUN_AS_ROOT").as_deref() == Ok("true") {
        return None;
    }
    // PID 1 uses numeric IDs directly, including on read-only root filesystems.
    if std::env::var_os("FRIGATE_IMAGE_VARIANT").is_some() {
        let id = |name| {
            std::env::var(name)
                .ok()
                .filter(|s| !s.is_empty())
                .map_or(Some(1000), |s| s.parse::<u32>().ok())
        };
        return Some((id("PUID")?, id("PGID")?));
    }
    let cname = CString::new(RUNTIME_USER).ok()?;
    let pw = unsafe { libc::getpwnam(cname.as_ptr()) };
    if pw.is_null() {
        return None;
    }
    let (uid, gid) = unsafe { ((*pw).pw_uid, (*pw).pw_gid) };
    Some((uid, gid))
}

/// Best-effort `chown` of `path` to the runtime user (`frigate`).
pub fn chown_to_runtime(path: &Path) {
    let Some((uid, gid)) = get_runtime_ids() else {
        return;
    };
    let Ok(cpath) = CString::new(path.to_string_lossy().as_bytes()) else {
        return;
    };
    let rc = unsafe { libc::chown(cpath.as_ptr(), uid, gid) };
    if rc != 0 {
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() != Some(libc::ENOENT) {
            crate::warning!("Unable to set ownership of {}: {err}", path.display());
        }
    }
}

/// Best-effort `chown` of a SQLite database file and its `-wal`/`-shm` sidecars.
pub fn chown_db_files(db_path: &Path) {
    chown_to_runtime(db_path);
    let base = db_path.to_string_lossy();
    for suffix in ["-wal", "-shm"] {
        let sidecar = Path::new(&format!("{base}{suffix}")).to_path_buf();
        if sidecar.exists() {
            chown_to_runtime(&sidecar);
        }
    }
}
