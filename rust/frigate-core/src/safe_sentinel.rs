//! Drop-in Rust port of `docker/main/rootfs/usr/local/bin/safe-sentinel`.
//!
//! Safely reads or writes root-owned sentinel files during container startup
//! (`prepare/run`), defending against symlink and FIFO attacks via
//! `O_NOFOLLOW | O_NONBLOCK`, `S_ISREG`, `st_uid == 0`, and `fchown(0, 0)`.

use std::fs::File;
use std::io::{Read, Write};
use std::os::fd::FromRawFd;
use std::os::unix::fs::MetadataExt;
use std::path::Path;

/// Execute `safe-sentinel read <path>` or `safe-sentinel write <path> <content>`.
pub fn run_cli(args: &[String]) -> Result<Option<String>, String> {
    match args {
        [cmd, path] if cmd == "read" => read_sentinel(Path::new(path)).map(Some),
        [cmd, path, content] if cmd == "write" => {
            write_sentinel(Path::new(path), content)?;
            Ok(None)
        }
        _ => Err("Usage: safe-sentinel <read PATH | write PATH CONTENT>".to_string()),
    }
}

pub fn read_sentinel(path: &Path) -> Result<String, String> {
    let cpath = std::ffi::CString::new(path.to_string_lossy().as_bytes())
        .map_err(|_| "path contains NUL".to_string())?;

    let fd = unsafe {
        libc::open(
            cpath.as_ptr(),
            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        let err = std::io::Error::last_os_error();
        return Err(format!("open {}: {err}", path.display()));
    }
    let mut file = unsafe { File::from_raw_fd(fd) };
    let meta = file.metadata().map_err(|e| format!("fstat: {e}"))?;
    if !meta.is_file() {
        return Err(format!("{} is not a regular file", path.display()));
    }
    // In production containers run as root, require root ownership (uid 0).
    let my_uid = unsafe { libc::geteuid() };
    if my_uid == 0 && meta.uid() != 0 {
        return Err(format!("{} is not owned by root", path.display()));
    }
    let mut content = String::new();
    file.read_to_string(&mut content)
        .map_err(|e| format!("read: {e}"))?;
    Ok(content)
}

pub fn write_sentinel(path: &Path, content: &str) -> Result<(), String> {
    let cpath = std::ffi::CString::new(path.to_string_lossy().as_bytes())
        .map_err(|_| "path contains NUL".to_string())?;

    let flags =
        libc::O_WRONLY | libc::O_CREAT | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC;
    let mut fd = unsafe { libc::open(cpath.as_ptr(), flags, 0o644) };
    let mut needs_replace = false;
    if fd < 0 {
        let err = std::io::Error::last_os_error();
        if matches!(err.raw_os_error(), Some(libc::ELOOP) | Some(libc::ENXIO)) {
            needs_replace = true;
        } else {
            return Err(format!("open {}: {err}", path.display()));
        }
    } else {
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe { libc::fstat(fd, &mut st) } != 0 || (st.st_mode & libc::S_IFMT) != libc::S_IFREG
        {
            unsafe { libc::close(fd) };
            needs_replace = true;
        }
    }

    if needs_replace {
        if unsafe { libc::unlink(cpath.as_ptr()) } != 0 {
            let err = std::io::Error::last_os_error();
            return Err(format!("unlink {}: {err}", path.display()));
        }
        fd = unsafe { libc::open(cpath.as_ptr(), flags | libc::O_EXCL, 0o644) };
        if fd < 0 {
            let err = std::io::Error::last_os_error();
            return Err(format!("open (excl) {}: {err}", path.display()));
        }
    }

    let mut file = unsafe { File::from_raw_fd(fd) };
    let my_uid = unsafe { libc::geteuid() };
    if my_uid == 0 {
        let rc = unsafe { libc::fchown(fd, 0, 0) };
        if rc != 0 {
            return Err(format!(
                "fchown failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        unsafe { libc::fchmod(fd, 0o644) };
    }
    file.set_len(0).map_err(|e| format!("truncate: {e}"))?;
    file.write_all(content.as_bytes())
        .map_err(|e| format!("write: {e}"))?;
    file.sync_all().map_err(|e| format!("sync: {e}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safe_sentinel_roundtrip_and_rejects_symlink() {
        let dir = std::env::temp_dir().join(format!("frigate-sentinel-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let target = dir.join("sentinel");
        write_sentinel(&target, "1000:1000\n").unwrap();
        assert_eq!(read_sentinel(&target).unwrap(), "1000:1000\n");

        let link = dir.join("symlink");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        // read rejects symlink
        assert!(read_sentinel(&link).is_err());
        // write unlinks symlink and creates a fresh regular file without modifying target
        write_sentinel(&link, "replaced\n").unwrap();
        assert_eq!(read_sentinel(&target).unwrap(), "1000:1000\n");
        assert_eq!(read_sentinel(&link).unwrap(), "replaced\n");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
