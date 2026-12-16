use super::Result;
use frigate_core::warning;
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::Path;

pub fn grant(uid: u32, gid: u32, groups: &[u32], extra: &str) -> Result<()> {
    let defaults = ["/dev/dri/*", "/dev/video*", "/dev/kfd", "/dev/nvidia*"];
    for pattern in defaults
        .into_iter()
        .chain(extra.split(',').map(str::trim).filter(|s| !s.is_empty()))
    {
        if !pattern.starts_with("/dev/") || pattern.contains("..") || pattern.contains("**") {
            return Err("DEVICE_ACL_PATHS must stay under /dev".into());
        }
        for path in glob::glob(pattern)?.flatten() {
            // Grant on the device node a link such as /dev/serial/by-id/* points to.
            let Ok(node) = path.canonicalize() else {
                continue;
            };
            if !node.starts_with("/dev/") {
                warning!("Skipping {}: it resolves outside /dev", path.display());
                continue;
            }
            if let Err(e) = set_acl(&node, uid)
                && !accessible(&node, uid, gid, groups)
            {
                warning!(
                    "Could not grant access to {}: {e}. Check EXTRA_GROUPS",
                    path.display()
                );
            }
        }
    }
    Ok(())
}

// A restricted container can deny ACL updates on a usable device. Check
// access with the service credentials, never with the supervisor's privileges.
fn accessible(path: &Path, uid: u32, gid: u32, groups: &[u32]) -> bool {
    let mode = libc::R_OK
        | if path.is_dir() {
            libc::X_OK
        } else {
            libc::W_OK
        };
    let Ok(path) = CString::new(path.as_os_str().as_encoded_bytes()) else {
        return false;
    };
    // Called during single-threaded initialization, before log readers start.
    // The child does no allocation and exits without running Rust destructors.
    unsafe {
        let pid = libc::fork();
        if pid < 0 {
            return false;
        }
        if pid == 0 {
            let ok = libc::setgroups(groups.len(), groups.as_ptr()) == 0
                && libc::setgid(gid) == 0
                && libc::setuid(uid) == 0
                && libc::access(path.as_ptr(), mode) == 0;
            libc::_exit(if ok { 0 } else { 1 });
        }
        let mut status = 0;
        while libc::waitpid(pid, &mut status, 0) < 0 {
            if std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
                return false;
            }
        }
        libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0
    }
}

// Linux libacl preserves named users and groups when updating the access mask.
type Acl = *mut c_void;
#[link(name = "libacl.so.1", kind = "dylib", modifiers = "+verbatim")]
unsafe extern "C" {
    fn acl_get_file(path: *const c_char, kind: i32) -> Acl;
    fn acl_to_any_text(
        acl: Acl,
        prefix: *const c_char,
        separator: c_char,
        options: i32,
    ) -> *mut c_char;
    fn acl_from_text(text: *const c_char) -> Acl;
    fn acl_calc_mask(acl: *mut Acl) -> i32;
    fn acl_set_file(path: *const c_char, kind: i32, acl: Acl) -> i32;
    fn acl_free(ptr: Acl) -> i32;
}
fn set_acl(path: &Path, uid: u32) -> Result<()> {
    const ACCESS: i32 = 0x8000;
    const NUMERIC: i32 = 8;
    let perms = if path.is_dir() { "rwx" } else { "rw-" };
    let path = CString::new(path.as_os_str().as_encoded_bytes())?;
    // Each libacl allocation is released with acl_free after its last use.
    unsafe {
        let old = acl_get_file(path.as_ptr(), ACCESS);
        if old.is_null() {
            return Err(std::io::Error::last_os_error().into());
        }
        let text = acl_to_any_text(old, std::ptr::null(), b',' as c_char, NUMERIC);
        acl_free(old);
        if text.is_null() {
            return Err("cannot read device ACL".into());
        }
        let entries = CStr::from_ptr(text).to_string_lossy().into_owned();
        acl_free(text.cast());
        let user = format!("user:{uid}:");
        let keep = entries
            .split(',')
            .filter(|e| !e.starts_with(&user))
            .collect::<Vec<_>>()
            .join(",");
        let new = CString::new(format!("{keep},{user}{perms}"))?;
        let mut acl = acl_from_text(new.as_ptr());
        if acl.is_null() {
            return Err(std::io::Error::last_os_error().into());
        }
        let failed = acl_calc_mask(&mut acl) != 0 || acl_set_file(path.as_ptr(), ACCESS, acl) != 0;
        let err = std::io::Error::last_os_error();
        acl_free(acl);
        if failed {
            return Err(err.into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn device_grant_can_be_repeated() {
        let file = std::env::temp_dir().join(format!("frigate-acl-{}", rand::random::<u64>()));
        std::fs::File::create_new(&file).unwrap();
        // An unprivileged user namespace may only map our own UID.
        let uid = unsafe { libc::geteuid() };
        for uid in [uid, uid] {
            set_acl(&file, uid).unwrap()
        }
        std::fs::remove_file(file).unwrap();
    }
}
