use super::{Result, devices};
use frigate_core::{info, safe_sentinel, warning};
use std::collections::BTreeSet;
use std::fs::{self, OpenOptions};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, lchown};
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::Command;

const SENTINEL: &str = "/config/.permissions_version";

fn id(s: &str) -> Result<u32> {
    s.parse::<u32>()
        .ok()
        .filter(|v| *v != 0 && *v != u32::MAX)
        .ok_or("expected a nonzero numeric user or group ID".into())
}

fn setting(name: &str, default: &str) -> String {
    std::env::var(name)
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| default.into())
}

pub struct Identity {
    root: bool,
    all_root: bool,
    services: BTreeSet<String>,
    uid: u32,
    gid: u32,
    groups: Vec<u32>,
}

impl Identity {
    pub fn load() -> Result<Self> {
        let root = unsafe { libc::geteuid() == 0 };
        let all_root = root && setting("FRIGATE_RUN_AS_ROOT", "") == "true";
        let mut identity = Self {
            root,
            all_root,
            services: BTreeSet::new(),
            uid: 1000,
            gid: 1000,
            groups: vec![],
        };
        if !root || all_root {
            return Ok(identity);
        }
        for service in setting("FRIGATE_ROOT_SERVICES", "")
            .split(',')
            .map(str::trim)
        {
            match service {
                "" => continue,
                "go2rtc" => {
                    warning!("Ignoring retired go2rtc service");
                    continue;
                }
                "frigate" | "http" => {
                    identity.services.insert(service.to_owned());
                }
                _ => {
                    return Err(format!(
                        "FRIGATE_ROOT_SERVICES contains unknown service '{service}'"
                    )
                    .into());
                }
            }
        }
        identity.uid = id(&setting("PUID", "1000"))?;
        identity.gid = id(&setting("PGID", "1000"))?;
        for entry in setting("EXTRA_GROUPS", "")
            .split([',', ' '])
            .filter(|s| !s.is_empty())
        {
            identity.groups.push(id(entry)?);
        }
        for line in fs::read_to_string("/etc/group")?.lines() {
            let fields: Vec<_> = line.split(':').collect();
            if fields.len() == 4 && matches!(fields[0], "video" | "render" | "plugdev" | "audio") {
                identity.groups.push(id(fields[2])?);
            }
        }
        identity.groups.sort_unstable();
        identity.groups.dedup();
        Ok(identity)
    }

    pub fn devices(&self) -> Result<()> {
        if self.root && !self.all_root && setting("FRIGATE_DEVICE_ACLS", "") != "false" {
            devices::grant(
                self.uid,
                self.gid,
                &self.groups,
                &setting("DEVICE_ACL_PATHS", ""),
            )?;
        }
        Ok(())
    }

    fn privileged(&self, name: &str) -> bool {
        self.all_root || self.services.contains("frigate") || self.services.contains(name)
    }

    pub fn configure(&self, cmd: &mut Command, name: &str) {
        if self.privileged(name) {
            return;
        }
        cmd.env("HOME", "/config");
        for (var, suffix) in [("PATH", "bin"), ("LD_LIBRARY_PATH", "lib")] {
            let mut paths: Vec<_> =
                std::env::split_paths(&std::env::var_os(var).unwrap_or_default())
                    .filter(|p| !p.as_os_str().is_empty())
                    .collect();
            paths.push(Path::new("/config/.local").join(suffix));
            if let Ok(value) = std::env::join_paths(paths) {
                cmd.env(var, value);
            }
        }
        if !self.root {
            return;
        }
        let (uid, gid, groups) = (self.uid, self.gid, self.groups.clone());
        // Only async-signal-safe syscalls between fork and exec. Never continue
        // with inherited root groups if any part of the drop fails.
        unsafe {
            cmd.pre_exec(move || {
                if libc::setgroups(groups.len(), groups.as_ptr()) != 0
                    || libc::setgid(gid) != 0
                    || libc::setuid(uid) != 0
                {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }

    pub fn control_owner(&self) -> Result<()> {
        if self.root && !self.privileged("frigate") {
            lchown("/tmp/frigate-stream", Some(self.uid), Some(self.gid))?;
        }
        Ok(())
    }

    pub fn prepare(&self) -> Result<()> {
        for path in ["/config", "/media/frigate", "/tmp/cache"] {
            if self.root || path == "/tmp/cache" {
                fs::create_dir_all(path)?;
            }
            if !fs::symlink_metadata(path)?.is_dir() {
                return Err(format!("expected a directory at {path}").into());
            }
        }
        if !self.root {
            return Ok(());
        }
        if self.all_root {
            if let Err(e) = fs::remove_file(SENTINEL)
                && e.kind() != std::io::ErrorKind::NotFound
            {
                return Err(e.into());
            }
            return Ok(());
        }
        lchown("/tmp/cache", Some(self.uid), Some(self.gid))?;
        let mut key = format!("2:{}:{}", self.uid, self.gid);
        if !self.services.is_empty() {
            key.push(':');
            key.push_str(&self.services.iter().cloned().collect::<Vec<_>>().join(","));
        }
        let roots = ["/config", "/media/frigate"];
        let mounted = fs::read_to_string("/proc/mounts")?.lines().any(|l| {
            l.split_whitespace()
                .nth(1)
                .is_some_and(|p| Path::new(p).starts_with(roots[1]))
        });
        let sentinel = Path::new(SENTINEL);
        let matches = || {
            roots.iter().all(|p| {
                fs::symlink_metadata(p).is_ok_and(|m| m.uid() == self.uid && m.gid() == self.gid)
            })
        };
        let old = mounted
            .then(|| safe_sentinel::read_sentinel(sentinel).ok())
            .flatten();
        if old
            .as_ref()
            .is_some_and(|s| s == &format!("{key}:unmanaged") || (s == &key && matches()))
        {
            info!("Ownership already applied, skipping");
        } else {
            // A replaced volume can have the same marker as the original.
            // Invalidate it before changing the root owner, even if a later
            // entry fails or shutdown interrupts the walk.
            if old.is_some()
                && let Err(e) = fs::remove_file(sentinel)
            {
                warning!("Could not clear stale ownership marker: {e}");
            }
            let mut sweep = Sweep::new(self.uid, self.gid, false);
            for root in roots {
                sweep.visit(Path::new(root));
            }
            if mounted && sweep.failures == 0 {
                if !matches() {
                    key.push_str(":unmanaged");
                }
                if let Err(e) = safe_sentinel::write_sentinel(sentinel, &key) {
                    warning!("Could not save ownership marker: {e}")
                }
            }
        }
        if !self.services.is_empty() {
            let mut sweep = Sweep::new(self.uid, self.gid, false);
            for root in ["/config", "/media/frigate/clips", "/media/frigate/exports"] {
                if Path::new(root).is_dir() {
                    sweep.visit(Path::new(root));
                }
            }
        }
        Ok(())
    }
}

struct Sweep {
    uid: u32,
    gid: u32,
    dry: bool,
    mismatches: u64,
    failures: u64,
}

impl Sweep {
    fn new(uid: u32, gid: u32, dry: bool) -> Self {
        Self {
            uid,
            gid,
            dry,
            mismatches: 0,
            failures: 0,
        }
    }

    fn failed(&mut self, path: &Path, e: std::io::Error) {
        self.failures += 1;
        if self.failures <= 5 {
            warning!("Ownership sweep incomplete for {}: {e}", path.display());
        }
    }

    fn visit(&mut self, path: &Path) {
        if let Err(e) = self.directory(path) {
            self.failed(path, e);
        }
    }

    fn needs_change(&mut self, m: &fs::Metadata) -> bool {
        if m.uid() == self.uid && m.gid() == self.gid {
            return false;
        }
        self.mismatches += 1;
        !self.dry
    }

    // Pin each parent while walking. A replaced directory cannot redirect
    // chown through a symlink outside the mount.
    fn directory(&mut self, path: &Path) -> std::io::Result<()> {
        let dir = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
            .open(path)?;
        let parent = format!("/proc/self/fd/{}", dir.as_raw_fd());
        let owner = dir.metadata().and_then(|m| {
            if self.needs_change(&m) {
                std::os::unix::fs::fchown(&dir, Some(self.uid), Some(self.gid))?;
            }
            Ok(())
        });
        if let Err(e) = owner {
            self.failed(path, e);
        }
        for entry in fs::read_dir(parent)? {
            let entry = match entry {
                Ok(entry) => entry,
                Err(e) => {
                    self.failed(path, e);
                    continue;
                }
            };
            if entry.file_name() == "lost+found" || entry.file_name() == ".permissions_version" {
                continue;
            }
            let result = entry.metadata().and_then(|m| {
                if m.is_dir() {
                    self.visit(&entry.path());
                } else if self.needs_change(&m) {
                    lchown(entry.path(), Some(self.uid), Some(self.gid))?;
                }
                Ok(())
            });
            if let Err(e) = result {
                self.failed(&entry.path(), e);
            }
        }
        Ok(())
    }
}

pub fn cli(args: &[String]) -> Result<()> {
    let dry = args.first().is_some_and(|s| s == "--dry-run");
    let [uid, gid, paths @ ..] = &args[usize::from(dry)..] else {
        return Err("expected UID GID PATH...".into());
    };
    if paths.is_empty() {
        return Err("missing volume".into());
    }
    let mut sweep = Sweep::new(id(uid)?, id(gid)?, dry);
    for path in paths {
        if !matches!(path.as_str(), "/config" | "/media/frigate") {
            return Err("unexpected volume".into());
        }
        let before = sweep.mismatches;
        sweep.visit(Path::new(path));
        let n = sweep.mismatches - before;
        info!("{path}: {n} ownership mismatches");
    }
    if sweep.failures != 0 {
        return Err(format!("{} ownership errors", sweep.failures).into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_root_and_unmapped_ids() {
        for value in ["0", "-1", "4294967295", "abc", ""] {
            assert!(id(value).is_err());
        }
        assert_eq!(id("1500").unwrap(), 1500);
    }
    #[test]
    fn dry_run_skips_sentinel_and_does_not_follow_links() {
        let root = std::env::temp_dir().join(format!("frigate-sweep-{}", rand::random::<u64>()));
        fs::create_dir_all(root.join("volume/lost+found")).unwrap();
        fs::write(root.join("volume/.permissions_version"), "test").unwrap();
        fs::write(root.join("volume/file"), "test").unwrap();
        std::os::unix::fs::symlink(&root, root.join("volume/link")).unwrap();
        let before = fs::metadata(&root).unwrap().uid();
        let mut sweep = Sweep::new(before + 1, 1000, true);
        sweep.visit(&root.join("missing"));
        sweep.visit(&root.join("volume"));
        assert_eq!(sweep.mismatches, 3);
        assert_eq!(sweep.failures, 1);
        assert_eq!(
            fs::metadata(root.join("volume/file")).unwrap().uid(),
            before
        );
        fs::remove_dir_all(root).unwrap();
    }
}
