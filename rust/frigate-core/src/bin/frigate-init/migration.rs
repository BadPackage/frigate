//! Import legacy add-on volumes before switching service credentials.
use super::Result;
use frigate_core::{info, warning};
use std::fs::{self, OpenOptions};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Component, Path};

fn relative(value: &str) -> Result<&Path> {
    let path = Path::new(value);
    if value.contains('\0')
        || !path.components().all(|c| matches!(c, Component::Normal(_)))
        || value.is_empty()
    {
        return Err("invalid legacy config path".into());
    }
    Ok(path)
}

fn transfer(src: &Path, dst: &Path, rel: &Path) -> Result<()> {
    let mut from = src.to_owned();
    let mut to = dst.to_owned();
    let last = rel.components().count();
    for (i, part) in rel.components().enumerate() {
        from.push(part);
        to.push(part);
        let meta = match fs::symlink_metadata(&from) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(e.into()),
        };
        if to.is_symlink() || (meta.is_symlink() && i + 1 < last) {
            warning!(
                "Not migrating {}: its path crosses a symlink",
                from.display()
            );
            return Ok(());
        }
        if meta.is_symlink() {
            return move_link(&from, &to);
        }
        if meta.is_dir() {
            fs::create_dir_all(&to)?;
        }
    }
    if from.is_dir() {
        for entry in fs::read_dir(&from)? {
            transfer(&from, &to, Path::new(&entry?.file_name()))?;
        }
        if let Err(e) = fs::remove_dir(&from) {
            warning!("Keeping {}: {e}", from.display());
        }
    } else if from.is_file() {
        if exists(&to)? {
            warning!(
                "Keeping {}: {} already exists",
                from.display(),
                to.display()
            );
        } else {
            move_file(&from, &to)?;
        }
    }
    Ok(())
}

fn exists(path: &Path) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e.into()),
    }
}

// Links move as links and are never followed.
fn move_link(from: &Path, to: &Path) -> Result<()> {
    if exists(to)? {
        warning!(
            "Keeping {}: {} already exists",
            from.display(),
            to.display()
        );
        return Ok(());
    }
    std::os::unix::fs::symlink(fs::read_link(from)?, to)?;
    fs::remove_file(from)?;
    Ok(())
}

// The temporary file lives on the destination mount. Publish atomically even
// on filesystems without hard links, without replacing an existing file.
fn publish(tmp: &Path, to: &Path) -> std::io::Result<()> {
    use std::ffi::CString;
    let src = CString::new(tmp.as_os_str().as_encoded_bytes())?;
    let dst = CString::new(to.as_os_str().as_encoded_bytes())?;
    // Both strings remain valid through the syscall.
    if unsafe {
        libc::renameat2(
            libc::AT_FDCWD,
            src.as_ptr(),
            libc::AT_FDCWD,
            dst.as_ptr(),
            libc::RENAME_NOREPLACE,
        )
    } == 0
    {
        return Ok(());
    }
    let err = std::io::Error::last_os_error();
    if matches!(
        err.raw_os_error(),
        Some(libc::ENOSYS | libc::EINVAL | libc::EOPNOTSUPP)
    ) {
        fs::hard_link(tmp, to)?;
        return fs::remove_file(tmp);
    }
    Err(err)
}

fn move_file(from: &Path, to: &Path) -> Result<()> {
    let mut input = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(from)?;
    let tmp = to.with_file_name(format!(".frigate-migration-{:016x}", rand::random::<u64>()));
    let mut out = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&tmp)?;
    // Publish only complete files and never clobber an existing destination.
    if let Err(e) = std::io::copy(&mut input, &mut out)
        .and_then(|_| out.sync_all())
        .and_then(|_| publish(&tmp, to))
    {
        let _ = fs::remove_file(&tmp);
        return Err(e.into());
    }
    fs::remove_file(from)?;
    Ok(())
}

fn database(src: &Path, dst: &Path, name: &str) -> Result<()> {
    if src.join(relative(name)?).is_file() {
        // Never attach legacy WAL data to an existing destination database.
        for suffix in ["", "-wal", "-shm"] {
            let to = dst.join(format!("{name}{suffix}"));
            if exists(&to)? {
                warning!(
                    "Not migrating {}: {} already exists",
                    src.join(name).display(),
                    to.display()
                );
                return Ok(());
            }
        }
        for suffix in ["-wal", "-shm", ""] {
            transfer(src, dst, relative(&format!("{name}{suffix}"))?)?;
        }
    }
    Ok(())
}

pub fn prepare() -> Result<()> {
    let mounts = fs::read_to_string("/proc/mounts")?;
    let mounted = |name: &str| {
        mounts
            .lines()
            .any(|l| l.split_whitespace().nth(1) == Some(name))
    };
    let home = Path::new("/homeassistant");
    let config = Path::new("/config");
    let media = Path::new("/media/frigate");
    let current = frigate_config::types::find_config_file(config);
    if mounted("/homeassistant") && !current.exists() {
        for ext in ["yml", "yaml"] {
            let old = home.join(format!("frigate.{ext}"));
            if !old.is_file() {
                continue;
            }
            info!("Migrating Home Assistant add-on configuration");
            let cfg: serde_json::Value = serde_saphyr::from_str(&fs::read_to_string(&old)?)
                .map_err(|_| "invalid add-on configuration")?;
            fs::create_dir_all(config)?;
            if let Some(name) = cfg
                .pointer("/database/path")
                .and_then(|v| v.as_str())
                .unwrap_or("/config/frigate.db")
                .strip_prefix("/config/")
            {
                database(home, config, name)?;
            }
            for key in [
                "/model/path",
                "/model/labelmap_path",
                "/ffmpeg/path",
                "/mqtt/tls_ca_certs",
                "/mqtt/tls_client_cert",
                "/mqtt/tls_client_key",
            ] {
                if let Some(name) = cfg
                    .pointer(key)
                    .and_then(|v| v.as_str())
                    .and_then(|s| s.strip_prefix("/config/"))
                {
                    let rel = relative(name)?;
                    if home.join(rel).is_file() {
                        transfer(home, config, rel)?;
                    }
                }
            }
            for name in [
                "model_cache",
                ".exports",
                ".jwt_secret",
                ".timeline",
                ".vacuum",
            ] {
                transfer(home, config, Path::new(name))?;
            }
            let new = config.join(format!("config.{ext}"));
            if old.is_symlink() {
                move_link(&old, &new)?;
            } else {
                move_file(&old, &new)?;
            }
            break;
        }
    }
    let current = frigate_config::types::find_config_file(config);
    if media.join("frigate.db").is_file() && current.is_file() {
        let cfg: serde_json::Value = serde_saphyr::from_str(&fs::read_to_string(current)?)
            .map_err(|_| "cannot determine legacy database path")?;
        if cfg.pointer("/database/path").is_none_or(|v| v.is_null()) {
            if !mounted("/config") {
                return Err("mount /config before migrating the media database".into());
            }
            database(media, config, "frigate.db")?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    #[test]
    fn legacy_paths_stay_inside_mounts() {
        for name in ["", "../media", "/tmp/x", "foo/../x", "a\0b"] {
            assert!(relative(name).is_err())
        }
        let dir = std::env::temp_dir().join(format!("frigate-legacy-{}", rand::random::<u64>()));
        let src = dir.join("old");
        let dst = dir.join("new");
        fs::create_dir_all(&src).unwrap();
        fs::create_dir_all(&dst).unwrap();
        symlink(&dst, src.join("escape")).unwrap();
        fs::write(dst.join("file"), "outside").unwrap();
        transfer(&src, &dst, Path::new("escape/file")).unwrap();
        assert_eq!(fs::read_to_string(dst.join("file")).unwrap(), "outside");
        assert!(src.join("escape").is_symlink());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn publishing_a_file_preserves_both_files_on_collision() {
        let dir = std::env::temp_dir().join(format!("frigate-publish-{}", rand::random::<u64>()));
        fs::create_dir(&dir).unwrap();
        let src = dir.join("old");
        let dst = dir.join("new");
        fs::write(&src, "legacy").unwrap();
        fs::write(&dst, "current").unwrap();
        assert!(move_file(&src, &dst).is_err());
        assert_eq!(fs::read_to_string(src).unwrap(), "legacy");
        assert_eq!(fs::read_to_string(dst).unwrap(), "current");
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 2);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn database_moves_with_sidecars_and_never_overwrites() {
        let dir = std::env::temp_dir().join(format!("frigate-db-{}", rand::random::<u64>()));
        let src = dir.join("old");
        let dst = dir.join("new");
        fs::create_dir_all(src.join("db")).unwrap();
        fs::create_dir_all(dst.join("db")).unwrap();
        let files = ["db/data", "db/data-shm", "db/data-wal"];
        for file in files {
            fs::write(src.join(file), file).unwrap()
        }
        fs::write(dst.join("db/data"), "keep").unwrap();
        database(&src, &dst, "db/data").unwrap();
        assert_eq!(fs::read_to_string(dst.join("db/data")).unwrap(), "keep");
        assert!(src.join("db/data-wal").exists());
        fs::remove_file(dst.join("db/data")).unwrap();
        database(&src, &dst, "db/data").unwrap();
        for file in files {
            assert_eq!(fs::read_to_string(dst.join(file)).unwrap(), file);
            assert!(!src.join(file).exists());
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn directories_move_links_as_links_and_keep_collisions() {
        let dir = std::env::temp_dir().join(format!("frigate-tree-{}", rand::random::<u64>()));
        let src = dir.join("old");
        let dst = dir.join("new");
        fs::create_dir_all(src.join("cache")).unwrap();
        fs::create_dir_all(dst.join("cache")).unwrap();
        fs::write(src.join("cache/model"), "model").unwrap();
        fs::write(src.join("cache/taken"), "legacy").unwrap();
        fs::write(dst.join("cache/taken"), "current").unwrap();
        symlink("model", src.join("cache/link")).unwrap();
        transfer(&src, &dst, Path::new("cache")).unwrap();
        assert_eq!(
            fs::read_to_string(dst.join("cache/model")).unwrap(),
            "model"
        );
        assert_eq!(
            fs::read_link(dst.join("cache/link")).unwrap(),
            Path::new("model")
        );
        assert_eq!(
            fs::read_to_string(dst.join("cache/taken")).unwrap(),
            "current"
        );
        assert_eq!(
            fs::read_to_string(src.join("cache/taken")).unwrap(),
            "legacy"
        );
        assert!(fs::symlink_metadata(src.join("cache/link")).is_err());
        fs::remove_dir_all(dir).unwrap();
    }
}
