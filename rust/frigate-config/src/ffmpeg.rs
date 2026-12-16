//! FFmpeg / FFprobe binary path resolution matching Frigate's container layout.

use std::path::Path;

const DEFAULT_BUNDLED_VERSION: &str = "9.1";

const RUNTIME_USER_WRITABLE_DIRS: &[&str] = &[
    "/config",
    "/media/frigate",
    "/tmp/cache",
    "/dev/shm",
    "/tmp",
];

/// Check that a custom ffmpeg path has no whitespace, quotes, or shell syntax.
pub fn is_valid_ffmpeg_path(path: &str) -> bool {
    if !path.starts_with('/') {
        return true;
    }
    if path.len() < 2 || path.contains("..") {
        return false;
    }
    path[1..]
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'+' | b'@' | b'/' | b'-'))
}

fn is_effective_root() -> bool {
    #[cfg(target_os = "linux")]
    {
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("Uid:") {
                    let mut parts = rest.split_whitespace();
                    let _real = parts.next();
                    if let Some(eff) = parts.next() {
                        return eff == "0";
                    }
                }
            }
        }
        false
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

fn service_is_granular_root(service: &str) -> bool {
    if !is_effective_root() {
        return false;
    }
    if std::env::var("FRIGATE_RUN_AS_ROOT").as_deref() == Ok("true") {
        return false;
    }
    let raw = std::env::var("FRIGATE_ROOT_SERVICES").unwrap_or_default();
    let entries: Vec<String> = raw
        .split(',')
        .map(|e| e.chars().filter(|c| !c.is_whitespace()).collect())
        .filter(|s: &String| !s.is_empty())
        .collect();
    if service == "http" {
        entries.iter().any(|e| e == "http" || e == "frigate")
    } else {
        entries.iter().any(|e| e == service)
    }
}

fn is_runtime_user_writable(path: &Path) -> bool {
    let resolved = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    RUNTIME_USER_WRITABLE_DIRS
        .iter()
        .any(|root| resolved == Path::new(root) || resolved.starts_with(Path::new(root)))
}

fn default_ffmpeg_version() -> String {
    std::env::var("DEFAULT_FFMPEG_VERSION")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_BUNDLED_VERSION.to_string())
}

fn included_ffmpeg_versions() -> Vec<String> {
    let fallback = default_ffmpeg_version();
    match std::env::var("INCLUDED_FFMPEG_VERSIONS") {
        Ok(raw) if !raw.trim().is_empty() => raw
            .split(':')
            .flat_map(|part| part.split(','))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect(),
        _ => vec![fallback],
    }
}

/// Resolve an ffmpeg version alias or custom install path to an executable path.
///
/// Mirrors `frigate/util/config.py:resolve_ffmpeg_path`:
/// - `"default"` / empty / unknown alias -> `/usr/lib/ffmpeg/<DEFAULT_FFMPEG_VERSION>/bin/<binary>`
/// - Included version alias (e.g. `"9.1"`) -> `/usr/lib/ffmpeg/<version>/bin/<binary>`
/// - Valid absolute path -> `<path>/bin/<binary>` (unless granular root & writable by runtime user)
///
/// If the resolved bundled `/usr/lib/ffmpeg/...` binary does not exist on disk
/// (for example in local development or unit tests outside the container image),
/// falls back to the bare `binary` name so `PATH` lookup still works.
pub fn resolve_ffmpeg_path(path: &str, binary: &str) -> String {
    resolve_ffmpeg_path_for_service(path, binary, "frigate")
}

/// Like [`resolve_ffmpeg_path`], checking granular root restrictions for `service`.
pub fn resolve_ffmpeg_path_for_service(path: &str, binary: &str, service: &str) -> String {
    let trimmed = path.trim();
    let default_ver = default_ffmpeg_version();
    let included = included_ffmpeg_versions();

    let bundled_version = if trimmed.is_empty()
        || trimmed == "default"
        || !is_valid_ffmpeg_path(trimmed)
        || (!trimmed.starts_with('/') && !included.iter().any(|v| v == trimmed))
    {
        Some(default_ver.clone())
    } else if included.iter().any(|v| v == trimmed) {
        Some(trimmed.to_string())
    } else {
        None
    };

    if let Some(ver) = bundled_version {
        let candidate = format!("/usr/lib/ffmpeg/{ver}/bin/{binary}");
        if Path::new(&candidate).exists() {
            return candidate;
        }
        return binary.to_string();
    }

    let custom = format!("{}/bin/{binary}", trimmed.trim_end_matches('/'));
    if !service_is_granular_root(service) {
        return custom;
    }

    let real = std::fs::canonicalize(&custom)
        .ok()
        .and_then(|p| p.to_str().map(String::from));
    if let Some(real_str) = real
        && is_valid_ffmpeg_path(&real_str)
        && !is_runtime_user_writable(Path::new(&real_str))
    {
        return real_str;
    }

    let candidate = format!("/usr/lib/ffmpeg/{default_ver}/bin/{binary}");
    if Path::new(&candidate).exists() {
        candidate
    } else {
        binary.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_custom_ffmpeg_paths() {
        assert!(is_valid_ffmpeg_path("default"));
        assert!(is_valid_ffmpeg_path("9.1"));
        assert!(is_valid_ffmpeg_path("/usr/lib/ffmpeg/9.1"));
        assert!(!is_valid_ffmpeg_path("/tmp/bad path"));
        assert!(!is_valid_ffmpeg_path("/tmp/bad;rm"));
        assert!(!is_valid_ffmpeg_path("/usr/../etc"));
    }

    #[test]
    fn resolves_custom_absolute_path() {
        let resolved = resolve_ffmpeg_path("/opt/custom-ffmpeg", "ffmpeg");
        assert_eq!(resolved, "/opt/custom-ffmpeg/bin/ffmpeg");
        let probe = resolve_ffmpeg_path("/opt/custom-ffmpeg/", "ffprobe");
        assert_eq!(probe, "/opt/custom-ffmpeg/bin/ffprobe");
    }

    #[test]
    fn default_resolves_to_bundled_or_fallback() {
        let resolved = resolve_ffmpeg_path("default", "ffmpeg");
        let bundled = format!("/usr/lib/ffmpeg/{}/bin/ffmpeg", default_ffmpeg_version());
        if Path::new(&bundled).exists() {
            assert_eq!(resolved, bundled);
        } else {
            assert_eq!(resolved, "ffmpeg");
        }
    }
}
