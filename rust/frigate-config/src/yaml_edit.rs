//! Config YAML editing, dotted-path flattening/merging, `.lock` file locking,
//! restricted restream source validation, and rollback-safe `POST /config/save`
//! & `PUT /config/set` helpers.

use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::path::Path;

use serde_json::{Map, Value};

use crate::migrations::write_config_atomic;
use crate::types::{FrigateConfig, REDACTED_CREDENTIAL_SENTINEL};

/// Split an escaped dotted path (`a.b\.c.0`) into segments (`["a", "b.c", "0"]`).
pub fn split_config_key_path(path: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut cur = String::new();
    let mut chars = path.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(next) = chars.next() {
                cur.push(next);
            }
        } else if c == '.' {
            parts.push(std::mem::take(&mut cur));
        } else {
            cur.push(c);
        }
    }
    parts.push(cur);
    parts
}

/// Escape a single key segment for dotted-path encoding.
pub fn escape_key_segment(seg: &str) -> String {
    seg.replace('\\', "\\\\").replace('.', "\\.")
}

/// Flatten a nested JSON object into escaped dotted paths, dropping untouched
/// redacted credential sentinels and converting `null` to deletion sentinel `""`.
pub fn flatten_config_data(
    val: &Value,
    prefix: &str,
    out: &mut BTreeMap<String, Value>,
) -> Result<(), String> {
    match val {
        Value::Object(map) => {
            if map.is_empty() && !prefix.is_empty() {
                out.insert(prefix.to_string(), Value::Object(Map::new()));
                return Ok(());
            }
            for (k, v) in map {
                let seg = escape_key_segment(k);
                let next = if prefix.is_empty() {
                    seg
                } else {
                    format!("{prefix}.{seg}")
                };
                if v.is_object() {
                    flatten_config_data(v, &next, out)?;
                } else if v.as_str() == Some(REDACTED_CREDENTIAL_SENTINEL) {
                    // Drop untouched masked credential so original secret stays intact
                    continue;
                } else if v.is_null() {
                    out.insert(next, Value::String(String::new()));
                } else {
                    out.insert(next, v.clone());
                }
            }
            Ok(())
        }
        other => {
            if !prefix.is_empty() {
                out.insert(prefix.to_string(), other.clone());
            }
            Ok(())
        }
    }
}

/// Apply bulk dotted-path updates onto a mutable JSON/YAML `Value` tree.
pub fn apply_dotted_updates(
    root: &mut Value,
    replace_paths: &[String],
    updates: &BTreeMap<String, Value>,
) {
    if !root.is_object() {
        *root = Value::Object(Map::new());
    }
    for rp in replace_paths {
        let segs = split_config_key_path(rp);
        delete_at_path(root, &segs);
    }
    for (path, val) in updates {
        let segs = split_config_key_path(path);
        if val.as_str() == Some("") {
            delete_at_path(root, &segs);
        } else {
            set_at_path(root, &segs, val.clone());
        }
    }
}

fn delete_at_path(cur: &mut Value, segs: &[String]) {
    if segs.is_empty() {
        return;
    }
    if segs.len() == 1 {
        match cur {
            Value::Object(m) => {
                m.remove(&segs[0]);
            }
            Value::Array(arr) => {
                if let Ok(idx) = segs[0].parse::<usize>()
                    && idx < arr.len()
                {
                    arr.remove(idx);
                }
            }
            _ => {}
        }
        return;
    }
    match cur {
        Value::Object(m) => {
            if let Some(child) = m.get_mut(&segs[0]) {
                delete_at_path(child, &segs[1..]);
            }
        }
        Value::Array(arr) => {
            if let Ok(idx) = segs[0].parse::<usize>()
                && let Some(child) = arr.get_mut(idx)
            {
                delete_at_path(child, &segs[1..]);
            }
        }
        _ => {}
    }
}

fn set_at_path(cur: &mut Value, segs: &[String], val: Value) {
    if segs.is_empty() {
        return;
    }
    if segs.len() == 1 {
        if let Value::Object(m) = cur {
            if let (Some(Value::Object(existing)), Value::Object(incoming)) =
                (m.get_mut(&segs[0]), &val)
            {
                for (k, v) in incoming {
                    existing.insert(k.clone(), v.clone());
                }
            } else {
                m.insert(segs[0].clone(), val);
            }
        } else if let Value::Array(arr) = cur
            && let Ok(idx) = segs[0].parse::<usize>()
        {
            while arr.len() <= idx {
                arr.push(Value::Object(Map::new()));
            }
            arr[idx] = val;
        }
        return;
    }

    let next_is_index = segs[1].parse::<usize>().is_ok();
    match cur {
        Value::Object(m) => {
            let entry = m.entry(segs[0].clone()).or_insert_with(|| {
                if next_is_index {
                    Value::Array(Vec::new())
                } else {
                    Value::Object(Map::new())
                }
            });
            set_at_path(entry, &segs[1..], val);
        }
        Value::Array(arr) => {
            if let Ok(idx) = segs[0].parse::<usize>() {
                while arr.len() <= idx {
                    arr.push(Value::Object(Map::new()));
                }
                set_at_path(&mut arr[idx], &segs[1..], val);
            }
        }
        _ => {}
    }
}

/// Reject newly added restricted restream sources (`exec:`, `echo:`, `ffmpeg:`)
/// when comparing `old_yaml` against `new_yaml`.
pub fn check_restricted_restream(old_raw: &str, new_raw: &str) -> Result<(), String> {
    let old_val: Value = serde_saphyr::from_str(old_raw).unwrap_or(Value::Null);
    let new_val: Value =
        serde_saphyr::from_str(new_raw).map_err(|e| format!("Invalid YAML: {e}"))?;

    let extract_sources = |v: &Value| -> BTreeMap<String, Vec<String>> {
        let mut out = BTreeMap::new();
        let streams = v
            .get("restream")
            .or_else(|| v.get("go2rtc"))
            .and_then(|r| r.get("streams"))
            .and_then(Value::as_object);
        if let Some(map) = streams {
            for (name, sv) in map {
                let list = match sv {
                    Value::String(s) => vec![s.clone()],
                    Value::Array(a) => a
                        .iter()
                        .filter_map(|x| x.as_str().map(String::from))
                        .collect(),
                    _ => Vec::new(),
                };
                out.insert(name.clone(), list);
            }
        }
        out
    };

    let old_sources = extract_sources(&old_val);
    let new_sources = extract_sources(&new_val);

    for (name, srcs) in new_sources {
        let old_set = old_sources.get(&name);
        for s in srcs {
            let lc = s.trim().to_ascii_lowercase();
            let restricted =
                lc.starts_with("exec:") || lc.starts_with("echo:") || lc.contains("ffmpeg:");
            if restricted && !old_set.is_some_and(|os| os.iter().any(|x| x == &s)) {
                return Err(format!(
                    "Restricted restream source is not allowed via API in stream '{name}'"
                ));
            }
        }
    }
    Ok(())
}

/// Acquire an exclusive advisory lock on `<config_file>.lock` and run `f`.
pub fn with_config_lock<T>(
    config_file: &Path,
    f: impl FnOnce() -> Result<T, String>,
) -> Result<T, String> {
    let lock_path = config_file.with_extension("yml.lock");
    if let Some(parent) = lock_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&lock_path)
        .map_err(|e| format!("Failed opening config lock {}: {e}", lock_path.display()))?;
    file.lock()
        .map_err(|e| format!("Failed acquiring config lock: {e}"))?;
    let res = f();
    let _ = file.unlock();
    res
}

/// Validate and save raw YAML (`POST /config/save`).
pub fn save_raw_config(config_file: &Path, new_raw: &str) -> Result<FrigateConfig, String> {
    if new_raw.trim().is_empty() {
        return Err("Config body cannot be empty".to_string());
    }
    let parsed = FrigateConfig::parse_yaml(new_raw)?;
    let old_raw = std::fs::read_to_string(config_file).unwrap_or_default();
    check_restricted_restream(&old_raw, new_raw)?;
    with_config_lock(config_file, || write_config_atomic(config_file, new_raw))?;
    Ok(parsed)
}

/// Apply locked dotted-path updates (`PUT /config/set`) with automatic rollback
/// if validation or restricted-restream checks fail.
pub fn update_config_file(
    config_file: &Path,
    replace_paths: &[String],
    updates: &BTreeMap<String, Value>,
) -> Result<FrigateConfig, String> {
    with_config_lock(config_file, || {
        let old_raw = std::fs::read_to_string(config_file).unwrap_or_default();
        let mut doc: Value = if old_raw.trim().is_empty() {
            Value::Object(Map::new())
        } else {
            serde_saphyr::from_str(&old_raw)
                .map_err(|e| format!("Failed reading existing YAML: {e}"))?
        };
        apply_dotted_updates(&mut doc, replace_paths, updates);
        let new_raw = serde_saphyr::to_string(&doc)
            .map_err(|e| format!("Failed serializing updated YAML: {e}"))?;
        check_restricted_restream(&old_raw, &new_raw)?;
        let validated = FrigateConfig::parse_yaml(&new_raw)?;
        write_config_atomic(config_file, &new_raw)?;
        Ok(validated)
    })
}

/// Remove a camera from the YAML config file (`DELETE /cameras/{camera_name}`).
pub fn delete_camera_from_config(
    config_file: &Path,
    camera_name: &str,
) -> Result<FrigateConfig, String> {
    let mut updates = BTreeMap::new();
    updates.insert(
        format!("cameras.{}", escape_key_segment(camera_name)),
        Value::String(String::new()),
    );
    update_config_file(config_file, &[], &updates)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dotted_path_escape_and_bulk_update_roundtrip() {
        assert_eq!(
            split_config_key_path(r"cameras.front\.door.detect.fps"),
            vec!["cameras", "front.door", "detect", "fps"]
        );
        let mut doc = serde_json::json!({
            "cameras": {
                "front": { "detect": { "fps": 5 } }
            }
        });
        let mut updates = BTreeMap::new();
        updates.insert(
            "cameras.front.detect.fps".to_string(),
            serde_json::json!(10),
        );
        apply_dotted_updates(&mut doc, &[], &updates);
        assert_eq!(
            doc["cameras"]["front"]["detect"]["fps"],
            serde_json::json!(10)
        );
    }
}
