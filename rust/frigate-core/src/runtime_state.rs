//! File-locked, atomic runtime toggle persistence (exact port of
//! `frigate/comms/runtime_state.py`).

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, OpenOptions};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Topic -> YAML key suffix under `cameras.<camera>.<suffix>`.
pub const TRACKED_TOPICS: &[(&str, &str)] = &[
    ("enabled", "enabled"),
    ("detect", "detect.enabled"),
    ("snapshots", "snapshots.enabled"),
    ("recordings", "record.enabled"),
    ("audio", "audio.enabled"),
];

pub fn is_tracked_topic(topic: &str) -> bool {
    TRACKED_TOPICS.iter().any(|(t, _)| *t == topic)
}

fn topic_for_yaml_suffix(suffix: &str) -> Option<&'static str> {
    TRACKED_TOPICS
        .iter()
        .find(|(_, s)| *s == suffix)
        .map(|(t, _)| *t)
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
struct RuntimeStateFile {
    #[serde(default)]
    cameras: BTreeMap<String, BTreeMap<String, bool>>,
}

struct FlockGuard {
    file: fs::File,
}

impl FlockGuard {
    fn acquire(lock_path: &Path) -> std::io::Result<Self> {
        if let Some(parent) = lock_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(lock_path)?;
        // SAFETY: valid file descriptor and LOCK_EX constant
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
        if rc != 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Self { file })
    }
}

impl Drop for FlockGuard {
    fn drop(&mut self) {
        // SAFETY: unlocking our own fd
        unsafe {
            libc::flock(self.file.as_raw_fd(), libc::LOCK_UN);
        }
    }
}

#[derive(Debug, Clone)]
pub struct RuntimeStatePersistence {
    path: PathBuf,
    lock_path: PathBuf,
}

impl RuntimeStatePersistence {
    pub fn new(path: PathBuf) -> Self {
        let mut lock_os = path.as_os_str().to_os_string();
        lock_os.push(".lock");
        Self {
            path,
            lock_path: PathBuf::from(lock_os),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn read_unlocked(&self) -> BTreeMap<String, BTreeMap<String, bool>> {
        let Ok(raw) = fs::read_to_string(&self.path) else {
            return BTreeMap::new();
        };
        let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&raw) else {
            warning!("Failed to parse runtime state at {}", self.path.display());
            return BTreeMap::new();
        };
        let Some(cams) = parsed.get("cameras").and_then(|v| v.as_object()) else {
            return BTreeMap::new();
        };
        let mut out = BTreeMap::new();
        for (cam, toggles) in cams {
            if let Some(map) = toggles.as_object() {
                let mut valid = BTreeMap::new();
                for (topic, val) in map {
                    if is_tracked_topic(topic)
                        && let Some(b) = val.as_bool()
                    {
                        valid.insert(topic.clone(), b);
                    }
                }
                if !valid.is_empty() {
                    out.insert(cam.clone(), valid);
                }
            }
        }
        out
    }

    fn write_unlocked(&self, cameras: &BTreeMap<String, BTreeMap<String, bool>>) {
        let payload = RuntimeStateFile {
            cameras: cameras.clone(),
        };
        let Ok(json_str) = serde_json::to_string_pretty(&payload) else {
            return;
        };
        if let Some(parent) = self.path.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = fs::create_dir_all(parent);
        }
        let mut tmp_os = self.path.as_os_str().to_os_string();
        tmp_os.push(".tmp");
        let tmp_path = PathBuf::from(tmp_os);
        if let Err(e) = fs::write(&tmp_path, json_str) {
            warning!("Failed writing {}: {e}", tmp_path.display());
            return;
        }
        if let Err(e) = fs::rename(&tmp_path, &self.path) {
            let _ = fs::remove_file(&tmp_path);
            warning!("Failed renaming runtime state: {e}");
        }
    }

    pub fn load(&self) -> BTreeMap<String, BTreeMap<String, bool>> {
        let Ok(_lock) = FlockGuard::acquire(&self.lock_path) else {
            return BTreeMap::new();
        };
        self.read_unlocked()
    }

    pub fn set(&self, camera: &str, topic: &str, value: bool) {
        if !is_tracked_topic(topic) {
            return;
        }
        let Ok(_lock) = FlockGuard::acquire(&self.lock_path) else {
            return;
        };
        let mut cameras = self.read_unlocked();
        cameras
            .entry(camera.to_string())
            .or_default()
            .insert(topic.to_string(), value);
        self.write_unlocked(&cameras);
    }

    pub fn clear_all(&self) {
        if !self.path.exists() {
            return;
        }
        let Ok(_lock) = FlockGuard::acquire(&self.lock_path) else {
            return;
        };
        self.write_unlocked(&BTreeMap::new());
    }

    pub fn clear_camera(&self, camera: &str) {
        if !self.path.exists() {
            return;
        }
        let Ok(_lock) = FlockGuard::acquire(&self.lock_path) else {
            return;
        };
        let mut cameras = self.read_unlocked();
        if cameras.remove(camera).is_some() {
            self.write_unlocked(&cameras);
        }
    }

    pub fn clear_for_yaml_keys(&self, dotted_keys: &[String]) {
        if !self.path.exists() || dotted_keys.is_empty() {
            return;
        }
        let mut to_clear: HashMap<String, Vec<&'static str>> = HashMap::new();
        for key in dotted_keys {
            let Some(rest) = key.strip_prefix("cameras.") else {
                continue;
            };
            let Some((cam, suffix)) = rest.split_once('.') else {
                continue;
            };
            if let Some(topic) = topic_for_yaml_suffix(suffix) {
                to_clear.entry(cam.to_string()).or_default().push(topic);
            }
        }
        if to_clear.is_empty() {
            return;
        }
        let Ok(_lock) = FlockGuard::acquire(&self.lock_path) else {
            return;
        };
        let mut cameras = self.read_unlocked();
        let mut changed = false;
        for (cam, topics) in to_clear {
            if let Some(cam_map) = cameras.get_mut(&cam) {
                for topic in topics {
                    if cam_map.remove(topic).is_some() {
                        changed = true;
                    }
                }
                if cam_map.is_empty() {
                    cameras.remove(&cam);
                }
            }
        }
        if changed {
            self.write_unlocked(&cameras);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_state(name: &str) -> (PathBuf, RuntimeStatePersistence) {
        let dir = std::env::temp_dir().join(format!(
            "frigate-core-rtstate-{}-{}",
            name,
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join(".runtime_state.json");
        (dir, RuntimeStatePersistence::new(path))
    }

    #[test]
    fn set_load_clear_camera_and_yaml_keys() {
        let (dir, store) = temp_state("basic");
        assert!(store.load().is_empty());

        store.set("front", "detect", false);
        store.set("front", "recordings", true);
        store.set("front", "untracked_topic", true);
        store.set("back", "enabled", false);

        let loaded = store.load();
        assert!(!loaded["front"]["detect"]);
        assert!(loaded["front"]["recordings"]);
        assert!(!loaded["front"].contains_key("untracked_topic"));
        assert!(!loaded["back"]["enabled"]);

        store.clear_for_yaml_keys(&[
            "cameras.front.detect.enabled".to_string(),
            "cameras.front.motion.threshold".to_string(),
        ]);
        let loaded = store.load();
        assert!(!loaded["front"].contains_key("detect"));
        assert!(loaded["front"]["recordings"]);

        store.clear_camera("back");
        assert!(!store.load().contains_key("back"));

        store.clear_all();
        assert!(store.load().is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupt_json_returns_empty_and_recovers() {
        let (dir, store) = temp_state("corrupt");
        fs::write(store.path(), "{not valid json").unwrap();
        assert!(store.load().is_empty());

        store.set("cam", "snapshots", true);
        assert!(store.load()["cam"]["snapshots"]);

        let _ = fs::remove_dir_all(&dir);
    }
}
