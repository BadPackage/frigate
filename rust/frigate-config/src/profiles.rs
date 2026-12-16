//! ProfileManager: snapshots per-camera base configs, merges active profile
//! overrides, persists active profile & activation timestamps to `/config/.profiles`,
//! and builds `GET /profiles` responses.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::types::{CameraConfig, FrigateConfig};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct PersistedProfiles {
    #[serde(default)]
    active: Option<String>,
    #[serde(default)]
    last_activated: BTreeMap<String, f64>,
}

/// Deep-merge JSON `overrides` onto `base` (objects merge recursively; scalars/arrays replace).
pub fn deep_merge(base: &mut Value, overrides: &Value) {
    match (base, overrides) {
        (Value::Object(b), Value::Object(o)) => {
            for (k, v) in o {
                deep_merge(b.entry(k.clone()).or_insert(Value::Null), v);
            }
        }
        (b, o) => {
            *b = o.clone();
        }
    }
}

pub struct ProfileManager {
    profiles_file: PathBuf,
    base_cameras: BTreeMap<String, CameraConfig>,
    persisted: PersistedProfiles,
}

impl ProfileManager {
    pub fn new(config_dir: &Path, config: &FrigateConfig) -> Self {
        let profiles_file = config_dir.join(".profiles");
        let persisted: PersistedProfiles = std::fs::read_to_string(&profiles_file)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();

        Self {
            profiles_file,
            base_cameras: config.cameras.clone(),
            persisted,
        }
    }

    pub fn snapshot_base(&mut self, config: &FrigateConfig) {
        self.base_cameras = config.cameras.clone();
    }

    pub fn base_cameras(&self) -> &BTreeMap<String, CameraConfig> {
        &self.base_cameras
    }

    pub fn active_profile(&self) -> Option<&str> {
        self.persisted.active.as_deref()
    }

    /// Restore the persisted profile onto `config` at startup.
    pub fn restore_persisted(&mut self, config: &mut FrigateConfig) {
        if let Some(name) = self.persisted.active.clone() {
            if config.profiles.contains_key(&name) {
                let _ = self.apply_to_config(config, Some(&name));
            } else {
                self.persisted.active = None;
                config.active_profile = None;
                self.save_persisted();
            }
        }
    }

    /// Activate (or deactivate with `None`) a profile and persist state to `/config/.profiles`.
    pub fn activate(
        &mut self,
        config: &mut FrigateConfig,
        profile_name: Option<&str>,
    ) -> Result<(), String> {
        let normalized = profile_name
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("none"));

        if let Some(name) = normalized
            && !config.profiles.contains_key(name)
        {
            return Err(format!("Unknown profile '{name}'"));
        }

        self.apply_to_config(config, normalized)?;
        self.persisted.active = normalized.map(String::from);
        if let Some(name) = normalized {
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs_f64())
                .unwrap_or(0.0);
            self.persisted.last_activated.insert(name.to_string(), now);
        }
        self.save_persisted();
        Ok(())
    }

    fn apply_to_config(
        &self,
        config: &mut FrigateConfig,
        profile_name: Option<&str>,
    ) -> Result<(), String> {
        // Always reset to base snapshot first
        config.cameras = self.base_cameras.clone();
        config.active_profile = profile_name.map(String::from);

        let Some(pname) = profile_name else {
            return Ok(());
        };

        for (cam_name, cam_cfg) in config.cameras.iter_mut() {
            let Some(profile_override) = cam_cfg.profiles.get(pname).cloned() else {
                continue;
            };
            let mut cam_val = serde_json::to_value(&*cam_cfg)
                .map_err(|e| format!("Failed serializing camera {cam_name}: {e}"))?;

            if let Some(en) = profile_override.enabled {
                cam_val["enabled"] = json!(en);
            }
            for (section, ov) in [
                ("audio", &profile_override.audio),
                ("birdseye", &profile_override.birdseye),
                ("detect", &profile_override.detect),
                ("face_recognition", &profile_override.face_recognition),
                ("lpr", &profile_override.lpr),
                ("motion", &profile_override.motion),
                ("notifications", &profile_override.notifications),
                ("objects", &profile_override.objects),
                ("record", &profile_override.record),
                ("review", &profile_override.review),
                ("snapshots", &profile_override.snapshots),
            ] {
                if let Some(ov_val) = ov {
                    deep_merge(&mut cam_val[section], ov_val);
                }
            }
            if let Some(ref zmap) = profile_override.zones
                && let Ok(zval) = serde_json::to_value(zmap)
            {
                deep_merge(&mut cam_val["zones"], &zval);
            }

            *cam_cfg = serde_json::from_value(cam_val)
                .map_err(|e| format!("Failed applying profile {pname} to {cam_name}: {e}"))?;
        }

        Ok(())
    }

    fn save_persisted(&self) {
        if let Some(parent) = self.profiles_file.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(&self.persisted) {
            let _ = std::fs::write(&self.profiles_file, json);
        }
    }

    /// Return the exact JSON payload served by `GET /api/profiles`.
    pub fn get_profile_info(&self, config: &FrigateConfig) -> Value {
        let profiles: Vec<Value> = config
            .profiles
            .iter()
            .map(|(name, def)| {
                json!({
                    "name": name,
                    "friendly_name": if def.friendly_name.is_empty() { name } else { &def.friendly_name },
                })
            })
            .collect();
        json!({
            "profiles": profiles,
            "active_profile": config.active_profile,
            "last_activated": self.persisted.last_activated,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_activation_merges_and_resets_to_base() {
        let yaml = r#"
profiles:
  night:
    friendly_name: Night Mode
cameras:
  front:
    detect:
      fps: 5
    profiles:
      night:
        detect:
          fps: 10
"#;
        let mut cfg = FrigateConfig::parse_yaml(yaml).unwrap();
        let dir = std::env::temp_dir().join(format!("frigate-prof-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut pm = ProfileManager::new(&dir, &cfg);
        assert_eq!(cfg.cameras["front"].detect.fps, 5);

        pm.activate(&mut cfg, Some("night")).unwrap();
        assert_eq!(cfg.active_profile.as_deref(), Some("night"));
        assert_eq!(cfg.cameras["front"].detect.fps, 10);

        pm.activate(&mut cfg, None).unwrap();
        assert_eq!(cfg.active_profile, None);
        assert_eq!(cfg.cameras["front"].detect.fps, 5);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
