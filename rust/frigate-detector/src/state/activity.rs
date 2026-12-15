//! Per-camera and per-zone object count tracking (port of `CameraActivityManager`
//! from `frigate/camera/activity_manager.py`).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde_json::Value;

use super::config::CameraStateConfig;

const NON_LOGO_ATTRIBUTES: &[&str] = &["face", "license_plate"];

#[derive(Debug, Clone, Default)]
struct CameraMeta {
    track_labels: Vec<String>,
    zones: BTreeMap<String, Vec<String>>,
}

#[derive(Debug, Default)]
pub struct CameraActivityManager {
    cameras: BTreeMap<String, CameraMeta>,
    pub last_camera_activity: BTreeMap<String, Value>,
    camera_all_object_counts: HashMap<String, HashMap<String, usize>>,
    camera_active_object_counts: HashMap<String, HashMap<String, usize>>,
    zone_all_object_counts: HashMap<String, HashMap<String, usize>>,
    zone_active_object_counts: HashMap<String, HashMap<String, usize>>,
    all_zone_labels: BTreeMap<String, BTreeSet<String>>,
}

impl CameraActivityManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn upsert_camera(&mut self, name: &str, cfg: &CameraStateConfig) {
        let zones: BTreeMap<String, Vec<String>> = cfg
            .zones
            .iter()
            .map(|(z, zc)| (z.clone(), zc.objects.clone()))
            .collect();
        self.cameras.insert(
            name.to_string(),
            CameraMeta {
                track_labels: cfg.track_labels.clone(),
                zones,
            },
        );
        self.last_camera_activity
            .entry(name.to_string())
            .or_insert_with(|| Value::Object(Default::default()));
        self.camera_all_object_counts
            .entry(name.to_string())
            .or_default();
        self.camera_active_object_counts
            .entry(name.to_string())
            .or_default();
        self.rebuild_zone_labels();
    }

    pub fn remove_camera(&mut self, name: &str) {
        self.cameras.remove(name);
        self.last_camera_activity.remove(name);
        self.camera_all_object_counts.remove(name);
        self.camera_active_object_counts.remove(name);
        self.rebuild_zone_labels();
    }

    fn rebuild_zone_labels(&mut self) {
        let mut new_zone_labels: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for meta in self.cameras.values() {
            for (zone, zone_objs) in &meta.zones {
                let set = new_zone_labels.entry(zone.clone()).or_default();
                let source = if zone_objs.is_empty() {
                    &meta.track_labels
                } else {
                    zone_objs
                };
                for label in source {
                    set.insert(label.clone());
                }
            }
        }

        self.zone_all_object_counts
            .retain(|z, _| new_zone_labels.contains_key(z));
        self.zone_active_object_counts
            .retain(|z, _| new_zone_labels.contains_key(z));

        for zone in new_zone_labels.keys() {
            self.zone_all_object_counts.entry(zone.clone()).or_default();
            self.zone_active_object_counts
                .entry(zone.clone())
                .or_default();
        }
        self.all_zone_labels = new_zone_labels;
    }

    /// Update activity for all cameras and return `(topic, count)` publishes.
    pub fn update_activity(
        &mut self,
        new_activity: BTreeMap<String, Value>,
    ) -> Vec<(String, usize)> {
        let mut publishes: Vec<(String, usize)> = Vec::new();
        let mut all_objects: Vec<&Value> = Vec::new();

        for (camera, activity) in &new_activity {
            let Some(meta) = self.cameras.get(camera).cloned() else {
                continue;
            };

            let new_objects = activity
                .get("objects")
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or(&[]);

            for obj in new_objects {
                all_objects.push(obj);
            }

            let prev_objects = self
                .last_camera_activity
                .get(camera)
                .and_then(|v| v.get("objects"))
                .and_then(Value::as_array)
                .map(Vec::as_slice);

            if prev_objects != Some(new_objects) {
                self.compare_camera_activity(camera, &meta, new_objects, &mut publishes);
            }
        }

        for (zone, labels) in &self.all_zone_labels {
            let mut all_zone_objects: HashMap<String, usize> = HashMap::new();
            let mut active_zone_objects: HashMap<String, usize> = HashMap::new();

            for obj in &all_objects {
                let in_zone = obj
                    .get("current_zones")
                    .and_then(Value::as_array)
                    .is_some_and(|arr| arr.iter().any(|z| z.as_str() == Some(zone.as_str())));
                if !in_zone {
                    continue;
                }
                let raw_label = obj.get("label").and_then(Value::as_str).unwrap_or("");
                let label = raw_label.replace("-verified", "");
                let stationary = obj
                    .get("stationary")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);

                *all_zone_objects.entry(label.clone()).or_insert(0) += 1;
                if !stationary {
                    *active_zone_objects.entry(label).or_insert(0) += 1;
                }
            }

            let mut any_changed = false;
            let z_all = self.zone_all_object_counts.entry(zone.clone()).or_default();
            let z_active = self
                .zone_active_object_counts
                .entry(zone.clone())
                .or_default();

            for label in labels {
                let new_count = all_zone_objects.get(label).copied().unwrap_or(0);
                let new_active_count = active_zone_objects.get(label).copied().unwrap_or(0);

                if z_all.get(label).copied() != Some(new_count) {
                    any_changed = true;
                    publishes.push((format!("{zone}/{label}"), new_count));
                    z_all.insert(label.clone(), new_count);
                }

                if z_active.get(label).copied() != Some(new_active_count) {
                    any_changed = true;
                    publishes.push((format!("{zone}/{label}/active"), new_active_count));
                    z_active.insert(label.clone(), new_active_count);
                }
            }

            if any_changed {
                let total_all: usize = all_zone_objects.values().sum();
                let total_active: usize = active_zone_objects.values().sum();
                publishes.push((format!("{zone}/all"), total_all));
                publishes.push((format!("{zone}/all/active"), total_active));
            }
        }

        self.last_camera_activity = new_activity;
        publishes
    }

    fn compare_camera_activity(
        &mut self,
        camera: &str,
        meta: &CameraMeta,
        new_objects: &[Value],
        publishes: &mut Vec<(String, usize)>,
    ) {
        let mut all_objects: HashMap<String, usize> = HashMap::new();
        let mut active_objects: HashMap<String, usize> = HashMap::new();

        for obj in new_objects {
            let raw_label = obj.get("label").and_then(Value::as_str).unwrap_or("");
            let label = raw_label.replace("-verified", "");
            let stationary = obj
                .get("stationary")
                .and_then(Value::as_bool)
                .unwrap_or(false);

            *all_objects.entry(label.clone()).or_insert(0) += 1;
            if !stationary {
                *active_objects.entry(label).or_insert(0) += 1;
            }
        }

        let mut any_changed = false;
        let c_all = self
            .camera_all_object_counts
            .entry(camera.to_string())
            .or_default();
        let c_active = self
            .camera_active_object_counts
            .entry(camera.to_string())
            .or_default();

        for label in &meta.track_labels {
            if NON_LOGO_ATTRIBUTES.contains(&label.as_str()) {
                continue;
            }

            let new_count = all_objects.get(label).copied().unwrap_or(0);
            let new_active_count = active_objects.get(label).copied().unwrap_or(0);

            if c_all.get(label).copied() != Some(new_count) {
                any_changed = true;
                publishes.push((format!("{camera}/{label}"), new_count));
                c_all.insert(label.clone(), new_count);
            }

            if c_active.get(label).copied() != Some(new_active_count) {
                any_changed = true;
                publishes.push((format!("{camera}/{label}/active"), new_active_count));
                c_active.insert(label.clone(), new_active_count);
            }
        }

        if any_changed {
            let total_all: usize = all_objects.values().sum();
            let total_active: usize = active_objects.values().sum();
            publishes.push((format!("{camera}/all"), total_all));
            publishes.push((format!("{camera}/all/active"), total_active));
        }
    }
}
