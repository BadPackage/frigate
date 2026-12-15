use std::collections::HashMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::track::Mask;

mod ordered_zones {
    use super::ZoneConfig;
    use serde::de::{MapAccess, Visitor};
    use serde::ser::SerializeMap;
    use serde::{Deserializer, Serializer};
    use std::fmt;

    pub fn serialize<S>(zones: &[(String, ZoneConfig)], serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut map = serializer.serialize_map(Some(zones.len()))?;
        for (k, v) in zones {
            map.serialize_entry(k, v)?;
        }
        map.end()
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Vec<(String, ZoneConfig)>, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct ZonesVisitor;
        impl<'de> Visitor<'de> for ZonesVisitor {
            type Value = Vec<(String, ZoneConfig)>;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a map of zone names to zone configs")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut out = Vec::new();
                while let Some((k, v)) = map.next_entry()? {
                    out.push((k, v));
                }
                Ok(out)
            }
        }
        deserializer.deserialize_map(ZonesVisitor)
    }
}

fn default_true() -> bool {
    true
}

fn default_pre_capture() -> f64 {
    5.0
}

fn default_fps() -> f64 {
    5.0
}

fn default_inertia() -> i64 {
    3
}

fn default_threshold() -> f64 {
    0.7
}

fn default_max_area() -> i64 {
    24_000_000
}

fn default_max_ratio() -> f64 {
    24_000_000.0
}

fn default_snapshot_quality() -> u8 {
    70
}

fn default_mqtt_height() -> u32 {
    270
}

fn default_mqtt_off_delay() -> f64 {
    30.0
}

fn default_best_image_timeout() -> f64 {
    60.0
}

fn default_unit_system() -> String {
    "metric".to_string()
}

fn default_clips_dir() -> PathBuf {
    PathBuf::from("/media/frigate/clips")
}

fn default_thumb_dir() -> PathBuf {
    PathBuf::from("/media/frigate/clips/thumbs")
}

fn default_timestamp_position() -> String {
    "tl".to_string()
}

fn default_timestamp_format() -> String {
    "%m/%d/%Y %H:%M:%S".to_string()
}

fn default_timestamp_color() -> [u8; 3] {
    [255, 255, 255]
}

fn default_timestamp_thickness() -> i32 {
    2
}

fn default_zoom_factor() -> f64 {
    0.3
}

fn default_zooming() -> String {
    "disabled".to_string()
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ZoneFilterConfig {
    #[serde(default)]
    pub min_area: i64,
    #[serde(default = "default_max_area")]
    pub max_area: i64,
    #[serde(default)]
    pub min_ratio: f64,
    #[serde(default = "default_max_ratio")]
    pub max_ratio: f64,
    #[serde(default = "default_threshold")]
    pub threshold: f64,
}

impl Default for ZoneFilterConfig {
    fn default() -> Self {
        Self {
            min_area: 0,
            max_area: default_max_area(),
            min_ratio: 0.0,
            max_ratio: default_max_ratio(),
            threshold: default_threshold(),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ZoneConfig {
    pub contour: Vec<[i64; 2]>,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_inertia")]
    pub inertia: i64,
    #[serde(default)]
    pub loitering_time: f64,
    #[serde(default)]
    pub objects: Vec<String>,
    #[serde(default)]
    pub filters: HashMap<String, ZoneFilterConfig>,
    #[serde(default)]
    pub distances: Vec<f64>,
    #[serde(default)]
    pub speed_threshold: Option<f64>,
    #[serde(default)]
    pub color: [u8; 3],
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SnapshotsConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub clean_copy: bool,
    #[serde(default)]
    pub timestamp: bool,
    #[serde(default = "default_true")]
    pub bounding_box: bool,
    #[serde(default)]
    pub crop: bool,
    #[serde(default)]
    pub height: Option<u32>,
    #[serde(default)]
    pub required_zones: Vec<String>,
    #[serde(default = "default_snapshot_quality")]
    pub quality: u8,
}

impl Default for SnapshotsConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            clean_copy: true,
            timestamp: false,
            bounding_box: true,
            crop: false,
            height: None,
            required_zones: Vec::new(),
            quality: default_snapshot_quality(),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ReviewCategoryConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub labels: Option<Vec<String>>,
    #[serde(default)]
    pub required_zones: Vec<String>,
}

impl Default for ReviewCategoryConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            labels: None,
            required_zones: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ReviewConfig {
    #[serde(default)]
    pub alerts: ReviewCategoryConfig,
    #[serde(default)]
    pub detections: ReviewCategoryConfig,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CameraMqttConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_true")]
    pub timestamp: bool,
    #[serde(default = "default_true")]
    pub bounding_box: bool,
    #[serde(default = "default_true")]
    pub crop: bool,
    #[serde(default = "default_mqtt_height")]
    pub height: u32,
    #[serde(default)]
    pub required_zones: Vec<String>,
    #[serde(default = "default_snapshot_quality")]
    pub quality: u8,
}

impl Default for CameraMqttConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            timestamp: true,
            bounding_box: true,
            crop: true,
            height: default_mqtt_height(),
            required_zones: Vec::new(),
            quality: default_snapshot_quality(),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TimestampStyleConfig {
    #[serde(default = "default_timestamp_position")]
    pub position: String,
    #[serde(default = "default_timestamp_format")]
    pub format: String,
    /// BGR color tuple matching OpenCV / Python `TimestampStyleConfig`.
    #[serde(default = "default_timestamp_color")]
    pub color: [u8; 3],
    #[serde(default)]
    pub effect: Option<String>,
    #[serde(default = "default_timestamp_thickness")]
    pub thickness: i32,
}

impl Default for TimestampStyleConfig {
    fn default() -> Self {
        Self {
            position: default_timestamp_position(),
            format: default_timestamp_format(),
            color: default_timestamp_color(),
            effect: None,
            thickness: default_timestamp_thickness(),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AutotrackingStateConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub enabled_in_config: bool,
    #[serde(default)]
    pub required_zones: Vec<String>,
    #[serde(default)]
    pub track: Vec<String>,
    #[serde(default = "default_zooming")]
    pub zooming: String,
    #[serde(default = "default_zoom_factor")]
    pub zoom_factor: f64,
    #[serde(default)]
    pub movement_weights: Vec<f64>,
}

impl Default for AutotrackingStateConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            enabled_in_config: false,
            required_zones: Vec::new(),
            track: Vec::new(),
            zooming: default_zooming(),
            zoom_factor: default_zoom_factor(),
            movement_weights: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CameraStateConfig {
    #[serde(default = "default_fps")]
    pub detect_fps: f64,
    pub width: i64,
    pub height: i64,
    #[serde(default)]
    pub stationary_threshold: i64,
    #[serde(default)]
    pub track_labels: Vec<String>,
    #[serde(default)]
    pub object_thresholds: HashMap<String, f64>,
    #[serde(default, with = "ordered_zones")]
    pub zones: Vec<(String, ZoneConfig)>,
    #[serde(default)]
    pub snapshots: SnapshotsConfig,
    #[serde(default)]
    pub record_enabled: bool,
    #[serde(default = "default_pre_capture")]
    pub record_event_pre_capture: f64,
    #[serde(default)]
    pub review: ReviewConfig,
    #[serde(default)]
    pub mqtt: CameraMqttConfig,
    #[serde(default = "default_mqtt_off_delay")]
    pub motion_mqtt_off_delay: f64,
    #[serde(default)]
    pub motion_mask: Option<Mask>,
    #[serde(default)]
    pub timestamp_style: TimestampStyleConfig,
    #[serde(default = "default_best_image_timeout")]
    pub best_image_timeout: f64,
    #[serde(default)]
    pub face_recognition_min_obj_area: i64,
    #[serde(default)]
    pub lpr_min_obj_area: i64,
    #[serde(default)]
    pub lp_objects: Vec<String>,
    /// BGR color per object label.
    #[serde(default)]
    pub colormap: HashMap<String, [u8; 3]>,
    #[serde(default)]
    pub all_attributes: Vec<String>,
    #[serde(default)]
    pub all_attribute_logos: Vec<String>,
    #[serde(default)]
    pub non_logo_attributes: Vec<String>,
    #[serde(default)]
    pub attributes_map: HashMap<String, Vec<String>>,
    #[serde(default = "default_unit_system")]
    pub unit_system: String,
    #[serde(default = "default_clips_dir")]
    pub clips_dir: PathBuf,
    #[serde(default = "default_thumb_dir")]
    pub thumb_dir: PathBuf,
    #[serde(default)]
    pub is_replay: bool,
    #[serde(default)]
    pub autotracking: AutotrackingStateConfig,
}

impl CameraStateConfig {
    pub fn threshold_for(&self, label: &str) -> f64 {
        self.object_thresholds
            .get(label)
            .copied()
            .unwrap_or(default_threshold())
    }

    pub fn color_for(&self, label: &str) -> [u8; 3] {
        self.colormap.get(label).copied().unwrap_or([0, 0, 255])
    }

    pub fn effective_stationary_threshold(&self) -> i64 {
        if self.stationary_threshold > 0 {
            self.stationary_threshold
        } else {
            50
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct DrawOptions {
    #[serde(default)]
    pub bounding_boxes: bool,
    #[serde(default)]
    pub timestamp: bool,
    #[serde(default)]
    pub zones: bool,
    #[serde(default)]
    pub mask: bool,
    #[serde(default)]
    pub motion_boxes: bool,
    #[serde(default)]
    pub regions: bool,
    #[serde(default)]
    pub paths: bool,
}
