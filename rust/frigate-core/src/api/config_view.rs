//! The `/config` response: the live config filled out to the shape of
//! Python's `FrigateConfig.model_dump()`, which the web UI reads.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use frigate_config::{CameraConfig, FrigateConfig};
use serde_json::{Map, Value, json};

static DEFAULTS: LazyLock<Value> = LazyLock::new(|| {
    serde_json::from_str(include_str!("config_defaults.json")).expect("config_defaults.json")
});

const INHERITED_SECTIONS: &[&str] = &[
    "audio",
    "audio_transcription",
    "birdseye",
    "detect",
    "face_recognition",
    "ffmpeg",
    "live",
    "lpr",
    "motion",
    "notifications",
    "objects",
    "record",
    "review",
    "semantic_search",
    "snapshots",
    "timestamp_style",
];

fn fill_missing(target: &mut Value, defaults: &Value) {
    let (Some(t), Some(d)) = (target.as_object_mut(), defaults.as_object()) else {
        return;
    };
    for (k, dv) in d {
        match t.get_mut(k) {
            None | Some(Value::Null) => {
                t.insert(k.clone(), dv.clone());
            }
            Some(tv) if tv.is_object() && dv.is_object() => fill_missing(tv, dv),
            _ => {}
        }
    }
}

fn set_path(root: &mut Value, path: &[&str], val: Value) {
    let mut cur = root;
    for key in &path[..path.len() - 1] {
        let Some(next) = cur.get_mut(*key) else {
            return;
        };
        cur = next;
    }
    if let Some(obj) = cur.as_object_mut() {
        obj.insert(path[path.len() - 1].to_string(), val);
    }
}

fn enabled_in_config(cam_json: &mut Value, base: &CameraConfig) {
    let sections: [(&[&str], bool); 9] = [
        (&["audio"], base.audio.enabled),
        (&["audio_transcription"], base.audio_transcription.enabled),
        (&["notifications"], base.notifications.enabled),
        (&["objects", "genai"], base.objects.genai.enabled),
        (&["onvif", "autotracking"], base.onvif.autotracking.enabled),
        (&["record"], base.record.enabled),
        (&["review", "alerts"], base.review.alerts.enabled),
        (&["review", "detections"], base.review.detections.enabled),
        (&["review", "genai"], base.review.genai.enabled),
    ];
    for (path, on) in sections {
        let mut full: Vec<&str> = path.to_vec();
        full.push("enabled_in_config");
        set_path(cam_json, &full, Value::Bool(on));
    }
}

pub fn config_view(cfg: &FrigateConfig, base_cameras: &BTreeMap<String, CameraConfig>) -> Value {
    let mut root = serde_json::to_value(cfg).unwrap_or_else(|_| json!({}));
    let defaults = &*DEFAULTS;
    fill_missing(&mut root, &defaults["global"]);

    if let Some(models) = root
        .pointer_mut("/classification/custom")
        .and_then(Value::as_object_mut)
    {
        let model_defaults = json!({ "enabled": true, "threshold": 0.8 });
        for (name, model) in models.iter_mut() {
            fill_missing(model, &model_defaults);
            if let Some(obj) = model.as_object_mut() {
                obj.insert("name".to_string(), Value::String(name.clone()));
            }
        }
    }

    let global = root.clone();
    let Some(cameras) = root.get_mut("cameras").and_then(Value::as_object_mut) else {
        return root;
    };
    for (name, cam_json) in cameras.iter_mut() {
        for section in INHERITED_SECTIONS {
            if let Some(g) = global.get(*section) {
                match cam_json.get_mut(*section) {
                    Some(c) if c.is_object() => fill_missing(c, g),
                    Some(Value::Null) | None => {
                        if let Some(obj) = cam_json.as_object_mut() {
                            obj.insert((*section).to_string(), g.clone());
                        }
                    }
                    _ => {}
                }
            }
        }
        fill_missing(cam_json, &defaults["camera"]);

        if let Some(inputs) = cam_json
            .pointer_mut("/ffmpeg/inputs")
            .and_then(Value::as_array_mut)
        {
            for input in inputs {
                fill_missing(input, &defaults["input"]);
            }
        }

        let live_streams_empty = cam_json
            .pointer("/live/streams")
            .and_then(Value::as_object)
            .is_none_or(Map::is_empty);
        if live_streams_empty {
            set_path(cam_json, &["live", "streams"], json!({ name: name }));
        }

        let current = cfg.cameras.get(name);
        let base = base_cameras.get(name).or(current);
        if let Some(obj) = cam_json.as_object_mut() {
            obj.insert("name".to_string(), Value::String(name.clone()));
            obj.insert(
                "enabled_in_config".to_string(),
                Value::Bool(base.is_some_and(|b| b.enabled)),
            );
            obj.insert("ffmpeg_cmds".to_string(), json!([]));
        }
        if let Some(base) = base {
            enabled_in_config(cam_json, base);
        }
    }
    root
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minimal_config_has_the_fields_the_live_page_reads() {
        let yaml = "mqtt:\n  enabled: false\nrecord:\n  enabled: true\ncameras:\n  front:\n    ffmpeg:\n      inputs:\n        - path: rtsp://x/y\n          roles: [detect]\n    detect:\n      width: 1280\n      height: 720\n";
        let mut cfg = FrigateConfig::parse_yaml(yaml).unwrap();
        cfg.normalize_and_validate().unwrap();
        let base = cfg.cameras.clone();
        cfg.cameras.get_mut("front").unwrap().record.enabled = false;

        let v = config_view(&cfg, &base);
        assert_eq!(v["camera_groups"], json!({}));
        let cam = &v["cameras"]["front"];
        assert_eq!(cam["name"], json!("front"));
        assert_eq!(cam["enabled_in_config"], json!(true));
        assert_eq!(cam["ui"]["dashboard"], json!(true));
        assert_eq!(cam["ui"]["order"], json!(0));
        assert_eq!(cam["live"]["streams"], json!({"front": "front"}));
        assert_eq!(cam["ffmpeg_cmds"], json!([]));
        assert_eq!(cam["record"]["enabled"], json!(false));
        assert_eq!(cam["record"]["enabled_in_config"], json!(true));
        assert!(cam["ffmpeg"]["inputs"][0]["global_args"].is_array());
        assert!(cam["mqtt"]["quality"].is_number());
        assert!(v["timestamp_style"].is_object());
    }

    #[test]
    fn custom_classification_models_carry_their_name() {
        let yaml = "mqtt:\n  enabled: false\nclassification:\n  custom:\n    door:\n      state_config:\n        cameras: {}\ncameras:\n  front:\n    ffmpeg:\n      inputs:\n        - path: rtsp://x/y\n          roles: [detect]\n";
        let mut cfg = FrigateConfig::parse_yaml(yaml).unwrap();
        cfg.normalize_and_validate().unwrap();
        let v = config_view(&cfg, &cfg.cameras.clone());
        let model = &v["classification"]["custom"]["door"];
        assert_eq!(model["name"], json!("door"));
        assert_eq!(model["enabled"], json!(true));
        assert_eq!(model["threshold"], json!(0.8));
    }

    #[test]
    fn user_values_win_over_defaults() {
        let yaml = "camera_groups:\n  yard:\n    cameras: [front]\n    icon: LuCar\n    order: 1\ncameras:\n  front:\n    ui:\n      order: 3\n      dashboard: false\n    ffmpeg:\n      inputs:\n        - path: rtsp://x/y\n          roles: [detect]\n";
        let mut cfg = FrigateConfig::parse_yaml(yaml).unwrap();
        cfg.normalize_and_validate().unwrap();
        let v = config_view(&cfg, &cfg.cameras.clone());
        assert_eq!(v["camera_groups"]["yard"]["order"], json!(1));
        assert_eq!(v["cameras"]["front"]["ui"]["order"], json!(3));
        assert_eq!(v["cameras"]["front"]["ui"]["dashboard"], json!(false));
    }
}
