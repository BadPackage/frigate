//! Frigate configuration migrations from 0.14 through 0.19.

use std::path::Path;

use serde_json::{Map, Value, json};

pub const CURRENT_CONFIG_VERSION: &str = "0.19-0";

/// Atomically write config text, preserving permissions and falling back to
/// copy-in-place when `rename` hits `EBUSY` on Docker single-file bind mounts.
pub fn write_config_atomic(config_file: &Path, content: &str) -> Result<(), String> {
    let real_path =
        std::fs::canonicalize(config_file).unwrap_or_else(|_| config_file.to_path_buf());
    let tmp_path = real_path.with_extension("yml.tmp");
    std::fs::write(&tmp_path, content)
        .map_err(|e| format!("Failed writing temp config {}: {e}", tmp_path.display()))?;

    if let Ok(meta) = std::fs::metadata(&real_path) {
        let _ = std::fs::set_permissions(&tmp_path, meta.permissions());
    }

    match std::fs::rename(&tmp_path, &real_path) {
        Ok(()) => Ok(()),
        Err(e) if e.raw_os_error() == Some(16) => {
            // EBUSY: single-file bind mount inside Docker
            std::fs::copy(&tmp_path, &real_path)
                .map_err(|ce| format!("Failed copying config onto bind mount: {ce}"))?;
            let _ = std::fs::remove_file(&tmp_path);
            Ok(())
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp_path);
            Err(format!("Failed replacing config file: {e}"))
        }
    }
}

/// Migrate a config YAML file in place if needed, writing a backup to
/// `<config_dir>/backup_config.yaml` before applying any changes.
pub fn migrate_config_file(config_file: &Path) -> Result<bool, String> {
    if !config_file.exists() {
        return Ok(false);
    }
    let raw = std::fs::read_to_string(config_file)
        .map_err(|e| format!("Failed reading {}: {e}", config_file.display()))?;
    if raw.trim().is_empty() {
        return Ok(false);
    }

    let mut val: Value =
        serde_saphyr::from_str(&raw).map_err(|e| format!("Failed parsing YAML: {e}"))?;
    if !val.is_object() {
        return Ok(false);
    }

    let changed = migrate_yaml_value(&mut val);
    if !changed {
        return Ok(false);
    }

    if let Some(parent) = config_file.parent() {
        let backup = parent.join("backup_config.yaml");
        let _ = std::fs::copy(config_file, backup);
    }

    let serialized = serde_saphyr::to_string(&val)
        .map_err(|e| format!("Failed serializing migrated YAML: {e}"))?;
    write_config_atomic(config_file, &serialized)?;
    Ok(true)
}

/// Apply all applicable migrations to a parsed YAML `Value` in place.
/// Returns `true` if any migration modified the document.
pub fn migrate_yaml_value(val: &mut Value) -> bool {
    let Some(root) = val.as_object_mut() else {
        return false;
    };
    let prev = root
        .get("version")
        .and_then(|v| {
            v.as_str()
                .map(String::from)
                .or_else(|| v.as_f64().map(|n| format!("{n}")))
        })
        .unwrap_or_else(|| "0.13".to_string());

    let mut changed = false;

    if prev.as_str() < "0.14" {
        migrate_014(root);
        changed = true;
    }
    if prev.as_str() < "0.15-0" {
        migrate_015_0(root);
        changed = true;
    }
    if prev.as_str() < "0.15-1" {
        migrate_015_1(root);
        changed = true;
    }
    if prev.as_str() < "0.16-0" {
        migrate_016_0(root);
        changed = true;
    }
    if prev.as_str() < "0.17-0" {
        migrate_017_0(root);
        changed = true;
    }
    if prev.as_str() < "0.18-0" {
        migrate_018_0(root);
        changed = true;
    }
    if prev.as_str() < "0.19-0" {
        migrate_019_0(root);
        changed = true;
    }

    if migrate_models(root) {
        changed = true;
    }
    if migrate_onnx_detectors(root) {
        changed = true;
    }
    if remove_analytics(root) {
        changed = true;
    }
    if rename_go2rtc_section(root) {
        changed = true;
    }

    changed
}

fn ensure_obj<'a>(map: &'a mut Map<String, Value>, key: &str) -> &'a mut Map<String, Value> {
    if !map.get(key).is_some_and(Value::is_object) {
        map.insert(key.to_string(), Value::Object(Map::new()));
    }
    map.get_mut(key).and_then(Value::as_object_mut).unwrap()
}

fn for_root_and_cameras(
    root: &mut Map<String, Value>,
    mut f: impl FnMut(&mut Map<String, Value>, bool),
) {
    f(root, true);
    if let Some(cams) = root.get_mut("cameras").and_then(Value::as_object_mut) {
        for cam in cams.values_mut() {
            if let Some(cobj) = cam.as_object_mut() {
                f(cobj, false);
            }
        }
    }
}

fn migrate_014(root: &mut Map<String, Value>) {
    for_root_and_cameras(root, |scope, is_global| {
        if let Some(rec) = scope.get_mut("record").and_then(Value::as_object_mut)
            && let Some(events) = rec.get_mut("events").and_then(Value::as_object_mut)
            && let Some(req_zones) = events.remove("required_zones")
        {
            let empty_events = events.is_empty();
            if empty_events {
                rec.remove("events");
            }
            let empty_rec = rec.is_empty();
            if empty_rec {
                scope.remove("record");
            }
            let alerts = ensure_obj(ensure_obj(scope, "review"), "alerts");
            alerts.entry("required_zones").or_insert(req_zones);
        }

        if let Some(ff) = scope.get_mut("ffmpeg").and_then(Value::as_object_mut)
            && let Some(out) = ff.get_mut("output_args").and_then(Value::as_object_mut)
        {
            out.remove("rtmp");
        }
        scope.remove("rtmp");

        if is_global && let Some(ui) = scope.get_mut("ui").and_then(Value::as_object_mut) {
            ui.remove("use_experimental");
            ui.remove("live_mode");
            if ui.is_empty() {
                scope.remove("ui");
            }
        }
    });
    root.insert("version".to_string(), json!("0.14"));
}

fn migrate_015_0(root: &mut Map<String, Value>) {
    for_root_and_cameras(root, |scope, _is_global| {
        let has_alert_zones = scope
            .get("review")
            .and_then(|r| r.get("alerts"))
            .and_then(|a| a.get("required_zones"))
            .is_some();
        let has_review_det = scope
            .get("review")
            .and_then(|r| r.get("detections"))
            .is_some();

        let Some(rec) = scope.get_mut("record").and_then(Value::as_object_mut) else {
            return;
        };
        let Some(Value::Object(events)) = rec.remove("events") else {
            return;
        };
        let fallback_days = rec
            .get("retain")
            .and_then(|r| r.get("days"))
            .cloned()
            .unwrap_or_else(|| json!(1));

        let pre = events.get("pre_capture").cloned();
        let post = events.get("post_capture").cloned();
        let retain_default = events.get("retain").and_then(|r| r.get("default")).cloned();
        let retain_mode = events.get("retain").and_then(|r| r.get("mode")).cloned();

        let make_tier = |days: Option<Value>| -> Value {
            let mut t = Map::new();
            if let Some(ref p) = pre {
                t.insert("pre_capture".to_string(), p.clone());
            }
            if let Some(ref p) = post {
                t.insert("post_capture".to_string(), p.clone());
            }
            let mut r = Map::new();
            if let Some(d) = days {
                r.insert("days".to_string(), d);
            }
            if let Some(ref m) = retain_mode {
                r.insert("mode".to_string(), m.clone());
            }
            if !r.is_empty() {
                t.insert("retain".to_string(), Value::Object(r));
            }
            Value::Object(t)
        };

        let alert_tier = make_tier(retain_default.clone());
        let det_days = if has_alert_zones && !has_review_det {
            Some(fallback_days)
        } else {
            retain_default
        };
        let det_tier = make_tier(det_days);

        rec.entry("alerts").or_insert(alert_tier);
        rec.entry("detections").or_insert(det_tier);
    });
    root.insert("version".to_string(), json!("0.15-0"));
}

fn migrate_015_1(root: &mut Map<String, Value>) {
    if let Some(dets) = root.get_mut("detectors").and_then(Value::as_object_mut) {
        for det in dets.values_mut() {
            if let Some(dobj) = det.as_object_mut()
                && let Some(Value::Object(mut m)) = dobj.remove("model")
                && let Some(path) = m.remove("path")
            {
                dobj.insert("model_path".to_string(), path);
            }
        }
    }
    root.insert("version".to_string(), json!("0.15-1"));
}

fn migrate_016_0(root: &mut Map<String, Value>) {
    let detect = ensure_obj(root, "detect");
    if detect.get("enabled").is_none_or(Value::is_null) {
        detect.insert("enabled".to_string(), json!(true));
    }

    if let Some(cams) = root.get_mut("cameras").and_then(Value::as_object_mut) {
        for cam in cams.values_mut() {
            let Some(cobj) = cam.as_object_mut() else {
                continue;
            };
            if let Some(live) = cobj.get_mut("live").and_then(Value::as_object_mut)
                && let Some(Value::String(stream_name)) = live.remove("stream_name")
            {
                let mut streams = Map::new();
                streams.insert(stream_name.clone(), json!(stream_name));
                live.insert("streams".to_string(), Value::Object(streams));
            }
            if let Some(onvif) = cobj.get_mut("onvif").and_then(Value::as_object_mut)
                && let Some(at) = onvif.get_mut("autotracking").and_then(Value::as_object_mut)
                && let Some(Value::String(mw)) = at.get_mut("movement_weights")
                && mw.split(',').count() == 5
            {
                mw.push_str(", 0");
            }
        }
    }
    root.insert("version".to_string(), json!("0.16-0"));
}

fn migrate_017_0(root: &mut Map<String, Value>) {
    for_root_and_cameras(root, |scope, is_global| {
        if let Some(rec) = scope.get_mut("record").and_then(Value::as_object_mut)
            && let Some(Value::Object(retain)) = rec.remove("retain")
        {
            let days = retain.get("days").cloned().unwrap_or_else(|| json!(0));
            let mode = retain.get("mode").and_then(Value::as_str).unwrap_or("all");

            if mode == "all" {
                rec.insert("continuous".to_string(), json!({ "days": days.clone() }));
                if is_global {
                    rec.insert("motion".to_string(), json!({ "days": days }));
                } else {
                    rec.insert("motion".to_string(), json!({ "days": 0 }));
                }
            } else {
                rec.insert("continuous".to_string(), json!({ "days": 0 }));
                rec.insert("motion".to_string(), json!({ "days": days }));
            }
        }

        if is_global {
            if let Some(genai) = scope.get_mut("genai").and_then(Value::as_object_mut) {
                let keep_keys = ["model", "provider", "base_url", "api_key"];
                let mut moved = Map::new();
                let keys: Vec<String> = genai.keys().cloned().collect();
                for k in keys {
                    if !keep_keys.contains(&k.as_str())
                        && let Some(v) = genai.remove(&k)
                    {
                        moved.insert(k, v);
                    }
                }
                if !moved.is_empty() {
                    let obj_genai = ensure_obj(ensure_obj(scope, "objects"), "genai");
                    for (k, v) in moved {
                        obj_genai.entry(k).or_insert(v);
                    }
                }
            }
        } else if let Some(cam_genai) = scope.remove("genai") {
            let objects = ensure_obj(scope, "objects");
            objects.entry("genai").or_insert(cam_genai);
        }
    });
    root.insert("version".to_string(), json!("0.17-0"));
}

fn convert_legacy_mask(val: Value, prefix: &str) -> Value {
    match val {
        Value::String(s) => {
            let mut m = Map::new();
            m.insert(
                format!("{prefix}_0"),
                json!({
                    "friendly_name": format!("{prefix}_0"),
                    "enabled": true,
                    "coordinates": s,
                }),
            );
            Value::Object(m)
        }
        Value::Array(arr) => {
            let mut m = Map::new();
            for (i, item) in arr.into_iter().enumerate() {
                let name = format!("{prefix}_{i}");
                m.insert(
                    name.clone(),
                    json!({
                        "friendly_name": name,
                        "enabled": true,
                        "coordinates": item,
                    }),
                );
            }
            Value::Object(m)
        }
        other => other,
    }
}

fn migrate_018_0(root: &mut Map<String, Value>) {
    if let Some(genai) = root.get("genai").and_then(Value::as_object)
        && genai.contains_key("provider")
    {
        let mut inner = genai.clone();
        inner
            .entry("roles".to_string())
            .or_insert_with(|| json!(["descriptions", "chat"]));
        let mut wrapped = Map::new();
        wrapped.insert("default".to_string(), Value::Object(inner));
        root.insert("genai".to_string(), Value::Object(wrapped));
    }

    for_root_and_cameras(root, |scope, is_global| {
        if let Some(rec) = scope.get_mut("record").and_then(Value::as_object_mut) {
            rec.remove("sync_recordings");
            if let Some(exp) = rec.get_mut("export").and_then(Value::as_object_mut) {
                exp.remove("timelapse_args");
                if exp.is_empty() {
                    rec.remove("export");
                }
            }
            if rec.is_empty() {
                scope.remove("record");
            }
        }
        if let Some(motion) = scope.get_mut("motion").and_then(Value::as_object_mut)
            && let Some(m) = motion.remove("mask")
        {
            motion.insert("mask".to_string(), convert_legacy_mask(m, "motion_mask"));
        }
        if let Some(objects) = scope.get_mut("objects").and_then(Value::as_object_mut) {
            if let Some(m) = objects.remove("mask") {
                objects.insert("mask".to_string(), convert_legacy_mask(m, "object_mask"));
            }
            if let Some(filters) = objects.get_mut("filters").and_then(Value::as_object_mut) {
                for (lbl, fval) in filters.iter_mut() {
                    if let Some(fobj) = fval.as_object_mut()
                        && let Some(m) = fobj.remove("mask")
                    {
                        fobj.insert(
                            "mask".to_string(),
                            convert_legacy_mask(m, &format!("object_mask_{lbl}")),
                        );
                    }
                }
            }
        }
        if let Some(snaps) = scope.get_mut("snapshots").and_then(Value::as_object_mut) {
            snaps.remove("clean_copy");
            if snaps.is_empty() {
                scope.remove("snapshots");
            }
        }
        if is_global && let Some(ui) = scope.get_mut("ui").and_then(Value::as_object_mut) {
            ui.remove("date_style");
            ui.remove("time_style");
            if ui.is_empty() {
                scope.remove("ui");
            }
        }
    });
    root.insert("version".to_string(), json!("0.18-0"));
}

fn migrate_birdseye_mode(obj: &mut Map<String, Value>) {
    if let Some(Value::String(mode)) = obj.remove("mode") {
        let modes = match mode.as_str() {
            "continuous" => vec!["continuous"],
            "motion" => vec!["motion"],
            _ => vec!["all_objects"],
        };
        obj.entry("modes").or_insert_with(|| json!(modes));
    }
}

fn migrate_019_0(root: &mut Map<String, Value>) {
    if let Some(be) = root.get_mut("birdseye").and_then(Value::as_object_mut) {
        migrate_birdseye_mode(be);
    }

    let mut any_transcription = root
        .get("audio_transcription")
        .and_then(|a| a.get("enabled"))
        .and_then(Value::as_bool)
        .unwrap_or(false);

    if let Some(cams) = root.get_mut("cameras").and_then(Value::as_object_mut) {
        for cam in cams.values_mut() {
            let Some(cobj) = cam.as_object_mut() else {
                continue;
            };
            if let Some(be) = cobj.get_mut("birdseye").and_then(Value::as_object_mut) {
                migrate_birdseye_mode(be);
            }
            if cobj
                .get("audio_transcription")
                .and_then(|a| a.get("enabled"))
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                any_transcription = true;
            }
            if let Some(profiles) = cobj.get_mut("profiles").and_then(Value::as_object_mut) {
                for p in profiles.values_mut() {
                    if let Some(pobj) = p.as_object_mut() {
                        if let Some(be) = pobj.get_mut("birdseye").and_then(Value::as_object_mut) {
                            migrate_birdseye_mode(be);
                        }
                        if pobj
                            .get("audio_transcription")
                            .and_then(|a| a.get("enabled"))
                            .and_then(Value::as_bool)
                            .unwrap_or(false)
                        {
                            any_transcription = true;
                        }
                    }
                }
            }
        }
    }

    if any_transcription {
        let at = ensure_obj(root, "audio_transcription");
        if at.get("language").is_none_or(Value::is_null) {
            at.insert("language".to_string(), json!("en"));
        }
    }

    root.insert("version".to_string(), json!(CURRENT_CONFIG_VERSION));
}

const IMPLICIT_LEGACY_CPU: &str = "__implicit_cpu__";

fn migrate_models(root: &mut Map<String, Value>) -> bool {
    if !root.contains_key("detectors") && !root.contains_key("model") {
        return false;
    }
    let detectors = root.remove("detectors");
    let model = root.remove("model");

    let mut devices = Vec::new();
    let mut first_model_path: Option<Value> = None;

    if let Some(Value::Object(dets)) = detectors {
        for det in dets.values() {
            let Some(dobj) = det.as_object() else {
                continue;
            };
            let dtype = dobj.get("type").and_then(Value::as_str).unwrap_or("cpu");
            if first_model_path.is_none()
                && let Some(mp) = dobj.get("model_path")
            {
                first_model_path = Some(mp.clone());
            }
            let dev_field = match dtype {
                "cpu" => dobj.get("num_threads"),
                "degirum" => dobj.get("location"),
                "zmq" => dobj.get("endpoint"),
                _ => dobj.get("device"),
            };
            let entry = match dev_field {
                Some(Value::String(s)) if !s.is_empty() => format!("{dtype}:{s}"),
                Some(Value::Number(n)) => format!("{dtype}:{n}"),
                _ => dtype.to_string(),
            };
            devices.push(entry);
        }
    }
    if devices.is_empty() {
        // Distinguish an implicit legacy CPU default from an explicit
        // `type: cpu` detector so `migrate_onnx_detectors` still strips
        // incompatible legacy default model fields while rewriting implicit
        // defaults to `onnx` (AUTO) and explicit CPU selections to `onnx:CPU`.
        devices.push(IMPLICIT_LEGACY_CPU.to_string());
    }

    let mut entry = match model {
        Some(Value::Object(m)) => m,
        _ => Map::new(),
    };
    entry.insert("scene".to_string(), json!("default"));
    if let Some(mp) = first_model_path {
        entry.entry("path").or_insert(mp);
    }
    entry.insert("devices".to_string(), json!(devices));

    root.insert(
        "models".to_string(),
        Value::Array(vec![Value::Object(entry)]),
    );
    true
}

fn migrate_onnx_detectors(root: &mut Map<String, Value>) -> bool {
    let Some(Value::Array(models)) = root.get_mut("models") else {
        return false;
    };
    let mut changed = false;
    for model in models.iter_mut() {
        let Some(mobj) = model.as_object_mut() else {
            continue;
        };
        let mut had_legacy_dev = false;
        if let Some(Value::Array(devs)) = mobj.get_mut("devices") {
            for d in devs.iter_mut() {
                if let Some(s) = d.as_str() {
                    if s == IMPLICIT_LEGACY_CPU {
                        *d = json!("onnx");
                        had_legacy_dev = true;
                        changed = true;
                    } else if s == "cpu" || s.starts_with("cpu:") {
                        *d = json!("onnx:CPU");
                        had_legacy_dev = true;
                        changed = true;
                    } else if let Some(dev) = s.strip_prefix("openvino:") {
                        *d = if dev.eq_ignore_ascii_case("CPU") {
                            json!("onnx:CPU")
                        } else {
                            json!("onnx")
                        };
                        had_legacy_dev = true;
                        changed = true;
                    } else if s == "openvino" {
                        *d = json!("onnx");
                        had_legacy_dev = true;
                        changed = true;
                    }
                }
            }
        }
        if had_legacy_dev {
            let path = mobj.get("path").and_then(Value::as_str);
            let is_legacy_default = path.is_none()
                || path == Some("/cpu_model.tflite")
                || path == Some("/openvino-model/ssdlite_mobilenet_v2.xml");
            if is_legacy_default {
                for k in [
                    "path",
                    "labelmap_path",
                    "width",
                    "height",
                    "input_tensor",
                    "input_pixel_format",
                    "input_dtype",
                    "model_type",
                ] {
                    mobj.remove(k);
                }
            }
        }
    }
    changed
}

fn remove_analytics(root: &mut Map<String, Value>) -> bool {
    if let Some(tel) = root.get_mut("telemetry").and_then(Value::as_object_mut)
        && tel.remove("analytics").is_some()
    {
        if tel.is_empty() {
            root.remove("telemetry");
        }
        return true;
    }
    false
}

fn rename_go2rtc_section(root: &mut Map<String, Value>) -> bool {
    if root.contains_key("go2rtc")
        && !root.contains_key("restream")
        && let Some(val) = root.remove("go2rtc")
    {
        root.insert("restream".to_string(), val);
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_chain_migrates_legacy_013_config_to_019_and_restream() {
        let legacy = r#"
version: "0.13"
detectors:
  cpu1:
    type: cpu
    num_threads: 3
go2rtc:
  streams:
    front: rtsp://cam/1
birdseye:
  mode: objects
telemetry:
  analytics: true
record:
  retain:
    days: 7
    mode: all
  events:
    required_zones: [porch]
    retain:
      default: 14
cameras:
  front:
    live:
      stream_name: front
    motion:
      mask: "0,0,100,100"
"#;
        let mut val: Value = serde_saphyr::from_str(legacy).unwrap();
        assert!(migrate_yaml_value(&mut val));
        assert_eq!(val["version"], json!(CURRENT_CONFIG_VERSION));
        assert!(val.get("go2rtc").is_none());
        assert!(val.get("restream").is_some());
        assert!(val.get("telemetry").is_none());
        assert_eq!(val["birdseye"]["modes"], json!(["all_objects"]));
        assert_eq!(val["models"][0]["devices"], json!(["onnx:CPU"]));
        assert_eq!(val["record"]["continuous"]["days"], json!(7));
        assert_eq!(val["record"]["motion"]["days"], json!(7));
        assert_eq!(val["review"]["alerts"]["required_zones"], json!(["porch"]));
        assert_eq!(
            val["cameras"]["front"]["live"]["streams"]["front"],
            json!("front")
        );
        assert!(val["cameras"]["front"]["motion"]["mask"]["motion_mask_0"].is_object());
    }

    #[test]
    fn legacy_model_without_detectors_drops_tflite_path_and_sets_onnx() {
        let legacy = r#"
version: "0.14"
model:
  path: /cpu_model.tflite
  width: 320
  height: 320
  input_tensor: nhwc
  input_pixel_format: rgb
  model_type: ssd
"#;
        let mut val: Value = serde_saphyr::from_str(legacy).unwrap();
        assert!(migrate_yaml_value(&mut val));
        assert_eq!(val["models"][0]["devices"], json!(["onnx"]));
        assert!(val["models"][0].get("path").is_none());
        assert!(val["models"][0].get("width").is_none());
        assert!(val["models"][0].get("height").is_none());
        assert!(val["models"][0].get("input_tensor").is_none());
        assert!(val["models"][0].get("input_pixel_format").is_none());
        assert!(val["models"][0].get("model_type").is_none());
    }

    #[test]
    fn legacy_custom_onnx_model_without_detectors_retains_path() {
        let legacy = r#"
version: "0.14"
model:
  path: /config/models/custom.onnx
  width: 640
  height: 640
"#;
        let mut val: Value = serde_saphyr::from_str(legacy).unwrap();
        assert!(migrate_yaml_value(&mut val));
        assert_eq!(val["models"][0]["devices"], json!(["onnx"]));
        assert_eq!(
            val["models"][0]["path"],
            json!("/config/models/custom.onnx")
        );
        assert_eq!(val["models"][0]["width"], json!(640));
        assert_eq!(val["models"][0]["height"], json!(640));
    }

    #[test]
    fn explicit_cpu_and_openvino_detectors_preserve_cpu_preference() {
        let legacy = r#"
version: "0.14"
detectors:
  cpu1:
    type: cpu
    num_threads: 4
  ov_cpu:
    type: openvino
    device: CPU
  ov_gpu:
    type: openvino
    device: GPU
model:
  path: /cpu_model.tflite
"#;
        let mut val: Value = serde_saphyr::from_str(legacy).unwrap();
        assert!(migrate_yaml_value(&mut val));
        assert_eq!(
            val["models"][0]["devices"],
            json!(["onnx:CPU", "onnx:CPU", "onnx"])
        );
        assert!(val["models"][0].get("path").is_none());
    }
}
