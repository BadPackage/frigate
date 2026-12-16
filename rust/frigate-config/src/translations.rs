//! Rust replacement for `generate_config_translations.py`: extracts English
//! config label/description JSON files from `generate_config_schema()` for
//! `web/public/locales/en/config/{global,cameras}.json`.

use serde_json::{Map, Value, json};

use crate::schema::generate_config_schema;

fn resolve_ref<'a>(schema: &'a Value, defs: &'a Map<String, Value>) -> &'a Value {
    if let Some(ref_str) = schema.get("$ref").and_then(Value::as_str)
        && let Some(name) = ref_str
            .strip_prefix("#/$defs/")
            .or_else(|| ref_str.strip_prefix("#/definitions/"))
        && let Some(target) = defs.get(name)
    {
        return target;
    }
    for branch_key in ["anyOf", "oneOf", "allOf"] {
        if let Some(arr) = schema.get(branch_key).and_then(Value::as_array) {
            for item in arr {
                if item.get("type").and_then(Value::as_str) == Some("null") {
                    continue;
                }
                let resolved = resolve_ref(item, defs);
                if resolved.get("properties").is_some() {
                    return resolved;
                }
            }
        }
    }
    schema
}

fn title_from_key(key: &str) -> String {
    key.split('_')
        .filter(|s| !s.is_empty())
        .map(|w| {
            let mut chars = w.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn extract_node(
    schema: &Value,
    defs: &Map<String, Value>,
    camera_rewrite: bool,
) -> Map<String, Value> {
    let mut out = Map::new();
    let resolved = resolve_ref(schema, defs);
    let Some(props) = resolved.get("properties").and_then(Value::as_object) else {
        return out;
    };

    for (key, prop) in props {
        let mut entry = Map::new();
        let label = prop
            .get("title")
            .and_then(Value::as_str)
            .map(String::from)
            .unwrap_or_else(|| title_from_key(key));
        entry.insert("label".to_string(), json!(label));

        if let Some(desc) = prop.get("description").and_then(Value::as_str) {
            let cleaned = if camera_rewrite {
                desc.replace(
                    "for all cameras; can be overridden per-camera",
                    "for this camera",
                )
            } else {
                desc.to_string()
            };
            entry.insert("description".to_string(), json!(cleaned));
        }

        let child_resolved = resolve_ref(prop, defs);
        if child_resolved.get("properties").is_some() {
            let nested = extract_node(child_resolved, defs, camera_rewrite);
            for (nk, nv) in nested {
                entry.insert(nk, nv);
            }
        }
        out.insert(key.clone(), Value::Object(entry));
    }

    out
}

/// Generate `(global_translations, camera_translations)` JSON objects from the
/// Rust `FrigateConfig` JSON Schema.
pub fn extract_config_translations() -> (Value, Value) {
    let schema = generate_config_schema();
    let empty_defs = Map::new();
    let defs = schema
        .get("$defs")
        .and_then(Value::as_object)
        .unwrap_or(&empty_defs);

    let mut global = extract_node(&schema, defs, false);
    global.remove("cameras");

    let cameras = defs
        .get("CameraConfig")
        .map(|cam_schema| extract_node(cam_schema, defs, true))
        .unwrap_or_default();

    (Value::Object(global), Value::Object(cameras))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_global_and_camera_translations() {
        let (global, cameras) = extract_config_translations();
        assert!(global.get("mqtt").is_some());
        assert!(global.get("cameras").is_none());
        assert!(cameras.get("detect").is_some());
        assert!(cameras.get("record").is_some());
    }
}
