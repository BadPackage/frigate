//! Draft 2020-12 JSON Schema generator matching Pydantic's
//! `FrigateConfig.model_json_schema()` (`$defs` + `#/$defs/CameraConfig`)
//! expected by the Frigate settings UI and Monaco YAML editor.

use schemars::r#gen::SchemaSettings;
use serde_json::Value;

use crate::types::FrigateConfig;

/// Generate `/config/schema.json` compatible with `web/src/hooks/use-config-schema.ts`,
/// `web/src/lib/config-schema/transformer.ts`, and Monaco YAML.
pub fn generate_config_schema() -> Value {
    let settings = SchemaSettings::draft2019_09().with(|s| {
        s.definitions_path = "#/$defs/".to_string();
        s.meta_schema = Some("https://json-schema.org/draft/2020-12/schema".to_string());
    });
    let generator = settings.into_generator();
    let root = generator.into_root_schema_for::<FrigateConfig>();
    let mut val = serde_json::to_value(root).unwrap_or_else(|_| serde_json::json!({}));

    // schemars 0.8 serializes definitions under "definitions" even when definitions_path
    // is "#/$defs/". Move "definitions" -> "$defs" to match Pydantic 2's exact layout.
    if let Some(obj) = val.as_object_mut()
        && let Some(defs) = obj.remove("definitions")
    {
        obj.insert("$defs".to_string(), defs);
    }

    val
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_contains_defs_and_camera_config() {
        let schema = generate_config_schema();
        let defs = schema
            .get("$defs")
            .and_then(Value::as_object)
            .expect("$defs must exist");
        assert!(
            defs.contains_key("CameraConfig"),
            "$defs must contain CameraConfig for settings UI"
        );
        let props = schema
            .get("properties")
            .and_then(Value::as_object)
            .expect("properties must exist");
        for section in [
            "mqtt", "auth", "record", "detect", "cameras", "birdseye", "review",
        ] {
            assert!(
                props.contains_key(section),
                "missing top-level section {section}"
            );
        }
    }
}
