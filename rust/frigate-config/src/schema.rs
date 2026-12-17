//! Draft 2020-12 JSON Schema generator matching Pydantic's
//! `FrigateConfig.model_json_schema()` (`$defs` + `#/$defs/CameraConfig`)
//! expected by the Frigate settings UI and Monaco YAML editor.

use schemars::generate::SchemaSettings;
use serde_json::Value;

use crate::types::FrigateConfig;

/// Generate `/config/schema.json` compatible with `web/src/hooks/use-config-schema.ts`,
/// `web/src/lib/config-schema/transformer.ts`, and Monaco YAML.
pub fn generate_config_schema() -> Value {
    let root = SchemaSettings::draft2020_12()
        .into_generator()
        .into_root_schema_for::<FrigateConfig>();
    root.to_value()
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
        assert_eq!(
            defs["AudioConfig"]["properties"]["labelmap"]["additionalProperties"],
            serde_json::json!({"type": "string"})
        );
    }
}
