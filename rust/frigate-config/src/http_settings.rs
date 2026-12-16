//! Drop-in Rust replacement for
//! `docker/main/rootfs/usr/local/frigate-stream/get_http_settings.py`.
//!
//! Reads Frigate's config file and `FRIGATE_BASE_PATH` and outputs the JSON
//! settings consumed by `http/run` and `frigate-stream serve`.
//!
//! Full config validation runs inside `frigate-core`. Any unrelated config or
//! YAML error here falls back to safe defaults so the HTTP server still starts
//! and serves the safe-mode UI, while preserving any valid configured listen
//! address so a fallback never widens the unauthenticated internal listener.

use std::path::Path;

use serde_json::{Map, Value, json};

use crate::types::{ListenAddress, find_config_file, parse_listen_address};

fn parse_listen_value(val: Option<&Value>, default_port: u16, key: &str) -> (ListenAddress, u16) {
    let parsed = match val {
        None | Some(Value::Null) => Ok((ListenAddress::Port(default_port), default_port)),
        Some(Value::Number(n)) => n
            .as_u64()
            .and_then(|u| u16::try_from(u).ok())
            .filter(|&p| p > 0)
            .map(|p| (ListenAddress::Port(p), p))
            .ok_or_else(|| format!("invalid listen port: {n}")),
        Some(Value::String(s)) => parse_listen_address(s),
        Some(other) => Err(format!("invalid listen value: {other}")),
    };

    match parsed {
        Ok(res) => res,
        Err(_) => {
            eprintln!("[WARN] Invalid networking.listen.{key}, using {default_port}");
            (ListenAddress::Port(default_port), default_port)
        }
    }
}

fn load_loose_config(config_file: &Path) -> Value {
    if !config_file.exists() {
        return Value::Object(Map::new());
    }
    let raw = match std::fs::read_to_string(config_file) {
        Ok(s) => s,
        Err(e) => {
            eprintln!(
                "[WARN] Failed reading {}: {e}; using default HTTP settings",
                config_file.display()
            );
            return Value::Object(Map::new());
        }
    };
    if raw.trim().is_empty() {
        return Value::Object(Map::new());
    }
    let is_json = config_file
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    let parsed: Result<Value, String> = if is_json {
        serde_json::from_str(&raw).map_err(|e| e.to_string())
    } else {
        serde_saphyr::from_str(&raw).map_err(|e| e.to_string())
    };
    match parsed {
        Ok(Value::Object(map)) => Value::Object(map),
        Ok(Value::Null) => Value::Object(Map::new()),
        Ok(_) => {
            eprintln!(
                "[WARN] Expected mapping in {}; using default HTTP settings",
                config_file.display()
            );
            Value::Object(Map::new())
        }
        Err(e) => {
            eprintln!(
                "[WARN] Failed parsing {}: {e}; using default HTTP settings",
                config_file.display()
            );
            Value::Object(Map::new())
        }
    }
}

/// Compute the JSON object printed by `frigate-core http-settings` for `http/run`.
pub fn build_http_settings(config_dir: &Path) -> Result<Value, String> {
    let config_file = find_config_file(config_dir);
    let root = load_loose_config(&config_file);

    let tls_enabled = root
        .get("tls")
        .and_then(Value::as_object)
        .and_then(|t| t.get("enabled"))
        .and_then(Value::as_bool)
        .unwrap_or(true);

    let networking = root.get("networking").and_then(Value::as_object);
    let ipv6_enabled = networking
        .and_then(|n| n.get("ipv6"))
        .and_then(Value::as_object)
        .and_then(|v| v.get("enabled"))
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let listen = networking
        .and_then(|n| n.get("listen"))
        .and_then(Value::as_object);
    let (internal_val, internal_port) =
        parse_listen_value(listen.and_then(|l| l.get("internal")), 5000, "internal");
    let (external_val, external_port) =
        parse_listen_value(listen.and_then(|l| l.get("external")), 8971, "external");

    if internal_port == external_port {
        return Err(format!(
            "networking.listen.internal and networking.listen.external cannot share port {internal_port}"
        ));
    }

    let (internal_addrs, _) = internal_val.bind_addresses(ipv6_enabled)?;
    let (external_addrs, _) = external_val.bind_addresses(ipv6_enabled)?;

    let mut trusted_headers = Vec::new();
    if let Some(header_map) = root
        .get("proxy")
        .and_then(Value::as_object)
        .and_then(|p| p.get("header_map"))
        .and_then(Value::as_object)
    {
        for field in ["user", "role"] {
            if let Some(s) = header_map
                .get(field)
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                trusted_headers.push(s.to_string());
            }
        }
    }

    let base_path = std::env::var("FRIGATE_BASE_PATH")
        .unwrap_or_default()
        .trim()
        .trim_end_matches('/')
        .to_string();

    Ok(json!({
        "internal": internal_addrs,
        "internal_port": internal_port,
        "external": external_addrs,
        "external_port": external_port,
        "tls_enabled": tls_enabled,
        "base_path": base_path,
        "trusted_headers": trusted_headers,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("frigate-http-set-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn http_settings_defaults_without_config_file() {
        let dir = temp_dir("defaults");
        let val = build_http_settings(&dir).unwrap();
        assert_eq!(val["internal"], json!(["0.0.0.0:5000"]));
        assert_eq!(val["internal_port"], json!(5000));
        assert_eq!(val["external"], json!(["0.0.0.0:8971"]));
        assert_eq!(val["external_port"], json!(8971));
        assert_eq!(val["tls_enabled"], json!(true));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn http_settings_preserves_loopback_host_port_even_with_ipv6() {
        let dir = temp_dir("host-port");
        std::fs::write(
            dir.join("config.yml"),
            r#"
networking:
  ipv6:
    enabled: true
  listen:
    internal: "127.0.0.1:5000"
    external: 8971
"#,
        )
        .unwrap();
        let val = build_http_settings(&dir).unwrap();
        // Specific internal bind must never be widened to 0.0.0.0 or [::]
        assert_eq!(val["internal"], json!(["127.0.0.1:5000"]));
        assert_eq!(val["internal_port"], json!(5000));
        // Wildcard external port still gets IPv6 listener
        assert_eq!(val["external"], json!(["0.0.0.0:8971", "[::]:8971"]));
        assert_eq!(val["external_port"], json!(8971));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn http_settings_survives_invalid_config_and_malformed_yaml() {
        let dir = temp_dir("broken-cfg");
        // Valid YAML with invalid FrigateConfig fields (e.g. bad auth.cookie_name)
        std::fs::write(
            dir.join("config.yml"),
            r#"
auth:
  cookie_name: "BAD-NAME!"
networking:
  listen:
    internal: "127.0.0.1:5050"
"#,
        )
        .unwrap();
        let val = build_http_settings(&dir).unwrap();
        assert_eq!(val["internal"], json!(["127.0.0.1:5050"]));
        assert_eq!(val["internal_port"], json!(5050));

        // Completely broken YAML syntax still returns defaults so safe-mode UI loads
        std::fs::write(dir.join("config.yml"), "cameras:\n  front: [unclosed\n").unwrap();
        let val2 = build_http_settings(&dir).unwrap();
        assert_eq!(val2["internal_port"], json!(5000));
        assert_eq!(val2["external_port"], json!(8971));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
