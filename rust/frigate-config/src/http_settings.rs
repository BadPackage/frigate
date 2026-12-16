//! Drop-in Rust replacement for
//! `docker/main/rootfs/usr/local/frigate-stream/get_http_settings.py`.
//!
//! Reads Frigate's config file and `FRIGATE_BASE_PATH` and outputs the JSON
//! settings consumed by `http/run` and `frigate-stream serve`.

use std::path::Path;

use serde_json::{Value, json};

use crate::types::{FrigateConfig, find_config_file};

/// Compute the JSON object printed by `frigate-core http-settings` for `http/run`.
pub fn build_http_settings(config_dir: &Path) -> Result<Value, String> {
    let config_file = find_config_file(config_dir);
    let cfg = if config_file.exists() {
        FrigateConfig::parse_file(&config_file)?
    } else {
        FrigateConfig::default()
    };

    let internal_port = cfg.networking.listen.internal;
    let external_port = cfg.networking.listen.external;
    if internal_port == external_port {
        return Err(format!(
            "networking.listen.internal and networking.listen.external cannot share port {internal_port}"
        ));
    }

    let internal_addrs = if cfg.networking.ipv6.enabled {
        vec![
            format!("[::]:{internal_port}"),
            format!("0.0.0.0:{internal_port}"),
        ]
    } else {
        vec![format!("0.0.0.0:{internal_port}")]
    };
    let external_addrs = if cfg.networking.ipv6.enabled {
        vec![
            format!("[::]:{external_port}"),
            format!("0.0.0.0:{external_port}"),
        ]
    } else {
        vec![format!("0.0.0.0:{external_port}")]
    };

    let mut trusted_headers = Vec::new();
    if let Some(u) = cfg
        .proxy
        .header_map
        .user
        .as_deref()
        .filter(|s| !s.is_empty())
    {
        trusted_headers.push(u.to_string());
    }
    if let Some(r) = cfg
        .proxy
        .header_map
        .role
        .as_deref()
        .filter(|s| !s.is_empty())
    {
        trusted_headers.push(r.to_string());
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
        "tls_enabled": cfg.tls.enabled,
        "base_path": base_path,
        "trusted_headers": trusted_headers,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn http_settings_defaults_without_config_file() {
        let dir = std::env::temp_dir().join(format!("frigate-http-set-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let val = build_http_settings(&dir).unwrap();
        assert_eq!(val["internal_port"], json!(5000));
        assert_eq!(val["external_port"], json!(8971));
        assert_eq!(val["tls_enabled"], json!(true));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
