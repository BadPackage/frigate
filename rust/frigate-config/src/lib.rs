//! Shared Frigate NVR configuration models, YAML parsing/updating,
//! config migrations, JSON Schema generation, profile manager, HTTP settings,
//! and UI translation extraction.

pub mod ffmpeg;
pub mod http_settings;
pub mod migrations;
pub mod profiles;
pub mod schema;
pub mod translations;
pub mod types;
pub mod yaml_edit;

pub use ffmpeg::{is_valid_ffmpeg_path, resolve_ffmpeg_path, resolve_ffmpeg_path_for_service};
pub use migrations::{CURRENT_CONFIG_VERSION, migrate_config_file, migrate_yaml_value};
pub use profiles::ProfileManager;
pub use schema::generate_config_schema;
pub use types::{CameraConfig, FrigateConfig, ListenAddress, parse_listen_address};

/// Shared configuration root for the container supervisor and control plane.
pub fn config_dir_from_env() -> std::path::PathBuf {
    std::env::var("CONFIG_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("/config"))
}
