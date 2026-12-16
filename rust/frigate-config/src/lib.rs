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
