//! Frigate's stream server: one connection per camera stream, fanned out to
//! detection, recording, audio detection and live viewers, in place of
//! go2rtc and the per-camera ffmpeg processes.

pub mod api;
pub mod audio;
pub mod av;
pub mod camera;
pub mod config;
pub mod convert;
pub mod detect;
pub mod flac;
pub mod hub;
pub mod live;
pub mod log;
pub mod media;
pub mod mp4;
pub mod record;
pub mod rtsp;
pub mod source;
pub mod stats;
pub mod timeline;
pub mod webrtc;
