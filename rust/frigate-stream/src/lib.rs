//! Frigate's stream server: one connection per camera stream, fanned out to
//! detection, recording, audio detection and live viewers, in place of
//! go2rtc, the per-camera ffmpeg processes and the audio detection process.

pub mod api;
pub mod audio;
pub mod av;
pub mod camera;
pub mod classify;
pub mod config;
pub mod convert;
pub mod detect;
pub mod flac;
pub mod http;
pub mod hub;
pub mod ipc;
pub mod live;
pub mod log;
pub mod media;
pub mod model;
pub mod mp4;
pub mod output;
pub mod record;
pub mod rtsp;
pub mod source;
pub mod stats;
pub mod timeline;
pub mod transcribe;
pub mod vod;
pub mod webrtc;
