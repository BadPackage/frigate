//! Frigate control plane (`frigate-core`): MQTT, WebSocket (with fail-closed
//! per-camera classifier), WebPush, Dispatcher command routing, runtime state,
//! and ZMQ IPC.

#[macro_use]
pub mod log;

pub mod api;
pub mod audio_activity;
pub mod bookkeeping;
pub mod config;
pub mod db;
pub mod dispatcher;
pub mod enrichment_rpc;
pub mod genai;
pub mod guard;
pub mod hardware;
pub mod ipc;
pub mod mqtt;
pub mod onvif;
pub mod ownership;
pub mod runtime_state;
pub mod safe_sentinel;
pub mod supervision;
pub mod webpush;
pub mod ws;
