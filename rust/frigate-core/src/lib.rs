//! Frigate control plane (`frigate-core`): MQTT, WebSocket (with fail-closed
//! per-camera classifier), WebPush, Dispatcher command routing, runtime state,
//! and ZMQ IPC.

#[macro_use]
pub mod log;

pub mod config;
pub mod dispatcher;
pub mod ipc;
pub mod mqtt;
pub mod runtime_state;
pub mod webpush;
pub mod ws;
