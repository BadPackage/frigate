//! Object state, zones, snapshots, thumbnails, camera activity counts, PTZ
//! autotracker motion math, and ZMQ/IPC coordination (Step 1.1).

pub mod activity;
pub mod camera_state;
pub mod config;
pub mod coordinator;
pub mod draw;
pub mod geometry;
pub mod ptz_math;
pub mod tracked_object;
