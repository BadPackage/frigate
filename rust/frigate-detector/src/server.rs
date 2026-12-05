//! Answers the cameras' detection requests.
//!
//! A camera writes its frame into its shared memory segment and sends its
//! name to this detector's REP socket. The reply is the detections, 20 rows of
//! 6 little endian float32 values.

use std::time::Instant;

use crate::config::Config;
use crate::decode::Detections;
use crate::engine::Engine;
use crate::shm::{Frames, Stats, monotonic};
use crate::{error, info};

pub fn to_bytes(detections: &Detections) -> Vec<u8> {
    detections
        .iter()
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect()
}

/// Serve requests until the socket fails. A failed inference ends the process
/// as well, so the supervisor starts a fresh one.
pub fn serve(config: &Config, engine: &mut Engine) -> Result<(), String> {
    let mut stats = Stats::open(config.stats_path.as_deref())?;
    let mut frames = Frames::new(&config.shm_dir);
    let frame_len = config.width * config.height * 3;
    let empty = to_bytes(&[[0.0; 6]; crate::decode::MAX_DETECTIONS]);

    let context = zmq::Context::new();
    let socket = context.socket(zmq::REP).map_err(|e| e.to_string())?;
    socket.set_linger(0).map_err(|e| e.to_string())?;
    socket
        .bind(&config.endpoint)
        .map_err(|e| format!("can't listen on {}: {e}", config.endpoint))?;
    info!(
        "Detecting objects with {} on {}",
        config.path.display(),
        engine.provider
    );

    loop {
        let request = socket
            .recv_bytes(0)
            .map_err(|e| format!("receive failed: {e}"))?;
        let camera = String::from_utf8_lossy(&request);

        let frame = match frames.get(&camera, frame_len) {
            Ok(frame) => frame,
            Err(e) => {
                error!("Failed to get the frame of {camera}: {e}");
                socket
                    .send(&empty, 0)
                    .map_err(|e| format!("send failed: {e}"))?;
                continue;
            }
        };

        stats.start(monotonic());
        let started = Instant::now();
        let detections = engine
            .detect(frame)
            .map_err(|e| format!("detection failed: {e}"))?;
        let elapsed = started.elapsed().as_secs_f64();

        socket
            .send(to_bytes(&detections), 0)
            .map_err(|e| format!("send failed: {e}"))?;
        stats.finish(elapsed);
    }
}
