//! Audio for Frigate's audio detection: the camera's audio decoded to 16 kHz
//! mono 16-bit PCM, as ffmpeg's `-f s16le -ar 16000 -ac 1` produced, written
//! to whoever connects to the camera's audio socket.
//!
//! The stream is only read while someone listens.

use std::io::{ErrorKind, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::av::AudioDecoder;
use crate::hub::{RecvError, Stream, Subscription};
use crate::media::Kind;
use crate::stats::CameraStats;
use crate::{debug, warning};

pub const SAMPLE_RATE: u32 = 16000;

pub fn socket_path(cache_dir: &Path, camera: &str) -> PathBuf {
    cache_dir.join(format!("audio_{camera}.sock"))
}

pub struct AudioOutput {
    pub camera: String,
    pub socket: PathBuf,
}

impl AudioOutput {
    pub fn run(&self, stream: Arc<Stream>, stats: &CameraStats, stop: &AtomicBool) {
        let _ = std::fs::remove_file(&self.socket);
        let listener = match UnixListener::bind(&self.socket) {
            Ok(listener) => listener,
            Err(e) => {
                warning!(
                    "{}: can't listen on {}: {e}",
                    self.camera,
                    self.socket.display()
                );
                return;
            }
        };
        let _ = listener.set_nonblocking(true);
        let mut listeners: Vec<UnixStream> = Vec::new();
        let mut sub: Option<Subscription> = None;
        let mut decoder: Option<(AudioDecoder, u64)> = None;
        let mut samples: Vec<i16> = Vec::new();

        while !stop.load(Ordering::Relaxed) {
            while let Ok((client, _)) = listener.accept() {
                // blocking writes with a timeout: a stuck reader is dropped
                let _ = client.set_nonblocking(false);
                let _ = client.set_write_timeout(Some(Duration::from_secs(2)));
                listeners.push(client);
            }

            stats
                .audio_listeners
                .store(listeners.len() as u64, Ordering::Relaxed);

            if listeners.is_empty() {
                sub = None;
                decoder = None;
                std::thread::sleep(Duration::from_millis(250));
                continue;
            }

            let sub =
                sub.get_or_insert_with(|| stream.subscribe(&format!("audio {}", self.camera)));

            let frame = match sub.recv_blocking(Duration::from_millis(250)) {
                None => continue,
                Some(Ok(frame)) => frame,
                Some(Err(RecvError::Lagged(_))) => continue,
                Some(Err(RecvError::Closed)) => break,
            };

            if frame.kind != Kind::Audio {
                continue;
            }

            let track = frame.track();

            if decoder
                .as_ref()
                .is_none_or(|(_, session)| *session != frame.tracks.session)
            {
                let extradata = track
                    .audio
                    .as_ref()
                    .map(|a| a.extra_data().to_vec())
                    .unwrap_or_default();

                match AudioDecoder::new(
                    track.codec,
                    &extradata,
                    track.clock_rate,
                    track.channels,
                    SAMPLE_RATE,
                    1,
                ) {
                    Ok(new) => decoder = Some((new, frame.tracks.session)),
                    Err(e) => {
                        warning!(
                            "{}: can't decode {} audio: {e}",
                            self.camera,
                            track.codec.name()
                        );
                        std::thread::sleep(Duration::from_secs(5));
                        continue;
                    }
                }
            }

            samples.clear();

            if let Err(e) = decoder
                .as_mut()
                .expect("set above")
                .0
                .decode(&frame.data, &mut samples)
            {
                debug!("{}: skipped undecodable audio: {e}", self.camera);
                continue;
            }

            let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
            listeners.retain_mut(|client| match client.write_all(&bytes) {
                Ok(()) => true,
                Err(e) if e.kind() == ErrorKind::Interrupted => true,
                Err(_) => false,
            });
        }

        let _ = std::fs::remove_file(&self.socket);
    }
}
