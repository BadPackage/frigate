//! Fragmented MP4 for live viewers: MSE over WebSocket and stream.mp4.
//!
//! Every frame goes out as its own fragment the moment it arrives, so the
//! browser buffers as little as it wants to.

use std::sync::Arc;

use crate::flac;
use crate::media::{Codec, Frame, Kind, Track, Tracks};
use crate::mp4::{self, Sample};
use crate::timeline::Timeline;

/// The codecs a browser said it plays, as MSE codec strings.
pub struct Supported(Vec<String>);

impl Supported {
    pub fn parse(list: &str) -> Self {
        Self(
            list.split(',')
                .map(|c| c.trim().to_ascii_lowercase())
                .collect(),
        )
    }

    pub fn all() -> Self {
        Self::parse("avc1,hvc1,mp4a.40.2,opus,flac")
    }

    pub fn plays(&self, codec: Codec) -> bool {
        let has = |prefix: &str| self.0.iter().any(|c| c.starts_with(prefix));

        match codec {
            Codec::H264 => has("avc1"),
            Codec::H265 => has("hvc1") || has("hev1"),
            Codec::Aac => has("mp4a.40"),
            Codec::Opus => has("opus"),
            Codec::Pcma | Codec::Pcmu => has("flac"),
        }
    }
}

struct TrackState {
    id: u32,
    kind: Kind,
    codec: Codec,
    timeline: Timeline,
    last_time: Option<i64>,
    last_duration: u32,
    /// Samples written, for FLAC frame numbers.
    samples: u64,
}

pub struct Fmp4 {
    tracks: Vec<TrackState>,
    /// The video parameters the init segment described.
    video_config: Option<Vec<u8>>,
    sequence: u32,
    need_key: bool,
}

pub enum Push {
    /// Nothing to send for this frame.
    Skip,
    Fragment(Vec<u8>),
    /// The source changed codecs or video parameters; the viewer needs a new
    /// init segment, so it should reconnect.
    Restart,
}

impl Fmp4 {
    /// The muxer, its init segment and the MSE type, for the tracks the
    /// viewer plays. None when it plays none of them.
    pub fn new(tracks: &Arc<Tracks>, supported: &Supported) -> Option<(Self, Vec<u8>, String)> {
        let chosen: Vec<&Track> = [tracks.video.as_ref(), tracks.audio.as_ref()]
            .into_iter()
            .flatten()
            .filter(|t| supported.plays(t.codec))
            .collect();

        if chosen.is_empty() {
            return None;
        }

        let init = mp4::init_segment(&chosen)?;
        let codecs: Vec<String> = chosen.iter().filter_map(|t| t.rfc6381()).collect();
        let mime = format!("video/mp4; codecs=\"{}\"", codecs.join(","));
        let states = chosen
            .iter()
            .enumerate()
            .map(|(i, t)| TrackState {
                id: i as u32 + 1,
                kind: if t.codec.is_video() {
                    Kind::Video
                } else {
                    Kind::Audio
                },
                codec: t.codec,
                timeline: Timeline::new(t.clock_rate),
                last_time: None,
                last_duration: if t.codec.is_video() {
                    t.clock_rate / 25
                } else {
                    1024
                },
                samples: 0,
            })
            .collect();
        let has_video = chosen.iter().any(|t| t.codec.is_video());

        Some((
            Self {
                tracks: states,
                video_config: tracks.video.as_ref().and_then(video_config),
                sequence: 0,
                need_key: has_video,
            },
            init,
            mime,
        ))
    }

    pub fn push(&mut self, frame: &Frame) -> Push {
        let Some(state) = self.tracks.iter_mut().find(|t| t.kind == frame.kind) else {
            return Push::Skip;
        };

        if frame.track().codec != state.codec {
            return Push::Restart;
        }

        if frame.kind == Kind::Video {
            if frame.tracks.video.as_ref().and_then(video_config) != self.video_config {
                return Push::Restart;
            }

            if self.need_key {
                if !frame.key {
                    return Push::Skip;
                }

                self.need_key = false;
            }
        } else if self.need_key {
            // audio would start before the video can
            return Push::Skip;
        }

        let time = state.timeline.map(frame);
        let duration = match state.last_time {
            Some(last) if time > last => (time - last) as u32,
            _ => state.last_duration,
        };
        state.last_time = Some(time);
        state.last_duration = duration;

        let flac_frame;
        let data: &[u8] = match state.codec {
            Codec::Pcma | Codec::Pcmu => {
                let decode = if state.codec == Codec::Pcma {
                    flac::alaw_to_linear
                } else {
                    flac::ulaw_to_linear
                };
                let samples: Vec<i16> = frame.data.iter().map(|b| decode(*b)).collect();
                let channels = frame.track().channels.max(1);
                flac_frame = flac::frame(&samples, channels, state.samples);
                state.samples += (samples.len() / channels as usize) as u64;
                &flac_frame
            }
            _ => &frame.data,
        };

        self.sequence += 1;
        Push::Fragment(mp4::fragment(
            self.sequence,
            &Sample {
                track_id: state.id,
                time: time.max(0) as u64,
                duration,
                key: frame.key,
                data,
            },
        ))
    }

    /// Called when the viewer fell behind and lost frames.
    pub fn lagged(&mut self) {
        self.need_key = self.tracks.iter().any(|t| t.kind == Kind::Video);
    }
}

fn video_config(track: &Track) -> Option<Vec<u8>> {
    track.video.as_ref().map(|v| v.extra_data().to_vec())
}
