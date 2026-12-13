//! Fragmented MP4 for live viewers: MSE over WebSocket and stream.mp4.
//!
//! Every frame goes out as its own fragment the moment it arrives, so the
//! browser buffers as little as it wants to.

use std::sync::Arc;

use crate::flac;
use crate::media::{Codec, Frame, Kind, Track, Tracks};
use crate::mp4::{self, Sample};
use crate::timeline::Timeline;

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
    samples: u64,
    /// With B-frames, each frame gets the time between two anchors shared
    /// over the frames decoded after the later one: (before, last, frames).
    anchors: Option<(Option<i64>, i64, u32)>,
    reordered: bool,
}

impl TrackState {
    fn reordered_duration(&mut self, time: i64, cts: i64) -> u32 {
        if cts == 0 {
            if let Some((Some(before), last, frames)) = self.anchors
                && frames > 0
                && last > before
            {
                self.last_duration = ((last - before) / i64::from(frames)).max(1) as u32;
            }

            self.anchors = Some((self.anchors.map(|(_, last, _)| last), time, 0));
        }

        if let Some((_, _, frames)) = &mut self.anchors {
            *frames += 1;
        }

        self.last_duration
    }
}

pub struct Fmp4 {
    tracks: Vec<TrackState>,
    video_config: Option<Vec<u8>>,
    sequence: u32,
    need_key: bool,
}

pub enum Push {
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
                anchors: None,
                reordered: false,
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
        state.reordered |= frame.cts != 0;
        let duration = if state.reordered {
            state.reordered_duration(time, frame.cts)
        } else {
            match state.last_time {
                Some(last) if time > last => (time - last) as u32,
                _ => state.last_duration,
            }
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
                cts: frame.cts.clamp(i32::MIN as i64, i32::MAX as i64) as i32,
                key: frame.key,
                data,
            },
        ))
    }

    pub fn lagged(&mut self) {
        self.need_key = self.tracks.iter().any(|t| t.kind == Kind::Video);
    }
}

fn video_config(track: &Track) -> Option<Vec<u8>> {
    track.video.as_ref().map(|v| v.extra_data().to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn b_frames_share_out_the_time_between_anchors() {
        let mut state = TrackState {
            id: 1,
            kind: Kind::Video,
            codec: Codec::H264,
            timeline: Timeline::new(90_000),
            last_time: None,
            last_duration: 3600,
            samples: 0,
            anchors: None,
            reordered: true,
        };
        // decode order I P B B P B B I, as the sanitizer gives them
        let frames = [
            (0, 0),
            (9000, 0),
            (9001, -6001),
            (9002, -3002),
            (18000, 0),
            (18001, -6001),
            (18002, -3002),
            (21000, 0),
        ];
        let durations: Vec<u32> = frames
            .iter()
            .map(|(time, cts)| state.reordered_duration(*time, *cts))
            .collect();

        assert_eq!(&durations[..4], &[3600; 4]);
        assert_eq!(&durations[4..], &[3000; 4]);
    }
}
