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
    video_clock: Option<VideoClock>,
}

struct VideoClock {
    next_dts: i64,
    anchor: i64,
    span: i64,
    frames: i64,
    step: i64,
    min_step: i64,
    pending_step: Option<i64>,
}

impl VideoClock {
    fn new(time: i64, step: u32, clock_rate: u32) -> Self {
        let min_step = i64::from(clock_rate / 240).max(1);
        Self {
            next_dts: time,
            anchor: time,
            span: 0,
            frames: 0,
            step: i64::from(step).max(min_step),
            min_step,
            pending_step: None,
        }
    }

    fn observe_step(&mut self, ticks: i64) {
        let pending = self.pending_step.take();
        if ticks < self.min_step {
            return;
        }

        // A large rate change needs two consistent groups to rule out packet loss.
        if (ticks - self.step).abs() <= self.step / 4
            || pending.is_some_and(|prev| (ticks - prev).abs() <= prev / 8)
        {
            self.step = ticks;
        } else {
            self.pending_step = Some(ticks);
        }
    }

    fn sample(&mut self, time: i64, cts: i64) -> (i64, u32, i32) {
        let mut dts = self.next_dts;
        let mut duration = self.step;
        if cts == 0 && self.frames > 0 {
            self.observe_step(self.span / self.frames);
            let drift = self.anchor + self.step - dts;
            // Leave room for the previous group's B-frame count across a gap.
            let restart = time - (self.frames - 1) * self.step;
            if restart - dts > 4 * self.step {
                dts = restart;
                duration = self.step;
            } else {
                duration = (self.step + drift)
                    .clamp(self.min_step.max((self.step + 1) / 2), self.step * 2);
            }
            self.span = time - self.anchor;
            self.anchor = time;
            self.frames = 0;
        }
        self.frames += 1;
        self.next_dts = dts + duration;
        let offset = (time + cts - dts).clamp(i32::MIN as i64, i32::MAX as i64);
        (dts, duration as u32, offset as i32)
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
                    t.video
                        .as_ref()
                        .and_then(|v| v.frame_rate())
                        .and_then(|(n, d)| {
                            (u64::from(t.clock_rate) * u64::from(n)).checked_div(u64::from(d))
                        })
                        .and_then(|ticks| u32::try_from(ticks).ok())
                        .filter(|&ticks| ticks > 0 && ticks <= t.clock_rate)
                        .unwrap_or(t.clock_rate / 25)
                } else {
                    1024
                },
                samples: 0,
                video_clock: None,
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
        let (dts, duration, cts) = if frame.kind == Kind::Video {
            state
                .video_clock
                .get_or_insert_with(|| {
                    VideoClock::new(time, state.last_duration, frame.track().clock_rate)
                })
                .sample(time, frame.cts)
        } else {
            if let Some(last) = state.last_time
                && time > last
            {
                state.last_duration = (time - last) as u32;
            }
            state.last_time = Some(time);
            (time, state.last_duration, 0)
        };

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
                time: dts.max(0) as u64,
                duration,
                cts,
                key: frame.key,
                data,
            },
        ))
    }

    pub fn lagged(&mut self) {
        for track in &mut self.tracks {
            track.video_clock = None;
        }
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
    fn dropped_frame_does_not_change_the_rate() {
        let mut clock = VideoClock::new(0, 3000, 90_000);
        for time in [0, 3000, 6000, 12000, 15000, 18000] {
            let (dts, duration, offset) = clock.sample(time, 0);
            assert_eq!(clock.step, 3000);
            assert_eq!(dts + i64::from(offset), time);
            assert!(dts <= time && duration <= 6000);
        }
        assert_eq!(clock.next_dts, 21000);
    }

    #[test]
    fn stall_restarts_decode_time_without_stretching_frames() {
        let mut clock = VideoClock::new(0, 3000, 90_000);
        for time in [0, 3000, 6000, 186000, 189000, 192000] {
            assert_eq!(clock.sample(time, 0), (time, 3000, 0));
        }
    }

    #[test]
    fn b_frames_keep_their_offsets_after_a_stall() {
        let mut clock = VideoClock::new(0, 3000, 90_000);
        let mut sanitizer = crate::timeline::PtsSanitizer::reordering(90_000);
        for (pts, expected_dts) in [
            (0, 0),
            (9000, 3000),
            (3000, 6000),
            (6000, 9000),
            (189000, 183000),
            (183000, 186000),
            (186000, 189000),
            (198000, 192000),
            (192000, 195000),
            (195000, 198000),
        ] {
            let (time, cts) = sanitizer.sanitize_reordered(pts, std::time::Instant::now());
            let (dts, duration, offset) = clock.sample(time, cts);
            assert_eq!(dts, expected_dts);
            assert_eq!(duration, 3000);
            assert_eq!(dts + i64::from(offset), pts);
        }
    }

    #[test]
    fn clamped_glitch_does_not_collapse_frame_duration() {
        let mut clock = VideoClock::new(0, 3000, 90_000);
        let mut sanitizer = crate::timeline::PtsSanitizer::reordering(90_000);
        for pts in [0, 3000, 6000, 5990, 9000, 12000, 15000] {
            let (time, cts) = sanitizer.sanitize_reordered(pts, std::time::Instant::now());
            let (_, duration, _) = clock.sample(time, cts);
            assert!(clock.step.abs_diff(3000) <= 1);
            assert!(duration >= 1500);
        }
        assert_eq!(clock.next_dts, 18000);
    }

    #[test]
    fn sustained_rate_changes_in_both_directions() {
        let mut clock = VideoClock::new(0, 3000, 90_000);
        let mut time = 0;
        clock.sample(time, 0);
        for step in [3000, 6000, 3000] {
            for _ in 0..10 {
                time += step;
                clock.sample(time, 0);
            }
            assert_eq!(clock.step, step);
            assert_eq!(clock.next_dts, time + step);
        }
    }

    #[test]
    fn decode_clock_recovers_from_an_inaccurate_initial_rate() {
        let mut clock = VideoClock::new(0, 3600, 90_000);
        let mut sanitizer = crate::timeline::PtsSanitizer::reordering(90_000);
        let mut next = 0;
        for pts in [
            0, 9000, 3000, 6000, 18000, 12000, 15000, 27000, 21000, 24000,
        ] {
            let (time, cts) = sanitizer.sanitize_reordered(pts, std::time::Instant::now());
            let (dts, duration, offset) = clock.sample(time, cts);
            assert_eq!(dts, next);
            assert_eq!(dts + i64::from(offset), pts);
            next += i64::from(duration);
        }
        assert_eq!(next, 30000);
    }

    #[test]
    fn live_decode_intervals_are_contiguous_and_preserve_presentation() {
        for raw in [
            [0, 3000, 6000, 9000, 12000, 15000, 18000, 21000],
            [0, 6000, 3000, 12000, 9000, 18000, 15000, 21000],
            [0, 9000, 3000, 6000, 18000, 12000, 15000, 21000],
        ] {
            let mut sanitizer = crate::timeline::PtsSanitizer::reordering(90_000);
            let mut clock = VideoClock::new(0, 3000, 90_000);
            let mut next = 0;
            for pts in raw {
                let (time, cts) = sanitizer.sanitize_reordered(pts, std::time::Instant::now());
                let (dts, duration, offset) = clock.sample(time, cts);
                assert_eq!(dts, next);
                assert_eq!(dts + i64::from(offset), pts);
                assert_eq!(duration, 3000);
                next += i64::from(duration);
            }
        }
    }
}
