//! Keeps a consumer's timestamps going forward when its source reconnects
//! and starts its own over, and sanitizes per-track source timestamps.

use std::time::Instant;

use crate::media::Frame;

/// Maximum normal timestamp step between consecutive frames before rebasing.
const MAX_PTS_JUMP_SECS: i64 = 10;

/// Consecutive clamped frames far behind the output clock before treating a
/// mid-sized backward shift as a permanent clock reset and rebasing.
const PERSISTENT_BACKWARD_CLAMPS: u32 = 5;

/// Sanitizes one track's RTP timestamps into a strictly monotonic timeline.
///
/// Small backward ticks or duplicate timestamps are clamped forward by one
/// tick without changing the track's offset, so subsequent normal frames
/// rejoin the camera's clock without accumulating drift. Large jumps (over
/// 10 seconds forward or backward) smoothly rebase the offset using elapsed
/// monotonic wall time so MP4 and MSE never see multi-hour duration spikes.
pub struct PtsSanitizer {
    clock_rate: u32,
    max_jump: i64,
    offset: i128,
    last_out: Option<i64>,
    last_time: Option<Instant>,
    clamped_streak: u32,
}

impl PtsSanitizer {
    pub fn new(clock_rate: u32) -> Self {
        let clock_rate = clock_rate.max(1);
        Self {
            clock_rate,
            max_jump: MAX_PTS_JUMP_SECS * clock_rate as i64,
            offset: 0,
            last_out: None,
            last_time: None,
            clamped_streak: 0,
        }
    }

    /// Maps `raw_pts` onto a strictly monotonic timeline for this track.
    pub fn sanitize(&mut self, raw_pts: i64, now: Instant) -> i64 {
        let Some(last_out) = self.last_out else {
            self.last_out = Some(raw_pts);
            self.last_time = Some(now);
            return raw_pts;
        };

        let mapped = i128::from(raw_pts) + self.offset;
        let delta = mapped - i128::from(last_out);
        let max_jump = i128::from(self.max_jump);

        let out = if delta > 0 && delta <= max_jump {
            self.clamped_streak = 0;
            mapped.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
        } else if delta <= 0 && delta >= -max_jump {
            self.clamped_streak += 1;
            if self.clamped_streak >= PERSISTENT_BACKWARD_CLAMPS
                && -delta > i128::from(self.clock_rate)
            {
                self.rebase(raw_pts, last_out, now)
            } else {
                last_out.saturating_add(1)
            }
        } else {
            self.rebase(raw_pts, last_out, now)
        };

        self.last_out = Some(out);
        self.last_time = Some(now);
        out
    }

    fn rebase(&mut self, raw_pts: i64, last_out: i64, now: Instant) -> i64 {
        self.clamped_streak = 0;
        let elapsed = self
            .last_time
            .map(|prev| now.saturating_duration_since(prev))
            .unwrap_or_default();
        let wall_ticks = (elapsed.as_secs_f64() * self.clock_rate as f64).round() as i64;
        let step = wall_ticks.clamp(1, self.max_jump);
        let out = last_out.saturating_add(step);
        self.offset = i128::from(out) - i128::from(raw_pts);
        out
    }
}

pub struct Timeline {
    session: u64,
    offset: i64,
    last: Option<i64>,
    /// Gap left between the last frame of one session and the first of the
    /// next, about one video frame.
    step: i64,
}

impl Timeline {
    pub fn new(clock_rate: u32) -> Self {
        Self {
            session: 0,
            offset: 0,
            last: None,
            step: (clock_rate / 30).max(1) as i64,
        }
    }

    /// The frame's time on this consumer's clock.
    pub fn map(&mut self, frame: &Frame) -> i64 {
        if frame.tracks.session != self.session {
            self.offset = match self.last {
                Some(last) => last + self.step - frame.pts,
                None => -frame.pts,
            };
            self.session = frame.tracks.session;
        }

        let time = frame.pts + self.offset;
        self.last = Some(time);
        time
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use super::*;
    use crate::media::{Kind, Tracks};

    fn frame(session: u64, pts: i64) -> Frame {
        Frame {
            tracks: Arc::new(Tracks {
                session,
                video: None,
                audio: None,
            }),
            kind: Kind::Video,
            pts,
            key: true,
            data: Default::default(),
            wall: 0.0,
        }
    }

    #[test]
    fn time_starts_at_zero_and_continues_over_reconnects() {
        let mut timeline = Timeline::new(90000);

        assert_eq!(timeline.map(&frame(1, 500)), 0);
        assert_eq!(timeline.map(&frame(1, 3500)), 3000);
        assert_eq!(timeline.map(&frame(2, 100)), 6000);
        assert_eq!(timeline.map(&frame(2, 3100)), 9000);
    }

    #[test]
    fn sanitizer_preserves_normal_monotonic_frames() {
        let mut sanitizer = PtsSanitizer::new(90_000);
        let t0 = Instant::now();

        assert_eq!(sanitizer.sanitize(1000, t0), 1000);
        assert_eq!(
            sanitizer.sanitize(4000, t0 + Duration::from_millis(33)),
            4000
        );
        assert_eq!(
            sanitizer.sanitize(7000, t0 + Duration::from_millis(66)),
            7000
        );
        assert_eq!(
            sanitizer.sanitize(10_000, t0 + Duration::from_millis(100)),
            10_000
        );
    }

    #[test]
    fn sanitizer_clamps_small_backward_glitch_and_rejoins_clock() {
        let mut sanitizer = PtsSanitizer::new(90_000);
        let t0 = Instant::now();

        assert_eq!(sanitizer.sanitize(0, t0), 0);
        assert_eq!(
            sanitizer.sanitize(3000, t0 + Duration::from_millis(33)),
            3000
        );
        assert_eq!(
            sanitizer.sanitize(6000, t0 + Duration::from_millis(66)),
            6000
        );
        // Small backward tick (for example, Reolink B-frame/RTP jitter)
        assert_eq!(
            sanitizer.sanitize(4500, t0 + Duration::from_millis(100)),
            6001
        );
        // Duplicate timestamp also advances monotonically
        assert_eq!(
            sanitizer.sanitize(6001, t0 + Duration::from_millis(110)),
            6002
        );
        // Normal frame rejoins the original camera clock with zero drift
        assert_eq!(
            sanitizer.sanitize(9000, t0 + Duration::from_millis(133)),
            9000
        );
    }

    #[test]
    fn sanitizer_rebases_large_forward_jump_using_wall_elapsed() {
        let mut sanitizer = PtsSanitizer::new(90_000);
        let t0 = Instant::now();

        assert_eq!(sanitizer.sanitize(0, t0), 0);
        assert_eq!(
            sanitizer.sanitize(3000, t0 + Duration::from_millis(33)),
            3000
        );

        // Camera clock jumps forward by 1 hour after 40 ms of wall time (3600 ticks)
        let jumped_raw = 3000 + 3600 * 90_000;
        let out = sanitizer.sanitize(jumped_raw, t0 + Duration::from_millis(73));
        assert_eq!(out, 3000 + 3600);

        // Subsequent frames continue smoothly from the rebased offset
        let next = sanitizer.sanitize(jumped_raw + 3000, t0 + Duration::from_millis(106));
        assert_eq!(next, out + 3000);
    }

    #[test]
    fn sanitizer_rebases_large_backward_jump_using_wall_elapsed() {
        let mut sanitizer = PtsSanitizer::new(90_000);
        let t0 = Instant::now();

        let start = 10_000_000;
        assert_eq!(sanitizer.sanitize(start, t0), start);
        assert_eq!(
            sanitizer.sanitize(start + 3000, t0 + Duration::from_millis(33)),
            start + 3000
        );

        // Camera resets RTP timestamp to 0 (> 10 s backward) after 50 ms (4500 ticks)
        let out = sanitizer.sanitize(0, t0 + Duration::from_millis(83));
        assert_eq!(out, start + 3000 + 4500);

        // Subsequent frames advance monotonically from the new offset
        let next = sanitizer.sanitize(3000, t0 + Duration::from_millis(116));
        assert_eq!(next, out + 3000);
    }

    #[test]
    fn sanitizer_rebases_persistent_mid_sized_backward_reset() {
        let mut sanitizer = PtsSanitizer::new(90_000);
        let t0 = Instant::now();

        // Stream ran for 3 seconds then reset to 0 (< 10 s, > 1 s backward)
        assert_eq!(sanitizer.sanitize(0, t0), 0);
        assert_eq!(
            sanitizer.sanitize(270_000, t0 + Duration::from_secs(3)),
            270_000
        );

        let mut prev = 270_000;
        for i in 0..10u64 {
            let t = t0 + Duration::from_secs(3) + Duration::from_millis(33 * (i + 1));
            let out = sanitizer.sanitize(i as i64 * 3000, t);
            assert!(out > prev, "frame {i} went backward: {out} <= {prev}");
            prev = out;
        }

        // After rebasing, frame spacing should be back to 3000 ticks
        let t_next = t0 + Duration::from_secs(3) + Duration::from_millis(33 * 11);
        let next = sanitizer.sanitize(10 * 3000, t_next);
        assert_eq!(next - prev, 3000);
    }
}
