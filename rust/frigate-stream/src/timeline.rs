use std::time::Instant;

use crate::media::Frame;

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
    reordering: bool,
    /// Reorder tracking on the camera's own (offset) timeline: the last
    /// time, the highest, the highest before it, and the frame interval.
    last_mapped: i64,
    top: i64,
    below: i64,
    step: Option<i64>,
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
            reordering: false,
            last_mapped: 0,
            top: 0,
            below: 0,
            step: None,
        }
    }

    /// For video, which may hold B-frames.
    pub fn reordering(clock_rate: u32) -> Self {
        Self {
            reordering: true,
            ..Self::new(clock_rate)
        }
    }

    pub fn sanitize(&mut self, raw_pts: i64, now: Instant) -> i64 {
        self.sanitize_reordered(raw_pts, now).0
    }

    /// The monotonic time and how far before it the frame is presented
    /// (`cts`, never positive). A B-frame steps back into the gap the
    /// anchor before it jumped over; jitter doesn't, so it is still clamped.
    pub fn sanitize_reordered(&mut self, raw_pts: i64, now: Instant) -> (i64, i64) {
        let Some(last_out) = self.last_out else {
            self.last_out = Some(raw_pts);
            self.last_time = Some(now);
            self.reset_reorder(raw_pts);
            return (raw_pts, 0);
        };

        let mapped = i128::from(raw_pts) + self.offset;
        let delta = mapped - i128::from(last_out);
        let max_jump = i128::from(self.max_jump);
        let mapped = mapped.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
        let mut cts = 0;
        let mut rebased = false;

        let out = if delta > 0 && delta <= max_jump {
            self.clamped_streak = 0;
            mapped
        } else if delta <= 0 && delta >= -max_jump {
            if self.reordered(mapped) {
                let out = last_out.saturating_add(1);
                cts = mapped - out;
                out
            } else {
                self.clamped_streak += 1;
                if self.clamped_streak >= PERSISTENT_BACKWARD_CLAMPS
                    && -delta > i128::from(self.clock_rate)
                {
                    rebased = true;
                    self.rebase(raw_pts, last_out, now)
                } else {
                    last_out.saturating_add(1)
                }
            }
        } else {
            rebased = true;
            self.rebase(raw_pts, last_out, now)
        };

        if rebased {
            self.reset_reorder(out);
        } else {
            self.track_reorder(mapped);
        }

        self.last_out = Some(out);
        self.last_time = Some(now);
        (out, cts)
    }

    fn reordered(&self, mapped: i64) -> bool {
        self.reordering
            && mapped > self.below
            && mapped < self.top
            && self
                .step
                .is_some_and(|step| self.top - self.below >= step * 3 / 2)
    }

    fn track_reorder(&mut self, mapped: i64) {
        let diff = mapped - self.last_mapped;

        // steps shorter than at 240 fps are jitter, not frames
        if diff >= i64::from(self.clock_rate / 240).max(1) {
            self.step = Some(self.step.map_or(diff, |step| step.min(diff)));
        }

        if mapped > self.top {
            self.below = self.top;
            self.top = mapped;
        }

        self.last_mapped = mapped;
    }

    fn reset_reorder(&mut self, at: i64) {
        self.last_mapped = at;
        self.top = at;
        self.below = at;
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
            cts: 0,
            key: true,
            data: Default::default(),
            wall: 0.0,
        }
    }

    #[test]
    fn b_frames_keep_their_presentation_time() {
        let mut sanitizer = PtsSanitizer::reordering(90_000);
        let now = Instant::now();
        // decode order, a 3000 tick frame interval, two B-frames per anchor
        let raw = [
            0, 9000, 3000, 6000, 18000, 12000, 15000, 27000, 21000, 24000,
        ];
        let out: Vec<(i64, i64)> = raw
            .iter()
            .map(|pts| sanitizer.sanitize_reordered(*pts, now))
            .collect();

        for pair in out.windows(2) {
            assert!(pair[1].0 > pair[0].0, "{out:?}");
        }

        // once the frame interval is known, presentation is the camera's
        for (i, (pts, cts)) in out.iter().enumerate().skip(4) {
            assert_eq!(pts + cts, raw[i], "{out:?}");
        }
    }

    #[test]
    fn jitter_is_still_clamped_without_reordering() {
        let mut sanitizer = PtsSanitizer::reordering(90_000);
        let now = Instant::now();
        let raw = [0, 3000, 6000, 5990, 9000, 12000, 11999, 15000];
        let out: Vec<(i64, i64)> = raw
            .iter()
            .map(|pts| sanitizer.sanitize_reordered(*pts, now))
            .collect();

        assert!(out.iter().all(|(_, cts)| *cts == 0), "{out:?}");
        assert_eq!(out[3].0, 6001);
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
        assert_eq!(
            sanitizer.sanitize(4500, t0 + Duration::from_millis(100)),
            6001
        );
        assert_eq!(
            sanitizer.sanitize(6001, t0 + Duration::from_millis(110)),
            6002
        );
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

        let jumped_raw = 3000 + 3600 * 90_000;
        let out = sanitizer.sanitize(jumped_raw, t0 + Duration::from_millis(73));
        assert_eq!(out, 3000 + 3600);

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

        let out = sanitizer.sanitize(0, t0 + Duration::from_millis(83));
        assert_eq!(out, start + 3000 + 4500);

        let next = sanitizer.sanitize(3000, t0 + Duration::from_millis(116));
        assert_eq!(next, out + 3000);
    }

    #[test]
    fn sanitizer_rebases_persistent_mid_sized_backward_reset() {
        let mut sanitizer = PtsSanitizer::new(90_000);
        let t0 = Instant::now();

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

        let t_next = t0 + Duration::from_secs(3) + Duration::from_millis(33 * 11);
        let next = sanitizer.sanitize(10 * 3000, t_next);
        assert_eq!(next - prev, 3000);
    }
}
