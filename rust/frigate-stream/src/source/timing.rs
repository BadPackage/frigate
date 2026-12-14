//! Passive timing for one native RTSP session. Neither the camera's clock
//! nor its nominal RTP frequency is trustworthy enough to pace playback.

use std::time::{Duration, Instant};

use crate::stats::IngestSnapshot;

#[derive(Default)]
pub(super) struct Timing {
    first: Option<(Instant, f64, f64)>,
    last: Option<(Instant, f64)>,
    first_report: Option<(Instant, u64)>,
    next_update: Option<Instant>,
    stats: IngestSnapshot,
}

fn millis(seconds: f64) -> i64 {
    (seconds * 1000.0).round() as i64
}

impl Timing {
    pub(super) fn video(
        &mut self,
        start: Instant,
        end: Instant,
        ready: Instant,
        rtp: f64,
        pts: f64,
    ) {
        let (origin, raw, sanitized) = *self.first.get_or_insert((end, rtp, pts));
        let elapsed = end.duration_since(origin);
        let s = &mut self.stats;
        s.elapsed_ms = elapsed.as_millis() as u64;
        s.rtp_drift_ms = millis(elapsed.as_secs_f64() - (rtp - raw));
        s.pts_drift_ms = millis(elapsed.as_secs_f64() - (pts - sanitized));
        if let Some((prev, _)) = self.last.replace((end, rtp)) {
            s.max_video_gap_ms = s
                .max_video_gap_ms
                .max(end.duration_since(prev).as_millis() as u64);
        }
        s.max_assembly_ms = s
            .max_assembly_ms
            .max(end.duration_since(start).as_millis() as u64);
        s.max_demux_ms = s
            .max_demux_ms
            .max(ready.duration_since(end).as_millis() as u64);
    }

    pub(super) fn report(&mut self, received: Instant, rtp: f64, ntp: u64) {
        let s = &mut self.stats;
        s.reports += 1;
        // Compare the report with the last picture at the same local instant.
        // A growing lead can reveal video queued ahead of the RTSP client.
        if let Some((end, last)) = self.last {
            s.report_lead_ms = Some(millis(
                rtp - last - received.duration_since(end).as_secs_f64(),
            ));
        }
        if ntp != 0 {
            let (origin, first) = *self.first_report.get_or_insert((received, ntp));
            // NTP is unsigned 32.32 and rolls over in 2036.
            let sender_elapsed = ntp.wrapping_sub(first) as i64 as f64 / 4294967296.0;
            s.report_drift_ms = Some(millis(
                received.duration_since(origin).as_secs_f64() - sender_elapsed,
            ));
        }
    }

    pub(super) fn published(
        &mut self,
        session: u64,
        ready: Instant,
        now: Instant,
    ) -> Option<IngestSnapshot> {
        let s = &mut self.stats;
        s.max_processing_ms = s
            .max_processing_ms
            .max(now.duration_since(ready).as_millis() as u64);
        if self.first.is_none() || self.next_update.is_some_and(|next| now < next) {
            return None;
        }
        self.next_update = Some(now + Duration::from_secs(1));
        s.session = session;
        Some(*s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slow_video_and_late_delivery_have_different_sender_reports() {
        let start = Instant::now();
        let later = start + Duration::from_secs(3600);
        let mut timing = Timing::default();
        timing.video(start, start, start, 0.0, 0.0);
        timing.report(start, 0.0, 100 << 32);
        timing.video(later, later, later, 3597.0, 3597.0);
        // Both video and reports spent three extra seconds in transit.
        timing.report(later, 3597.0, 3697 << 32);
        assert_eq!(timing.stats.rtp_drift_ms, 3000);
        assert_eq!(timing.stats.pts_drift_ms, 3000);
        assert_eq!(timing.stats.report_drift_ms, Some(3000));
        assert_eq!(timing.stats.report_lead_ms, Some(0));

        // If only video fell behind, a current report leads the video.
        timing.report(later, 3600.0, 3700 << 32);
        assert_eq!(timing.stats.report_drift_ms, Some(0));
        assert_eq!(timing.stats.report_lead_ms, Some(3000));
    }

    #[test]
    fn local_stalls_are_separate_from_media_drift() {
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let mut timing = Timing::default();
        timing.video(start, start, start, 1.0, 1.0);
        let first = timing.published(42, start, start).unwrap();
        assert_eq!(first.report_drift_ms, None);
        assert_eq!(first.report_lead_ms, None);
        assert!(timing.published(42, at(10), at(210)).is_none());
        timing.video(at(990), at(1000), at(1060), 22.0, 2.0);
        let snapshot = timing.published(42, at(1060), at(1061)).unwrap();
        assert_eq!(snapshot.session, 42);
        assert_eq!(snapshot.max_processing_ms, 200);
        assert_eq!(snapshot.max_video_gap_ms, 1000);
        assert_eq!(snapshot.max_assembly_ms, 10);
        assert_eq!(snapshot.max_demux_ms, 60);
        assert_eq!(snapshot.rtp_drift_ms, -20000);
        assert_eq!(snapshot.pts_drift_ms, 0);
    }
}
