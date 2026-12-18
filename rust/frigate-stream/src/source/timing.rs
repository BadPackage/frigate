//! Passive timing for one native RTSP session. Neither the camera's clock
//! nor its nominal RTP frequency is trustworthy enough to pace playback.

use std::time::{Duration, Instant};

use crate::stats::IngestSnapshot;

/// How much later than at the start of the session the camera may send its
/// pictures, by its own sender reports, before the session is replaced. The
/// start is the median of the first steady reports, and ratchets down if a
/// cached startup GOP drains after the baseline was set.
const MAX_LEAD_GROWTH: f64 = 0.8;
const BASELINE_SETTLE_MS: u64 = 2_000;
const BASELINE_REPORTS: usize = 3;
const LAGGING_REPORTS: u32 = 2;
const IMPROVING_REPORTS: usize = 3;
const BASELINE_IMPROVE_MARGIN: f64 = 0.1;
const MIN_SESSION_MS: u64 = 20_000;

#[derive(Default)]
pub(super) struct Timing {
    first: Option<(Instant, f64, f64)>,
    last: Option<(Instant, f64)>,
    first_report: Option<(Instant, u64)>,
    leads: Vec<f64>,
    lower_leads: Vec<f64>,
    baseline: Option<f64>,
    growth: f64,
    lagging_reports: u32,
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
            let lead = rtp - last - received.duration_since(end).as_secs_f64();
            s.report_lead_ms = Some(millis(lead));
            match self.baseline {
                Some(baseline) => {
                    if lead < baseline - BASELINE_IMPROVE_MARGIN {
                        self.lower_leads.push(lead);
                        if self.lower_leads.len() >= IMPROVING_REPORTS {
                            self.lower_leads.sort_by(f64::total_cmp);
                            self.baseline = Some(self.lower_leads[self.lower_leads.len() / 2]);
                            self.lower_leads.clear();
                        }
                    } else {
                        self.lower_leads.clear();
                    }

                    let active_baseline = self.baseline.unwrap_or(baseline);
                    self.growth = lead - active_baseline;
                    if self.growth > MAX_LEAD_GROWTH {
                        self.lagging_reports += 1;
                    } else {
                        self.lagging_reports = 0;
                    }
                }
                None if s.elapsed_ms >= BASELINE_SETTLE_MS => {
                    self.leads.push(lead);
                    if self.leads.len() == BASELINE_REPORTS {
                        self.leads.sort_by(f64::total_cmp);
                        self.baseline = Some(self.leads[BASELINE_REPORTS / 2]);
                    }
                }
                None => {}
            }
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

    /// Seconds the camera has fallen behind its own clock since the session
    /// started, once enough reports agree. Such a camera queues pictures for
    /// this connection and sends them no faster than it makes new ones, so
    /// the delay never shrinks until the connection is replaced.
    pub(super) fn behind(&self) -> Option<f64> {
        (self.lagging_reports >= LAGGING_REPORTS && self.stats.elapsed_ms >= MIN_SESSION_MS)
            .then_some(self.growth)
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

    /// Reports every 10 s on a camera whose reports lead its pictures by
    /// `lead(t)` and whose pictures are on time.
    fn session(lead: impl Fn(u32) -> f64, reports: u32) -> Timing {
        let start = Instant::now();
        let mut timing = Timing::default();
        for i in 0..reports {
            let t = f64::from(i) * 10.0;
            let at = start + Duration::from_secs_f64(t);
            timing.video(at, at, at, t, t);
            timing.report(at, t + lead(i), (100 + u64::from(i) * 10) << 32);
        }
        timing
    }

    #[test]
    fn a_camera_queueing_pictures_is_behind() {
        // Report 0 is at t=0s (skipped by settle window). Reports 1..=3 establish
        // baseline 0.2s. Report 4 has growth 1.0s (1st lagging), report 5 has
        // growth 2.0s (2nd lagging) at t=50s >= MIN_SESSION_MS.
        let late = |i: u32| if i < 4 { 0.2 } else { 0.2 + f64::from(i - 3) };
        assert_eq!(session(late, 5).behind(), None);
        let behind = session(late, 6).behind().unwrap();
        assert!((behind - 2.0).abs() < 1e-9, "{behind}");
    }

    #[test]
    fn startup_gop_burst_does_not_mask_later_delay() {
        // Reports 1..=3 see a 2.0 s startup burst, then reports 4..=6 settle to
        // 0.1 s (ratcheting baseline down to 0.1 s). Reports 7..=8 lag at 1.2 s
        // (+1.1 s over settled baseline), which must trigger even though 1.2 s
        // is below the initial 2.0 s burst.
        let burst_then_lag = |i: u32| match i {
            0..=3 => 2.0,
            4..=6 => 0.1,
            _ => 1.2,
        };
        assert_eq!(session(burst_then_lag, 8).behind(), None);
        let behind = session(burst_then_lag, 9).behind().unwrap();
        assert!((behind - 1.1).abs() < 1e-9, "{behind}");
    }

    #[test]
    fn odd_reports_and_steady_offsets_are_not_behind() {
        // An odd first report, then steady video 3 s behind the reports.
        let odd_first = |i: u32| if i == 0 { -5.0 } else { 3.0 };
        assert_eq!(session(odd_first, 100).behind(), None);
        // One odd report later on.
        let odd_later = |i: u32| if i == 20 { 9.0 } else { 0.1 };
        assert_eq!(session(odd_later, 100).behind(), None);
        // One odd low report does not pull the baseline down.
        let odd_low = |i: u32| if i == 20 { -5.0 } else { 0.1 };
        assert_eq!(session(odd_low, 100).behind(), None);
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
