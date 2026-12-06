//! Keeps a consumer's timestamps going forward when its source reconnects
//! and starts its own over.

use crate::media::Frame;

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
}
