//! Frigate's per camera tracker: motion detection, region selection,
//! detection and object tracking, ported from frigate/video/detect.py and the
//! modules it used, so it runs next to the model with no round trip.

pub mod camera;
pub mod contours;
pub mod estimator;
pub mod histogram;
pub mod image;
pub mod motion;
pub mod norfair;
pub mod numeric;
pub mod objects;
pub mod ptz;
pub mod regions;
pub mod stationary;
pub mod tensor;

use serde::{Deserialize, Serialize};

/// A box as (x1, y1, x2, y2) pixels.
pub type BoxI = [i64; 4];

/// A mask as run lengths, starting with a run of unset pixels.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(transparent)]
pub struct Mask(pub Vec<usize>);

impl Mask {
    /// The mask as one flag per pixel. Pixels past the runs are unset.
    pub fn decode(&self, len: usize) -> Vec<bool> {
        let mut out = Vec::with_capacity(len);
        let mut set = false;

        for &run in &self.0 {
            let n = run.min(len - out.len());
            out.extend(std::iter::repeat_n(set, n));
            set = !set;
        }

        out.resize(len, false);
        out
    }

    /// The run lengths of a mask.
    pub fn encode(flags: &[bool]) -> Self {
        let mut runs = Vec::new();
        let mut current = false;
        let mut count = 0;

        for &f in flags {
            if f == current {
                count += 1;
            } else {
                runs.push(count);
                current = f;
                count = 1;
            }
        }

        runs.push(count);
        Self(runs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masks_round_trip() {
        let flags = [false, true, true, false, true];
        let mask = Mask::encode(&flags);
        assert_eq!(mask.0, vec![1, 2, 1, 1]);
        assert_eq!(mask.decode(5), flags);
        assert_eq!(Mask(vec![]).decode(2), vec![false, false]);
    }
}
