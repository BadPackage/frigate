//! Camera motion of an autotracking PTZ: the coordinate transforms the
//! tracker follows objects through while the camera moves.

/// A transform between the current frame's coordinates (relative) and the
/// coordinates of the frame the motion estimator started from (absolute),
/// as norfair's `TranslationTransformation` and `HomographyTransformation`.
#[derive(Clone, Debug, PartialEq)]
pub enum Transform {
    Translation([f64; 2]),
    Homography {
        matrix: [[f64; 3]; 3],
        inverse: [[f64; 3]; 3],
    },
}

/// Map points (x, y pairs) through a homography.
fn project(m: &[[f64; 3]; 3], points: [f64; 4]) -> [f64; 4] {
    let mut out = [0.0; 4];

    for p in 0..2 {
        let (x, y) = (points[2 * p], points[2 * p + 1]);
        let tx = x * m[0][0] + y * m[0][1] + m[0][2];
        let ty = x * m[1][0] + y * m[1][1] + m[1][2];
        let mut tw = x * m[2][0] + y * m[2][1] + m[2][2];

        if tw == 0.0 {
            tw = 0.0000001;
        }

        out[2 * p] = tx / tw;
        out[2 * p + 1] = ty / tw;
    }

    out
}

/// The inverse of a 3x3 matrix, or None if it is singular.
pub fn invert(m: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c =
        |r0: usize, r1: usize, c0: usize, c1: usize| m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0];
    let det = m[0][0] * c(1, 2, 1, 2) - m[0][1] * c(1, 2, 0, 2) + m[0][2] * c(1, 2, 0, 1);

    if det == 0.0 || !det.is_finite() {
        return None;
    }

    let inv = 1.0 / det;
    Some([
        [
            c(1, 2, 1, 2) * inv,
            -c(0, 2, 1, 2) * inv,
            c(0, 1, 1, 2) * inv,
        ],
        [
            -c(1, 2, 0, 2) * inv,
            c(0, 2, 0, 2) * inv,
            -c(0, 1, 0, 2) * inv,
        ],
        [
            c(1, 2, 0, 1) * inv,
            -c(0, 2, 0, 1) * inv,
            c(0, 1, 0, 1) * inv,
        ],
    ])
}

impl Transform {
    pub fn homography(matrix: [[f64; 3]; 3]) -> Option<Self> {
        Some(Self::Homography {
            matrix,
            inverse: invert(&matrix)?,
        })
    }

    pub fn abs_to_rel(&self, points: [f64; 4]) -> [f64; 4] {
        match self {
            Self::Translation(v) => [
                points[0] + v[0],
                points[1] + v[1],
                points[2] + v[0],
                points[3] + v[1],
            ],
            Self::Homography { matrix, .. } => project(matrix, points),
        }
    }

    pub fn rel_to_abs(&self, points: [f64; 4]) -> [f64; 4] {
        match self {
            Self::Translation(v) => [
                points[0] - v[0],
                points[1] - v[1],
                points[2] - v[0],
                points[3] - v[1],
            ],
            Self::Homography { inverse, .. } => project(inverse, points),
        }
    }

    /// Whether every value is finite. A near singular homography can make
    /// inf or nan, which would poison every later estimate.
    pub fn is_finite(&self) -> bool {
        match self {
            Self::Translation(v) => v.iter().all(|x| x.is_finite()),
            Self::Homography { matrix, inverse } => matrix
                .iter()
                .chain(inverse)
                .flatten()
                .all(|x| x.is_finite()),
        }
    }
}

/// `ptz_moving_at_frame_time`: whether the PTZ moved at a frame time. The
/// start time is 0 until autotracking first moves the camera.
pub fn moving_at(frame_time: f64, start_time: f64, stop_time: f64) -> bool {
    (start_time != 0.0 && frame_time > start_time)
        && (stop_time == 0.0 || (start_time <= frame_time && frame_time <= stop_time))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transforms_round_trip() {
        let t = Transform::Translation([3.0, -2.0]);
        let p = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(t.rel_to_abs(t.abs_to_rel(p)), p);

        let h =
            Transform::homography([[1.1, 0.0, 5.0], [0.0, 1.1, -3.0], [0.0, 0.0, 1.0]]).unwrap();
        let back = h.rel_to_abs(h.abs_to_rel(p));

        for (a, b) in back.iter().zip(p) {
            assert!((a - b).abs() < 1e-9);
        }
    }

    #[test]
    fn moving_needs_a_start() {
        assert!(!moving_at(5.0, 0.0, 0.0));
        assert!(moving_at(5.0, 4.0, 0.0));
        assert!(!moving_at(5.0, 4.0, 4.5));
    }
}
