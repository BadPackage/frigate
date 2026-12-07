//! norfair's `MotionEstimator` as Frigate's `PtzMotionEstimator` used it:
//! while an autotracking PTZ moves, it follows corners between frames
//! (Shi-Tomasi corners, pyramidal Lucas-Kanade) and turns their moves into a
//! translation, or a RANSAC homography when the camera zooms.
//!
//! OpenCV's implementations can't be matched bit for bit, so this follows
//! the same algorithms and is tested on known camera moves.

use super::ptz::Transform;

/// Most corners the estimator follows, and how far apart they are
/// (the AUTOTRACKING_MOTION_MAX_POINTS and _MIN_DISTANCE Python used).
const MAX_POINTS: usize = 500;
const MIN_DISTANCE: f64 = 20.0;
const QUALITY_LEVEL: f32 = 0.01;
/// The share of points a transform has to explain to keep the reference
/// frame.
const PROPORTION_USED: f64 = 0.9;

/// A float image.
struct Plane {
    w: usize,
    h: usize,
    data: Vec<f32>,
}

impl Plane {
    /// A pixel, reflected at the edges (OpenCV's default border).
    fn at(&self, x: i64, y: i64) -> f32 {
        let reflect = |v: i64, n: usize| -> usize {
            let n = n as i64;

            if n == 1 {
                return 0;
            }

            let period = 2 * (n - 1);
            let m = v.rem_euclid(period);
            (if m >= n { period - m } else { m }) as usize
        };
        self.data[reflect(y, self.h) * self.w + reflect(x, self.w)]
    }

    /// A bilinear sample, clamped at the edges.
    fn sample(&self, x: f32, y: f32) -> f32 {
        let x = x.clamp(0.0, (self.w - 1) as f32);
        let y = y.clamp(0.0, (self.h - 1) as f32);
        let (x0, y0) = (x.floor() as usize, y.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(self.w - 1), (y0 + 1).min(self.h - 1));
        let (fx, fy) = (x - x0 as f32, y - y0 as f32);
        let p = |x: usize, y: usize| self.data[y * self.w + x];
        let top = p(x0, y0) + (p(x1, y0) - p(x0, y0)) * fx;
        let bottom = p(x0, y1) + (p(x1, y1) - p(x0, y1)) * fx;
        top + (bottom - top) * fy
    }

    /// Half the size after a 5 tap Gaussian, as `cv2.pyrDown`.
    fn down(&self) -> Self {
        const K: [f32; 5] = [1.0, 4.0, 6.0, 4.0, 1.0];
        let (w, h) = (self.w.div_ceil(2), self.h.div_ceil(2));
        let mut rows = Plane {
            w: self.w,
            h,
            data: vec![0.0; self.w * h],
        };

        for y in 0..h {
            for x in 0..self.w {
                let acc: f32 = K
                    .iter()
                    .enumerate()
                    .map(|(k, wt)| wt * self.at(x as i64, 2 * y as i64 + k as i64 - 2))
                    .sum();
                rows.data[y * self.w + x] = acc / 16.0;
            }
        }

        let mut out = Plane {
            w,
            h,
            data: vec![0.0; w * h],
        };

        for y in 0..h {
            for x in 0..w {
                let acc: f32 = K
                    .iter()
                    .enumerate()
                    .map(|(k, wt)| wt * rows.at(2 * x as i64 + k as i64 - 2, y as i64))
                    .sum();
                out.data[y * w + x] = acc / 16.0;
            }
        }

        out
    }

    /// Scharr derivatives, scaled to intensity per pixel.
    fn gradients(&self) -> (Plane, Plane) {
        let mut gx = vec![0f32; self.w * self.h];
        let mut gy = vec![0f32; self.w * self.h];

        for y in 0..self.h as i64 {
            for x in 0..self.w as i64 {
                let p = |dx: i64, dy: i64| self.at(x + dx, y + dy);
                let dx = 3.0 * (p(1, -1) - p(-1, -1))
                    + 10.0 * (p(1, 0) - p(-1, 0))
                    + 3.0 * (p(1, 1) - p(-1, 1));
                let dy = 3.0 * (p(-1, 1) - p(-1, -1))
                    + 10.0 * (p(0, 1) - p(0, -1))
                    + 3.0 * (p(1, 1) - p(1, -1));
                let i = y as usize * self.w + x as usize;
                gx[i] = dx / 32.0;
                gy[i] = dy / 32.0;
            }
        }

        let plane = |data| Plane {
            w: self.w,
            h: self.h,
            data,
        };
        (plane(gx), plane(gy))
    }
}

/// Shi-Tomasi corners, as `cv2.goodFeaturesToTrack` with a block size of 3:
/// local maxima of the smaller structure tensor eigenvalue above a share of
/// the strongest, strongest first, kept `MIN_DISTANCE` apart.
fn good_features(gray: &Plane, mask: Option<&[bool]>) -> Vec<[f32; 2]> {
    let (w, h) = (gray.w, gray.h);
    let (gx, gy) = gray.gradients();
    let mut eig = vec![0f32; w * h];
    let mut max = 0f32;

    for y in 0..h as i64 {
        for x in 0..w as i64 {
            let (mut a, mut b, mut c) = (0.0, 0.0, 0.0);

            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (ix, iy) = (gx.at(x + dx, y + dy), gy.at(x + dx, y + dy));
                    a += ix * ix;
                    b += ix * iy;
                    c += iy * iy;
                }
            }

            let (a, c) = (a * 0.5, c * 0.5);
            let v = (a + c) - ((a - c) * (a - c) + b * b).sqrt();
            eig[y as usize * w + x as usize] = v;
            max = max.max(v);
        }
    }

    let threshold = max * QUALITY_LEVEL;
    let mut corners: Vec<(f32, usize, usize)> = Vec::new();

    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            let v = eig[y * w + x];

            if v <= threshold || mask.is_some_and(|m| !m[y * w + x]) {
                continue;
            }

            let is_max = (y - 1..=y + 1).all(|yy| (x - 1..=x + 1).all(|xx| eig[yy * w + xx] <= v));

            if is_max {
                corners.push((v, x, y));
            }
        }
    }

    corners.sort_by(|a, b| b.0.total_cmp(&a.0));

    // a grid of cells the size of the distance keeps the checks local
    let cell = MIN_DISTANCE as usize;
    let (gw, gh) = (w.div_ceil(cell), h.div_ceil(cell));
    let mut grid: Vec<Vec<[f32; 2]>> = vec![Vec::new(); gw * gh];
    let mut out = Vec::new();
    let min2 = (MIN_DISTANCE * MIN_DISTANCE) as f32;

    for (_, x, y) in corners {
        let (cx, cy) = (x / cell, y / cell);
        let close = (cy.saturating_sub(1)..=(cy + 1).min(gh - 1)).any(|gy| {
            (cx.saturating_sub(1)..=(cx + 1).min(gw - 1)).any(|gx| {
                grid[gy * gw + gx].iter().any(|p| {
                    let (dx, dy) = (p[0] - x as f32, p[1] - y as f32);
                    dx * dx + dy * dy < min2
                })
            })
        });

        if close {
            continue;
        }

        let p = [x as f32, y as f32];
        grid[cy * gw + cx].push(p);
        out.push(p);

        if out.len() >= MAX_POINTS {
            break;
        }
    }

    out
}

const WINDOW: i64 = 21;
const PYRAMID_LEVELS: usize = 3;
const LK_ITERATIONS: usize = 30;
const LK_EPSILON: f32 = 0.01;
/// The smallest eigenvalue a window needs to be followed, per pixel and in
/// intensity units (OpenCV's 1e-4 is in its fixed point units).
const MIN_EIGEN: f32 = 0.1;

struct Level {
    image: Plane,
    gx: Plane,
    gy: Plane,
}

fn pyramid(gray: Plane) -> Vec<Level> {
    let mut images = vec![gray];

    while images.len() <= PYRAMID_LEVELS {
        let last = images.last().expect("one level");

        if last.w / 2 < WINDOW as usize || last.h / 2 < WINDOW as usize {
            break;
        }

        images.push(last.down());
    }

    images
        .into_iter()
        .map(|image| {
            let (gx, gy) = image.gradients();
            Level { image, gx, gy }
        })
        .collect()
}

/// Pyramidal Lucas-Kanade, as `cv2.calcOpticalFlowPyrLK` with its defaults:
/// where each point went, or None where it was lost.
fn optical_flow(prev: &[Level], next: &[Level], points: &[[f32; 2]]) -> Vec<Option<[f32; 2]>> {
    let half = (WINDOW - 1) as f32 / 2.0;
    let area = (WINDOW * WINDOW) as f32;
    let top = prev.len().min(next.len()) - 1;

    points
        .iter()
        .map(|&p| {
            let mut guess = [0f32; 2];

            for level in (0..=top).rev() {
                let scale = (1u32 << level) as f32;
                let (pl, nl) = (&prev[level], &next[level]);
                let pt = [p[0] / scale, p[1] / scale];
                let mut next_pt = if level == top {
                    pt
                } else {
                    [guess[0] * 2.0, guess[1] * 2.0]
                };

                let mut window = Vec::with_capacity((WINDOW * WINDOW) as usize);
                let (mut a11, mut a12, mut a22) = (0f32, 0f32, 0f32);

                for wy in 0..WINDOW {
                    for wx in 0..WINDOW {
                        let (x, y) = (pt[0] - half + wx as f32, pt[1] - half + wy as f32);
                        let (ix, iy) = (pl.gx.sample(x, y), pl.gy.sample(x, y));
                        window.push((pl.image.sample(x, y), ix, iy));
                        a11 += ix * ix;
                        a12 += ix * iy;
                        a22 += iy * iy;
                    }
                }

                let det = a11 * a22 - a12 * a12;
                let min_eig = (a22 + a11 - ((a11 - a22) * (a11 - a22) + 4.0 * a12 * a12).sqrt())
                    / (2.0 * area);

                if min_eig < MIN_EIGEN || det < f32::EPSILON {
                    if level == 0 {
                        return None;
                    }

                    guess = next_pt;
                    continue;
                }

                let mut prev_delta = [0f32; 2];

                for iteration in 0..LK_ITERATIONS {
                    let (x0, y0) = (next_pt[0] - half, next_pt[1] - half);

                    if x0 < -half
                        || y0 < -half
                        || x0 >= nl.image.w as f32 - half
                        || y0 >= nl.image.h as f32 - half
                    {
                        if level == 0 {
                            return None;
                        }

                        break;
                    }

                    let (mut b1, mut b2) = (0f32, 0f32);

                    for wy in 0..WINDOW {
                        for wx in 0..WINDOW {
                            let (i, ix, iy) = window[(wy * WINDOW + wx) as usize];
                            let diff = nl.image.sample(x0 + wx as f32, y0 + wy as f32) - i;
                            b1 += diff * ix;
                            b2 += diff * iy;
                        }
                    }

                    let delta = [(a12 * b2 - a22 * b1) / det, (a12 * b1 - a11 * b2) / det];
                    next_pt[0] += delta[0];
                    next_pt[1] += delta[1];

                    if delta[0] * delta[0] + delta[1] * delta[1] <= LK_EPSILON * LK_EPSILON {
                        break;
                    }

                    // oscillating: settle in the middle
                    if iteration > 0
                        && (delta[0] + prev_delta[0]).abs() < LK_EPSILON
                        && (delta[1] + prev_delta[1]).abs() < LK_EPSILON
                    {
                        next_pt[0] -= delta[0] * 0.5;
                        next_pt[1] -= delta[1] * 0.5;
                        break;
                    }

                    prev_delta = delta;
                }

                guess = next_pt;
            }

            Some(guess)
        })
        .collect()
}

/// A small deterministic random source for RANSAC.
struct Lcg(u64);

impl Lcg {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) % n as u64) as usize
    }
}

/// Solve a square linear system by Gaussian elimination with pivoting.
fn solve<const N: usize>(mut a: [[f64; N]; N], mut b: [f64; N]) -> Option<[f64; N]> {
    for col in 0..N {
        let pivot = (col..N).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;

        if a[pivot][col].abs() < 1e-12 {
            return None;
        }

        a.swap(col, pivot);
        b.swap(col, pivot);

        for row in col + 1..N {
            let f = a[row][col] / a[col][col];

            for k in col..N {
                a[row][k] -= f * a[col][k];
            }

            b[row] -= f * b[col];
        }
    }

    let mut x = [0.0; N];

    for row in (0..N).rev() {
        let v = b[row] - (row + 1..N).map(|k| a[row][k] * x[k]).sum::<f64>();
        x[row] = v / a[row][row];
    }

    Some(x)
}

/// Points centered on their mean and scaled to an average distance of
/// sqrt(2), with the matrix that does it, which keeps the fit well
/// conditioned at pixel coordinates.
fn normalize(points: &[[f64; 2]]) -> (Vec<[f64; 2]>, [[f64; 3]; 3]) {
    let n = points.len() as f64;
    let cx = points.iter().map(|p| p[0]).sum::<f64>() / n;
    let cy = points.iter().map(|p| p[1]).sum::<f64>() / n;
    let mean = points
        .iter()
        .map(|p| ((p[0] - cx).powi(2) + (p[1] - cy).powi(2)).sqrt())
        .sum::<f64>()
        / n;
    let s = if mean > 0.0 {
        std::f64::consts::SQRT_2 / mean
    } else {
        1.0
    };
    let out = points
        .iter()
        .map(|p| [(p[0] - cx) * s, (p[1] - cy) * s])
        .collect();
    (out, [[s, 0.0, -s * cx], [0.0, s, -s * cy], [0.0, 0.0, 1.0]])
}

/// The homography (with h33 = 1) that best maps `src` onto `dst`, by least
/// squares over the DLT equations.
fn fit_homography(src: &[[f64; 2]], dst: &[[f64; 2]]) -> Option<[[f64; 3]; 3]> {
    let (src_n, ts) = normalize(src);
    let (dst_n, td) = normalize(dst);
    let mut ata = [[0.0; 8]; 8];
    let mut atb = [0.0; 8];

    for (s, d) in src_n.iter().zip(&dst_n) {
        let (x, y, u, v) = (s[0], s[1], d[0], d[1]);
        let rows = [
            ([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y], u),
            ([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y], v),
        ];

        for (r, rhs) in rows {
            for i in 0..8 {
                for j in 0..8 {
                    ata[i][j] += r[i] * r[j];
                }

                atb[i] += r[i] * rhs;
            }
        }
    }

    let h = solve(ata, atb)?;
    let hn = [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]];
    let m = multiply(&super::ptz::invert(&td)?, &multiply(&hn, &ts));

    if m[2][2] == 0.0 || !m.iter().flatten().all(|v| v.is_finite()) {
        return None;
    }

    let k = 1.0 / m[2][2];
    Some(m.map(|row| row.map(|v| v * k)))
}

fn reprojection_error(m: &[[f64; 3]; 3], s: [f64; 2], d: [f64; 2]) -> f64 {
    let w = m[2][0] * s[0] + m[2][1] * s[1] + m[2][2];
    let x = (m[0][0] * s[0] + m[0][1] * s[1] + m[0][2]) / w;
    let y = (m[1][0] * s[0] + m[1][1] * s[1] + m[1][2]) / w;
    (x - d[0]).powi(2) + (y - d[1]).powi(2)
}

/// `cv2.findHomography` with RANSAC (a reprojection threshold of 3, at most
/// 2000 iterations, 0.995 confidence): the homography and which points it
/// explains.
fn find_homography(src: &[[f64; 2]], dst: &[[f64; 2]]) -> Option<([[f64; 3]; 3], Vec<bool>)> {
    const THRESHOLD: f64 = 3.0;
    const CONFIDENCE: f64 = 0.995;
    let n = src.len();

    if n < 4 {
        return None;
    }

    let inliers_of = |m: &[[f64; 3]; 3]| -> Vec<bool> {
        src.iter()
            .zip(dst)
            .map(|(&s, &d)| reprojection_error(m, s, d) <= THRESHOLD * THRESHOLD)
            .collect()
    };
    let mut rng = Lcg(0xFFFF_FFFF);
    let mut best: Option<([[f64; 3]; 3], Vec<bool>, usize)> = None;
    let mut iterations = 2000usize;
    let mut i = 0;

    while i < iterations {
        i += 1;
        let mut pick = [0usize; 4];

        for k in 0..4 {
            pick[k] = loop {
                let c = rng.below(n);

                if !pick[..k].contains(&c) {
                    break c;
                }
            };
        }

        let s: Vec<[f64; 2]> = pick.iter().map(|&k| src[k]).collect();
        let d: Vec<[f64; 2]> = pick.iter().map(|&k| dst[k]).collect();
        let Some(m) = fit_homography(&s, &d) else {
            continue;
        };
        let inliers = inliers_of(&m);
        let count = inliers.iter().filter(|v| **v).count();

        if best.as_ref().is_none_or(|b| count > b.2) {
            let ratio = count as f64 / n as f64;
            let needed = (1.0 - CONFIDENCE).ln() / (1.0 - ratio.powi(4)).ln();

            if needed.is_finite() && needed >= 0.0 {
                iterations = iterations.min(needed.ceil() as usize);
            }

            best = Some((m, inliers, count));
        }
    }

    let (m, inliers, _) = best?;

    // refine on every inlier
    let pick = |points: &[[f64; 2]]| -> Vec<[f64; 2]> {
        points
            .iter()
            .zip(&inliers)
            .filter(|p| *p.1)
            .map(|p| *p.0)
            .collect()
    };

    match fit_homography(&pick(src), &pick(dst)) {
        Some(refined) => {
            let used = inliers_of(&refined);
            Some((refined, used))
        }
        None => Some((m, inliers)),
    }
}

fn multiply(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];

    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }

    out
}

/// Turns point moves into a transform, keeping the transform to the
/// reference frame.
#[derive(Clone, Debug)]
enum Getter {
    Translation(Option<[f64; 2]>),
    Homography(Option<[[f64; 3]; 3]>),
}

impl Getter {
    fn new(zooming: bool) -> Self {
        if zooming {
            Self::Homography(None)
        } else {
            Self::Translation(None)
        }
    }

    /// The transform for these point moves, and whether to move the
    /// reference frame. Errors where norfair raised.
    fn get(
        &mut self,
        curr: &[[f64; 2]],
        prev: &[[f64; 2]],
    ) -> Result<(bool, Option<Transform>), ()> {
        match self {
            Self::Translation(data) => {
                if prev.is_empty() {
                    return Err(());
                }

                // the most common move, in bins of 0.2 pixels; ties go to
                // the smallest bin, as np.unique sorts them
                let mut counts: Vec<([i64; 2], usize)> = Vec::new();

                for (c, p) in curr.iter().zip(prev) {
                    let bin = [
                        ((c[0] - p[0]) / 0.2).round_ties_even() as i64,
                        ((c[1] - p[1]) / 0.2).round_ties_even() as i64,
                    ];

                    match counts.iter_mut().find(|(b, _)| *b == bin) {
                        Some((_, n)) => *n += 1,
                        None => counts.push((bin, 1)),
                    }
                }

                counts.sort();
                let mut best = 0;

                for (i, entry) in counts.iter().enumerate() {
                    if entry.1 > counts[best].1 {
                        best = i;
                    }
                }

                let (bin, count) = counts[best];
                let update = (count as f64 / prev.len() as f64) < PROPORTION_USED;
                let mut mode = [bin[0] as f64 * 0.2, bin[1] as f64 * 0.2];

                if let Some(d) = data {
                    mode = [mode[0] + d[0], mode[1] + d[1]];
                }

                if update {
                    *data = Some(mode);
                }

                Ok((update, Some(Transform::Translation(mode))))
            }
            Self::Homography(data) => {
                if prev.len() < 4 || curr.len() < 4 {
                    return Ok((true, data.and_then(Transform::homography)));
                }

                let (m, used) = find_homography(prev, curr).ok_or(())?;
                let proportion = used.iter().filter(|v| **v).count() as f64 / used.len() as f64;
                let update = proportion < PROPORTION_USED;
                let m = match data {
                    Some(d) => multiply(&m, d),
                    None => m,
                };

                if update {
                    *data = Some(m);
                }

                Ok((update, Transform::homography(m)))
            }
        }
    }
}

pub struct MotionEstimator {
    zooming: bool,
    getter: Getter,
    prev: Option<Vec<Level>>,
    prev_mask: Option<Vec<bool>>,
    prev_points: Option<Vec<[f32; 2]>>,
    last: Option<Transform>,
    reset_requested: bool,
}

impl MotionEstimator {
    pub fn new(zooming: bool) -> Self {
        Self {
            zooming,
            getter: Getter::new(zooming),
            prev: None,
            prev_mask: None,
            prev_points: None,
            last: None,
            reset_requested: false,
        }
    }

    /// The last transform.
    pub fn last(&self) -> Option<Transform> {
        self.last.clone()
    }

    /// Whether a bad transform asked the autotracker for a reset.
    pub fn take_reset_request(&mut self) -> bool {
        std::mem::take(&mut self.reset_requested)
    }

    /// The transform at this I420 frame. `boxes` are left out, as is what
    /// `motion_mask` (the pixels to use) leaves out.
    pub fn update(
        &mut self,
        frame: &[u8],
        width: usize,
        height: usize,
        boxes: &[[i64; 4]],
        motion_mask: Option<&[bool]>,
    ) -> Option<Transform> {
        let gray = Plane {
            w: width,
            h: height,
            data: frame[..width * height].iter().map(|&v| v as f32).collect(),
        };
        let mut mask = motion_mask.map_or_else(|| vec![true; width * height], <[bool]>::to_vec);

        for b in boxes {
            let clamp = |v: i64, n: usize| v.clamp(0, n as i64) as usize;
            let (x0, x1) = (clamp(b[0], width), clamp(b[2], width));

            for y in clamp(b[1], height)..clamp(b[3], height) {
                mask[y * width + x0..y * width + x1.max(x0)].fill(false);
            }
        }

        let next = pyramid(gray);
        let prev = match self.prev.take() {
            Some(p) => p,
            None => {
                self.prev_mask = Some(mask.clone());
                pyramid(Plane {
                    w: width,
                    h: height,
                    data: next[0].image.data.clone(),
                })
            }
        };

        let points = match self.prev_points.take() {
            Some(p) => p,
            None => good_features(&prev[0].image, self.prev_mask.as_deref()),
        };
        let mut curr_pts = Vec::new();
        let mut prev_pts = Vec::new();

        for (p, c) in points.iter().zip(optical_flow(&prev, &next, &points)) {
            if let Some(c) = c {
                curr_pts.push([c[0] as f64, c[1] as f64]);
                prev_pts.push([p[0] as f64, p[1] as f64]);
            }
        }

        let (update, transform) = match self.getter.get(&curr_pts, &prev_pts) {
            Ok(r) => r,
            Err(()) => {
                self.getter = Getter::new(self.zooming);
                (true, None)
            }
        };

        if update {
            self.prev = Some(next);
            self.prev_points = None;
            self.prev_mask = Some(mask);
        } else {
            self.prev = Some(prev);
            self.prev_points = Some(
                prev_pts
                    .iter()
                    .map(|p| [p[0] as f32, p[1] as f32])
                    .collect(),
            );
        }

        // a degenerate transform would poison every later estimate
        let transform = match transform {
            Some(t) if !t.is_finite() => {
                self.reset_requested = true;
                None
            }
            t => t,
        };

        self.last = transform.clone();
        transform
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A textured picture moved by (dx, dy), as an I420 frame.
    fn shifted(width: usize, height: usize, dx: f64, dy: f64, zoom: f64) -> Vec<u8> {
        let mut frame = vec![128u8; width * height * 3 / 2];
        let (cx, cy) = (width as f64 / 2.0, height as f64 / 2.0);

        for y in 0..height {
            for x in 0..width {
                let sx = (x as f64 - cx) / zoom + cx - dx;
                let sy = (y as f64 - cy) / zoom + cy - dy;
                let v = 128.0
                    + 50.0 * (sx * 0.11).sin() * (sy * 0.07).cos()
                    + 40.0 * (sx * 0.031 + sy * 0.047).sin()
                    + 30.0 * ((sx * 0.013).cos() * (sy * 0.019).sin());
                frame[y * width + x] = v.clamp(0.0, 255.0) as u8;
            }
        }

        frame
    }

    #[test]
    fn the_estimator_follows_a_pan() {
        let (w, h) = (320, 240);
        let mut estimator = MotionEstimator::new(false);
        let t = estimator.update(&shifted(w, h, 0.0, 0.0, 1.0), w, h, &[], None);
        assert_eq!(t, Some(Transform::Translation([0.0, 0.0])));

        let t = estimator.update(&shifted(w, h, 6.0, -4.0, 1.0), w, h, &[], None);
        let Some(Transform::Translation(v)) = t else {
            panic!("a translation, not {t:?}");
        };
        assert!(
            (v[0] - 6.0).abs() < 0.3 && (v[1] + 4.0).abs() < 0.3,
            "{v:?}"
        );

        // the reference frame stays, so the moves add up
        let t = estimator.update(
            &shifted(w, h, 9.0, -4.0, 1.0),
            w,
            h,
            &[[10, 10, 60, 60]],
            None,
        );
        let Some(Transform::Translation(v)) = t else {
            panic!("a translation, not {t:?}");
        };
        assert!(
            (v[0] - 9.0).abs() < 0.3 && (v[1] + 4.0).abs() < 0.3,
            "{v:?}"
        );
    }

    #[test]
    fn the_estimator_follows_a_zoom() {
        let (w, h) = (320, 240);
        let mut estimator = MotionEstimator::new(true);
        estimator.update(&shifted(w, h, 0.0, 0.0, 1.0), w, h, &[], None);
        let t = estimator
            .update(&shifted(w, h, 5.0, 3.0, 1.05), w, h, &[], None)
            .expect("a transform");

        // where a point of the first frame is in the second
        let (cx, cy) = (w as f64 / 2.0, h as f64 / 2.0);
        let moved = t.abs_to_rel([100.0, 100.0, 200.0, 150.0]);

        for (i, a) in moved.iter().enumerate() {
            let (v, c, d) = if i % 2 == 0 {
                ([100.0, 200.0][i / 2], cx, 5.0)
            } else {
                ([100.0, 150.0][i / 2], cy, 3.0)
            };
            let expected = (v + d - c) * 1.05 + c;
            assert!((a - expected).abs() < 0.5, "{moved:?}");
        }
    }

    #[test]
    fn homographies_fit_exact_points() {
        let m = [[1.05, 0.01, 4.0], [-0.02, 0.98, -3.0], [0.0001, 0.0, 1.0]];
        let src: Vec<[f64; 2]> = (0..30)
            .map(|i| [(i * 37 % 300) as f64, (i * 53 % 200) as f64])
            .collect();
        let dst: Vec<[f64; 2]> = src
            .iter()
            .map(|&p| {
                let w = m[2][0] * p[0] + m[2][1] * p[1] + m[2][2];
                [
                    (m[0][0] * p[0] + m[0][1] * p[1] + m[0][2]) / w,
                    (m[1][0] * p[0] + m[1][1] * p[1] + m[1][2]) / w,
                ]
            })
            .collect();
        let (fit, used) = find_homography(&src, &dst).expect("a fit");
        assert!(used.iter().all(|u| *u));

        for (a, b) in fit.iter().flatten().zip(m.iter().flatten()) {
            assert!((a - b).abs() < 1e-6, "{fit:?}");
        }
    }
}
