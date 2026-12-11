//! Five-point face alignment: a 4-DOF similarity transform fitted with
//! LMEDS, then a bicubic warp onto the ArcFace template.

use crate::track::image::Image;

/// Side length of the standard ArcFace alignment template.
pub const FACE_TEMPLATE_SIZE: f32 = 112.0;

/// Five-point ArcFace alignment template (left eye, right eye, nose, left mouth, right mouth).
pub const FACE_TEMPLATE: [[f32; 2]; 5] = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
];

/// 4-DOF 2D similarity transform (rotation + uniform scale + translation, no reflection):
/// `x' = a * x - b * y + tx`, `y' = b * x + a * y + ty`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Similarity2D {
    pub a: f64,
    pub b: f64,
    pub tx: f64,
    pub ty: f64,
}

impl Similarity2D {
    pub fn apply(self, x: f64, y: f64) -> (f64, f64) {
        (
            self.a * x - self.b * y + self.tx,
            self.b * x + self.a * y + self.ty,
        )
    }

    fn det(self) -> f64 {
        self.a * self.a + self.b * self.b
    }
}

/// Fit an exact 2-point 4-DOF similarity transform mapping `(p0, p1) -> (q0, q1)`.
fn fit_similarity_2pt(
    p0: [f64; 2],
    p1: [f64; 2],
    q0: [f64; 2],
    q1: [f64; 2],
) -> Option<Similarity2D> {
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let denom = dx * dx + dy * dy;
    if denom < 1e-12 {
        return None;
    }

    let ux = q1[0] - q0[0];
    let uy = q1[1] - q0[1];
    let a = (dx * ux + dy * uy) / denom;
    let b = (dx * uy - dy * ux) / denom;
    let tx = q0[0] - (a * p0[0] - b * p0[1]);
    let ty = q0[1] - (b * p0[0] + a * p0[1]);

    let sim = Similarity2D { a, b, tx, ty };
    if sim.det() < 1e-12 || !a.is_finite() || !b.is_finite() || !tx.is_finite() || !ty.is_finite() {
        return None;
    }
    Some(sim)
}

/// Closed-form least-squares 4-DOF similarity transform over a subset of indices.
fn fit_similarity_ls(
    src: &[[f64; 2]; 5],
    dst: &[[f64; 2]; 5],
    indices: &[usize],
) -> Option<Similarity2D> {
    if indices.len() < 2 {
        return None;
    }

    let n = indices.len() as f64;
    let mut mp = [0.0f64; 2];
    let mut mq = [0.0f64; 2];
    for &k in indices {
        mp[0] += src[k][0];
        mp[1] += src[k][1];
        mq[0] += dst[k][0];
        mq[1] += dst[k][1];
    }
    mp[0] /= n;
    mp[1] /= n;
    mq[0] /= n;
    mq[1] /= n;

    let mut denom = 0.0f64;
    let mut num_a = 0.0f64;
    let mut num_b = 0.0f64;
    for &k in indices {
        let dpx = src[k][0] - mp[0];
        let dpy = src[k][1] - mp[1];
        let dqx = dst[k][0] - mq[0];
        let dqy = dst[k][1] - mq[1];
        denom += dpx * dpx + dpy * dpy;
        num_a += dpx * dqx + dpy * dqy;
        num_b += dpx * dqy - dpy * dqx;
    }

    if denom < 1e-12 {
        return None;
    }

    let a = num_a / denom;
    let b = num_b / denom;
    let tx = mq[0] - (a * mp[0] - b * mp[1]);
    let ty = mq[1] - (b * mp[0] + a * mp[1]);

    let sim = Similarity2D { a, b, tx, ty };
    if sim.det() < 1e-12 || !a.is_finite() || !b.is_finite() || !tx.is_finite() || !ty.is_finite() {
        return None;
    }
    Some(sim)
}

/// LMEDS 4-DOF similarity estimator over 5 landmarks, matching OpenCV's
/// `estimateAffinePartial2D(..., method=cv2.LMEDS)`.
///
/// Exhaustively checks all `C(5, 2) = 10` minimal 2-point subsets, selects the
/// candidate minimizing the median squared reprojection error, and refines on
/// LMEDS inliers with least squares.
pub fn estimate_similarity_lmeds(
    src_f32: &[[f32; 2]; 5],
    dst_f32: &[[f32; 2]; 5],
) -> Option<Similarity2D> {
    let mut src = [[0.0f64; 2]; 5];
    let mut dst = [[0.0f64; 2]; 5];
    for i in 0..5 {
        src[i] = [src_f32[i][0] as f64, src_f32[i][1] as f64];
        dst[i] = [dst_f32[i][0] as f64, dst_f32[i][1] as f64];
    }

    let mut best_sim: Option<Similarity2D> = None;
    let mut best_median = f64::INFINITY;
    let mut best_errs = [0.0f64; 5];

    for i in 0..5 {
        for j in (i + 1)..5 {
            let Some(sim) = fit_similarity_2pt(src[i], src[j], dst[i], dst[j]) else {
                continue;
            };

            let mut errs = [0.0f64; 5];
            for k in 0..5 {
                let (px, py) = sim.apply(src[k][0], src[k][1]);
                let ex = px - dst[k][0];
                let ey = py - dst[k][1];
                errs[k] = ex * ex + ey * ey;
            }

            let mut sorted = errs;
            sorted.sort_by(f64::total_cmp);
            let median = sorted[2];

            if median < best_median {
                best_median = median;
                best_sim = Some(sim);
                best_errs = errs;
            }
        }
    }

    let best = best_sim?;

    // Standard LMEDS robust scale estimate for N=5, model_points=2.
    let sigma = (1.4826 * (1.0 + 5.0 / 3.0) * best_median.sqrt()).max(1e-3);
    let thresh_sq = (2.5 * sigma) * (2.5 * sigma);
    let inliers: Vec<usize> = (0..5).filter(|&k| best_errs[k] <= thresh_sq).collect();

    if inliers.len() >= 2 {
        fit_similarity_ls(&src, &dst, &inliers).or(Some(best))
    } else {
        Some(best)
    }
}

/// Catmull-Rom (Keys cubic with A = -0.5) 4-tap interpolation weights for `t in [0, 1]`.
#[inline]
fn catmull_rom_weights(t: f64) -> [f64; 4] {
    const A: f64 = -0.5;
    let t2 = t * t;
    let t3 = t2 * t;
    let w0 = A * t3 - 2.0 * A * t2 + A * t;
    let w1 = (A + 2.0) * t3 - (A + 3.0) * t2 + 1.0;
    let w2 = -(A + 2.0) * t3 + (2.0 * A + 3.0) * t2 - A * t;
    let w3 = -A * t3 + A * t2;
    [w0, w1, w2, w3]
}

/// Warp a face onto the ArcFace 5-point template using an LMEDS similarity fit
/// and bicubic (Catmull-Rom) interpolation with zero constant border.
pub fn align_face(rgb: &Image, landmarks: &[[f32; 2]; 5], output_size: usize) -> Option<Image> {
    if rgb.width == 0 || rgb.height == 0 || rgb.channels != 3 || output_size == 0 {
        return None;
    }

    let scale = output_size as f32 / FACE_TEMPLATE_SIZE;
    let mut dst_template = [[0.0f32; 2]; 5];
    for i in 0..5 {
        dst_template[i] = [FACE_TEMPLATE[i][0] * scale, FACE_TEMPLATE[i][1] * scale];
    }

    let sim = estimate_similarity_lmeds(landmarks, &dst_template)?;
    let det = sim.det();
    if det < 1e-12 {
        return None;
    }

    // Inverse similarity transform maps output (dx, dy) back to source (sx, sy).
    let inv_a = sim.a / det;
    let inv_b = sim.b / det;
    let src_w = rgb.width as isize;
    let src_h = rgb.height as isize;
    let mut out = Image::new(output_size, output_size, 3);

    for dy in 0..output_size {
        let uy = dy as f64 - sim.ty;
        for dx in 0..output_size {
            let ux = dx as f64 - sim.tx;
            let sx = inv_a * ux + inv_b * uy;
            let sy = -inv_b * ux + inv_a * uy;

            let x0 = sx.floor() as isize;
            let y0 = sy.floor() as isize;
            let fx = sx - x0 as f64;
            let fy = sy - y0 as f64;

            let wx = catmull_rom_weights(fx);
            let wy = catmull_rom_weights(fy);

            let mut acc = [0.0f64; 3];
            for (ky, &wy_val) in wy.iter().enumerate() {
                let iy = y0 + ky as isize - 1;
                if iy < 0 || iy >= src_h {
                    continue;
                }
                let row = rgb.row(iy as usize);
                for (kx, &wx_val) in wx.iter().enumerate() {
                    let ix = x0 + kx as isize - 1;
                    if ix < 0 || ix >= src_w {
                        continue;
                    }
                    let w = wx_val * wy_val;
                    let idx = ix as usize * 3;
                    acc[0] += w * row[idx] as f64;
                    acc[1] += w * row[idx + 1] as f64;
                    acc[2] += w * row[idx + 2] as f64;
                }
            }

            let dst_idx = (dy * output_size + dx) * 3;
            out.data[dst_idx] = acc[0].clamp(0.0, 255.0).round_ties_even() as u8;
            out.data[dst_idx + 1] = acc[1].clamp(0.0, 255.0).round_ties_even() as u8;
            out.data[dst_idx + 2] = acc[2].clamp(0.0, 255.0).round_ties_even() as u8;
        }
    }

    Some(out)
}
