//! Native Rust face recognition pipeline: SCRFD detection, 5-point LMEDS
//! similarity alignment, yaw and directional blur quality filtering,
//! ArcFace/MobileFaceNet embedding, robust trimmed-mean gallery, and
//! zero-copy `/dev/shm` I420 cropping.

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use memmap2::Mmap;
use serde::{Deserialize, Serialize};

use crate::enrichment::{ModelRunner, NativeInput, NativeOutput};
use crate::log::{self, Level};
use crate::shm::Frames;
use crate::track::image::{Image, Interpolation, resize};
use crate::warning;

fn log_debug(message: &str) {
    log::write(Level::Debug, message);
}

/// Fixed square input resolution expected by SCRFD ONNX models.
pub const SCRFD_INPUT_SIZE: usize = 640;

/// Feature-map strides output by SCRFD in order.
pub const SCRFD_STRIDES: [usize; 3] = [8, 16, 32];

/// Number of anchors per spatial grid point in SCRFD.
pub const SCRFD_ANCHORS_PER_POINT: usize = 2;

/// Non-maximum suppression IoU threshold for SCRFD detections.
pub const NMS_THRESHOLD: f32 = 0.4;

/// Fraction of crop size padded on every side before running SCRFD on tight crops.
pub const CROP_PADDING: f64 = 0.5;

/// Side length of the standard ArcFace alignment template.
pub const FACE_TEMPLATE_SIZE: f32 = 112.0;

/// Side length of the ArcFace / MobileFaceNet input tensor.
pub const ARCFACE_INPUT_SIZE: usize = 112;

/// Five-point ArcFace alignment template (left eye, right eye, nose, left mouth, right mouth).
pub const FACE_TEMPLATE: [[f32; 2]; 5] = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
];

/// Minimum directional edge-strength ratio to accept a face as unblurred.
pub const MIN_EDGE_BALANCE: f32 = 0.45;

/// Maximum nose offset in eye distances before rejecting a turned face.
pub const MAX_YAW: f32 = 0.45;

/// Minimum cosine similarity gap between top two people before clamping to unknown.
pub const MIN_MARGIN: f32 = 0.08;

/// Default per-dimension trim fraction for `build_class_mean`.
pub const DEFAULT_TRIM: f64 = 0.15;

/// Default vector-wise cosine outlier threshold for `build_class_mean`.
pub const DEFAULT_OUTLIER_THRESHOLD: f32 = 0.30;

/// Default minimum retained sample fraction for `build_class_mean`.
pub const DEFAULT_MIN_KEEP_FRAC: f64 = 0.7;

/// Default maximum outlier filtering iterations for `build_class_mean`.
pub const DEFAULT_MAX_ITERS: usize = 3;

// OpenCV fixed-point BT.601 YUV420 -> RGB coefficients (matching track::image).
const CY: i32 = 1220542;
const CUB: i32 = 2116026;
const CUG: i32 = -409993;
const CVG: i32 = -852492;
const CVR: i32 = 1673527;
const SHIFT: i32 = 20;

/// A detected face with clamped integer box and unclamped sub-pixel landmarks.
#[derive(Clone, Debug, PartialEq)]
pub struct FaceDetection {
    pub face: [i32; 4],
    pub landmarks: [[f32; 2]; 5],
    pub score: f32,
}

/// Raw unscaled detection in SCRFD 640x640 input coordinates.
#[derive(Clone, Debug)]
pub struct RawDetection {
    pub bbox: [f32; 4],
    pub landmarks: [[f32; 2]; 5],
    pub score: f32,
}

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

/// Inclusive pixel box area matching `frigate.util.image.area`.
pub fn box_area(bbox: [i32; 4]) -> i64 {
    let w = (bbox[2] - bbox[0] + 1).max(0) as i64;
    let h = (bbox[3] - bbox[1] + 1).max(0) as i64;
    w * h
}

/// Preprocess an RGB image into SCRFD's `[1, 3, 640, 640]` NCHW float32 tensor.
///
/// Returns `(tensor, scale)` or `None` if the image is empty.
pub fn preprocess_scrfd(rgb: &Image) -> Option<(Vec<f32>, f64)> {
    if rgb.width == 0 || rgb.height == 0 || rgb.channels != 3 {
        return None;
    }

    let max_dim = rgb.width.max(rgb.height) as f64;
    let scale = SCRFD_INPUT_SIZE as f64 / max_dim;
    let new_w = ((rgb.width as f64 * scale).round_ties_even() as isize)
        .clamp(1, SCRFD_INPUT_SIZE as isize) as usize;
    let new_h = ((rgb.height as f64 * scale).round_ties_even() as isize)
        .clamp(1, SCRFD_INPUT_SIZE as isize) as usize;

    let mode = if scale < 1.0 {
        Interpolation::Area
    } else {
        Interpolation::Linear
    };
    let resized = resize(rgb, new_w, new_h, mode);

    // The 640x640 black letterbox canvas normalizes to (0.0 - 127.5) / 128.0.
    let plane = SCRFD_INPUT_SIZE * SCRFD_INPUT_SIZE;
    let black_norm = -127.5f32 / 128.0f32;
    let mut tensor = vec![black_norm; 3 * plane];

    for y in 0..new_h {
        let src_row = resized.row(y);
        let dst_row = y * SCRFD_INPUT_SIZE;
        for x in 0..new_w {
            let s = x * 3;
            let d = dst_row + x;
            tensor[d] = (src_row[s] as f32 - 127.5) / 128.0;
            tensor[plane + d] = (src_row[s + 1] as f32 - 127.5) / 128.0;
            tensor[2 * plane + d] = (src_row[s + 2] as f32 - 127.5) / 128.0;
        }
    }

    Some((tensor, scale))
}

/// Decode SCRFD's 9 output tensors (3 strides each of scores, box distances,
/// and 5-point landmark offsets) into raw detections above `threshold`.
pub fn decode_scrfd(outputs: &[NativeOutput], threshold: f32) -> Result<Vec<RawDetection>, String> {
    let count = SCRFD_STRIDES.len();
    if outputs.len() < count * 3 {
        return Err(format!(
            "SCRFD expected at least {} output tensors, got {}",
            count * 3,
            outputs.len()
        ));
    }

    let mut raw = Vec::new();

    for (i, &stride) in SCRFD_STRIDES.iter().enumerate() {
        let grid = SCRFD_INPUT_SIZE / stride;
        let num_anchors = grid * grid * SCRFD_ANCHORS_PER_POINT;
        let stride_f = stride as f32;

        let scores = &outputs[i].data;
        let dists = &outputs[i + count].data;
        let kps = &outputs[i + 2 * count].data;

        if scores.len() < num_anchors
            || dists.len() < num_anchors * 4
            || kps.len() < num_anchors * 10
        {
            return Err(format!(
                "SCRFD stride {stride} outputs too small: scores={}, dists={}, kps={}, expected anchors={num_anchors}",
                scores.len(),
                dists.len(),
                kps.len()
            ));
        }

        for (a, &score) in scores.iter().take(num_anchors).enumerate() {
            if score < threshold {
                continue;
            }

            let cell = a / SCRFD_ANCHORS_PER_POINT;
            let gy = cell / grid;
            let gx = cell % grid;
            let cx = (gx * stride) as f32;
            let cy = (gy * stride) as f32;

            let d = &dists[a * 4..a * 4 + 4];
            let bbox = [
                cx - d[0] * stride_f,
                cy - d[1] * stride_f,
                cx + d[2] * stride_f,
                cy + d[3] * stride_f,
            ];

            let k = &kps[a * 10..a * 10 + 10];
            let mut landmarks = [[0.0f32; 2]; 5];
            for j in 0..5 {
                landmarks[j] = [cx + k[2 * j] * stride_f, cy + k[2 * j + 1] * stride_f];
            }

            raw.push(RawDetection {
                bbox,
                landmarks,
                score,
            });
        }
    }

    Ok(raw)
}

/// Greedy non-maximum suppression returning kept indices in descending score order.
pub fn nms_boxes(detections: &[RawDetection], iou_threshold: f32) -> Vec<usize> {
    if detections.is_empty() {
        return Vec::new();
    }

    let mut order: Vec<usize> = (0..detections.len()).collect();
    order.sort_by(|&a, &b| {
        detections[b]
            .score
            .total_cmp(&detections[a].score)
            .then_with(|| a.cmp(&b))
    });

    let areas: Vec<f32> = detections
        .iter()
        .map(|d| (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]))
        .collect();

    let mut keep = Vec::new();
    let mut suppressed = vec![false; detections.len()];

    for idx_pos in 0..order.len() {
        let best = order[idx_pos];
        if suppressed[best] {
            continue;
        }
        keep.push(best);
        let b = detections[best].bbox;
        let area_b = areas[best];

        for &other in &order[idx_pos + 1..] {
            if suppressed[other] {
                continue;
            }
            let o = detections[other].bbox;
            let x1 = b[0].max(o[0]);
            let y1 = b[1].max(o[1]);
            let x2 = b[2].min(o[2]);
            let y2 = b[3].min(o[3]);
            let overlap = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
            let denom = area_b + areas[other] - overlap;
            let iou = if denom > 0.0 { overlap / denom } else { 0.0 };
            if iou > iou_threshold {
                suppressed[other] = true;
            }
        }
    }

    keep
}

/// Postprocess SCRFD outputs into image-coordinate [`FaceDetection`]s.
pub fn postprocess_scrfd(
    outputs: &[NativeOutput],
    threshold: f32,
    scale: f64,
    width: usize,
    height: usize,
) -> Result<Vec<FaceDetection>, String> {
    let raw = decode_scrfd(outputs, threshold)?;
    let kept = nms_boxes(&raw, NMS_THRESHOLD);
    let w_i32 = width as i32;
    let h_i32 = height as i32;

    let mut faces = Vec::with_capacity(kept.len());
    for i in kept {
        let det = &raw[i];
        let x1 = ((det.bbox[0] as f64 / scale) as i32).clamp(0, w_i32);
        let y1 = ((det.bbox[1] as f64 / scale) as i32).clamp(0, h_i32);
        let x2 = ((det.bbox[2] as f64 / scale) as i32).clamp(0, w_i32);
        let y2 = ((det.bbox[3] as f64 / scale) as i32).clamp(0, h_i32);

        let mut landmarks = [[0.0f32; 2]; 5];
        for j in 0..5 {
            landmarks[j] = [
                (det.landmarks[j][0] as f64 / scale) as f32,
                (det.landmarks[j][1] as f64 / scale) as f32,
            ];
        }

        faces.push(FaceDetection {
            face: [x1, y1, x2, y2],
            landmarks,
            score: det.score,
        });
    }

    Ok(faces)
}

/// Pad an RGB image on all 4 sides with constant black pixels.
pub fn pad_rgb_black(src: &Image, pad_x: usize, pad_y: usize) -> Image {
    let new_w = src.width + 2 * pad_x;
    let new_h = src.height + 2 * pad_y;
    let mut dst = Image::new(new_w, new_h, 3);
    let src_stride = src.width * 3;
    let dst_stride = new_w * 3;
    let x_off = pad_x * 3;

    for y in 0..src.height {
        let dst_row_start = (y + pad_y) * dst_stride + x_off;
        dst.data[dst_row_start..dst_row_start + src_stride].copy_from_slice(src.row(y));
    }

    dst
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

/// Signed horizontal offset of the nose from the midpoint of the eyes, in eye distances.
pub fn compute_yaw(landmarks: &[[f32; 2]; 5]) -> f32 {
    let left_eye = landmarks[0];
    let right_eye = landmarks[1];
    let nose = landmarks[2];
    let ex = right_eye[0] - left_eye[0];
    let ey = right_eye[1] - left_eye[1];
    let dist_sq = ex * ex + ey * ey;
    if dist_sq == 0.0 {
        return f32::INFINITY;
    }
    let mid_x = (left_eye[0] + right_eye[0]) * 0.5;
    let mid_y = (left_eye[1] + right_eye[1]) * 0.5;
    let ox = nose[0] - mid_x;
    let oy = nose[1] - mid_y;
    (ox * ex + oy * ey) / dist_sq
}

/// Mirror index using OpenCV's `BORDER_REFLECT_101` (`dcb|abcdefg|fed`).
#[inline]
fn reflect_101(mut idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let n = len as isize;
    while idx < 0 || idx >= n {
        if idx < 0 {
            idx = -idx;
        }
        if idx >= n {
            idx = 2 * n - 2 - idx;
        }
    }
    idx as usize
}

/// Ratio of weakest to strongest directional Sobel edge strength across the
/// inner face `[36..100, 24..88]` of an aligned RGB face crop.
pub fn edge_balance(aligned_rgb: &Image) -> f32 {
    if aligned_rgb.height == 0 || aligned_rgb.width == 0 || aligned_rgb.channels != 3 {
        return 0.0;
    }

    let scale = aligned_rgb.height as f64 / FACE_TEMPLATE_SIZE as f64;
    let r0 = ((36.0 * scale) as usize).min(aligned_rgb.height);
    let r1 = ((100.0 * scale) as usize).min(aligned_rgb.height);
    let c0 = ((24.0 * scale) as usize).min(aligned_rgb.width);
    let c1 = ((88.0 * scale) as usize).min(aligned_rgb.width);

    if r1 <= r0 || c1 <= c0 {
        return 0.0;
    }

    let h = r1 - r0;
    let w = c1 - c0;
    let mut gray = vec![0.0f32; h * w];

    for y in 0..h {
        let row = aligned_rgb.row(r0 + y);
        for x in 0..w {
            let idx = (c0 + x) * 3;
            let r = row[idx] as f32;
            let g = row[idx + 1] as f32;
            let b = row[idx + 2] as f32;
            gray[y * w + x] = 0.299 * r + 0.587 * g + 0.114 * b;
        }
    }

    let mut dx = vec![0.0f32; h * w];
    let mut dy = vec![0.0f32; h * w];

    for y in 0..h {
        let ym1 = reflect_101(y as isize - 1, h) * w;
        let y0 = y * w;
        let yp1 = reflect_101(y as isize + 1, h) * w;
        for x in 0..w {
            let xm1 = reflect_101(x as isize - 1, w);
            let xp1 = reflect_101(x as isize + 1, w);

            let tl = gray[ym1 + xm1];
            let tc = gray[ym1 + x];
            let tr = gray[ym1 + xp1];
            let ml = gray[y0 + xm1];
            let mr = gray[y0 + xp1];
            let bl = gray[yp1 + xm1];
            let bc = gray[yp1 + x];
            let br = gray[yp1 + xp1];

            dx[y0 + x] = -tl + tr - 2.0 * ml + 2.0 * mr - bl + br;
            dy[y0 + x] = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
        }
    }

    let n = (h * w) as f64;
    let mut min_strength = f64::INFINITY;
    let mut max_strength = 0.0f64;

    for step in 0..8 {
        let angle = (step as f64 * 22.5).to_radians();
        let cos_a = angle.cos() as f32;
        let sin_a = angle.sin() as f32;
        let mut sum = 0.0f64;
        for i in 0..(h * w) {
            sum += (cos_a * dx[i] + sin_a * dy[i]).abs() as f64;
        }
        let strength = sum / n;
        if strength < min_strength {
            min_strength = strength;
        }
        if strength > max_strength {
            max_strength = strength;
        }
    }

    if max_strength == 0.0 {
        0.0
    } else {
        (min_strength / max_strength) as f32
    }
}

/// Evaluate face quality from landmarks and an aligned 112x112 RGB face crop.
pub fn quality_issue_for_aligned(
    landmarks: &[[f32; 2]; 5],
    aligned_rgb: Option<&Image>,
    blur_confidence_filter: bool,
) -> Option<String> {
    let turned = compute_yaw(landmarks).abs();
    if turned > MAX_YAW {
        return Some(format!("turned away (yaw {turned:.2})"));
    }

    if !blur_confidence_filter {
        return None;
    }

    let Some(aligned) = aligned_rgb else {
        return Some("could not be aligned".to_string());
    };

    let balance = edge_balance(aligned);
    if balance < MIN_EDGE_BALANCE {
        return Some(format!("too blurry (edge balance {balance:.2})"));
    }

    None
}

/// Convert an aligned 112x112 RGB face into ArcFace's NCHW float32 tensor.
pub fn preprocess_arcface(aligned_rgb: &Image) -> Result<Vec<f32>, String> {
    if aligned_rgb.width != ARCFACE_INPUT_SIZE
        || aligned_rgb.height != ARCFACE_INPUT_SIZE
        || aligned_rgb.channels != 3
    {
        return Err(format!(
            "ArcFace expects 112x112x3 RGB image, got {}x{}x{}",
            aligned_rgb.width, aligned_rgb.height, aligned_rgb.channels
        ));
    }

    let plane = ARCFACE_INPUT_SIZE * ARCFACE_INPUT_SIZE;
    let mut out = vec![0.0f32; 3 * plane];

    for i in 0..plane {
        let s = i * 3;
        out[i] = aligned_rgb.data[s] as f32 / 127.5 - 1.0;
        out[plane + i] = aligned_rgb.data[s + 1] as f32 / 127.5 - 1.0;
        out[2 * plane + i] = aligned_rgb.data[s + 2] as f32 / 127.5 - 1.0;
    }

    Ok(out)
}

/// L2-normalize an embedding vector using `norm + 1e-9`.
pub fn l2_normalize(emb: &[f32]) -> Vec<f32> {
    let norm = emb.iter().map(|&v| v * v).sum::<f32>().sqrt();
    let denom = norm + 1e-9;
    emb.iter().map(|&v| v / denom).collect()
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Per-column trimmed mean matching `scipy.stats.trim_mean(arr, trim, axis=0)`.
pub fn trim_mean_columns(embs: &[&[f32]], trim: f64) -> Vec<f32> {
    if embs.is_empty() {
        return Vec::new();
    }
    let n = embs.len();
    let dim = embs[0].len();
    let lowercut = (trim * n as f64).floor() as usize;
    let uppercut = n.saturating_sub(lowercut);

    let mut col = Vec::with_capacity(n);
    let mut out = vec![0.0f32; dim];

    for d in 0..dim {
        col.clear();
        for e in embs {
            col.push(e[d] as f64);
        }
        col.sort_by(f64::total_cmp);
        let slice = if lowercut < uppercut {
            &col[lowercut..uppercut]
        } else {
            &col[..]
        };
        let mean = slice.iter().sum::<f64>() / slice.len() as f64;
        out[d] = mean as f32;
    }

    out
}

/// Two-layer robust trimmed-mean class centroid, returned unit-normalized.
///
/// Layer 1 iteratively drops whole embeddings whose cosine similarity to the
/// current centroid falls below `outlier_threshold` (while retaining at least
/// `max(5, ceil(min_keep_frac * n))` samples). Collections with fewer than 5
/// embeddings bypass Layer 1.
///
/// Layer 2 computes a per-dimension trimmed mean (`trim`) across retained
/// embeddings and L2-normalizes the final centroid.
pub fn build_class_mean(
    embs: &[Vec<f32>],
    trim: f64,
    outlier_threshold: f32,
    min_keep_frac: f64,
    max_iters: usize,
) -> Vec<f32> {
    if embs.is_empty() {
        return Vec::new();
    }

    let n = embs.len();
    if n < 5 {
        let refs: Vec<&[f32]> = embs.iter().map(Vec::as_slice).collect();
        let mean = trim_mean_columns(&refs, trim);
        return l2_normalize(&mean);
    }

    let e_norms: Vec<Vec<f32>> = embs.iter().map(|e| l2_normalize(e)).collect();
    let floor = 5usize
        .max((min_keep_frac * n as f64).ceil() as usize)
        .min(n);
    let mut keep = vec![true; n];

    for _ in 0..max_iters {
        let retained: Vec<&[f32]> = embs
            .iter()
            .zip(keep.iter())
            .filter_map(|(e, &k)| k.then_some(e.as_slice()))
            .collect();
        let mean = trim_mean_columns(&retained, trim);
        let m_norm = l2_normalize(&mean);

        let cos: Vec<f32> = e_norms.iter().map(|e| dot_f32(e, &m_norm)).collect();
        let mut new_keep: Vec<bool> = cos.iter().map(|&c| c >= outlier_threshold).collect();

        let kept_count = new_keep.iter().filter(|&&k| k).count();
        if kept_count < floor {
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| cos[b].total_cmp(&cos[a]).then_with(|| a.cmp(&b)));
            new_keep.fill(false);
            for &idx in order.iter().take(floor) {
                new_keep[idx] = true;
            }
        }

        if new_keep == keep {
            break;
        }
        keep = new_keep;
    }

    let retained: Vec<&[f32]> = embs
        .iter()
        .zip(keep.iter())
        .filter_map(|(e, &k)| k.then_some(e.as_slice()))
        .collect();
    let final_mean = trim_mean_columns(&retained, trim);
    l2_normalize(&final_mean)
}

/// Map cosine similarity to recognition confidence via Frigate's sigmoid.
pub fn similarity_to_confidence(cosine_similarity: f64) -> f64 {
    1.0 / (1.0 + (-20.0 * (cosine_similarity - 0.3)).exp())
}

/// Classify a unit-normalized embedding against person centroids.
///
/// Applies Frigate's ambiguity margin (`MIN_MARGIN`) when multiple people exist
/// and rounds confidence to 2 decimal places.
pub fn classify_embedding(
    embedding: &[f32],
    centroids: &HashMap<String, Vec<f32>>,
    unknown_score: f64,
) -> Option<(String, f64)> {
    if centroids.is_empty() {
        return None;
    }

    let mut sims: Vec<(f32, &str)> = centroids
        .iter()
        .map(|(name, mean)| (dot_f32(embedding, mean), name.as_str()))
        .collect();
    sims.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.cmp(a.1)));

    let (best_sim, best_name) = sims[0];
    let mut score = similarity_to_confidence(best_sim as f64);

    if sims.len() > 1 && (best_sim - sims[1].0) < MIN_MARGIN {
        log_debug(&format!(
            "Face is {:.2} from {} and {:.2} from {}, too close to tell apart",
            best_sim, best_name, sims[1].0, sims[1].1
        ));
        score = score.min(unknown_score);
    }

    let rounded = (score * 100.0).round_ties_even() / 100.0;
    Some((best_name.to_string(), rounded))
}

/// Convert ONLY the cropped `[x1, y1, x2, y2]` region of an I420 frame directly
/// to RGB, using OpenCV's fixed-point BT.601 coefficients.
///
/// Returns `(rgb_crop, clamped_bbox)`.
pub fn i420_crop_to_rgb(
    i420: &[u8],
    frame_w: usize,
    frame_h: usize,
    bbox: [i32; 4],
) -> Result<(Image, [i32; 4]), String> {
    if frame_w == 0 || frame_h == 0 || !frame_w.is_multiple_of(2) || !frame_h.is_multiple_of(2) {
        return Err(format!("invalid I420 frame dimensions {frame_w}x{frame_h}"));
    }

    let expected = frame_w * frame_h * 3 / 2;
    if i420.len() < expected {
        return Err(format!(
            "I420 buffer holds {} bytes, expected at least {expected} for {frame_w}x{frame_h}",
            i420.len()
        ));
    }

    let cx1 = bbox[0].clamp(0, frame_w as i32) as usize;
    let cy1 = bbox[1].clamp(0, frame_h as i32) as usize;
    let cx2 = bbox[2].clamp(0, frame_w as i32) as usize;
    let cy2 = bbox[3].clamp(0, frame_h as i32) as usize;
    let clamped = [cx1 as i32, cy1 as i32, cx2 as i32, cy2 as i32];

    if cx2 <= cx1 || cy2 <= cy1 {
        return Ok((Image::new(0, 0, 3), clamped));
    }

    let cw = cx2 - cx1;
    let ch = cy2 - cy1;
    let mut out = Image::new(cw, ch, 3);

    let y_len = frame_w * frame_h;
    let uv_w = frame_w / 2;
    let uv_len = uv_w * (frame_h / 2);
    let y_plane = &i420[..y_len];
    let u_plane = &i420[y_len..y_len + uv_len];
    let v_plane = &i420[y_len + uv_len..y_len + 2 * uv_len];

    for dy in 0..ch {
        let y = cy1 + dy;
        let y_row = y * frame_w;
        let uv_row = (y / 2) * uv_w;
        let dst_row = dy * cw * 3;
        for dx in 0..cw {
            let x = cx1 + dx;
            let uv = uv_row + (x / 2);
            let u = u_plane[uv] as i32 - 128;
            let v = v_plane[uv] as i32 - 128;
            let ruv = (1 << (SHIFT - 1)) + CVR * v;
            let guv = (1 << (SHIFT - 1)) + CVG * v + CUG * u;
            let buv = (1 << (SHIFT - 1)) + CUB * u;
            let yy = (y_plane[y_row + x] as i32 - 16).max(0) * CY;
            let r = ((yy + ruv) >> SHIFT).clamp(0, 255) as u8;
            let g = ((yy + guv) >> SHIFT).clamp(0, 255) as u8;
            let b = ((yy + buv) >> SHIFT).clamp(0, 255) as u8;
            let p = dst_row + dx * 3;
            out.data[p] = r;
            out.data[p + 1] = g;
            out.data[p + 2] = b;
        }
    }

    Ok((out, clamped))
}

/// Crop a sub-rectangle `[x1, y1, x2, y2]` out of an RGB [`Image`].
fn crop_rgb(src: &Image, bbox: [i32; 4]) -> Image {
    let x1 = bbox[0].clamp(0, src.width as i32) as usize;
    let y1 = bbox[1].clamp(0, src.height as i32) as usize;
    let x2 = bbox[2].clamp(0, src.width as i32) as usize;
    let y2 = bbox[3].clamp(0, src.height as i32) as usize;
    if x2 <= x1 || y2 <= y1 {
        return Image::new(0, 0, 3);
    }

    let cw = x2 - x1;
    let ch = y2 - y1;
    let mut out = Image::new(cw, ch, 3);
    let row_bytes = cw * 3;
    let x_off = x1 * 3;

    for y in 0..ch {
        let s = src.row(y1 + y);
        let d = y * row_bytes;
        out.data[d..d + row_bytes].copy_from_slice(&s[x_off..x_off + row_bytes]);
    }
    out
}

fn decode_image_bytes_to_rgb(bytes: &[u8]) -> Result<Image, String> {
    let dyn_img =
        image::load_from_memory(bytes).map_err(|e| format!("failed to decode image: {e}"))?;
    let rgb = dyn_img.to_rgb8();
    let (w, h) = rgb.dimensions();
    Ok(Image::from_data(w as usize, h as usize, 3, rgb.into_raw()))
}

fn open_image_file_to_rgb(path: &Path) -> Result<Image, String> {
    let dyn_img =
        image::open(path).map_err(|e| format!("failed to open image {}: {e}", path.display()))?;
    let rgb = dyn_img.to_rgb8();
    let (w, h) = rgb.dimensions();
    Ok(Image::from_data(w as usize, h as usize, 3, rgb.into_raw()))
}

/// Zero-copy `/dev/shm` reader supporting both explicit frame slot names and
/// `{camera}_frame_times` ledger lookup with timestamp verification.
struct ShmCropReader {
    dir: PathBuf,
    frames: Frames,
    ledgers: HashMap<String, (u64, Mmap)>,
}

impl ShmCropReader {
    fn new(dir: PathBuf) -> Self {
        Self {
            frames: Frames::new(&dir),
            dir,
            ledgers: HashMap::new(),
        }
    }

    fn valid_segment_name(name: &str) -> bool {
        !name.is_empty() && !name.contains('/') && !name.starts_with('.')
    }

    fn map_ledger(&mut self, camera: &str) -> Option<&[u8]> {
        if !Self::valid_segment_name(camera) {
            return None;
        }
        let ledger_name = format!("{camera}_frame_times");
        let path = self.dir.join(&ledger_name);
        let inode = std::fs::metadata(&path).ok()?.ino();

        let stale = self
            .ledgers
            .get(&ledger_name)
            .is_none_or(|(mapped, _)| *mapped != inode);
        if stale {
            let file = File::open(&path).ok()?;
            // SAFETY: Frigate's capture server writes slot timestamps as 8-byte
            // native-endian f64s while readers check them before and after reads.
            let map = unsafe { Mmap::map(&file) }.ok()?;
            self.ledgers.insert(ledger_name.clone(), (inode, map));
        }

        self.ledgers.get(&ledger_name).map(|(_, m)| &m[..])
    }

    fn ledger_slot_matches(&mut self, camera: &str, slot: usize, expected_time: f64) -> bool {
        let Some(bytes) = self.map_ledger(camera) else {
            return false;
        };
        let offset = slot.saturating_mul(8);
        let Some(chunk) = bytes.get(offset..offset + 8) else {
            return false;
        };
        let actual = f64::from_ne_bytes(chunk.try_into().unwrap());
        actual == expected_time
    }

    fn find_slot_by_time(&mut self, camera: &str, expected_time: f64) -> Option<usize> {
        let bytes = self.map_ledger(camera)?;
        let count = bytes.len() / 8;
        for i in 0..count {
            let actual = f64::from_ne_bytes(bytes[i * 8..i * 8 + 8].try_into().unwrap());
            if actual == expected_time {
                return Some(i);
            }
        }
        None
    }

    /// Resolve the slot, verify the ledger timestamp, convert ONLY `bbox` to
    /// RGB, and re-verify the ledger timestamp after the copy.
    fn read_crop(
        &mut self,
        shm_name: Option<&str>,
        camera: Option<&str>,
        frame_time: Option<f64>,
        width: usize,
        height: usize,
        bbox: [i32; 4],
    ) -> Result<Option<(Image, [i32; 4])>, String> {
        let (slot_name, verify_info): (String, Option<(String, usize, f64)>) =
            if let Some(name) = shm_name {
                if !Self::valid_segment_name(name) {
                    return Ok(None);
                }
                let verify = if let Some(ft) = frame_time {
                    if let Some((cam_part, idx_part)) = name.rsplit_once("_frame")
                        && let Ok(slot_idx) = idx_part.parse::<usize>()
                    {
                        let cam = camera.unwrap_or(cam_part);
                        if !self.ledger_slot_matches(cam, slot_idx, ft) {
                            return Ok(None);
                        }
                        Some((cam.to_string(), slot_idx, ft))
                    } else {
                        None
                    }
                } else {
                    None
                };
                (name.to_string(), verify)
            } else if let (Some(cam), Some(ft)) = (camera, frame_time) {
                let Some(slot_idx) = self.find_slot_by_time(cam, ft) else {
                    return Ok(None);
                };
                (
                    format!("{cam}_frame{slot_idx}"),
                    Some((cam.to_string(), slot_idx, ft)),
                )
            } else {
                return Ok(None);
            };

        if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return Err(format!("invalid I420 frame dimensions {width}x{height}"));
        }
        let expected_len = width * height * 3 / 2;
        let Ok(slice) = self.frames.get(&slot_name, expected_len) else {
            return Ok(None);
        };

        let result = i420_crop_to_rgb(slice, width, height, bbox)?;

        // Re-check the ledger timestamp after reading to rule out a mid-read wrap.
        if let Some((cam, slot_idx, ft)) = verify_info
            && !self.ledger_slot_matches(&cam, slot_idx, ft)
        {
            return Ok(None);
        }

        Ok(Some(result))
    }
}

/// Configuration parameters for `face_configure`.
#[derive(Clone, Debug, Deserialize)]
pub struct FaceConfigureParams {
    pub detector_path: PathBuf,
    #[serde(default)]
    pub detector_device: String,
    pub embedder_path: PathBuf,
    #[serde(default)]
    pub embedder_device: String,
    #[serde(default = "default_embedder_model_type")]
    pub embedder_model_type: String,
    pub face_dir: PathBuf,
    #[serde(default = "default_unknown_score")]
    pub unknown_score: f64,
    #[serde(default = "default_blur_filter")]
    pub blur_confidence_filter: bool,
}

fn default_embedder_model_type() -> String {
    "arcface".to_string()
}

fn default_unknown_score() -> f64 {
    0.8
}

fn default_blur_filter() -> bool {
    true
}

/// Result returned by `face_configure`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct FaceConfigureResult {
    pub detector_model_id: u64,
    pub detector_device: String,
    pub embedder_model_id: u64,
    pub embedder_device: String,
}

/// Processing mode for `face_process_shm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FaceProcessMode {
    Manual,
    Attribute,
}

/// Parameters for `face_process_shm`.
#[derive(Clone, Debug, Deserialize)]
pub struct FaceProcessShmParams {
    #[serde(default)]
    pub shm_name: Option<String>,
    #[serde(default)]
    pub camera: Option<String>,
    #[serde(default)]
    pub frame_time: Option<f64>,
    #[serde(default)]
    pub width: usize,
    #[serde(default)]
    pub height: usize,
    pub bbox: [i32; 4],
    #[serde(default = "default_process_mode")]
    pub mode: FaceProcessMode,
    #[serde(default = "default_detection_threshold")]
    pub detection_threshold: f32,
    #[serde(default)]
    pub min_area: i64,
    #[serde(default)]
    pub return_crop: bool,
    #[serde(default)]
    pub raw_rgb_bytes: usize,
    #[serde(default)]
    pub crop_width: usize,
    #[serde(default)]
    pub crop_height: usize,
}

fn default_process_mode() -> FaceProcessMode {
    FaceProcessMode::Manual
}

fn default_detection_threshold() -> f32 {
    0.7
}

/// Result returned by `face_process_shm`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct FaceProcessShmResult {
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub face_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub face_box: Option<[i32; 4]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub face_area: Option<i64>,
    #[serde(default)]
    pub crop_width: usize,
    #[serde(default)]
    pub crop_height: usize,
    #[serde(default)]
    pub crop_bytes: usize,
}

impl FaceProcessShmResult {
    fn status_only(status: &str) -> Self {
        Self {
            status: status.to_string(),
            reason: None,
            face_name: None,
            score: None,
            face_box: None,
            face_area: None,
            crop_width: 0,
            crop_height: 0,
            crop_bytes: 0,
        }
    }
}

/// Result returned by `face_recognize` and `face_reprocess`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct FaceMatchResult {
    pub found: bool,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub face_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
}

/// Result returned by `face_detect_crop`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct FaceDetectCropResult {
    pub found: bool,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bbox: Option<[i32; 4]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub landmarks: Option<[[f32; 2]; 5]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<f32>,
}

#[derive(Clone, Debug)]
struct FaceRuntimeConfig {
    detector_model_id: u64,
    detector_input_name: String,
    embedder_model_id: u64,
    embedder_input_name: String,
    face_dir: PathBuf,
    unknown_score: f64,
    blur_confidence_filter: bool,
}

enum GalleryState {
    Empty,
    Building {
        generation: u64,
    },
    Ready {
        generation: u64,
        centroids: Arc<HashMap<String, Vec<f32>>>,
    },
}

/// End-to-end native Rust face recognition engine sharing the ONNX [`ModelRunner`].
pub struct FaceEngine {
    runner: Arc<dyn ModelRunner>,
    shm: Mutex<ShmCropReader>,
    config: RwLock<Option<FaceRuntimeConfig>>,
    gallery: Arc<Mutex<GalleryState>>,
    gallery_gen: Arc<AtomicU64>,
}

impl FaceEngine {
    pub fn new(runner: Arc<dyn ModelRunner>, shm_dir: PathBuf) -> Self {
        Self {
            runner,
            shm: Mutex::new(ShmCropReader::new(shm_dir)),
            config: RwLock::new(None),
            gallery: Arc::new(Mutex::new(GalleryState::Empty)),
            gallery_gen: Arc::new(AtomicU64::new(1)),
        }
    }

    fn require_config(&self) -> Result<FaceRuntimeConfig, String> {
        let cfg = self.config.read().unwrap_or_else(|p| p.into_inner());
        cfg.clone()
            .ok_or_else(|| "face engine not configured".to_string())
    }

    /// Load SCRFD and ArcFace/MobileFaceNet models into the shared session store,
    /// store runtime settings, and trigger initial gallery build if needed.
    pub fn configure(&self, params: FaceConfigureParams) -> Result<FaceConfigureResult, String> {
        let det_loaded = self.runner.load_model(
            params.detector_path,
            params.detector_device,
            "scrfd".to_string(),
        )?;
        let emb_loaded = self.runner.load_model(
            params.embedder_path,
            params.embedder_device,
            params.embedder_model_type,
        )?;

        let detector_input_name = det_loaded
            .inputs
            .first()
            .map(|i| i.name.clone())
            .unwrap_or_else(|| "input.1".to_string());
        let embedder_input_name = emb_loaded
            .inputs
            .first()
            .map(|i| i.name.clone())
            .unwrap_or_else(|| "input.1".to_string());

        let new_cfg = FaceRuntimeConfig {
            detector_model_id: det_loaded.model_id,
            detector_input_name,
            embedder_model_id: emb_loaded.model_id,
            embedder_input_name,
            face_dir: params.face_dir,
            unknown_score: params.unknown_score,
            blur_confidence_filter: params.blur_confidence_filter,
        };

        let needs_rebuild = {
            let mut guard = self.config.write().unwrap_or_else(|p| p.into_inner());
            let changed = match guard.as_ref() {
                None => true,
                Some(prev) => {
                    prev.detector_model_id != new_cfg.detector_model_id
                        || prev.embedder_model_id != new_cfg.embedder_model_id
                        || prev.face_dir != new_cfg.face_dir
                        || prev.blur_confidence_filter != new_cfg.blur_confidence_filter
                }
            };
            *guard = Some(new_cfg.clone());
            changed
        };

        if needs_rebuild {
            self.clear_gallery();
            self.ensure_gallery_started(&new_cfg);
        }

        Ok(FaceConfigureResult {
            detector_model_id: det_loaded.model_id,
            detector_device: det_loaded.device,
            embedder_model_id: emb_loaded.model_id,
            embedder_device: emb_loaded.device,
        })
    }

    /// Clear cached gallery centroids so the next classification rebuilds them.
    pub fn clear_gallery(&self) {
        self.gallery_gen.fetch_add(1, Ordering::AcqRel);
        let mut state = self.gallery.lock().unwrap_or_else(|p| p.into_inner());
        *state = GalleryState::Empty;
    }

    /// Return ready centroids if available, or start a background build thread
    /// and return `None` if the gallery is still building.
    fn get_or_start_gallery(
        &self,
        cfg: &FaceRuntimeConfig,
    ) -> Option<Arc<HashMap<String, Vec<f32>>>> {
        let mut state = self.gallery.lock().unwrap_or_else(|p| p.into_inner());
        let current_gen = self.gallery_gen.load(Ordering::Acquire);

        match &*state {
            GalleryState::Ready {
                generation,
                centroids,
            } if *generation == current_gen => {
                return Some(centroids.clone());
            }
            GalleryState::Building { generation } if *generation == current_gen => {
                return None;
            }
            _ => {}
        }

        *state = GalleryState::Building {
            generation: current_gen,
        };
        drop(state);

        self.spawn_gallery_builder(cfg.clone(), current_gen);
        None
    }

    fn ensure_gallery_started(&self, cfg: &FaceRuntimeConfig) {
        let _ = self.get_or_start_gallery(cfg);
    }

    fn spawn_gallery_builder(&self, cfg: FaceRuntimeConfig, build_gen: u64) {
        let runner = self.runner.clone();
        let gallery = self.gallery.clone();
        let gallery_gen = self.gallery_gen.clone();

        let spawned = std::thread::Builder::new()
            .name("face:gallery".to_string())
            .spawn(move || {
                let centroids = build_gallery_sync(&*runner, &cfg);
                let mut state = gallery.lock().unwrap_or_else(|p| p.into_inner());
                if gallery_gen.load(Ordering::Acquire) == build_gen {
                    *state = GalleryState::Ready {
                        generation: build_gen,
                        centroids: Arc::new(centroids),
                    };
                }
            });

        if let Err(e) = spawned {
            warning!("Failed to spawn face gallery build thread: {e}");
            let mut state = self.gallery.lock().unwrap_or_else(|p| p.into_inner());
            if matches!(*state, GalleryState::Building { generation } if generation == build_gen) {
                *state = GalleryState::Empty;
            }
        }
    }

    /// Process a single tracked person/face crop from `/dev/shm` (or raw RGB bytes).
    pub fn process_shm(
        &self,
        params: FaceProcessShmParams,
        raw_rgb: &[u8],
    ) -> Result<(FaceProcessShmResult, Vec<u8>), String> {
        let cfg = self.require_config()?;

        let crop = if params.raw_rgb_bytes > 0 {
            let expected = params
                .crop_width
                .checked_mul(params.crop_height)
                .and_then(|v| v.checked_mul(3))
                .ok_or_else(|| "crop dimensions overflowed".to_string())?;
            if params.raw_rgb_bytes != expected || raw_rgb.len() != expected {
                return Err(format!(
                    "raw RGB payload length {} does not match {}x{}x3",
                    raw_rgb.len(),
                    params.crop_width,
                    params.crop_height
                ));
            }
            Image::from_data(params.crop_width, params.crop_height, 3, raw_rgb.to_vec())
        } else {
            let read = {
                let mut shm = self.shm.lock().unwrap_or_else(|p| p.into_inner());
                shm.read_crop(
                    params.shm_name.as_deref(),
                    params.camera.as_deref(),
                    params.frame_time,
                    params.width,
                    params.height,
                    params.bbox,
                )?
            };
            match read {
                Some((img, _)) => img,
                None => {
                    return Ok((
                        FaceProcessShmResult::status_only("frame_missing"),
                        Vec::new(),
                    ));
                }
            }
        };

        if crop.width == 0 || crop.height == 0 {
            return Ok((FaceProcessShmResult::status_only("no_face"), Vec::new()));
        }

        let (landmarks, face_box, save_box, face_area) = match params.mode {
            FaceProcessMode::Manual => {
                let Some(det) =
                    detect_largest(&*self.runner, &cfg, &crop, params.detection_threshold)?
                else {
                    return Ok((FaceProcessShmResult::status_only("no_face"), Vec::new()));
                };

                let area_check = box_area(det.face);
                if area_check < params.min_area {
                    let mut res = FaceProcessShmResult::status_only("too_small");
                    res.face_box = Some(det.face);
                    res.face_area = Some(area_check);
                    return Ok((res, Vec::new()));
                }

                let fw = (det.face[2] - det.face[0]).max(0) as i64;
                let fh = (det.face[3] - det.face[1]).max(0) as i64;
                if fw == 0 || fh == 0 {
                    return Ok((FaceProcessShmResult::status_only("no_face"), Vec::new()));
                }

                (det.landmarks, det.face, det.face, fw * fh)
            }
            FaceProcessMode::Attribute => {
                let area_check = box_area(params.bbox);
                if area_check < params.min_area {
                    let mut res = FaceProcessShmResult::status_only("too_small");
                    res.face_box = Some(params.bbox);
                    res.face_area = Some(area_check);
                    return Ok((res, Vec::new()));
                }

                let Some(det) =
                    detect_in_crop(&*self.runner, &cfg, &crop, params.detection_threshold)?
                else {
                    return Ok((FaceProcessShmResult::status_only("no_face"), Vec::new()));
                };

                let full_crop_box = [0, 0, crop.width as i32, crop.height as i32];
                let pixel_area = (crop.width * crop.height) as i64;
                (det.landmarks, params.bbox, full_crop_box, pixel_area)
            }
        };

        // Check yaw before warping so badly turned faces skip alignment cost.
        let turned = compute_yaw(&landmarks).abs();
        if turned > MAX_YAW {
            let mut res = FaceProcessShmResult::status_only("quality_issue");
            res.reason = Some(format!("turned away (yaw {turned:.2})"));
            res.face_box = Some(face_box);
            res.face_area = Some(face_area);
            return Ok((res, Vec::new()));
        }

        // Align once and reuse for both blur filtering and ArcFace embedding.
        let aligned = align_face(&crop, &landmarks, ARCFACE_INPUT_SIZE);
        if let Some(reason) =
            quality_issue_for_aligned(&landmarks, aligned.as_ref(), cfg.blur_confidence_filter)
        {
            let mut res = FaceProcessShmResult::status_only("quality_issue");
            res.reason = Some(reason);
            res.face_box = Some(face_box);
            res.face_area = Some(face_area);
            return Ok((res, Vec::new()));
        }
        let Some(aligned) = aligned else {
            let mut res = FaceProcessShmResult::status_only("quality_issue");
            res.reason = Some("could not be aligned".to_string());
            return Ok((res, Vec::new()));
        };

        let Some(centroids) = self.get_or_start_gallery(&cfg) else {
            return Ok((FaceProcessShmResult::status_only("building"), Vec::new()));
        };
        if centroids.is_empty() {
            return Ok((FaceProcessShmResult::status_only("building"), Vec::new()));
        }

        let emb = embed_aligned(&*self.runner, &cfg, &aligned)?;
        let Some((face_name, score)) = classify_embedding(&emb, &centroids, cfg.unknown_score)
        else {
            return Ok((FaceProcessShmResult::status_only("building"), Vec::new()));
        };

        let (crop_width, crop_height, crop_payload) = if params.return_crop {
            let face_crop = crop_rgb(&crop, save_box);
            (face_crop.width, face_crop.height, face_crop.data)
        } else {
            (0, 0, Vec::new())
        };

        let res = FaceProcessShmResult {
            status: "ok".to_string(),
            reason: None,
            face_name: Some(face_name),
            score: Some(score),
            face_box: Some(face_box),
            face_area: Some(face_area),
            crop_width,
            crop_height,
            crop_bytes: crop_payload.len(),
        };
        Ok((res, crop_payload))
    }

    /// Detect the largest face in an encoded image and classify it against the gallery.
    pub fn recognize(&self, image_bytes: &[u8], threshold: f32) -> Result<FaceMatchResult, String> {
        let cfg = self.require_config()?;
        let Ok(rgb) = decode_image_bytes_to_rgb(image_bytes) else {
            return Ok(FaceMatchResult {
                found: false,
                status: "invalid_image".to_string(),
                face_name: None,
                score: None,
            });
        };

        let Some(det) = detect_largest(&*self.runner, &cfg, &rgb, threshold)? else {
            return Ok(FaceMatchResult {
                found: false,
                status: "no_face".to_string(),
                face_name: None,
                score: None,
            });
        };

        let Some(centroids) = self.get_or_start_gallery(&cfg) else {
            return Ok(FaceMatchResult {
                found: false,
                status: "building".to_string(),
                face_name: None,
                score: None,
            });
        };
        if centroids.is_empty() {
            return Ok(FaceMatchResult {
                found: false,
                status: "building".to_string(),
                face_name: None,
                score: None,
            });
        }

        let Some(aligned) = align_face(&rgb, &det.landmarks, ARCFACE_INPUT_SIZE) else {
            return Ok(FaceMatchResult {
                found: false,
                status: "not_recognized".to_string(),
                face_name: None,
                score: None,
            });
        };

        let emb = embed_aligned(&*self.runner, &cfg, &aligned)?;
        let Some((face_name, score)) = classify_embedding(&emb, &centroids, cfg.unknown_score)
        else {
            return Ok(FaceMatchResult {
                found: false,
                status: "not_recognized".to_string(),
                face_name: None,
                score: None,
            });
        };

        Ok(FaceMatchResult {
            found: true,
            status: "ok".to_string(),
            face_name: Some(face_name),
            score: Some(score),
        })
    }

    /// Detect the largest face bbox in an encoded image (used by `register_face`).
    pub fn detect_crop(
        &self,
        image_bytes: &[u8],
        threshold: f32,
    ) -> Result<FaceDetectCropResult, String> {
        let cfg = self.require_config()?;
        let Ok(rgb) = decode_image_bytes_to_rgb(image_bytes) else {
            return Ok(FaceDetectCropResult {
                found: false,
                status: "invalid_image".to_string(),
                bbox: None,
                landmarks: None,
                score: None,
            });
        };

        let Some(det) = detect_largest(&*self.runner, &cfg, &rgb, threshold)? else {
            return Ok(FaceDetectCropResult {
                found: false,
                status: "no_face".to_string(),
                bbox: None,
                landmarks: None,
                score: None,
            });
        };

        Ok(FaceDetectCropResult {
            found: true,
            status: "ok".to_string(),
            bbox: Some(det.face),
            landmarks: Some(det.landmarks),
            score: Some(det.score),
        })
    }

    /// Reprocess an existing tight face crop file on disk via `detect_in_crop` + classify.
    pub fn reprocess(&self, image_path: &Path, threshold: f32) -> Result<FaceMatchResult, String> {
        let cfg = self.require_config()?;
        let Ok(rgb) = open_image_file_to_rgb(image_path) else {
            return Ok(FaceMatchResult {
                found: false,
                status: "invalid_image".to_string(),
                face_name: None,
                score: None,
            });
        };

        let Some(centroids) = self.get_or_start_gallery(&cfg) else {
            return Ok(FaceMatchResult {
                found: false,
                status: "building".to_string(),
                face_name: None,
                score: None,
            });
        };
        if centroids.is_empty() {
            return Ok(FaceMatchResult {
                found: false,
                status: "building".to_string(),
                face_name: None,
                score: None,
            });
        }

        let Some(det) = detect_in_crop(&*self.runner, &cfg, &rgb, threshold)? else {
            return Ok(FaceMatchResult {
                found: false,
                status: "no_face".to_string(),
                face_name: None,
                score: None,
            });
        };

        let Some(aligned) = align_face(&rgb, &det.landmarks, ARCFACE_INPUT_SIZE) else {
            return Ok(FaceMatchResult {
                found: false,
                status: "no_face".to_string(),
                face_name: None,
                score: None,
            });
        };

        let emb = embed_aligned(&*self.runner, &cfg, &aligned)?;
        let Some((face_name, score)) = classify_embedding(&emb, &centroids, cfg.unknown_score)
        else {
            return Ok(FaceMatchResult {
                found: false,
                status: "building".to_string(),
                face_name: None,
                score: None,
            });
        };

        Ok(FaceMatchResult {
            found: true,
            status: "ok".to_string(),
            face_name: Some(face_name),
            score: Some(score),
        })
    }
}

fn detect_all(
    runner: &dyn ModelRunner,
    cfg: &FaceRuntimeConfig,
    rgb: &Image,
    threshold: f32,
) -> Result<Vec<FaceDetection>, String> {
    let Some((tensor, scale)) = preprocess_scrfd(rgb) else {
        return Ok(Vec::new());
    };

    let inputs = vec![NativeInput::F32 {
        name: cfg.detector_input_name.clone(),
        shape: vec![1, 3, SCRFD_INPUT_SIZE, SCRFD_INPUT_SIZE],
        data: tensor,
    }];
    let outputs = runner.run_native(cfg.detector_model_id, inputs)?;
    postprocess_scrfd(&outputs, threshold, scale, rgb.width, rgb.height)
}

fn detect_largest(
    runner: &dyn ModelRunner,
    cfg: &FaceRuntimeConfig,
    rgb: &Image,
    threshold: f32,
) -> Result<Option<FaceDetection>, String> {
    let faces = detect_all(runner, cfg, rgb, threshold)?;
    Ok(faces.into_iter().max_by_key(|f| box_area(f.face)))
}

fn detect_in_crop(
    runner: &dyn ModelRunner,
    cfg: &FaceRuntimeConfig,
    crop: &Image,
    threshold: f32,
) -> Result<Option<FaceDetection>, String> {
    if crop.width == 0 || crop.height == 0 {
        return Ok(None);
    }

    let pad_x = (crop.width as f64 * CROP_PADDING) as usize;
    let pad_y = (crop.height as f64 * CROP_PADDING) as usize;
    let padded = pad_rgb_black(crop, pad_x, pad_y);

    let Some(det) = detect_largest(runner, cfg, &padded, threshold)? else {
        return Ok(None);
    };

    let px = pad_x as i32;
    let py = pad_y as i32;
    let w = crop.width as i32;
    let h = crop.height as i32;

    let mut landmarks = [[0.0f32; 2]; 5];
    for i in 0..5 {
        landmarks[i] = [
            det.landmarks[i][0] - pad_x as f32,
            det.landmarks[i][1] - pad_y as f32,
        ];
    }

    Ok(Some(FaceDetection {
        face: [
            (det.face[0] - px).clamp(0, w),
            (det.face[1] - py).clamp(0, h),
            (det.face[2] - px).clamp(0, w),
            (det.face[3] - py).clamp(0, h),
        ],
        landmarks,
        score: det.score,
    }))
}

fn embed_aligned(
    runner: &dyn ModelRunner,
    cfg: &FaceRuntimeConfig,
    aligned_rgb: &Image,
) -> Result<Vec<f32>, String> {
    let tensor = preprocess_arcface(aligned_rgb)?;
    let inputs = vec![NativeInput::F32 {
        name: cfg.embedder_input_name.clone(),
        shape: vec![1, 3, ARCFACE_INPUT_SIZE, ARCFACE_INPUT_SIZE],
        data: tensor,
    }];
    let outputs = runner.run_native(cfg.embedder_model_id, inputs)?;
    let first = outputs
        .first()
        .ok_or_else(|| "face embedder returned no outputs".to_string())?;
    Ok(l2_normalize(&first.data))
}

fn build_gallery_sync(
    runner: &dyn ModelRunner,
    cfg: &FaceRuntimeConfig,
) -> HashMap<String, Vec<f32>> {
    let mut centroids = HashMap::new();
    let Ok(entries) = std::fs::read_dir(&cfg.face_dir) else {
        log_debug(&format!(
            "Face directory {} is not readable yet",
            cfg.face_dir.display()
        ));
        return centroids;
    };

    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Some(name) = entry.file_name().to_str().map(String::from) else {
            continue;
        };
        if name == "train" {
            continue;
        }

        let Ok(files) = std::fs::read_dir(&path) else {
            continue;
        };

        let mut usable: Vec<Vec<f32>> = Vec::new();
        let mut poor: Vec<Vec<f32>> = Vec::new();

        for file in files.flatten() {
            let file_path = file.path();
            if !file_path.is_file() {
                continue;
            }
            let Ok(rgb) = open_image_file_to_rgb(&file_path) else {
                continue;
            };
            let Ok(Some(det)) = detect_in_crop(runner, cfg, &rgb, 0.5) else {
                continue;
            };
            let Some(aligned) = align_face(&rgb, &det.landmarks, ARCFACE_INPUT_SIZE) else {
                continue;
            };
            let Ok(emb) = embed_aligned(runner, cfg, &aligned) else {
                continue;
            };

            if quality_issue_for_aligned(&det.landmarks, Some(&aligned), cfg.blur_confidence_filter)
                .is_none()
            {
                usable.push(emb);
            } else {
                poor.push(emb);
            }
        }

        if !usable.is_empty() && !poor.is_empty() {
            log_debug(&format!(
                "Leaving {} poor quality faces of {} out of the model",
                poor.len(),
                name
            ));
        }

        let chosen = if !usable.is_empty() { usable } else { poor };
        if !chosen.is_empty() {
            let centroid = build_class_mean(
                &chosen,
                DEFAULT_TRIM,
                DEFAULT_OUTLIER_THRESHOLD,
                DEFAULT_MIN_KEEP_FRAC,
                DEFAULT_MAX_ITERS,
            );
            centroids.insert(name, centroid);
        }
    }

    log_debug(&format!(
        "Finished building the face recognition gallery ({} people)",
        centroids.len()
    ));
    centroids
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;
    use std::time::{Duration, Instant};

    use image::{ImageFormat, Rgb, RgbImage};

    use super::*;
    use crate::enrichment::{IoMeta, LoadModelResult};
    use crate::track::image::{ColorOrder, yuv420_to_rgb};

    fn scrfd_outputs(faces: &[(usize, usize, f32, f32)]) -> Vec<NativeOutput> {
        let mut outputs = Vec::with_capacity(9);
        let sizes: [usize; 3] = SCRFD_STRIDES.map(|s| (SCRFD_INPUT_SIZE / s).pow(2) * 2);

        for (i, &sz) in sizes.iter().enumerate() {
            outputs.push(NativeOutput {
                name: format!("score_{i}"),
                shape: vec![sz, 1],
                data: vec![0.0f32; sz],
            });
        }
        for (i, &sz) in sizes.iter().enumerate() {
            outputs.push(NativeOutput {
                name: format!("bbox_{i}"),
                shape: vec![sz, 4],
                data: vec![0.0f32; sz * 4],
            });
        }
        for (i, &sz) in sizes.iter().enumerate() {
            outputs.push(NativeOutput {
                name: format!("kps_{i}"),
                shape: vec![sz, 10],
                data: vec![0.0f32; sz * 10],
            });
        }

        let cols = SCRFD_INPUT_SIZE / 8;
        for &(x, y, score, half_box) in faces {
            let idx = ((y / 8) * cols + x / 8) * 2;
            outputs[0].data[idx] = score;
            for side in 0..4 {
                outputs[3].data[idx * 4 + side] = half_box / 8.0;
            }
            let box_size = half_box * 2.0;
            for j in 0..5 {
                let ox = FACE_TEMPLATE[j][0] * (box_size / FACE_TEMPLATE_SIZE) - half_box;
                let oy = FACE_TEMPLATE[j][1] * (box_size / FACE_TEMPLATE_SIZE) - half_box;
                outputs[6].data[idx * 10 + j * 2] = ox / 8.0;
                outputs[6].data[idx * 10 + j * 2 + 1] = oy / 8.0;
            }
        }

        outputs
    }

    #[test]
    fn scrfd_decode_nms_scaling_and_clamping() {
        // 1280x960 image scales by 0.5 to 640x480.
        let outputs = scrfd_outputs(&[(200, 120, 0.9, 20.0)]);
        let faces = postprocess_scrfd(&outputs, 0.5, 0.5, 1280, 960).unwrap();
        assert_eq!(faces.len(), 1);
        assert_eq!(faces[0].face, [360, 200, 440, 280]);
        assert!((faces[0].landmarks[2][0] - 400.0).abs() < 1.0);
        assert!((faces[0].score - 0.9).abs() < 1e-5);

        // Threshold filtering drops low scores.
        let low = scrfd_outputs(&[(200, 120, 0.4, 20.0)]);
        assert!(
            postprocess_scrfd(&low, 0.5, 1.0, 640, 640)
                .unwrap()
                .is_empty()
        );

        // Overlapping duplicate is suppressed by NMS.
        let dup = scrfd_outputs(&[(200, 200, 0.9, 20.0), (208, 200, 0.8, 20.0)]);
        let faces = postprocess_scrfd(&dup, 0.5, 1.0, 640, 640).unwrap();
        assert_eq!(faces.len(), 1);
        assert!((faces[0].score - 0.9).abs() < 1e-5);

        // Edge face box is clamped while landmarks remain unclamped.
        let edge = scrfd_outputs(&[(0, 0, 0.9, 20.0)]);
        let faces = postprocess_scrfd(&edge, 0.5, 1.0, 640, 640).unwrap();
        assert_eq!(faces[0].face[0], 0);
        assert_eq!(faces[0].face[1], 0);
        assert!(faces[0].landmarks[0][0] < 0.0);

        // Largest face selection uses inclusive box area.
        let multi = scrfd_outputs(&[(100, 100, 0.95, 20.0), (400, 400, 0.8, 40.0)]);
        let faces = postprocess_scrfd(&multi, 0.5, 1.0, 640, 640).unwrap();
        let largest = faces.into_iter().max_by_key(|f| box_area(f.face)).unwrap();
        assert_eq!(largest.face, [360, 360, 440, 440]);
    }

    #[test]
    fn align_face_warps_scaled_rotated_and_shifted_landmarks_onto_template() {
        for output_size in [112usize, 160] {
            let scale_out = output_size as f32 / FACE_TEMPLATE_SIZE;
            // Source landmarks: scaled 2x, rotated 15 degrees, shifted by (80, 30).
            let theta = 15.0f32.to_radians();
            let (sin_t, cos_t) = theta.sin_cos();
            let mut source = [[0.0f32; 2]; 5];
            for i in 0..5 {
                let x = FACE_TEMPLATE[i][0] * 2.0;
                let y = FACE_TEMPLATE[i][1] * 2.0;
                source[i] = [x * cos_t - y * sin_t + 80.0, x * sin_t + y * cos_t + 30.0];
            }

            let mut img = Image::new(360, 360, 3);
            for &[lx, ly] in &source {
                let cx = lx.round() as isize;
                let cy = ly.round() as isize;
                for dy in -4..=4 {
                    for dx in -4..=4 {
                        if dx * dx + dy * dy <= 16 {
                            let px = (cx + dx) as usize;
                            let py = (cy + dy) as usize;
                            let idx = (py * img.width + px) * 3;
                            img.data[idx..idx + 3].copy_from_slice(&[255, 255, 255]);
                        }
                    }
                }
            }

            let aligned = align_face(&img, &source, output_size).unwrap();
            assert_eq!(aligned.width, output_size);
            assert_eq!(aligned.height, output_size);

            for &[tx, ty] in &FACE_TEMPLATE {
                let gx = (tx * scale_out) as isize;
                let gy = (ty * scale_out) as isize;
                let mut peak = 0u8;
                for dy in -2..=2 {
                    for dx in -2..=2 {
                        let x = (gx + dx).clamp(0, output_size as isize - 1) as usize;
                        let y = (gy + dy).clamp(0, output_size as isize - 1) as usize;
                        peak = peak.max(aligned.data[(y * output_size + x) * 3]);
                    }
                }
                assert!(
                    peak > 200,
                    "landmark did not land near ({gx}, {gy}) at size {output_size}: peak={peak}"
                );
            }
        }

        // Degenerate collapsed landmarks return None.
        let img = Image::new(112, 112, 3);
        let collapsed = [[50.0, 50.0]; 5];
        assert!(align_face(&img, &collapsed, 112).is_none());
    }

    #[test]
    fn yaw_and_directional_blur_quality_checks() {
        // Frontal template has near-zero yaw.
        assert!(compute_yaw(&FACE_TEMPLATE).abs() < 0.02);

        // Turned face (nose aligned with right eye) exceeds MAX_YAW.
        let mut turned = FACE_TEMPLATE;
        turned[2][0] = turned[1][0];
        assert!(compute_yaw(&turned) > MAX_YAW);
        let issue = quality_issue_for_aligned(&turned, None, true).unwrap();
        assert!(issue.contains("turned away"));

        // Flat constant image has zero edge balance and is rejected when filter is on.
        let flat = Image::from_data(112, 112, 3, vec![128u8; 112 * 112 * 3]);
        assert_eq!(edge_balance(&flat), 0.0);
        let issue = quality_issue_for_aligned(&FACE_TEMPLATE, Some(&flat), true).unwrap();
        assert!(issue.contains("blurry"));
        assert!(quality_issue_for_aligned(&FACE_TEMPLATE, Some(&flat), false).is_none());

        // Isotropic random texture passes with high edge balance.
        let mut state: u64 = 0x1234_5678_9abc_def0;
        let mut detailed = Image::new(112, 112, 3);
        for px in &mut detailed.data {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            *px = (state >> 56) as u8;
        }
        assert!(edge_balance(&detailed) > 0.8);
        assert!(quality_issue_for_aligned(&FACE_TEMPLATE, Some(&detailed), true).is_none());

        // Horizontally smeared image (15px box blur along X) is rejected as blurry.
        let mut smeared = Image::new(112, 112, 3);
        for y in 0..112 {
            for x in 0..112 {
                for c in 0..3 {
                    let mut sum = 0u32;
                    for k in -7..=7isize {
                        let sx = reflect_101(x as isize + k, 112);
                        sum += detailed.data[(y * 112 + sx) * 3 + c] as u32;
                    }
                    smeared.data[(y * 112 + x) * 3 + c] = (sum / 15) as u8;
                }
            }
        }
        assert!(edge_balance(&smeared) < MIN_EDGE_BALANCE);
        let issue = quality_issue_for_aligned(&FACE_TEMPLATE, Some(&smeared), true).unwrap();
        assert!(issue.contains("blurry"));
    }

    #[test]
    fn build_class_mean_rejects_outliers_and_classifies_with_margin() {
        // 8 genuine embeddings around [1, 0, 0] plus 2 corrupted orthogonal/opposite ones.
        let mut embs: Vec<Vec<f32>> = (0..8)
            .map(|i| l2_normalize(&[1.0, (i as f32 - 3.5) * 0.02, 0.01]))
            .collect();
        embs.push(vec![0.0, 1.0, 0.0]);
        embs.push(vec![-1.0, 0.0, 0.0]);

        let centroid = build_class_mean(
            &embs,
            DEFAULT_TRIM,
            DEFAULT_OUTLIER_THRESHOLD,
            DEFAULT_MIN_KEEP_FRAC,
            DEFAULT_MAX_ITERS,
        );
        let norm: f32 = centroid.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
        assert!(
            centroid[0] > 0.995,
            "outliers should be dropped: {centroid:?}"
        );

        // Fewer than 5 embeddings still computes unit-normalized trimmed mean.
        let small = build_class_mean(
            &[vec![1.0, 0.0, 0.0], vec![0.8, 0.6, 0.0]],
            DEFAULT_TRIM,
            DEFAULT_OUTLIER_THRESHOLD,
            DEFAULT_MIN_KEEP_FRAC,
            DEFAULT_MAX_ITERS,
        );
        assert!((small.iter().map(|v| v * v).sum::<f32>().sqrt() - 1.0).abs() < 1e-5);

        // Classification picks closest person and matches sigmoid formula.
        let mut centroids = HashMap::new();
        centroids.insert("tom".to_string(), vec![1.0, 0.0, 0.0]);
        centroids.insert("sam".to_string(), vec![0.0, 1.0, 0.0]);

        let q = l2_normalize(&[0.9, 0.1, 0.4]);
        let (name, score) = classify_embedding(&q, &centroids, 0.8).unwrap();
        assert_eq!(name, "tom");
        let expected = (similarity_to_confidence(q[0] as f64) * 100.0).round_ties_even() / 100.0;
        assert!((score - expected).abs() < 1e-6);

        // Ambiguous query equidistant between tom and sam is clamped to unknown_score.
        let ambig = l2_normalize(&[1.0, 1.0, 0.2]);
        let (_, ambig_score) = classify_embedding(&ambig, &centroids, 0.8).unwrap();
        assert!(ambig_score <= 0.8);

        // Single-person gallery does not apply the margin clamp.
        let mut single = HashMap::new();
        single.insert("tom".to_string(), vec![1.0, 0.0, 0.0]);
        let q_single = l2_normalize(&[1.0, 0.05, 0.0]);
        let (_, single_score) = classify_embedding(&q_single, &single, 0.8).unwrap();
        assert!(single_score > 0.99);
    }

    #[test]
    fn i420_crop_matches_full_frame_conversion_pixel_for_pixel() {
        let w = 64usize;
        let h = 48usize;
        let mut i420 = vec![0u8; w * h * 3 / 2];
        for (i, b) in i420.iter_mut().enumerate() {
            *b = ((i * 37 + 13) % 256) as u8;
        }

        let full_rgb = yuv420_to_rgb(&i420, w, h, ColorOrder::Rgb);
        let bbox = [11, 7, 45, 39];
        let (crop, clamped) = i420_crop_to_rgb(&i420, w, h, bbox).unwrap();
        assert_eq!(clamped, bbox);
        assert_eq!(crop.width, 34);
        assert_eq!(crop.height, 32);

        for y in 0..crop.height {
            for x in 0..crop.width {
                let c_idx = (y * crop.width + x) * 3;
                let f_idx = ((y + 7) * w + (x + 11)) * 3;
                assert_eq!(
                    &crop.data[c_idx..c_idx + 3],
                    &full_rgb.data[f_idx..f_idx + 3],
                    "mismatch at ({x}, {y})"
                );
            }
        }

        // Out-of-bounds bbox is clamped cleanly.
        let (edge_crop, edge_clamped) = i420_crop_to_rgb(&i420, w, h, [-5, -3, 10, 8]).unwrap();
        assert_eq!(edge_clamped, [0, 0, 10, 8]);
        assert_eq!((edge_crop.width, edge_crop.height), (10, 8));
    }

    struct StubFaceRunner {
        next_id: AtomicU64,
        det_id: AtomicU64,
        emb_id: AtomicU64,
    }

    impl StubFaceRunner {
        fn new() -> Self {
            Self {
                next_id: AtomicU64::new(1),
                det_id: AtomicU64::new(0),
                emb_id: AtomicU64::new(0),
            }
        }
    }

    impl ModelRunner for StubFaceRunner {
        fn load_model(
            &self,
            _path: PathBuf,
            device: String,
            model_type: String,
        ) -> Result<LoadModelResult, String> {
            let id = self.next_id.fetch_add(1, Ordering::Relaxed);
            if model_type == "scrfd" {
                self.det_id.store(id, Ordering::Relaxed);
            } else {
                self.emb_id.store(id, Ordering::Relaxed);
            }
            Ok(LoadModelResult {
                model_id: id,
                device: if device.is_empty() {
                    "CPU".to_string()
                } else {
                    device
                },
                inputs: vec![IoMeta {
                    name: "input.1".to_string(),
                    dtype: "f32".to_string(),
                    shape: vec![Some(1), Some(3), Some(112), Some(112)],
                }],
                outputs: vec![],
            })
        }

        fn run_native(
            &self,
            model_id: u64,
            inputs: Vec<NativeInput>,
        ) -> Result<Vec<NativeOutput>, String> {
            if model_id == self.det_id.load(Ordering::Relaxed) {
                // Return one centered frontal face in the 640x640 input.
                return Ok(scrfd_outputs(&[(320, 320, 0.95, 160.0)]));
            }

            // Produce an embedding driven by average R vs B intensity in the aligned face.
            let NativeInput::F32 { data, .. } = &inputs[0] else {
                return Err("expected f32 input".to_string());
            };
            let plane = ARCFACE_INPUT_SIZE * ARCFACE_INPUT_SIZE;
            let mean_r: f32 = data[..plane].iter().sum::<f32>() / plane as f32;
            let mean_b: f32 = data[2 * plane..3 * plane].iter().sum::<f32>() / plane as f32;
            let emb = if mean_r >= mean_b {
                vec![1.0, 0.0, 0.0, 0.0]
            } else {
                vec![0.0, 1.0, 0.0, 0.0]
            };
            Ok(vec![NativeOutput {
                name: "embedding".to_string(),
                shape: vec![1, 4],
                data: emb,
            }])
        }
    }

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("frigate-face-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_textured_png(path: &Path, red_dominant: bool) {
        let mut img = RgbImage::new(160, 160);
        for y in 0..160u32 {
            for x in 0..160u32 {
                let checker = if ((x / 4) + (y / 4)) % 2 == 0 {
                    40u8
                } else {
                    0u8
                };
                let rgb = if red_dominant {
                    Rgb([210 + checker, 40 + checker, 20 + checker])
                } else {
                    Rgb([20 + checker, 40 + checker, 210 + checker])
                };
                img.put_pixel(x, y, rgb);
            }
        }
        img.save(path).unwrap();
    }

    fn encode_textured_png(red_dominant: bool) -> Vec<u8> {
        let mut img = RgbImage::new(160, 160);
        for y in 0..160u32 {
            for x in 0..160u32 {
                let checker = if ((x / 4) + (y / 4)) % 2 == 0 {
                    40u8
                } else {
                    0u8
                };
                let rgb = if red_dominant {
                    Rgb([210 + checker, 40 + checker, 20 + checker])
                } else {
                    Rgb([20 + checker, 40 + checker, 210 + checker])
                };
                img.put_pixel(x, y, rgb);
            }
        }
        let mut buf = Cursor::new(Vec::new());
        img.write_to(&mut buf, ImageFormat::Png).unwrap();
        buf.into_inner()
    }

    #[test]
    fn face_engine_gallery_build_shm_crop_recognize_detect_and_reprocess() {
        let dir = temp_dir("engine");
        let shm_dir = dir.join("shm");
        let face_dir = dir.join("faces");
        std::fs::create_dir_all(&shm_dir).unwrap();
        std::fs::create_dir_all(face_dir.join("alice")).unwrap();
        std::fs::create_dir_all(face_dir.join("bob")).unwrap();
        std::fs::create_dir_all(face_dir.join("train")).unwrap();

        write_textured_png(&face_dir.join("alice/a1.png"), true);
        write_textured_png(&face_dir.join("bob/b1.png"), false);
        // Files in train/ must be ignored when building the gallery.
        write_textured_png(&face_dir.join("train/ignored.png"), true);

        let runner = Arc::new(StubFaceRunner::new());
        let engine = FaceEngine::new(runner, shm_dir.clone());

        let cfg_res = engine
            .configure(FaceConfigureParams {
                detector_path: PathBuf::from("/models/scrfd.onnx"),
                detector_device: "CPU".to_string(),
                embedder_path: PathBuf::from("/models/arcface.onnx"),
                embedder_device: "CPU".to_string(),
                embedder_model_type: "arcface".to_string(),
                face_dir: face_dir.clone(),
                unknown_score: 0.8,
                blur_confidence_filter: true,
            })
            .unwrap();
        assert_eq!(cfg_res.detector_device, "CPU");
        assert_eq!(cfg_res.embedder_device, "CPU");

        // Wait briefly for the background gallery builder thread to finish.
        let deadline = Instant::now() + Duration::from_secs(5);
        let alice_bytes = encode_textured_png(true);
        let rec = loop {
            let res = engine.recognize(&alice_bytes, 0.5).unwrap();
            if res.status != "building" || Instant::now() >= deadline {
                break res;
            }
            std::thread::sleep(Duration::from_millis(10));
        };
        assert!(rec.found);
        assert_eq!(rec.face_name.as_deref(), Some("alice"));
        assert!(rec.score.unwrap() > 0.99);

        // detect_crop returns the face box.
        let crop_det = engine.detect_crop(&alice_bytes, 0.5).unwrap();
        assert!(crop_det.found);
        assert!(crop_det.bbox.is_some());

        // reprocess classifies an image file on disk via detect_in_crop.
        let reproc = engine.reprocess(&face_dir.join("bob/b1.png"), 0.5).unwrap();
        assert!(reproc.found);
        assert_eq!(reproc.face_name.as_deref(), Some("bob"));

        // Write a real I420 frame and ledger in shm_dir and verify zero-copy SHM crop!
        let fw = 200usize;
        let fh = 200usize;
        let mut i420 = vec![0u8; fw * fh * 3 / 2];
        // Textured high-V (reddish) frame in YUV420: alternating Y to pass blur check.
        for y in 0..fh {
            for x in 0..fw {
                i420[y * fw + x] = if ((x / 4) + (y / 4)) % 2 == 0 {
                    140
                } else {
                    90
                };
            }
        }
        let y_len = fw * fh;
        let uv_len = (fw / 2) * (fh / 2);
        // Low U (blue), high V (red) -> red-dominant RGB -> matches "alice".
        i420[y_len..y_len + uv_len].fill(60);
        i420[y_len + uv_len..].fill(220);

        let frame_time = 1700000123.5f64;
        std::fs::write(shm_dir.join("front_frame1"), &i420).unwrap();
        let mut ledger = Vec::new();
        ledger.extend_from_slice(&0.0f64.to_ne_bytes());
        ledger.extend_from_slice(&frame_time.to_ne_bytes());
        std::fs::write(shm_dir.join("front_frame_times"), &ledger).unwrap();

        // Lookup by (camera, frame_time) without explicit shm_name.
        let (shm_res, crop_bytes) = engine
            .process_shm(
                FaceProcessShmParams {
                    shm_name: None,
                    camera: Some("front".to_string()),
                    frame_time: Some(frame_time),
                    width: fw,
                    height: fh,
                    bbox: [20, 20, 180, 180],
                    mode: FaceProcessMode::Manual,
                    detection_threshold: 0.7,
                    min_area: 100,
                    return_crop: true,
                    raw_rgb_bytes: 0,
                    crop_width: 0,
                    crop_height: 0,
                },
                &[],
            )
            .unwrap();
        assert_eq!(shm_res.status, "ok");
        assert_eq!(shm_res.face_name.as_deref(), Some("alice"));
        assert!(shm_res.crop_bytes > 0);
        assert_eq!(crop_bytes.len(), shm_res.crop_bytes);
        assert_eq!(
            crop_bytes.len(),
            shm_res.crop_width * shm_res.crop_height * 3
        );

        // Stale frame_time returns frame_missing without erroring.
        let (stale_res, _) = engine
            .process_shm(
                FaceProcessShmParams {
                    shm_name: Some("front_frame1".to_string()),
                    camera: Some("front".to_string()),
                    frame_time: Some(frame_time + 1.0),
                    width: fw,
                    height: fh,
                    bbox: [20, 20, 180, 180],
                    mode: FaceProcessMode::Manual,
                    detection_threshold: 0.7,
                    min_area: 100,
                    return_crop: false,
                    raw_rgb_bytes: 0,
                    crop_width: 0,
                    crop_height: 0,
                },
                &[],
            )
            .unwrap();
        assert_eq!(stale_res.status, "frame_missing");

        // min_area check rejects too-small faces.
        let (small_res, _) = engine
            .process_shm(
                FaceProcessShmParams {
                    shm_name: Some("front_frame1".to_string()),
                    camera: Some("front".to_string()),
                    frame_time: Some(frame_time),
                    width: fw,
                    height: fh,
                    bbox: [20, 20, 180, 180],
                    mode: FaceProcessMode::Manual,
                    detection_threshold: 0.7,
                    min_area: 999_999,
                    return_crop: false,
                    raw_rgb_bytes: 0,
                    crop_width: 0,
                    crop_height: 0,
                },
                &[],
            )
            .unwrap();
        assert_eq!(small_res.status, "too_small");

        // Attribute mode + raw_rgb fallback + quality_issue rejection on flat crop.
        let mut textured_rgb = vec![0u8; 80 * 80 * 3];
        for y in 0..80 {
            for x in 0..80 {
                let c = if ((x / 4) + (y / 4)) % 2 == 0 {
                    220u8
                } else {
                    40u8
                };
                let idx = (y * 80 + x) * 3;
                textured_rgb[idx] = c;
                textured_rgb[idx + 1] = 20;
                textured_rgb[idx + 2] = 10;
            }
        }
        let (attr_res, attr_crop) = engine
            .process_shm(
                FaceProcessShmParams {
                    shm_name: None,
                    camera: None,
                    frame_time: None,
                    width: 0,
                    height: 0,
                    bbox: [10, 10, 90, 90],
                    mode: FaceProcessMode::Attribute,
                    detection_threshold: 0.7,
                    min_area: 100,
                    return_crop: true,
                    raw_rgb_bytes: textured_rgb.len(),
                    crop_width: 80,
                    crop_height: 80,
                },
                &textured_rgb,
            )
            .unwrap();
        assert_eq!(attr_res.status, "ok");
        assert_eq!(attr_res.face_name.as_deref(), Some("alice"));
        assert_eq!(attr_res.face_area, Some(80 * 80));
        assert_eq!(attr_crop.len(), 80 * 80 * 3);

        let flat_rgb = vec![128u8; 80 * 80 * 3];
        let (blur_res, _) = engine
            .process_shm(
                FaceProcessShmParams {
                    shm_name: None,
                    camera: None,
                    frame_time: None,
                    width: 0,
                    height: 0,
                    bbox: [10, 10, 90, 90],
                    mode: FaceProcessMode::Attribute,
                    detection_threshold: 0.7,
                    min_area: 100,
                    return_crop: false,
                    raw_rgb_bytes: flat_rgb.len(),
                    crop_width: 80,
                    crop_height: 80,
                },
                &flat_rgb,
            )
            .unwrap();
        assert_eq!(blur_res.status, "quality_issue");
        assert!(blur_res.reason.as_deref().unwrap().contains("blurry"));

        // clear_gallery drops centroids so next call triggers rebuild.
        engine.clear_gallery();
        let after_clear = engine.recognize(&alice_bytes, 0.5).unwrap();
        assert!(after_clear.status == "building" || after_clear.status == "ok");

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn detect_in_crop_pads_by_half_and_subtracts_padding_from_results() {
        // Crop is 80x100 -> padded by pad_x=40, pad_y=50 -> 160x200.
        // Scale for 160x200 into 640 is 640 / 200 = 3.2.
        // Place a face at (320, 320) with half_box=160 in 640 space:
        // In padded 160x200 coords: box = [160/3.2, 160/3.2, 480/3.2, 480/3.2] = [50, 50, 150, 150].
        // Subtracting (40, 50) and clamping to (80, 100): [10, 0, 80, 100].
        let runner = StubFaceRunner::new();
        runner
            .load_model(
                PathBuf::from("/scrfd.onnx"),
                "CPU".to_string(),
                "scrfd".to_string(),
            )
            .unwrap();
        let cfg = FaceRuntimeConfig {
            detector_model_id: 1,
            detector_input_name: "input.1".to_string(),
            embedder_model_id: 2,
            embedder_input_name: "input.1".to_string(),
            face_dir: PathBuf::new(),
            unknown_score: 0.8,
            blur_confidence_filter: true,
        };
        let crop = Image::new(80, 100, 3);
        let det = detect_in_crop(&runner, &cfg, &crop, 0.5).unwrap().unwrap();
        assert_eq!(det.face, [10, 0, 80, 100]);
        // Nose landmark (index 2) is at center (320/3.2 - 40, 320/3.2 - 50) = (~60, ~50).
        assert!((det.landmarks[2][0] - 60.0).abs() < 2.0);
        assert!((det.landmarks[2][1] - 64.0).abs() < 20.0);
    }
}
