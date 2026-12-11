//! Quality filters for aligned faces: head yaw from the landmarks and
//! directional blur from edge balance.

use crate::track::image::Image;

use super::align::FACE_TEMPLATE_SIZE;

/// Minimum directional edge-strength ratio to accept a face as unblurred.
pub const MIN_EDGE_BALANCE: f32 = 0.45;

/// Maximum nose offset in eye distances before rejecting a turned face.
pub const MAX_YAW: f32 = 0.45;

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
pub(super) fn reflect_101(mut idx: isize, len: usize) -> usize {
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
