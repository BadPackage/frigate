//! Color histograms of object boxes, which the PTZ tracker re-identifies
//! objects with (`get_histogram` and `cv2.compareHist`).

use super::image::{ColorOrder, yuv420_to_rgb};

pub const BINS: usize = 512;

/// The normalized 8x8x8 BGR histogram of a box in an I420 frame. Box edges
/// widen to even coordinates to keep the chroma aligned.
pub fn histogram(frame: &[u8], width: usize, height: usize, b: [i64; 4]) -> Vec<f32> {
    let (w, h) = (width as i64, height as i64);
    let x_min = (b[0].div_euclid(2) * 2).max(0);
    let y_min = (b[1].div_euclid(2) * 2).max(0);
    let x_max = ((b[2] + 1).div_euclid(2) * 2).min(w);
    let y_max = ((b[3] + 1).div_euclid(2) * 2).min(h);

    if x_max - x_min < 2 || y_max - y_min < 2 {
        return vec![0.0; BINS];
    }

    let (x0, y0, x1, y1) = (
        x_min as usize,
        y_min as usize,
        x_max as usize,
        y_max as usize,
    );
    let (cw, ch) = (x1 - x0, y1 - y0);
    let mut crop = Vec::with_capacity(cw * ch * 3 / 2);

    for y in y0..y1 {
        crop.extend_from_slice(&frame[y * width + x0..y * width + x1]);
    }

    let uv_width = width / 2;

    for plane in 0..2 {
        let base = width * height + plane * (width * height / 4);

        for y in y0 / 2..y1 / 2 {
            crop.extend_from_slice(
                &frame[base + y * uv_width + x0 / 2..base + y * uv_width + x1 / 2],
            );
        }
    }

    let bgr = yuv420_to_rgb(&crop, cw, ch, ColorOrder::Bgr);
    let mut hist = vec![0f32; BINS];

    for px in bgr.data.as_chunks::<3>().0 {
        let i = ((px[0] >> 5) as usize) * 64 + ((px[1] >> 5) as usize) * 8 + (px[2] >> 5) as usize;
        hist[i] += 1.0;
    }

    let norm: f64 = hist
        .iter()
        .map(|&v| v as f64 * v as f64)
        .sum::<f64>()
        .sqrt();

    if norm > 0.0 {
        let scale = 1.0 / norm;

        for v in &mut hist {
            *v = (*v as f64 * scale) as f32;
        }
    }

    hist
}

/// `cv2.compareHist` with `HISTCMP_CORREL`.
pub fn correlation(a: &[f32], b: &[f32]) -> f64 {
    let (mut s1, mut s2, mut s11, mut s12, mut s22) = (0.0, 0.0, 0.0, 0.0, 0.0);

    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (x as f64, y as f64);
        s1 += x;
        s2 += y;
        s11 += x * x;
        s12 += x * y;
        s22 += y * y;
    }

    let scale = 1.0 / a.len() as f64;
    let num = s12 - s1 * s2 * scale;
    let denom2 = (s11 - s1 * s1 * scale) * (s22 - s2 * s2 * scale);

    if denom2.abs() > f64::EPSILON {
        num / denom2.sqrt()
    } else {
        1.0
    }
}
