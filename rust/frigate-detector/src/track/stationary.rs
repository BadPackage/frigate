//! Telling whether a stationary object really moved, ported from
//! frigate/track/stationary_classifier.py.

use std::collections::HashMap;
use std::f64::consts::PI;

use super::BoxI;
use super::image::{Image, Interpolation, gaussian_filter, resize};

/// IoU thresholds and history sizes of a group of labels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Thresholds {
    /// Below this IoU the object is active right away.
    pub known_active_iou: f64,
    /// Below this IoU a stationary object may have moved.
    pub stationary_check_iou: f64,
    /// Below this IoU an active object may have changed position.
    pub active_check_iou: f64,
    pub max_stationary_history: usize,
    pub motion_classifier_enabled: bool,
}

const DEFAULT: Thresholds = Thresholds {
    known_active_iou: 0.2,
    stationary_check_iou: 0.6,
    active_check_iou: 0.9,
    max_stationary_history: 10,
    motion_classifier_enabled: false,
};

/// `get_stationary_threshold`.
pub fn thresholds(label: &str) -> Thresholds {
    match label {
        // expected to be stationary
        "bbq_grill" | "package" | "waste_bin" => Thresholds {
            known_active_iou: 0.0,
            motion_classifier_enabled: true,
            ..DEFAULT
        },
        // active, but can stand still for long
        "bicycle" | "boat" | "car" | "motorcycle" | "tractor" | "truck" => Thresholds {
            active_check_iou: 0.75,
            motion_classifier_enabled: true,
            ..DEFAULT
        },
        // not expected to be stationary
        "license_plate" => Thresholds {
            known_active_iou: 0.9,
            stationary_check_iou: 0.9,
            max_stationary_history: 4,
            ..DEFAULT
        },
        _ => DEFAULT,
    }
}

pub const CROP_SIZE: usize = 96;
const NCC_KEEP_THRESHOLD: f64 = 0.90;
const NCC_ACTIVE_THRESHOLD: f64 = 0.85;
const SHIFT_KEEP_THRESHOLD: f64 = 0.02;
const SHIFT_ACTIVE_THRESHOLD: f64 = 0.04;
const DRIFT_ACTIVE_THRESHOLD: f64 = 0.12;
const CHANGED_FRAMES_TO_FLIP: u32 = 2;

/// The normalized luma of a box: clamped to the frame, resized to
/// [`CROP_SIZE`] square and blurred.
pub fn y_crop(frame: &[u8], width: usize, height: usize, b: BoxI) -> Image {
    let (w, h) = (width as i64, height as i64);
    let x1 = b[0].min(w - 1).max(0);
    let y1 = b[1].min(h - 1).max(0);
    let mut x2 = b[2].min(w - 1).max(0);
    let mut y2 = b[3].min(h - 1).max(0);

    if x2 <= x1 {
        x2 = (x1 + 1).min(w - 1);
    }

    if y2 <= y1 {
        y2 = (y1 + 1).min(h - 1);
    }

    let (cw, ch) = ((x2 - x1) as usize, (y2 - y1) as usize);
    let mut crop = Vec::with_capacity(cw * ch);

    for y in y1 as usize..y2 as usize {
        crop.extend_from_slice(&frame[y * width + x1 as usize..y * width + x2 as usize]);
    }

    let resized = resize(
        &Image::gray(cw, ch, crop),
        CROP_SIZE,
        CROP_SIZE,
        Interpolation::Area,
    );
    gaussian_filter(&resized, 0.5, None)
}

/// `cv2.matchTemplate` with `TM_CCOEFF_NORMED` on two images of one size.
pub fn ncc(image: &Image, template: &Image) -> f64 {
    let n = image.data.len() as f64;
    let mean_i = image.data.iter().map(|&v| v as f64).sum::<f64>() / n;
    let mean_t = template.data.iter().map(|&v| v as f64).sum::<f64>() / n;
    let (mut num, mut var_i, mut var_t) = (0.0, 0.0, 0.0);

    for (&a, &b) in image.data.iter().zip(&template.data) {
        let (a, b) = (a as f64 - mean_i, b as f64 - mean_t);
        num += a * b;
        var_i += a * a;
        var_t += b * b;
    }

    // OpenCV takes a flat template as a perfect match
    if var_t.sqrt() < f64::EPSILON {
        return 1.0;
    }

    let t = (var_i * var_t).sqrt();

    if t <= f64::EPSILON {
        return 0.0;
    }

    let r = num / t;

    if r.abs() < 1.0 {
        r
    } else if r.abs() < 1.125 {
        r.signum()
    } else {
        0.0
    }
}

/// `np.hanning(n)`.
fn hanning(n: usize) -> Vec<f64> {
    if n == 1 {
        return vec![1.0];
    }

    (0..n)
        .map(|i| {
            let k = 1.0 - n as f64 + 2.0 * i as f64;
            0.5 + 0.5 * (PI * k / (n as f64 - 1.0)).cos()
        })
        .collect()
}

/// A square 2D DFT, done as row then column transforms.
struct Dft {
    n: usize,
    cos: Vec<f64>,
    sin: Vec<f64>,
}

impl Dft {
    fn new(n: usize) -> Self {
        let angle = |k: usize| 2.0 * PI * k as f64 / n as f64;
        Self {
            n,
            cos: (0..n).map(|k| angle(k).cos()).collect(),
            sin: (0..n).map(|k| angle(k).sin()).collect(),
        }
    }

    /// Transform `re` and `im` in place: forward, or inverse without
    /// scaling.
    fn transform(&self, re: &mut [f64], im: &mut [f64], inverse: bool) {
        let n = self.n;
        let sign = if inverse { 1.0 } else { -1.0 };
        let mut out_re = vec![0f64; n];
        let mut out_im = vec![0f64; n];

        for pass in 0..2 {
            for line in 0..n {
                let at = |i: usize| {
                    if pass == 0 {
                        line * n + i
                    } else {
                        i * n + line
                    }
                };

                for (k, (or, oi)) in out_re.iter_mut().zip(out_im.iter_mut()).enumerate() {
                    let (mut sr, mut si) = (0.0, 0.0);

                    for j in 0..n {
                        let t = (k * j) % n;
                        let (c, s) = (self.cos[t], sign * self.sin[t]);
                        let (xr, xi) = (re[at(j)], im[at(j)]);
                        sr += xr * c - xi * s;
                        si += xr * s + xi * c;
                    }

                    *or = sr;
                    *oi = si;
                }

                for k in 0..n {
                    re[at(k)] = out_re[k];
                    im[at(k)] = out_im[k];
                }
            }
        }
    }
}

/// `cv2.phaseCorrelate` of two windowed images of `n` x `n`.
fn phase_correlate(dft: &Dft, a: &[f64], b: &[f64]) -> (f64, f64) {
    let n = dft.n;
    let (mut ar, mut ai) = (a.to_vec(), vec![0f64; n * n]);
    let (mut br, mut bi) = (b.to_vec(), vec![0f64; n * n]);
    dft.transform(&mut ar, &mut ai, false);
    dft.transform(&mut br, &mut bi, false);

    // the normalized cross power spectrum, A * conj(B) / |A * conj(B)|
    let mut cr = vec![0f64; n * n];
    let mut ci = vec![0f64; n * n];

    for i in 0..n * n {
        let pr = ar[i] * br[i] + ai[i] * bi[i];
        let pi = ai[i] * br[i] - ar[i] * bi[i];
        let mag = (pr * pr + pi * pi).sqrt();
        let denom = 1.0 / (mag * mag + f64::EPSILON);
        cr[i] = pr * mag * denom;
        ci[i] = pi * mag * denom;
    }

    dft.transform(&mut cr, &mut ci, true);

    // shift the zero frequency to the center
    let half = n / 2;
    let shifted = |x: usize, y: usize| cr[((y + half) % n) * n + (x + half) % n];
    let (mut peak, mut px, mut py) = (f64::NEG_INFINITY, 0usize, 0usize);

    for y in 0..n {
        for x in 0..n {
            let v = shifted(x, y);

            if v > peak {
                peak = v;
                px = x;
                py = y;
            }
        }
    }

    // the peak's weighted centroid over 5x5, for sub pixel accuracy
    let (x0, x1) = (px.saturating_sub(2), (px + 2).min(n - 1));
    let (y0, y1) = (py.saturating_sub(2), (py + 2).min(n - 1));
    let (mut cx, mut cy, mut sum) = (0.0, 0.0, 0.0);

    for y in y0..=y1 {
        for x in x0..=x1 {
            let v = shifted(x, y);
            cx += x as f64 * v;
            cy += y as f64 * v;
            sum += v;
        }
    }

    sum += f64::EPSILON;
    let center = n as f64 / 2.0;
    (center - cx / sum, center - cy / sum)
}

/// Compares the region of a stationary object with what it looked like when
/// it stopped, so a jittery box doesn't flip it to active.
pub struct MotionClassifier {
    anchors: HashMap<String, (BoxI, Image)>,
    changed_counts: HashMap<String, u32>,
    shift_histories: HashMap<String, Vec<f64>>,
    window: Vec<f64>,
    dft: Dft,
}

impl Default for MotionClassifier {
    fn default() -> Self {
        let hann = hanning(CROP_SIZE);
        let mut window = vec![0f64; CROP_SIZE * CROP_SIZE];

        for (y, wy) in hann.iter().enumerate() {
            for (x, wx) in hann.iter().enumerate() {
                window[y * CROP_SIZE + x] = wy * wx;
            }
        }

        Self {
            anchors: HashMap::new(),
            changed_counts: HashMap::new(),
            shift_histories: HashMap::new(),
            window,
            dft: Dft::new(CROP_SIZE),
        }
    }
}

impl MotionClassifier {
    pub fn has_anchor(&self, id: &str) -> bool {
        self.anchors.contains_key(id)
    }

    /// The phase correlation shift between two crops, in pixels.
    pub fn shift(&self, anchor: &Image, current: &Image) -> (f64, f64) {
        let window = |img: &Image| -> Vec<f64> {
            img.data
                .iter()
                .zip(&self.window)
                .map(|(&v, &w)| v as f64 * w)
                .collect()
        };
        phase_correlate(&self.dft, &window(anchor), &window(current))
    }

    /// Forget the anchor when the object becomes active.
    pub fn on_active(&mut self, id: &str) {
        self.anchors.remove(id);
        self.changed_counts.insert(id.to_string(), 0);
        self.shift_histories.insert(id.to_string(), Vec::new());
    }

    /// Drop all state of an object no longer tracked.
    pub fn forget(&mut self, id: &str) {
        self.anchors.remove(id);
        self.changed_counts.remove(id);
        self.shift_histories.remove(id);
    }

    pub fn clear(&mut self) {
        self.anchors.clear();
        self.changed_counts.clear();
        self.shift_histories.clear();
    }

    /// Remember what the object's (median) box looks like now.
    pub fn ensure_anchor(&mut self, id: &str, frame: &[u8], width: usize, height: usize, b: BoxI) {
        if !self.anchors.contains_key(id) {
            self.anchors
                .insert(id.to_string(), (b, y_crop(frame, width, height, b)));
            self.changed_counts.insert(id.to_string(), 0);
            self.shift_histories.insert(id.to_string(), Vec::new());
        }
    }

    /// True to keep the object stationary, false to flip it to active.
    pub fn evaluate(&mut self, id: &str, frame: &[u8], width: usize, height: usize) -> bool {
        let Some((anchor_box, anchor)) = self.anchors.get(id) else {
            return true;
        };

        let current = y_crop(frame, width, height, *anchor_box);
        let ncc = ncc(&current, anchor);
        let (sx, sy) = self.shift(anchor, &current);
        let shift = sx.hypot(sy) / CROP_SIZE as f64;

        let history = self.shift_histories.entry(id.to_string()).or_default();
        history.push(shift);

        if history.len() > 5 {
            history.drain(..history.len() - 5);
        }

        let drift: f64 = history.iter().sum();

        if ncc >= NCC_KEEP_THRESHOLD && shift < SHIFT_KEEP_THRESHOLD {
            self.changed_counts.insert(id.to_string(), 0);
            return true;
        }

        let moved = ncc < NCC_ACTIVE_THRESHOLD
            || shift >= SHIFT_ACTIVE_THRESHOLD
            || drift >= DRIFT_ACTIVE_THRESHOLD;

        if moved {
            let count = self.changed_counts.entry(id.to_string()).or_default();
            *count += 1;

            if *count >= CHANGED_FRAMES_TO_FLIP || drift >= DRIFT_ACTIVE_THRESHOLD {
                return false;
            }
        } else {
            self.changed_counts.insert(id.to_string(), 0);
        }

        true
    }
}
