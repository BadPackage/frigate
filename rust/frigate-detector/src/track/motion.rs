//! Frigate's improved motion detector, ported from
//! frigate/motion/improved_motion.py.

use serde::Deserialize;

use super::contours::external_contours;
use super::image::{Image, Interpolation, dilate3, gaussian_filter, resize};
use super::numeric::percentile_u8;
use super::{BoxI, Mask};

const CONTRAST_HISTORY: usize = 50;

/// The camera's motion settings, as Frigate sends them.
#[derive(Clone, Debug, Deserialize)]
pub struct MotionConfig {
    pub enabled: bool,
    pub threshold: i64,
    pub lightning_threshold: f64,
    #[serde(default)]
    pub skip_motion_threshold: Option<f64>,
    pub improve_contrast: bool,
    #[serde(default)]
    pub contour_area: Option<i64>,
    pub frame_alpha: f64,
    #[serde(default)]
    pub frame_height: Option<usize>,
    /// Pixels of the motion sized frame the masks cover, as run lengths.
    pub mask: Mask,
}

/// What the motion detector needs to know about an autotracking PTZ.
#[derive(Clone, Copy, Debug, Default)]
pub struct PtzMotion {
    pub autotracking: bool,
    pub motor_stopped: bool,
    pub stop_time: f64,
}

pub struct MotionDetector {
    pub config: MotionConfig,
    frame_width: usize,
    frame_height: usize,
    resize_factor: f64,
    width: usize,
    height: usize,
    mask: Vec<bool>,
    avg_frame: Vec<f32>,
    motion_frame_count: u32,
    calibrating: bool,
    contrast_values: [[u8; 2]; CONTRAST_HISTORY],
    contrast_index: usize,
    last_stop_time: Option<f64>,
}

impl MotionDetector {
    /// A detector for frames of `width` x `height` (the detect size).
    pub fn new(width: usize, height: usize, config: MotionConfig) -> Self {
        let motion_height = config.frame_height.unwrap_or(height).max(1);
        let motion_width = motion_height * width / height;
        let mut detector = Self {
            frame_width: width,
            frame_height: height,
            resize_factor: height as f64 / motion_height as f64,
            width: motion_width,
            height: motion_height,
            mask: Vec::new(),
            avg_frame: Vec::new(),
            motion_frame_count: 0,
            calibrating: true,
            contrast_values: [[0, 255]; CONTRAST_HISTORY],
            contrast_index: 0,
            last_stop_time: None,
            config,
        };
        detector.update_mask();
        detector
    }

    /// The motion frame size, which the mask has to match.
    pub fn size(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    pub fn is_calibrating(&self) -> bool {
        self.calibrating
    }

    /// Take new motion settings, which start a new calibration.
    pub fn update_config(&mut self, config: MotionConfig) {
        self.config = config;
        self.update_mask();
    }

    fn update_mask(&mut self) {
        self.mask = self.config.mask.decode(self.width * self.height);
        self.avg_frame = vec![0.0; self.width * self.height];
        self.calibrating = true;
        self.motion_frame_count = 0;
    }

    fn accumulate(&mut self, frame: &[u8], alpha: f64) {
        let alpha = alpha as f32;

        for (avg, &v) in self.avg_frame.iter_mut().zip(frame) {
            *avg = (v as f32 - *avg).mul_add(alpha, *avg);
        }
    }

    /// The motion boxes of an I420 frame of the detect size.
    pub fn detect(&mut self, frame: &[u8], ptz: PtzMotion) -> Vec<BoxI> {
        if !self.config.enabled {
            return Vec::new();
        }

        // while an autotracking PTZ moves, most of the frame counts as motion
        if ptz.autotracking && !ptz.motor_stopped {
            let (w, h) = (self.frame_width as f64, self.frame_height as f64);
            return vec![[
                (w * 0.1) as i64,
                (h * 0.1) as i64,
                (w * 0.9) as i64,
                (h * 0.9) as i64,
            ]];
        }

        let gray = Image::gray(
            self.frame_width,
            self.frame_height,
            frame[..self.frame_width * self.frame_height].to_vec(),
        );
        let mut resized = resize(&gray, self.width, self.height, Interpolation::Nearest);

        if self.config.improve_contrast {
            self.improve_contrast(&mut resized.data);
        }

        // masked pixels match the average frame at startup
        for (v, &masked) in resized.data.iter_mut().zip(&self.mask) {
            if masked {
                *v = 0;
            }
        }

        let resized = gaussian_filter(&resized, 1.0, Some(1));
        let threshold = self.config.threshold;
        let thresh: Vec<u8> = resized
            .data
            .iter()
            .zip(&self.avg_frame)
            .map(|(&v, &avg)| {
                let avg = (avg.abs().round_ties_even() as i64).clamp(0, 255);
                if (v as i64 - avg).abs() > threshold {
                    255
                } else {
                    0
                }
            })
            .collect();
        let dilated = dilate3(&Image::gray(self.width, self.height, thresh));

        let mut boxes = Vec::new();
        let mut total_area = 0.0;
        let min_area = self.config.contour_area.unwrap_or(0) as f64;

        for contour in external_contours(&dilated) {
            total_area += contour.area;

            if contour.area > min_area {
                let rf = self.resize_factor;
                boxes.push([
                    (contour.x as f64 * rf) as i64,
                    (contour.y as f64 * rf) as i64,
                    ((contour.x + contour.width) as f64 * rf) as i64,
                    ((contour.y + contour.height) as f64 * rf) as i64,
                ]);
            }
        }

        let mut pct_motion = total_area / (self.width * self.height) as f64;

        // a PTZ that just stopped starts a new baseline
        if ptz.autotracking
            && ptz.motor_stopped
            && self.last_stop_time != Some(ptz.stop_time)
            && ptz.stop_time != 0.0
        {
            self.last_stop_time = Some(ptz.stop_time);
            self.avg_frame = resized.data.iter().map(|&v| v as f32).collect();
            boxes.clear();
            pct_motion = 0.0;
        }

        if let Some(skip) = self.config.skip_motion_threshold
            && pct_motion > skip
        {
            // blend the frame in, or the background stays frozen and every
            // following frame skips too
            self.calibrating = true;
            self.accumulate(&resized.data, 0.2);
            self.motion_frame_count = 0;
            return Vec::new();
        }

        if pct_motion < 0.05 && boxes.len() <= 4 {
            self.calibrating = false;
        }

        if self.calibrating || pct_motion > self.config.lightning_threshold {
            self.calibrating = true;
        }

        let alpha = if self.calibrating {
            0.2
        } else {
            self.config.frame_alpha
        };

        if !boxes.is_empty() {
            self.motion_frame_count += 1;

            // only average in the frame once the difference persists
            if self.motion_frame_count >= 10 {
                self.accumulate(&resized.data, alpha);
            }
        } else {
            self.accumulate(&resized.data, alpha);
            self.motion_frame_count = 0;
        }

        boxes
    }

    fn improve_contrast(&mut self, data: &mut [u8]) {
        let mut histogram = [0u32; 256];

        for &v in data.iter() {
            histogram[v as usize] += 1;
        }

        let min = percentile_u8(&histogram, data.len(), 4.0) as u8;
        let max = percentile_u8(&histogram, data.len(), 96.0) as u8;

        // a single colored picture has no contrast to stretch
        if min >= max {
            return;
        }

        self.contrast_values[self.contrast_index] = [min, max];
        self.contrast_index = (self.contrast_index + 1) % CONTRAST_HISTORY;

        let (mut low, mut high) = (0u32, 0u32);

        for [l, h] in self.contrast_values {
            low += l as u32;
            high += h as u32;
        }

        let low = low as f64 / CONTRAST_HISTORY as f64;
        let high = high as f64 / CONTRAST_HISTORY as f64;

        for v in data.iter_mut() {
            let clipped = (*v as f64).clamp(low, high);
            *v = ((clipped - low) / (high - low) * 255.0) as u8;
        }
    }
}
