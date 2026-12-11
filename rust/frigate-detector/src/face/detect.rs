//! SCRFD face detection: input preprocessing, anchor decoding, NMS and
//! scaling back to image coordinates.

use crate::enrichment::NativeOutput;
use crate::track::image::{Image, Interpolation, resize};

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
