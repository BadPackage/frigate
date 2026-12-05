//! Turns raw model outputs into Frigate's detection rows.
//!
//! Every decoder returns up to [`MAX_DETECTIONS`] rows of
//! `[class_id, score, y_min, x_min, y_max, x_max]` with coordinates relative to
//! the model input, padded with zeros. They are ports of the Python decoders
//! Frigate used before (`frigate/util/model.py`, the onnx and openvino
//! detector plugins and the TFLite SSD post processing), down to their quirks,
//! and `tests/parity.rs` checks them against outputs recorded from that code.

use serde::Deserialize;

pub const MAX_DETECTIONS: usize = 20;

/// Score a candidate must beat to be kept, and the IoU above which NMS drops
/// the lower scoring of two boxes.
const THRESHOLD: f32 = 0.4;
const NMS_THRESHOLD: f64 = 0.4;

pub type Detections = [[f32; 6]; MAX_DETECTIONS];

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
pub enum ModelType {
    #[serde(rename = "dfine")]
    Dfine,
    #[serde(rename = "rfdetr")]
    Rfdetr,
    #[serde(rename = "ssd")]
    Ssd,
    #[serde(rename = "yolox")]
    Yolox,
    #[serde(rename = "yolonas")]
    Yolonas,
    #[serde(rename = "yolo-generic")]
    YoloGeneric,
}

/// One model output, converted to f32.
#[derive(Clone, Debug, Deserialize)]
pub struct Output {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl Output {
    /// The shape with the size one dimensions removed, like numpy's squeeze.
    fn squeezed(&self) -> Vec<usize> {
        self.shape.iter().copied().filter(|&d| d != 1).collect()
    }
}

/// Decode a model's outputs.
///
/// `width` and `height` are the model input size, which pixel coordinates are
/// divided by.
pub fn decode(
    model_type: ModelType,
    outputs: &[Output],
    width: usize,
    height: usize,
) -> Result<Detections, String> {
    let first = outputs.first().ok_or("the model has no outputs")?;
    let (w, h) = (width as f32, height as f32);

    match model_type {
        ModelType::Dfine => {
            let [labels, boxes, scores, ..] = outputs else {
                return Err(format!(
                    "D-FINE models have 3 outputs (labels, boxes, scores), found {}",
                    outputs.len()
                ));
            };
            dfine(labels, boxes, scores, w, h)
        }
        ModelType::Rfdetr => {
            let [boxes, logits, ..] = outputs else {
                return Err(format!(
                    "RF-DETR models have 2 outputs (boxes, logits), found {}",
                    outputs.len()
                ));
            };
            rfdetr(boxes, logits)
        }
        ModelType::Yolonas => yolonas(first, w, h),
        ModelType::YoloGeneric if outputs.len() > 1 => yolo_multipart(outputs, w, h),
        ModelType::YoloGeneric => yolo_nms(first, w, h),
        ModelType::Yolox => yolox(first, width, height),
        ModelType::Ssd if outputs.len() >= 4 => ssd_postprocess(outputs),
        ModelType::Ssd => ssd(first),
    }
}

/// `cv2.dnn.NMSBoxes`: candidates scoring above `score_threshold`, sorted by
/// score (stable, so ties keep their order), are kept unless they overlap an
/// already kept box by more than `nms_threshold`. Boxes are x1, y1, x2, y2.
pub fn nms(
    boxes: &[[f32; 4]],
    scores: &[f32],
    score_threshold: f32,
    nms_threshold: f64,
) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len())
        .filter(|&i| scores[i] > score_threshold)
        .collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));

    // OpenCV works on Rect2d (x, y, width, height), with the size computed in
    // float32 by xyxy_to_xywh_for_nms
    let rects: Vec<[f64; 4]> = boxes
        .iter()
        .map(|b| {
            [
                b[0] as f64,
                b[1] as f64,
                (b[2] - b[0]) as f64,
                (b[3] - b[1]) as f64,
            ]
        })
        .collect();

    let mut keep: Vec<usize> = Vec::new();

    for i in order {
        if keep
            .iter()
            .all(|&k| overlap(&rects[i], &rects[k]) <= nms_threshold)
        {
            keep.push(i);
        }
    }

    keep
}

/// OpenCV's rectOverlap (one minus the Jaccard distance) of two Rect2d.
fn overlap(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let area_a = a[2] * a[3];
    let area_b = b[2] * b[3];

    if area_a + area_b <= f64::EPSILON {
        return 1.0;
    }

    let x = a[0].max(b[0]);
    let y = a[1].max(b[1]);
    let width = (a[0] + a[2]).min(b[0] + b[2]) - x;
    let height = (a[1] + a[3]).min(b[1] + b[3]) - y;
    let intersection = if width <= 0.0 || height <= 0.0 {
        0.0
    } else {
        width * height
    };

    intersection / (area_a + area_b - intersection)
}

/// Index of the first largest value, like numpy's argmax.
fn argmax(values: impl Iterator<Item = f32>) -> (usize, f32) {
    let mut best = (0, f32::NEG_INFINITY);

    for (i, v) in values.enumerate() {
        if v > best.1 {
            best = (i, v);
        }
    }

    best
}

/// Write the NMS survivors, given as (class, score, x1, y1, x2, y2) with
/// coordinates already relative, in Frigate's row order.
fn rows(kept: impl Iterator<Item = [f32; 6]>) -> Detections {
    let mut detections = [[0.0; 6]; MAX_DETECTIONS];

    for (row, [class_id, score, x1, y1, x2, y2]) in detections.iter_mut().zip(kept) {
        *row = [class_id, score, y1, x1, y2, x2];
    }

    detections
}

fn expect_len(output: &Output, len: usize, what: &str) -> Result<(), String> {
    if output.data.len() == len {
        Ok(())
    } else {
        Err(format!(
            "{what} has {} values, expected {len} (shape {:?})",
            output.data.len(),
            output.shape
        ))
    }
}

fn dfine(
    labels: &Output,
    boxes: &Output,
    scores: &Output,
    w: f32,
    h: f32,
) -> Result<Detections, String> {
    let n = scores.data.len();
    expect_len(labels, n, "the D-FINE labels output")?;
    expect_len(boxes, n * 4, "the D-FINE boxes output")?;

    let candidates: Vec<usize> = (0..n).filter(|&i| scores.data[i] > THRESHOLD).collect();
    // divided by [height, width, height, width] as the Python decoder did, which
    // only matters for models that are not square
    let scale = [h, w, h, w];
    let candidate_boxes: Vec<[f32; 4]> = candidates
        .iter()
        .map(|&i| std::array::from_fn(|j| boxes.data[i * 4 + j] / scale[j]))
        .collect();
    let candidate_scores: Vec<f32> = candidates.iter().map(|&i| scores.data[i]).collect();

    let kept = nms(
        &candidate_boxes,
        &candidate_scores,
        THRESHOLD,
        NMS_THRESHOLD,
    );
    Ok(rows(kept.into_iter().map(|k| {
        let [x1, y1, x2, y2] = candidate_boxes[k];
        [
            labels.data[candidates[k]],
            candidate_scores[k],
            x1,
            y1,
            x2,
            y2,
        ]
    })))
}

fn rfdetr(boxes: &Output, logits: &Output) -> Result<Detections, String> {
    let n = boxes.data.len() / 4;
    let classes = logits.data.len().checked_div(n).unwrap_or(0);

    if classes < 2 || logits.data.len() != n * classes {
        return Err(format!(
            "RF-DETR outputs don't match: boxes {:?}, logits {:?}",
            boxes.shape, logits.shape
        ));
    }

    let mut candidate_boxes = Vec::new();
    let mut candidate_scores = Vec::new();
    let mut candidate_labels = Vec::new();

    for i in 0..n {
        let row = &logits.data[i * classes..(i + 1) * classes];
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exp: Vec<f32> = row.iter().map(|v| (v - max).exp()).collect();
        let sum: f32 = exp.iter().sum();
        // the first class is skipped, so labels are shifted down by one
        let (label, score) = argmax(exp[1..].iter().map(|e| e / sum));

        if score > THRESHOLD {
            let [cx, cy, bw, bh]: [f32; 4] = std::array::from_fn(|j| boxes.data[i * 4 + j]);
            candidate_boxes.push([cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0]);
            candidate_scores.push(score);
            candidate_labels.push(label as f32);
        }
    }

    let kept = nms(
        &candidate_boxes,
        &candidate_scores,
        THRESHOLD,
        NMS_THRESHOLD,
    );
    Ok(rows(kept.into_iter().map(|k| {
        let [x1, y1, x2, y2] = candidate_boxes[k];
        [candidate_labels[k], candidate_scores[k], x1, y1, x2, y2]
    })))
}

/// YOLO-NAS exported in flat format: rows of
/// `[batch, x1, y1, x2, y2, score, class]`, padded with class -1 on GPU.
fn yolonas(output: &Output, w: f32, h: f32) -> Result<Detections, String> {
    if output.shape.last() != Some(&7) {
        return Err(format!(
            "YOLO-NAS models must be exported in flat format, with a [N, 7] output. Found {:?}",
            output.shape
        ));
    }

    let mut detections = [[0.0; 6]; MAX_DETECTIONS];

    for (row, &[_, x1, y1, x2, y2, score, class_id]) in
        detections.iter_mut().zip(output.data.as_chunks::<7>().0)
    {
        if class_id < 0.0 {
            break;
        }

        *row = [class_id, score, y1 / h, x1 / w, y2 / h, x2 / w];
    }

    Ok(detections)
}

/// A single output holding `[cx, cy, w, h, class scores...]` per anchor, in
/// either orientation, decoded with NMS.
fn yolo_nms(output: &Output, w: f32, h: f32) -> Result<Detections, String> {
    let &[rows_, cols] = output.squeezed().as_slice() else {
        return Err(format!("unexpected YOLO output shape {:?}", output.shape));
    };

    // (features, anchors) is read as its transpose (anchors, features)
    let (anchors, features, anchor_step, feature_step) = if rows_ < cols {
        (cols, rows_, 1, cols)
    } else {
        (rows_, cols, cols, 1)
    };
    let at = |i: usize, f: usize| output.data[i * anchor_step + f * feature_step];

    if features < 5 {
        return Err(format!("unexpected YOLO output shape {:?}", output.shape));
    }

    let mut candidate_boxes = Vec::new();
    let mut candidate_scores = Vec::new();
    let mut candidate_classes = Vec::new();

    for i in 0..anchors {
        let (class_id, score) = argmax((4..features).map(|f| at(i, f)));

        if score > THRESHOLD {
            let (cx, cy, bw, bh) = (at(i, 0), at(i, 1), at(i, 2), at(i, 3));
            candidate_boxes.push([cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0]);
            candidate_scores.push(score);
            candidate_classes.push(class_id as f32);
        }
    }

    let kept = nms(
        &candidate_boxes,
        &candidate_scores,
        THRESHOLD,
        NMS_THRESHOLD,
    );
    Ok(rows(kept.into_iter().map(|k| {
        let [x1, y1, x2, y2] = candidate_boxes[k];
        [
            candidate_classes[k],
            candidate_scores[k],
            x1 / w,
            y1 / h,
            x2 / w,
            y2 / h,
        ]
    })))
}

/// Three anchor based heads (YOLOv3/v4/v7 style), each `[1, 3 * 85, ny, nx]`.
fn yolo_multipart(outputs: &[Output], w: f32, h: f32) -> Result<Detections, String> {
    const ANCHORS: [[(f32, f32); 3]; 3] = [
        [(12.0, 16.0), (19.0, 36.0), (40.0, 28.0)],
        [(36.0, 75.0), (76.0, 55.0), (72.0, 146.0)],
        [(142.0, 110.0), (192.0, 243.0), (459.0, 401.0)],
    ];
    const STRIDES: [f32; 3] = [8.0, 16.0, 32.0];
    const ATTRIBUTES: usize = 85;

    let mut candidate_boxes = Vec::new();
    let mut candidate_scores = Vec::new();
    let mut candidate_classes = Vec::new();

    for (head, output) in outputs.iter().enumerate().take(3) {
        let &[_, channels, ny, nx] = output.shape.as_slice() else {
            return Err(format!("unexpected YOLO head shape {:?}", output.shape));
        };

        if channels != 3 * ATTRIBUTES {
            return Err(format!("unexpected YOLO head shape {:?}", output.shape));
        }

        expect_len(output, channels * ny * nx, "a YOLO head")?;
        let stride = STRIDES[head];

        for (a, &(anchor_w, anchor_h)) in ANCHORS[head].iter().enumerate() {
            for y in 0..ny {
                for x in 0..nx {
                    let at = |c: usize| output.data[((a * ATTRIBUTES + c) * ny + y) * nx + x];
                    let (class_id, class_conf) = argmax((5..ATTRIBUTES).map(at));
                    let conf = class_conf * at(4);

                    if conf < THRESHOLD {
                        continue;
                    }

                    let bx = ((at(0) * 2.0 - 0.5) + x as f32) * stride;
                    let by = ((at(1) * 2.0 - 0.5) + y as f32) * stride;
                    let bw = (at(2) * 2.0).powi(2) * anchor_w;
                    let bh = (at(3) * 2.0).powi(2) * anchor_h;

                    candidate_boxes.push([
                        (bx - bw / 2.0).max(0.0),
                        (by - bh / 2.0).max(0.0),
                        (bx + bw / 2.0).min(w),
                        (by + bh / 2.0).min(h),
                    ]);
                    candidate_scores.push(conf);
                    candidate_classes.push(class_id as f32);
                }
            }
        }
    }

    let kept = nms(
        &candidate_boxes,
        &candidate_scores,
        THRESHOLD,
        NMS_THRESHOLD,
    );
    Ok(rows(kept.into_iter().map(|k| {
        let [x1, y1, x2, y2] = candidate_boxes[k];
        [
            candidate_classes[k],
            candidate_scores[k],
            x1 / w,
            y1 / h,
            x2 / w,
            y2 / h,
        ]
    })))
}

/// YOLOX without decoding in the graph: `[1, anchors, 5 + classes]` of grid
/// offsets, log sizes, objectness and class scores.
fn yolox(output: &Output, width: usize, height: usize) -> Result<Detections, String> {
    let grid: Vec<(f32, f32, f32)> = [8, 16, 32]
        .into_iter()
        .flat_map(|stride| {
            let (rows_, cols) = (height / stride, width / stride);
            (0..rows_)
                .flat_map(move |y| (0..cols).map(move |x| (x as f32, y as f32, stride as f32)))
        })
        .collect();

    let anchors = grid.len();
    let attributes = output.data.len().checked_div(anchors).unwrap_or(0);

    if attributes < 6 || output.data.len() != anchors * attributes {
        return Err(format!(
            "YOLOX output {:?} doesn't match the {anchors} anchors of a {width}x{height} input",
            output.shape
        ));
    }

    let (w, h) = (width as f32, height as f32);
    let mut candidate_boxes = Vec::with_capacity(anchors);
    let mut candidate_scores = Vec::with_capacity(anchors);
    let mut candidate_classes = Vec::with_capacity(anchors);

    for (p, &(gx, gy, stride)) in output.data.chunks_exact(attributes).zip(&grid) {
        let cx = (p[0] + gx) * stride;
        let cy = (p[1] + gy) * stride;
        let bw = p[2].exp() * stride;
        let bh = p[3].exp() * stride;
        let (class_id, score) = argmax(p[5..].iter().map(|c| p[4] * c));

        candidate_boxes.push([cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0]);
        candidate_scores.push(score);
        candidate_classes.push(class_id as f32);
    }

    let kept = nms(
        &candidate_boxes,
        &candidate_scores,
        THRESHOLD,
        NMS_THRESHOLD,
    );
    Ok(rows(kept.into_iter().map(|k| {
        let [x1, y1, x2, y2] = candidate_boxes[k];
        [
            candidate_classes[k],
            candidate_scores[k],
            x1 / w,
            y1 / h,
            x2 / w,
            y2 / h,
        ]
    })))
}

/// SSD with a fused DetectionOutput: `[1, 1, N, 7]` rows of
/// `[image, class, score, x_min, y_min, x_max, y_max]`, already sorted and
/// relative. The first rows are taken as they are.
fn ssd(output: &Output) -> Result<Detections, String> {
    if output.shape.last() != Some(&7) {
        return Err(format!(
            "SSD models need a [1, 1, N, 7] detection output, or the 4 outputs of a detection post processor. Found {:?}",
            output.shape
        ));
    }

    let mut detections = [[0.0; 6]; MAX_DETECTIONS];

    for (row, p) in detections.iter_mut().zip(output.data.as_chunks::<7>().0) {
        *row = [p[1], p[2], p[4], p[3], p[6], p[5]];
    }

    Ok(detections)
}

/// SSD ending in a detection post processor (TFLite_Detection_PostProcess):
/// boxes as `[y_min, x_min, y_max, x_max]`, classes, scores and a count, with
/// the rows sorted by score.
fn ssd_postprocess(outputs: &[Output]) -> Result<Detections, String> {
    let [boxes, classes, scores, count, ..] = outputs else {
        unreachable!("checked by the caller");
    };
    let count = count.data.first().copied().unwrap_or(0.0).max(0.0) as usize;
    let count = count
        .min(scores.data.len())
        .min(classes.data.len())
        .min(boxes.data.len() / 4);
    let mut detections = [[0.0; 6]; MAX_DETECTIONS];

    for (i, row) in detections.iter_mut().enumerate().take(count) {
        if scores.data[i] < THRESHOLD {
            break;
        }

        let b = &boxes.data[i * 4..i * 4 + 4];
        *row = [classes.data[i], scores.data[i], b[0], b[1], b[2], b[3]];
    }

    Ok(detections)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nms_matches_opencv_ordering_and_threshold() {
        // OpenCV keeps ties in input order and needs a score above the threshold
        let boxes = [
            [0.0, 0.0, 10.0, 10.0],
            [50.0, 50.0, 60.0, 60.0],
            [100.0, 100.0, 110.0, 110.0],
        ];
        assert_eq!(nms(&boxes, &[0.5, 0.9, 0.5], 0.4, 0.4), vec![1, 0, 2]);
        assert_eq!(nms(&boxes, &[0.4, 0.41, 0.4], 0.4, 0.4), vec![1]);
    }

    #[test]
    fn nms_drops_overlapping_boxes() {
        let boxes = [
            [0.1, 0.1, 0.6, 0.6],
            [0.15, 0.12, 0.65, 0.62],
            [0.6, 0.6, 0.8, 0.8],
        ];
        assert_eq!(nms(&boxes, &[0.9, 0.8, 0.7], 0.4, 0.4), vec![0, 2]);
    }

    #[test]
    fn missing_outputs_are_an_error() {
        let one = [Output {
            shape: vec![1, 4],
            data: vec![0.0; 4],
        }];
        assert!(decode(ModelType::Dfine, &one, 320, 320).is_err());
        assert!(decode(ModelType::Rfdetr, &one, 320, 320).is_err());
        assert!(decode(ModelType::Yolonas, &one, 320, 320).is_err());
        assert!(decode(ModelType::Ssd, &one, 320, 320).is_err());
        assert!(decode(ModelType::Yolox, &one, 320, 320).is_err());
        assert!(decode(ModelType::Dfine, &[], 320, 320).is_err());
    }
}
