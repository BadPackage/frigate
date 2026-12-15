//! PaddleOCR DBNet detection post-processing, perspective warp, grayscale
//! enhancement (bilateral + sharpen + CLAHE), and CTC greedy decoding.

use std::path::Path;

use image::imageops::{FilterType, resize};
use image::{Rgb, RgbImage};

pub type Quad = [[f32; 2]; 4];

const REC_INPUT_H: u32 = 48;
const REC_DEFAULT_W: u32 = 320;
const DET_MEAN: [f32; 3] = [123.675, 116.28, 103.53];
const DET_INV_STD: [f32; 3] = [1.0 / 58.395, 1.0 / 57.12, 1.0 / 57.375];

/// CTC greedy decoder for PaddleOCR recognition output (`[T, C]` probabilities).
pub struct CtcDecoder {
    chars: Vec<String>,
}

impl CtcDecoder {
    pub fn from_file(path: Option<&Path>) -> Self {
        let mut chars = vec!["blank".to_string()];
        let loaded = path
            .and_then(|p| std::fs::read_to_string(p).ok())
            .map(|content| {
                content
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty())
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
            });

        if let Some(dict) = loaded
            && !dict.is_empty()
        {
            chars.extend(dict);
            chars.push(" ".to_string());
        } else {
            for ch in [
                "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ":", ";", "<", "=", ">", "?",
                "@", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O",
                "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "[", "\\", "]", "^", "_",
                "`", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o",
                "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z", "{", "|", "}", "~", "!",
                "\"", "#", "$", "%", "&", "'", "(", ")", "*", "+", ",", "-", ".", "/", " ", " ",
            ] {
                chars.push(ch.to_string());
            }
        }
        Self { chars }
    }

    /// Decode a single sequence `[steps, num_classes]` into `(text, per_char_confidences)`.
    pub fn decode_one(
        &self,
        probs: &[f32],
        steps: usize,
        num_classes: usize,
    ) -> (String, Vec<f64>) {
        let mut text = String::new();
        let mut confs = Vec::new();
        let mut prev_idx = 0usize;

        for t in 0..steps {
            let row = &probs[t * num_classes..(t + 1) * num_classes];
            let mut best_idx = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (c, &p) in row.iter().enumerate() {
                if p > best_val {
                    best_val = p;
                    best_idx = c;
                }
            }
            if best_idx != 0 && (t == 0 || best_idx != prev_idx) {
                if let Some(ch) = self.chars.get(best_idx) {
                    text.push_str(ch);
                }
                confs.push((best_val + 1e-8).clamp(0.0, 1.0) as f64);
            }
            prev_idx = best_idx;
        }

        (text, confs)
    }
}

/// Resize an RGB image for DBNet detection: longest side <= `max_size`, dims rounded to multiples of 32.
pub fn preprocess_detection_image(image: &RgbImage, max_size: u32) -> (Vec<f32>, usize, usize) {
    let padded_holder;
    let src = if image.width() + image.height() < 64 {
        let new_h = image.height().max(32);
        let new_w = image.width().max(32);
        let mut canvas = RgbImage::new(new_w, new_h);
        for y in 0..image.height() {
            for x in 0..image.width() {
                canvas.put_pixel(x, y, *image.get_pixel(x, y));
            }
        }
        padded_holder = canvas;
        &padded_holder
    } else {
        image
    };

    let (w, h) = (src.width(), src.height());
    let ratio = (max_size as f32 / w.max(h) as f32).min(1.0);
    let resize_h = (((h as f32 * ratio).floor() / 32.0).round() as u32 * 32).max(32);
    let resize_w = (((w as f32 * ratio).floor() / 32.0).round() as u32 * 32).max(32);

    let resized = resize(src, resize_w, resize_h, FilterType::Triangle);
    let rw = resize_w as usize;
    let rh = resize_h as usize;
    let plane = rw * rh;
    let mut out = vec![0.0f32; 3 * plane];

    for y in 0..rh {
        for x in 0..rw {
            let p = resized.get_pixel(x as u32, y as u32).0;
            let idx = y * rw + x;
            for c in 0..3 {
                out[c * plane + idx] = (p[c] as f32 - DET_MEAN[c]) * DET_INV_STD[c];
            }
        }
    }

    (out, rh, rw)
}

/// Extract text quadrilaterals from DBNet probability map `[map_h, map_w]` and map
/// them back to original image dimensions `(dest_w, dest_h)`.
#[allow(clippy::too_many_arguments)]
pub fn boxes_from_bitmap(
    prob_map: &[f32],
    map_h: usize,
    map_w: usize,
    mask_thresh: f32,
    box_thresh: f32,
    unclip_ratio: f32,
    min_size: f32,
    dest_w: u32,
    dest_h: u32,
) -> Vec<Quad> {
    if map_h == 0 || map_w == 0 {
        return Vec::new();
    }

    let mut visited = vec![false; map_h * map_w];
    let mut boxes = Vec::new();
    let mut stack = Vec::new();

    for sy in 0..map_h {
        for sx in 0..map_w {
            let start_idx = sy * map_w + sx;
            if visited[start_idx] || prob_map[start_idx] <= mask_thresh {
                continue;
            }

            // Connected-component flood fill (4-connected).
            let mut min_x = sx;
            let mut max_x = sx;
            let mut min_y = sy;
            let mut max_y = sy;
            let mut score_sum = 0.0f64;
            let mut count = 0usize;
            let mut boundary_pts: Vec<[f32; 2]> = Vec::new();

            visited[start_idx] = true;
            stack.clear();
            stack.push((sx, sy));

            while let Some((x, y)) = stack.pop() {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
                score_sum += prob_map[y * map_w + x] as f64;
                count += 1;

                let mut is_boundary = x == 0 || y == 0 || x + 1 == map_w || y + 1 == map_h;
                let neighbors = [
                    (x.wrapping_sub(1), y, x > 0),
                    (x + 1, y, x + 1 < map_w),
                    (x, y.wrapping_sub(1), y > 0),
                    (x, y + 1, y + 1 < map_h),
                ];
                for (nx, ny, ok) in neighbors {
                    if !ok {
                        continue;
                    }
                    let nidx = ny * map_w + nx;
                    if prob_map[nidx] <= mask_thresh {
                        is_boundary = true;
                    } else if !visited[nidx] {
                        visited[nidx] = true;
                        stack.push((nx, ny));
                    }
                }
                if is_boundary {
                    boundary_pts.push([x as f32, y as f32]);
                }
            }

            if count < 4 || boundary_pts.len() < 3 {
                continue;
            }
            let mean_score = (score_sum / count as f64) as f32;
            if mean_score < box_thresh {
                continue;
            }

            let hull = convex_hull(&boundary_pts);
            let (rect, sside) = min_area_rect(&hull);
            if sside < min_size {
                continue;
            }

            let expanded = expand_quad(&rect, unclip_ratio);
            let (_, exp_sside) = min_area_rect(&expanded);
            if exp_sside < min_size + 2.0 {
                continue;
            }

            let sx_scale = dest_w as f32 / map_w as f32;
            let sy_scale = dest_h as f32 / map_h as f32;
            let mut quad: Quad = [[0.0; 2]; 4];
            for (i, pt) in expanded.iter().enumerate() {
                quad[i] = [
                    (pt[0] * sx_scale).clamp(0.0, dest_w as f32),
                    (pt[1] * sy_scale).clamp(0.0, dest_h as f32),
                ];
            }
            let ordered = clockwise_order(quad);
            let edge_w = dist(ordered[0], ordered[1]);
            let edge_h = dist(ordered[0], ordered[3]);
            if edge_w > 3.0 && edge_h > 3.0 {
                boxes.push(ordered);
            }
        }
    }

    sort_boxes(&mut boxes);
    boxes
}

fn dist(a: [f32; 2], b: [f32; 2]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

/// Andrew's monotone chain convex hull.
fn convex_hull(points: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let mut pts = points.to_vec();
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    pts.dedup();
    if pts.len() <= 2 {
        return pts;
    }

    let cross = |o: [f32; 2], a: [f32; 2], b: [f32; 2]| -> f32 {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };

    let mut lower = Vec::new();
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }

    let mut upper = Vec::new();
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }

    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Minimum-area bounding rectangle of a convex hull, returning `(corners, min_side)`.
fn min_area_rect(hull: &[[f32; 2]]) -> (Quad, f32) {
    if hull.is_empty() {
        return ([[0.0; 2]; 4], 0.0);
    }
    if hull.len() < 3 {
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for p in hull {
            min_x = min_x.min(p[0]);
            max_x = max_x.max(p[0]);
            min_y = min_y.min(p[1]);
            max_y = max_y.max(p[1]);
        }
        let q = [
            [min_x, min_y],
            [max_x, min_y],
            [max_x, max_y],
            [min_x, max_y],
        ];
        return (q, (max_x - min_x).min(max_y - min_y));
    }

    let mut best_area = f32::INFINITY;
    let mut best_quad = [[0.0; 2]; 4];
    let mut best_min_side = 0.0f32;

    for i in 0..hull.len() {
        let p0 = hull[i];
        let p1 = hull[(i + 1) % hull.len()];
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let len = (dx * dx + dy * dy).sqrt();
        if len < 1e-6 {
            continue;
        }
        let ux = dx / len;
        let uy = dy / len;
        let vx = -uy;
        let vy = ux;

        let mut min_u = f32::INFINITY;
        let mut max_u = f32::NEG_INFINITY;
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;

        for p in hull {
            let u = p[0] * ux + p[1] * uy;
            let v = p[0] * vx + p[1] * vy;
            min_u = min_u.min(u);
            max_u = max_u.max(u);
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }

        let w = max_u - min_u;
        let h = max_v - min_v;
        let area = w * h;
        if area < best_area {
            best_area = area;
            best_min_side = w.min(h);
            best_quad = [
                [min_u * ux + min_v * vx, min_u * uy + min_v * vy],
                [max_u * ux + min_v * vx, max_u * uy + min_v * vy],
                [max_u * ux + max_v * vx, max_u * uy + max_v * vy],
                [min_u * ux + max_v * vx, min_u * uy + max_v * vy],
            ];
        }
    }

    (clockwise_order(best_quad), best_min_side)
}

/// Outward offset of a quad by `distance = area * unclip_ratio / perimeter`.
fn expand_quad(quad: &Quad, unclip_ratio: f32) -> Quad {
    let mut area = 0.0f32;
    let mut perim = 0.0f32;
    for i in 0..4 {
        let a = quad[i];
        let b = quad[(i + 1) % 4];
        area += a[0] * b[1] - b[0] * a[1];
        perim += dist(a, b);
    }
    area = area.abs() * 0.5;
    if perim < 1e-6 {
        return *quad;
    }
    let offset = area * unclip_ratio / perim;

    let cx = (quad[0][0] + quad[1][0] + quad[2][0] + quad[3][0]) * 0.25;
    let cy = (quad[0][1] + quad[1][1] + quad[2][1] + quad[3][1]) * 0.25;

    let mut out = [[0.0; 2]; 4];
    for (i, &p) in quad.iter().enumerate() {
        let dx = p[0] - cx;
        let dy = p[1] - cy;
        let r = (dx * dx + dy * dy).sqrt().max(1e-6);
        out[i] = [p[0] + dx / r * offset, p[1] + dy / r * offset];
    }
    out
}

/// Order 4 points as `[top-left, top-right, bottom-right, bottom-left]`.
pub fn clockwise_order(mut pts: Quad) -> Quad {
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let (tl, bl) = if pts[0][1] <= pts[1][1] {
        (pts[0], pts[1])
    } else {
        (pts[1], pts[0])
    };
    let (tr, br) = if pts[2][1] <= pts[3][1] {
        (pts[2], pts[3])
    } else {
        (pts[3], pts[2])
    };
    [tl, tr, br, bl]
}

fn sort_boxes(boxes: &mut [Quad]) {
    boxes.sort_by(|a, b| {
        a[0][1]
            .total_cmp(&b[0][1])
            .then_with(|| a[0][0].total_cmp(&b[0][0]))
    });
    for i in 0..boxes.len().saturating_sub(1) {
        if (boxes[i + 1][0][1] - boxes[i][0][1]).abs() < 10.0 && boxes[i + 1][0][0] < boxes[i][0][0]
        {
            boxes.swap(i, i + 1);
        }
    }
}

/// Merge boxes on the same text line separated by a small horizontal gap.
pub fn merge_nearby_boxes(boxes: Vec<Quad>, plate_width: f32) -> Vec<Quad> {
    if boxes.len() <= 1 {
        return boxes;
    }
    let gap_thresh = plate_width * 0.1;
    let mut merged: Vec<Quad> = Vec::new();

    for quad in boxes {
        let mut did_merge = false;
        let (x1, y1, x2, y2) = quad_bounds(&quad);
        for existing in &mut merged {
            let (ex1, ey1, ex2, ey2) = quad_bounds(existing);
            let h_gap = (x1 - ex2).max(ex1 - x2);
            let v_overlap = (y2.min(ey2) - y1.max(ey1)) / (y2 - y1).max(ey2 - ey1).max(1.0);
            if h_gap <= gap_thresh && v_overlap >= -0.2 {
                let nx1 = x1.min(ex1);
                let ny1 = y1.min(ey1);
                let nx2 = x2.max(ex2);
                let ny2 = y2.max(ey2);
                *existing = [[nx1, ny1], [nx2, ny1], [nx2, ny2], [nx1, ny2]];
                did_merge = true;
                break;
            }
        }
        if !did_merge {
            merged.push(quad);
        }
    }
    sort_boxes(&mut merged);
    merged
}

fn quad_bounds(q: &Quad) -> (f32, f32, f32, f32) {
    let min_x = q.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
    let min_y = q.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
    let max_x = q.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
    let max_y = q.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
    (min_x, min_y, max_x, max_y)
}

/// Perspective-warp the quadrilateral out of `image` into an upright rectangular crop,
/// rotating 90 degrees clockwise if `height / width >= 1.5`.
pub fn crop_license_plate(image: &RgbImage, points: &Quad) -> Option<RgbImage> {
    let crop_w = dist(points[0], points[1]).max(dist(points[2], points[3])) as u32;
    let crop_h = dist(points[0], points[3]).max(dist(points[1], points[2])) as u32;
    if crop_w < 2 || crop_h < 2 {
        return None;
    }

    let dst = [
        [0.0f64, 0.0],
        [crop_w as f64, 0.0],
        [crop_w as f64, crop_h as f64],
        [0.0, crop_h as f64],
    ];
    let src = [
        [points[0][0] as f64, points[0][1] as f64],
        [points[1][0] as f64, points[1][1] as f64],
        [points[2][0] as f64, points[2][1] as f64],
        [points[3][0] as f64, points[3][1] as f64],
    ];
    // Solve inverse homography: dst -> src
    let h_inv = compute_homography(&dst, &src)?;

    let (iw, ih) = (image.width() as i32, image.height() as i32);
    let mut out = RgbImage::new(crop_w, crop_h);
    for y in 0..crop_h {
        for x in 0..crop_w {
            let xf = x as f64;
            let yf = y as f64;
            let denom = h_inv[6] * xf + h_inv[7] * yf + 1.0;
            let sx = (h_inv[0] * xf + h_inv[1] * yf + h_inv[2]) / denom;
            let sy = (h_inv[3] * xf + h_inv[4] * yf + h_inv[5]) / denom;
            let px = sample_bilinear_replicate(image, iw, ih, sx, sy);
            out.put_pixel(x, y, px);
        }
    }

    if (out.height() as f32 / out.width() as f32) >= 1.5 {
        Some(image::imageops::rotate90(&out))
    } else {
        Some(out)
    }
}

fn sample_bilinear_replicate(img: &RgbImage, w: i32, h: i32, sx: f64, sy: f64) -> Rgb<u8> {
    let x0 = sx.floor() as i32;
    let y0 = sy.floor() as i32;
    let fx = (sx - x0 as f64) as f32;
    let fy = (sy - y0 as f64) as f32;

    let get = |x: i32, y: i32| -> [f32; 3] {
        let cx = x.clamp(0, w - 1) as u32;
        let cy = y.clamp(0, h - 1) as u32;
        let p = img.get_pixel(cx, cy).0;
        [p[0] as f32, p[1] as f32, p[2] as f32]
    };

    let p00 = get(x0, y0);
    let p10 = get(x0 + 1, y0);
    let p01 = get(x0, y0 + 1);
    let p11 = get(x0 + 1, y0 + 1);

    let mut rgb = [0u8; 3];
    for c in 0..3 {
        let top = p00[c] * (1.0 - fx) + p10[c] * fx;
        let bot = p01[c] * (1.0 - fx) + p11[c] * fx;
        rgb[c] = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8;
    }
    Rgb(rgb)
}

fn compute_homography(src: &[[f64; 2]; 4], dst: &[[f64; 2]; 4]) -> Option<[f64; 8]> {
    let mut a = [[0.0f64; 9]; 8];
    for i in 0..4 {
        let [x, y] = src[i];
        let [u, v] = dst[i];
        a[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u];
        a[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v];
    }

    // Gaussian elimination with partial pivoting
    for col in 0..8 {
        let mut pivot = col;
        let mut max_val = a[col][col].abs();
        for (row, item) in a.iter().enumerate().skip(col + 1) {
            if item[col].abs() > max_val {
                max_val = item[col].abs();
                pivot = row;
            }
        }
        if max_val < 1e-12 {
            return None;
        }
        a.swap(col, pivot);
        let div = a[col][col];
        for v in &mut a[col][col..9] {
            *v /= div;
        }
        for row in 0..8 {
            if row == col {
                continue;
            }
            let factor = a[row][col];
            for k in col..9 {
                a[row][k] -= factor * a[col][k];
            }
        }
    }

    let mut h = [0.0f64; 8];
    for i in 0..8 {
        h[i] = a[i][8];
    }
    Some(h)
}

/// Preprocess a batch of cropped plate images for PaddleOCR recognition (`[N, 3, 48, W]`).
pub fn preprocess_recognition_batch(
    crops: &[RgbImage],
    enhancement: u32,
) -> (Vec<f32>, usize, usize) {
    let mut max_wh_ratio = REC_DEFAULT_W as f32 / REC_INPUT_H as f32;
    for crop in crops {
        if crop.height() > 0 {
            max_wh_ratio = max_wh_ratio.max(crop.width() as f32 / crop.height() as f32);
        }
    }
    let input_w = (REC_INPUT_H as f32 * max_wh_ratio) as u32;
    let iw = input_w as usize;
    let ih = REC_INPUT_H as usize;
    let plane = iw * ih;
    let mut batch = Vec::with_capacity(crops.len() * 3 * plane);

    for crop in crops {
        let mut gray = to_grayscale(crop);
        let (gw, gh) = (crop.width() as usize, crop.height() as usize);
        if enhancement > 3 {
            let smoothed = bilateral_filter(
                &gray,
                gw,
                gh,
                2 + (enhancement as usize / 2).min(4),
                10.0 * enhancement as f32,
            );
            gray = sharpen_3x3(&smoothed, gw, gh);
        }
        if enhancement > 0 {
            let clip = if enhancement > 5 { 2.0 } else { 1.5 };
            gray = clahe(&gray, gw, gh, clip);
        }

        let mut rgb = RgbImage::new(crop.width(), crop.height());
        for y in 0..gh {
            for x in 0..gw {
                let v = gray[y * gw + x];
                rgb.put_pixel(x as u32, y as u32, Rgb([v, v, v]));
            }
        }

        let aspect = crop.width() as f32 / crop.height().max(1) as f32;
        let resized_w = ((REC_INPUT_H as f32 * aspect).ceil() as u32).clamp(1, input_w);
        let resized = resize(&rgb, resized_w, REC_INPUT_H, FilterType::Triangle);

        let rw = resized_w as usize;
        let mut sum = [0.0f64; 3];
        let mut norm = vec![0.0f32; 3 * ih * rw];
        for y in 0..ih {
            for x in 0..rw {
                let p = resized.get_pixel(x as u32, y as u32).0;
                for c in 0..3 {
                    let v = (p[c] as f32 / 255.0 - 0.5) / 0.5;
                    norm[c * ih * rw + y * rw + x] = v;
                    sum[c] += v as f64;
                }
            }
        }
        let denom = (ih * rw) as f64;
        for c in 0..3 {
            let mean = (sum[c] / denom) as f32;
            let mut channel = vec![mean; plane];
            for y in 0..ih {
                for x in 0..rw {
                    channel[y * iw + x] = norm[c * ih * rw + y * rw + x];
                }
            }
            batch.extend_from_slice(&channel);
        }
    }

    (batch, ih, iw)
}

fn to_grayscale(img: &RgbImage) -> Vec<u8> {
    let mut out = Vec::with_capacity((img.width() * img.height()) as usize);
    for p in img.pixels() {
        let g = (0.299 * p.0[0] as f32 + 0.587 * p.0[1] as f32 + 0.114 * p.0[2] as f32)
            .round()
            .clamp(0.0, 255.0) as u8;
        out.push(g);
    }
    out
}

fn bilateral_filter(src: &[u8], w: usize, h: usize, radius: usize, sigma: f32) -> Vec<u8> {
    let mut dst = vec![0u8; w * h];
    let inv_two_sigma_sq = -0.5 / (sigma * sigma).max(1.0);
    let r = radius as isize;

    for y in 0..h {
        for x in 0..w {
            let center = src[y * w + x] as f32;
            let mut sum = 0.0f32;
            let mut wsum = 0.0f32;
            for dy in -r..=r {
                let ny = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                for dx in -r..=r {
                    let nx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                    let val = src[ny * w + nx] as f32;
                    let spatial = (dx * dx + dy * dy) as f32;
                    let range = (val - center) * (val - center);
                    let weight = ((spatial + range) * inv_two_sigma_sq).exp();
                    sum += val * weight;
                    wsum += weight;
                }
            }
            dst[y * w + x] = (sum / wsum.max(1e-6)).round().clamp(0.0, 255.0) as u8;
        }
    }
    dst
}

fn sharpen_3x3(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut dst = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0i32;
            for dy in -1isize..=1 {
                let ny = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                for dx in -1isize..=1 {
                    let nx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                    let k = if dx == 0 && dy == 0 { 9 } else { -1 };
                    acc += k * src[ny * w + nx] as i32;
                }
            }
            dst[y * w + x] = acc.clamp(0, 255) as u8;
        }
    }
    dst
}

/// Global contrast-limited histogram equalization (lightweight CLAHE approximation).
fn clahe(src: &[u8], w: usize, h: usize, clip_limit: f32) -> Vec<u8> {
    let n = (w * h).max(1);
    let mut hist = [0u32; 256];
    for &v in src {
        hist[v as usize] += 1;
    }
    let limit = ((n as f32 / 256.0) * clip_limit).max(1.0) as u32;
    let mut excess = 0u32;
    for bin in &mut hist {
        if *bin > limit {
            excess += *bin - limit;
            *bin = limit;
        }
    }
    let redist = excess / 256;
    for bin in &mut hist {
        *bin += redist;
    }
    let mut cdf = [0u32; 256];
    let mut run = 0u32;
    for i in 0..256 {
        run += hist[i];
        cdf[i] = run;
    }
    let total = run.max(1) as f32;
    src.iter()
        .map(|&v| {
            ((cdf[v as usize] as f32 / total) * 255.0)
                .round()
                .clamp(0.0, 255.0) as u8
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctc_decoder_collapses_repeats_and_blanks() {
        let dec = CtcDecoder::from_file(None);
        // indices: 18='A', 19='B', 0=blank
        let num_classes = dec.chars.len();
        let steps = 5;
        let mut probs = vec![0.0f32; steps * num_classes];
        let seq = [18, 18, 0, 18, 19];
        for (t, &idx) in seq.iter().enumerate() {
            probs[t * num_classes + idx] = 0.9;
        }
        let (text, confs) = dec.decode_one(&probs, steps, num_classes);
        assert_eq!(text, "AAB");
        assert_eq!(confs.len(), 3);
    }

    #[test]
    fn boxes_from_bitmap_finds_rectangle() {
        let (w, h) = (64, 32);
        let mut map = vec![0.0f32; w * h];
        for y in 10..22 {
            for x in 12..52 {
                map[y * w + x] = 0.9;
            }
        }
        let boxes = boxes_from_bitmap(&map, h, w, 0.3, 0.6, 1.5, 3.0, 128, 64);
        assert_eq!(boxes.len(), 1);
    }
}
