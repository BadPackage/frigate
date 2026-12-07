//! Box math, region selection and detection reduction, ported from
//! frigate/util/object.py and frigate/util/image.py.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use super::{BoxI, Mask};

pub const GRID_SIZE: usize = 8;

/// One cell of a camera's region grid: the region sizes objects there had.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct GridCell {
    #[serde(default)]
    pub sizes: Vec<f64>,
    #[serde(default)]
    pub x: Option<usize>,
    #[serde(default)]
    pub y: Option<usize>,
    #[serde(default)]
    pub mean: Option<f64>,
    #[serde(default)]
    pub std_dev: Option<f64>,
}

/// The grid, indexed `[x][y]`.
pub type RegionGrid = Vec<Vec<GridCell>>;

/// Python's `//` for floats, computed the way CPython does.
pub fn py_floordiv(a: f64, b: f64) -> f64 {
    let m = a % b;
    let mut div = (a - m) / b;

    if m != 0.0 && ((b < 0.0) != (m < 0.0)) {
        div -= 1.0;
    }

    if div == 0.0 {
        return 0.0f64.copysign(a / b);
    }

    let floor = div.floor();

    if div - floor > 0.5 {
        floor + 1.0
    } else {
        floor
    }
}

/// `area`, which counts both edges.
pub fn area<T: Into<f64> + Copy>(b: [T; 4]) -> f64 {
    (b[2].into() - b[0].into() + 1.0) * (b[3].into() - b[1].into() + 1.0)
}

pub fn area_i(b: BoxI) -> i64 {
    (b[2] - b[0] + 1) * (b[3] - b[1] + 1)
}

/// `intersection`, or None when the boxes don't touch.
pub fn intersection(a: [f64; 4], b: [f64; 4]) -> Option<[f64; 4]> {
    if a[2] < b[0] || a[0] > b[2] || a[1] > b[3] || a[3] < b[1] {
        return None;
    }

    Some([
        a[0].max(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].min(b[3]),
    ])
}

/// `intersection_over_union`.
pub fn iou(a: [f64; 4], b: [f64; 4]) -> f64 {
    let Some(i) = intersection(a, b) else {
        return 0.0;
    };
    let inter = (i[2] - i[0] + 1.0).max(0.0) * (i[3] - i[1] + 1.0).max(0.0);

    if inter == 0.0 {
        return 0.0;
    }

    let a_area = (a[2] - a[0] + 1.0) * (a[3] - a[1] + 1.0);
    let b_area = (b[2] - b[0] + 1.0) * (b[3] - b[1] + 1.0);
    inter / (a_area + b_area - inter)
}

pub fn to_f(b: BoxI) -> [f64; 4] {
    [b[0] as f64, b[1] as f64, b[2] as f64, b[3] as f64]
}

pub fn box_overlaps(a: BoxI, b: BoxI) -> bool {
    !(a[2] < b[0] || a[0] > b[2] || a[1] > b[3] || a[3] < b[1])
}

/// Whether `b` is inside `a`.
pub fn box_inside(a: BoxI, b: BoxI) -> bool {
    b[0] >= a[0] && b[1] >= a[1] && b[2] <= a[2] && b[3] <= a[3]
}

pub fn intersects_any(a: BoxI, boxes: &[BoxI]) -> bool {
    boxes.iter().any(|&b| box_overlaps(a, b))
}

pub fn inside_any(a: BoxI, boxes: &[BoxI]) -> bool {
    boxes.iter().any(|&b| box_inside(b, a))
}

/// `calculate_region`: a square of at least `model_size` around the box,
/// kept inside the frame where it fits. `frame` is (height, width).
pub fn calculate_region(
    frame: (usize, usize),
    xmin: f64,
    ymin: f64,
    xmax: f64,
    ymax: f64,
    model_size: i64,
    multiplier: f64,
) -> BoxI {
    let longest = (xmax - xmin).max(ymax - ymin);
    let mut size = (py_floordiv(longest * multiplier, 4.0) * 4.0) as i64;

    if size < model_size {
        size = model_size;
    }

    let place = |min: f64, max: f64, limit: usize| -> i64 {
        let mut offset = ((max - min) / 2.0 + min - size as f64 / 2.0) as i64;

        if offset < 0 {
            offset = 0;
        } else if offset > limit as i64 - size {
            offset = (limit as i64 - size).max(0);
        }

        offset
    };
    let x = place(xmin, xmax, frame.1);
    let y = place(ymin, ymax, frame.0);
    [x, y, x + size, y + size]
}

/// `get_min_region_size` of a model.
pub fn min_region_size(model_width: usize, model_height: usize) -> i64 {
    let largest = model_width.max(model_height) as i64;

    if largest < 320 {
        if largest % 4 == 0 {
            return largest;
        }

        return (largest + 3) / 4 * 4;
    }

    320
}

fn cluster_boundary(b: BoxI, min_region: i64) -> BoxI {
    let w = (b[2] - b[0]) as f64;
    let h = (b[3] - b[1]) as f64;
    let max_area = (w * h).abs() / 0.1;
    let max_size = (min_region as f64).max((max_area.sqrt() as i64) as f64);
    let cx = w / 2.0 + b[0] as f64;
    let cy = h / 2.0 + b[1] as f64;
    let dx = (max_size - w / 2.0 * 1.1) as i64 as f64;
    let dy = (max_size - h / 2.0 * 1.1) as i64 as f64;
    [
        (cx - dx) as i64,
        (cy - dy) as i64,
        (cx + dx) as i64,
        (cy + dy) as i64,
    ]
}

fn cluster_bounds(frame: (usize, usize), cluster: &[usize], boxes: &[BoxI]) -> BoxI {
    let mut b = [frame.1 as i64, frame.0 as i64, 0, 0];

    for &i in cluster {
        b[0] = b[0].min(boxes[i][0]);
        b[1] = b[1].min(boxes[i][1]);
        b[2] = b[2].max(boxes[i][2]);
        b[3] = b[3].max(boxes[i][3]);
    }

    b
}

/// `get_cluster_region`.
pub fn cluster_region(
    frame: (usize, usize),
    min_region: i64,
    cluster: &[usize],
    boxes: &[BoxI],
) -> BoxI {
    let b = cluster_bounds(frame, cluster, boxes);
    calculate_region(
        frame,
        b[0] as f64,
        b[1] as f64,
        b[2] as f64,
        b[3] as f64,
        min_region,
        1.35,
    )
}

/// `get_cluster_candidates`: groups of boxes that fit one region, each
/// sorted, in the order their first box comes.
pub fn cluster_candidates(
    frame: (usize, usize),
    min_region: i64,
    boxes: &[BoxI],
) -> Vec<Vec<usize>> {
    let mut used = vec![false; boxes.len()];
    let mut clusters = Vec::new();

    for (i, &b) in boxes.iter().enumerate() {
        if used[i] {
            continue;
        }

        let mut cluster = vec![i];
        used[i] = true;
        let boundary = cluster_boundary(b, min_region);

        for (j, &other) in boxes.iter().enumerate() {
            if used[j] || !box_inside(boundary, other) {
                continue;
            }

            let mut potential = cluster.clone();
            potential.push(j);
            let region = cluster_region(frame, min_region, &potential, boxes);
            let mut should = true;

            if region[2] - region[0] > min_region {
                for &k in &potential {
                    // boxes should be more than 5% of the region
                    if (area_i(boxes[k]) as f64 / area_i(region) as f64) < 0.05 {
                        should = false;
                        break;
                    }
                }
            }

            if should {
                cluster.push(j);
                used[j] = true;
            }
        }

        cluster.sort_unstable();
        clusters.push(cluster);
    }

    clusters
}

/// `get_region_from_grid`.
pub fn region_from_grid(
    frame: (usize, usize),
    cluster: BoxI,
    min_region: i64,
    grid: &RegionGrid,
) -> BoxI {
    let b = calculate_region(
        frame,
        cluster[0] as f64,
        cluster[1] as f64,
        cluster[2] as f64,
        cluster[3] as f64,
        min_region,
        2.0,
    );
    let (h, w) = (frame.0 as f64, frame.1 as f64);
    let cx = b[0] as f64 + ((b[2] as f64).min(w) - b[0] as f64) / 2.0;
    let cy = b[1] as f64 + ((b[3] as f64).min(h) - b[1] as f64) / 2.0;
    let gx = (cx / w * GRID_SIZE as f64) as usize;
    let gy = (cy / h * GRID_SIZE as f64) as usize;

    let Some(cell) = grid.get(gx).and_then(|col| col.get(gy)) else {
        return b;
    };

    let (Some(mean), Some(std_dev)) = (cell.mean, cell.std_dev) else {
        return b;
    };

    if cell.sizes.is_empty() {
        return b;
    }

    let calc = (b[2] - b[0]) as f64 / w;

    // within or above the expected size: keep it
    if (mean - std_dev) <= calc {
        return b;
    }

    let size = mean * w;
    calculate_region(
        frame,
        (cx - size / 2.0).max(0.0),
        (cy - size / 2.0).max(0.0),
        (cx + size / 2.0).min(w),
        (cy + size / 2.0).min(h),
        min_region,
        2.0,
    )
}

/// `get_cluster_region_from_grid`.
pub fn cluster_region_from_grid(
    frame: (usize, usize),
    min_region: i64,
    cluster: &[usize],
    boxes: &[BoxI],
    grid: &RegionGrid,
) -> BoxI {
    region_from_grid(
        frame,
        cluster_bounds(frame, cluster, boxes),
        min_region,
        grid,
    )
}

/// `get_startup_regions`: the regions of the 8 cells with the most history.
pub fn startup_regions(frame: (usize, usize), min_region: i64, grid: &RegionGrid) -> Vec<BoxI> {
    // Python sorts the cells flattened x major, stably, by history size
    let mut cells: Vec<&GridCell> = grid.iter().flatten().collect();
    cells.sort_by_key(|c| std::cmp::Reverse(c.sizes.len()));
    let mut regions = Vec::new();

    for cell in cells.into_iter().take(8) {
        if cell.sizes.is_empty() {
            break;
        }

        let x = frame.1 as f64 / GRID_SIZE as f64 * (0.5 + cell.x.unwrap_or(0) as f64);
        let y = frame.0 as f64 / GRID_SIZE as f64 * (0.5 + cell.y.unwrap_or(0) as f64);
        let size = cell.mean.unwrap_or(0.0) * frame.1 as f64;
        regions.push(calculate_region(
            frame,
            x - size / 2.0,
            y - size / 2.0,
            x + size / 2.0,
            y + size / 2.0,
            min_region,
            1.0,
        ));
    }

    regions
}

/// A detection in frame coordinates: the tuple the Python tracker passed on.
#[derive(Clone, Debug, PartialEq)]
pub struct Detection {
    pub label: String,
    pub score: f64,
    pub bbox: BoxI,
    pub area: i64,
    pub ratio: f64,
    pub region: BoxI,
}

/// An object filter of the camera, with its mask as run lengths over the
/// detect frame.
#[derive(Clone, Debug, Deserialize)]
pub struct Filter {
    pub min_area: f64,
    pub max_area: f64,
    pub min_score: f64,
    pub min_ratio: f64,
    pub max_ratio: f64,
    #[serde(default)]
    pub mask: Option<Mask>,
}

/// A filter ready to apply, its mask unpacked.
#[derive(Clone, Debug)]
pub struct ObjectFilter {
    pub filter: Filter,
    pub mask: Option<Vec<bool>>,
}

/// `is_object_filtered`. Masks are `width` x `height` with true where
/// objects are kept.
pub fn is_filtered(
    det: &Detection,
    track: &[String],
    filters: &HashMap<String, ObjectFilter>,
    width: usize,
    height: usize,
) -> bool {
    if !track.contains(&det.label) {
        return true;
    }

    let Some(f) = filters.get(&det.label) else {
        return false;
    };
    let s = &f.filter;
    let area = det.area as f64;

    if s.min_area > area || s.max_area < area || s.min_score > det.score {
        return true;
    }

    if s.min_ratio > det.ratio || s.max_ratio < det.ratio {
        return true;
    }

    if let Some(mask) = &f.mask {
        let y = (det.bbox[3].max(0) as usize).min(height - 1);
        let x = (((det.bbox[2] + det.bbox[0]) as f64 / 2.0) as i64).max(0) as usize;
        let x = x.min(width - 1);

        if !mask[y * width + x] {
            return true;
        }
    }

    false
}

fn clipped(det: &Detection, frame: (usize, usize)) -> bool {
    let (b, r) = (det.bbox, det.region);
    let (h, w) = (frame.0 as i64, frame.1 as i64);
    (r[0] > 5 && b[0] - r[0] <= 5)
        || (r[1] > 5 && b[1] - r[1] <= 5)
        || (w - r[2] > 5 && r[2] - b[2] <= 5)
        || (h - r[3] > 5 && r[3] - b[3] <= 5)
}

fn nms_threshold(label: &str) -> f32 {
    if label == "car" { 0.6 } else { 0.4 }
}

fn consolidation_threshold(label: &str) -> f64 {
    match label {
        "car" => 0.8,
        "face" => 0.5,
        _ => 0.9,
    }
}

/// Group by label in the order labels first appear.
fn groups(dets: Vec<Detection>) -> Vec<Vec<Detection>> {
    let mut out: Vec<Vec<Detection>> = Vec::new();

    for d in dets {
        match out.iter_mut().find(|g| g[0].label == d.label) {
            Some(g) => g.push(d),
            None => out.push(vec![d]),
        }
    }

    out
}

/// OpenCV's `NMSBoxes` with a score threshold of 0.5.
fn nms(group: &[Detection], scores: &[f32], threshold: f32) -> Vec<usize> {
    let mut order: Vec<usize> = (0..group.len()).filter(|&i| scores[i] > 0.5).collect();
    order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).expect("finite scores"));
    let rect = |d: &Detection| {
        let b = d.bbox;
        (b[0], b[1], b[2] - b[0], b[3] - b[1])
    };
    let mut kept: Vec<usize> = Vec::new();

    for i in order {
        let (ax, ay, aw, ah) = rect(&group[i]);
        let keep = kept.iter().all(|&k| {
            let (bx, by, bw, bh) = rect(&group[k]);
            let x1 = ax.max(bx);
            let y1 = ay.max(by);
            let iw = (ax + aw).min(bx + bw) - x1;
            let ih = (ay + ah).min(by + bh) - y1;
            let inter = if iw <= 0 || ih <= 0 { 0 } else { iw * ih };
            let (a, b) = ((aw * ah) as f64, (bw * bh) as f64);
            let overlap = if a + b <= 0.0 {
                1.0
            } else {
                1.0 - (1.0 - inter as f64 / (a + b - inter as f64))
            };
            overlap <= threshold as f64
        });

        if keep {
            kept.push(i);
        }
    }

    kept
}

/// `reduce_detections`: non-maximum suppression per label, then dropping
/// detections mostly inside a larger one of the same label.
pub fn reduce_detections(frame: (usize, usize), detections: Vec<Detection>) -> Vec<Detection> {
    let mut selected = Vec::new();

    for group in groups(detections) {
        let scores: Vec<f32> = group
            .iter()
            .map(|d| {
                if clipped(d, frame) {
                    0.6
                } else {
                    d.score as f32
                }
            })
            .collect();

        for i in nms(&group, &scores, nms_threshold(&group[0].label)) {
            selected.push(group[i].clone());
        }
    }

    let mut consolidated = Vec::new();

    for group in groups(selected) {
        if group.len() == 1 {
            consolidated.extend(group);
            continue;
        }

        let mut sorted = group;
        sorted.sort_by_key(|d| d.area);

        for i in 0..sorted.len() {
            let current = &sorted[i];
            let current_area = area_i(current.bbox) as f64;
            let mut overlap = false;

            for other in &sorted[i + 1..] {
                // a small box far behind a large one is a different object
                if current_area / (area_i(other.bbox) as f64) < 0.05 {
                    continue;
                }

                if let Some(inter) = intersection(to_f(current.bbox), to_f(other.bbox))
                    && area(inter) / current_area > consolidation_threshold(&current.label)
                {
                    overlap = true;
                    break;
                }
            }

            if !overlap {
                consolidated.push(sorted[i].clone());
            }
        }
    }

    consolidated
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floor_division_matches_python() {
        assert_eq!(py_floordiv(7.0, 4.0), 1.0);
        assert_eq!(py_floordiv(-7.0, 4.0), -2.0);
        assert_eq!(py_floordiv(8.0, 4.0), 2.0);
    }

    #[test]
    fn regions_stay_in_the_frame() {
        assert_eq!(
            calculate_region((360, 640), 600.0, 300.0, 640.0, 360.0, 160, 2.0),
            [480, 200, 640, 360]
        );
    }
}
