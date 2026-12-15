use serde::{Deserialize, Serialize};

use super::config::ReviewConfig;
use crate::track::BoxI;
use crate::track::camera::Attribute;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Alert,
    Detection,
}

/// Sanitize a floating point value (replace NaN/Inf with 0.0), matching
/// `frigate.util.builtin.sanitize_float`.
pub fn sanitize_float(val: f64) -> f64 {
    if val.is_finite() { val } else { 0.0 }
}

/// Exact port of OpenCV's `cv2.pointPolygonTest(contour, pt, measureDist=False) >= 0`.
///
/// Returns `true` if `pt` is inside or on any edge/vertex of `contour`.
pub fn point_in_polygon(contour: &[[i64; 2]], pt: [i64; 2]) -> bool {
    let n = contour.len();
    if n == 0 {
        return false;
    }

    let x = pt[0] as f64;
    let y = pt[1] as f64;
    let mut counter: i32 = 0;

    let mut v0 = contour[n - 1];
    for &v in contour {
        let mut x1 = v0[0] as f64;
        let mut y1 = v0[1] as f64;
        let mut x2 = v[0] as f64;
        let mut y2 = v[1] as f64;
        v0 = v;

        // Check if point lies on a horizontal edge or vertex
        if (y1 == y && y2 == y && x >= x1.min(x2) && x <= x1.max(x2))
            || (x1 == x && y1 == y)
            || (x2 == x && y2 == y)
        {
            return true;
        }

        if y1 > y2 {
            std::mem::swap(&mut x1, &mut x2);
            std::mem::swap(&mut y1, &mut y2);
        }

        // Now y1 <= y2
        if y < y1 || y > y2 {
            continue;
        }

        let cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1);
        if cross == 0.0 {
            if x >= x1.min(x2) && x <= x1.max(x2) {
                return true;
            }
            continue;
        }

        // OpenCV half-open interval on y: y1 <= y < y2 (strictly below upper endpoint)
        if y < y2 && cross > 0.0 {
            counter += 1;
        }
    }

    (counter & 1) != 0
}

/// Exact port of `frigate.util.velocity.order_points_clockwise`.
pub fn order_points_clockwise(points: &[[i64; 2]]) -> Vec<[i64; 2]> {
    if points.is_empty() {
        return Vec::new();
    }

    let mut top_left = points[0];
    for &p in &points[1..] {
        if (p[1], p[0]) < (top_left[1], top_left[0]) {
            top_left = p;
        }
    }

    let mut remaining: Vec<[i64; 2]> = points.iter().copied().filter(|&p| p != top_left).collect();
    remaining.sort_by(|a, b| {
        let ang_a = ((a[1] - top_left[1]) as f64).atan2((a[0] - top_left[0]) as f64);
        let ang_b = ((b[1] - top_left[1]) as f64).atan2((b[0] - top_left[0]) as f64);
        ang_a
            .partial_cmp(&ang_b)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut out = Vec::with_capacity(points.len());
    out.push(top_left);
    out.extend(remaining);
    out
}

/// Exact port of `frigate.util.velocity.calculate_real_world_speed`.
pub fn calculate_real_world_speed(
    zone_contour: &[[i64; 2]],
    distances: &[f64],
    velocity_pixels: [f64; 4],
    position: [i64; 2],
    camera_fps: f64,
) -> (f64, f64) {
    if zone_contour.len() < 4 || distances.len() < 4 {
        return (0.0, 0.0);
    }

    let ordered = order_points_clockwise(zone_contour);
    if ordered.len() < 4 {
        return (0.0, 0.0);
    }

    let mut ordered_distances = [0.0f64; 4];
    for (dst_idx, pt) in ordered.iter().take(4).enumerate() {
        if let Some(orig_idx) = zone_contour.iter().position(|p| p == pt) {
            ordered_distances[dst_idx] = distances[orig_idx];
        }
    }

    let (a, b, c, d) = (ordered[0], ordered[1], ordered[2], ordered[3]);
    let dist = |p1: [i64; 2], p2: [i64; 2]| -> f64 {
        let dx = (p2[0] - p1[0]) as f64;
        let dy = (p2[1] - p1[1]) as f64;
        (dx * dx + dy * dy).sqrt()
    };

    let ab_scale = ordered_distances[0] / dist(a, b);
    let bc_scale = ordered_distances[1] / dist(b, c);
    let cd_scale = ordered_distances[2] / dist(c, d);
    let da_scale = ordered_distances[3] / dist(d, a);

    let scale = if (b[0] - a[0]) == 0 || (d[1] - a[1]) == 0 {
        0.0
    } else {
        let x_norm = (position[0] - a[0]) as f64 / (b[0] - a[0]) as f64;
        let y_norm = (position[1] - a[1]) as f64 / (d[1] - a[1]) as f64;
        let vertical_scale = ab_scale + (cd_scale - ab_scale) * y_norm;
        let horizontal_scale = da_scale + (bc_scale - da_scale) * x_norm;
        (vertical_scale + horizontal_scale) / 2.0
    };

    // velocity_pixels is [[vx0, vy0], [vx1, vy1]] flattened as [vx0, vy0, vx1, vy1]
    let avg_vx = (velocity_pixels[0] + velocity_pixels[2]) / 2.0;
    let avg_vy = (velocity_pixels[1] + velocity_pixels[3]) / 2.0;

    let speed_x = avg_vx * scale * camera_fps;
    let speed_y = avg_vy * scale * camera_fps;
    let speed_magnitude = (speed_x * speed_x + speed_y * speed_y).sqrt();

    let mut angle = avg_vy.atan2(avg_vx).to_degrees();
    if angle < 0.0 {
        angle += 360.0;
    }

    (speed_magnitude, angle)
}

/// Exact port of `frigate.review.severity.get_review_severity`.
#[allow(clippy::too_many_arguments)]
pub fn get_review_severity(
    review: &ReviewConfig,
    stationary_threshold: i64,
    label: &str,
    current_zones: &[String],
    false_positive: bool,
    detected: bool,
    position_changes: i64,
    motionless_count: i64,
    pending_loitering: bool,
) -> Option<Severity> {
    if motionless_count >= stationary_threshold && !pending_loitering {
        return None;
    }

    if position_changes == 0 {
        return None;
    }

    if !detected || false_positive {
        return None;
    }

    let alert_label_ok = review
        .alerts
        .labels
        .as_ref()
        .is_some_and(|labels| labels.iter().any(|l| l == label));
    let alert_zone_ok = review.alerts.required_zones.is_empty()
        || current_zones
            .iter()
            .any(|z| review.alerts.required_zones.iter().any(|rz| rz == z));

    if review.alerts.enabled && alert_label_ok && alert_zone_ok {
        return Some(Severity::Alert);
    }

    let det_label_ok = match &review.detections.labels {
        None => true,
        Some(labels) => labels.iter().any(|l| l == label),
    };
    let det_zone_ok = review.detections.required_zones.is_empty()
        || current_zones
            .iter()
            .any(|z| review.detections.required_zones.iter().any(|rz| rz == z));

    if review.detections.enabled && det_label_ok && det_zone_ok {
        return Some(Severity::Detection);
    }

    None
}

/// Exact port of `frigate.util.image.on_edge`.
pub fn on_edge(bbox: BoxI, frame_height: i64, frame_width: i64) -> bool {
    bbox[0] == 0 || bbox[1] == 0 || bbox[2] == frame_width - 1 || bbox[3] == frame_height - 1
}

/// Exact port of `frigate.util.image.has_better_attr`.
pub fn has_better_attr(
    current_attrs: &[Attribute],
    new_attrs: &[Attribute],
    attr_label: &str,
) -> bool {
    let max_new = new_attrs
        .iter()
        .filter(|a| a.label == attr_label)
        .map(|a| a.score)
        .fold(0.0f64, f64::max);
    let max_cur = current_attrs
        .iter()
        .filter(|a| a.label == attr_label)
        .map(|a| a.score)
        .fold(0.0f64, f64::max);
    max_new > max_cur
}

/// Exact port of `frigate.util.image.is_better_thumbnail`.
#[allow(clippy::too_many_arguments)]
pub fn is_better_thumbnail(
    label_attributes: &[String],
    current_box: BoxI,
    current_score: f64,
    current_area: i64,
    current_attrs: &[Attribute],
    new_box: BoxI,
    new_score: f64,
    new_area: i64,
    new_attrs: &[Attribute],
    frame_height: i64,
    frame_width: i64,
) -> bool {
    for attr_label in label_attributes {
        if has_better_attr(current_attrs, new_attrs, attr_label) {
            return true;
        }
        if current_attrs.iter().any(|a| a.label == *attr_label) {
            return false;
        }
    }

    if on_edge(new_box, frame_height, frame_width)
        && !on_edge(current_box, frame_height, frame_width)
    {
        return false;
    }

    if new_score > current_score + 0.05 {
        return true;
    }

    if (new_area as f64) > (current_area as f64) * 1.1 {
        return true;
    }

    false
}
