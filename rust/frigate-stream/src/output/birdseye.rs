//! Birdseye: the active cameras composited onto one canvas, ported from
//! Frigate's `BirdsEyeFrameManager`. The canvas goes to JSMpeg viewers, to
//! `/dev/shm/birdseye` for snapshots, and, while someone plays the restream,
//! as H.264 into the hub's `birdseye` stream.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};

use super::video::{I420Scaler, Rect, blank_i420};
use crate::config::{BirdseyeConfig, BirdseyeMode, CameraOutput};
use crate::{debug, error};

/// Seconds to hold the shown cameras before swapping one out at max_cameras.
const CAMERA_HOLD_SECONDS: f64 = 5.0;
const KNOWN_ASPECTS: [(u32, u32); 10] = [
    (16, 9),
    (9, 16),
    (20, 10),
    (16, 3),
    (16, 6),
    (32, 9),
    (12, 9),
    (9, 12),
    (22, 15),
    (1, 1),
];

/// Restream consumers connected now; the H.264 encoder runs while any are.
pub static RESTREAM_VIEWERS: AtomicUsize = AtomicUsize::new(0);

/// Counts a running restream producer while it lives.
pub struct RestreamDemand;

impl RestreamDemand {
    pub fn join() -> Self {
        RESTREAM_VIEWERS.fetch_add(1, Ordering::Relaxed);
        Self
    }
}

impl Drop for RestreamDemand {
    fn drop(&mut self) {
        RESTREAM_VIEWERS.fetch_sub(1, Ordering::Relaxed);
    }
}

pub fn standard_aspect(width: u32, height: u32) -> (u32, u32) {
    let ratio = width as f64 / height.max(1) as f64;
    *KNOWN_ASPECTS
        .iter()
        .min_by(|a, b| {
            let da = (a.0 as f64 / a.1 as f64 - ratio).abs();
            let db = (b.0 as f64 / b.1 as f64 - ratio).abs();
            da.total_cmp(&db)
        })
        .expect("known aspects")
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a.max(1) } else { gcd(b, a % b) }
}

fn reduced_aspect(width: u32, height: u32) -> (u32, u32) {
    let g = gcd(width, height);
    standard_aspect(width / g, height / g)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Position {
    pub x: i64,
    pub y: i64,
    pub width: i64,
    pub height: i64,
}

type Layout = Vec<Vec<(String, Position)>>;

#[derive(Default)]
struct CameraState {
    width: u32,
    height: u32,
    last_active_frame: f64,
    live_active: bool,
    current_frame: Option<std::sync::Arc<Vec<u8>>>,
    current_frame_time: f64,
}

pub struct Activity {
    pub has_object: bool,
    pub has_motion: bool,
}

pub struct Birdseye {
    pub config: BirdseyeConfig,
    pub width: usize,
    pub height: usize,
    canvas_height: f64,
    coefficients: HashMap<usize, f64>,
    pub frame: Vec<u8>,
    blank: Vec<u8>,
    cameras: BTreeMap<String, CameraState>,
    camera_config: BTreeMap<String, CameraOutput>,
    pub layout: Layout,
    active: BTreeSet<String>,
    layout_order: Vec<String>,
    pub last_output_time: f64,
    last_refresh_time: f64,
    pub review_severity: HashMap<String, String>,
    scaler: I420Scaler,
}

impl Birdseye {
    pub fn new(config: &BirdseyeConfig, logo: Option<(usize, usize, Vec<u8>)>) -> Self {
        let (width, height) = (
            config.width.max(2) as usize & !1,
            config.height.max(2) as usize & !1,
        );
        let aspect = reduced_aspect(width as u32, height as u32);
        let mut blank = blank_i420(width, height, 16);

        if let Some((lw, lh, luma)) = logo {
            let (x0, y0) = (
                (width / 2).saturating_sub(lw / 2),
                (height / 2).saturating_sub(lh / 2),
            );

            for row in 0..lh.min(height - y0) {
                let cols = lw.min(width - x0);
                blank[(y0 + row) * width + x0..(y0 + row) * width + x0 + cols]
                    .copy_from_slice(&luma[row * lw..row * lw + cols]);
            }
        }

        Self {
            config: config.clone(),
            width,
            height,
            canvas_height: (width as f64 * aspect.1 as f64) / aspect.0 as f64,
            coefficients: HashMap::new(),
            frame: blank.clone(),
            blank,
            cameras: BTreeMap::new(),
            camera_config: BTreeMap::new(),
            layout: Vec::new(),
            active: BTreeSet::new(),
            layout_order: Vec::new(),
            last_output_time: 0.0,
            last_refresh_time: f64::NEG_INFINITY,
            review_severity: HashMap::new(),
            scaler: I420Scaler::bilinear(),
        }
    }

    /// The cameras as configured now; removed ones leave Birdseye.
    pub fn set_cameras(&mut self, cameras: &BTreeMap<String, CameraOutput>) {
        self.cameras.retain(|name, _| cameras.contains_key(name));

        for (name, config) in cameras {
            let state = self.cameras.entry(name.clone()).or_default();

            if (state.width, state.height) != (config.width, config.height) {
                state.current_frame = None;
            }

            state.width = config.width;
            state.height = config.height;
        }

        self.review_severity
            .retain(|name, _| cameras.contains_key(name));
        self.camera_config = cameras.clone();
    }

    pub fn review_update(&mut self, update: &serde_json::Value) {
        let Some(camera) = update["after"]["camera"].as_str() else {
            return;
        };

        if update["type"] == "end" {
            self.review_severity.remove(camera);
        } else if let Some(severity) = update["after"]["severity"].as_str() {
            self.review_severity
                .insert(camera.to_string(), severity.to_string());
        }
    }

    pub fn clear(&mut self) {
        self.frame.copy_from_slice(&self.blank);
    }

    fn threshold_active(modes: &[BirdseyeMode], activity: &Activity) -> bool {
        (modes.contains(&BirdseyeMode::Motion) && activity.has_motion)
            || (modes.contains(&BirdseyeMode::AllObjects) && activity.has_object)
    }

    fn live_active(modes: &[BirdseyeMode], severity: Option<&str>) -> bool {
        modes.contains(&BirdseyeMode::Continuous)
            || (modes.contains(&BirdseyeMode::Alerts) && severity == Some("alert"))
            || (modes.contains(&BirdseyeMode::Detections) && severity == Some("detection"))
    }

    pub fn coordinates(&self) -> serde_json::Value {
        let mut out = serde_json::Map::new();

        for (camera, p) in self.layout.iter().flatten() {
            out.insert(
                camera.clone(),
                serde_json::json!({"x": p.x, "y": p.y, "width": p.width, "height": p.height}),
            );
        }

        out.into()
    }

    /// A new frame of `camera`. Returns (send a frame, the layout changed).
    /// `now` is a monotonic time in seconds.
    pub fn update(
        &mut self,
        camera: &str,
        activity: &Activity,
        frame_time: f64,
        frame: Option<std::sync::Arc<Vec<u8>>>,
        now: f64,
    ) -> (bool, bool) {
        let Some(config) = self.camera_config.get(camera).cloned() else {
            return (false, false);
        };
        let severity = self.review_severity.get(camera).cloned();
        let Some(state) = self.cameras.get_mut(camera) else {
            return (false, false);
        };
        let mut force = false;

        if !config.birdseye || !config.enabled {
            if state.last_active_frame > 0.0 || state.live_active {
                state.last_active_frame = 0.0;
                state.live_active = false;
                force = true;
            } else {
                return (false, false);
            }
        } else {
            state.current_frame = frame.clone();
            state.current_frame_time = frame_time;

            if Self::threshold_active(&config.birdseye_modes, activity) {
                state.last_active_frame = frame_time;
            }

            state.live_active = Self::live_active(&config.birdseye_modes, severity.as_deref());
        }

        // at most 10 fps
        if !force && now - self.last_output_time < 0.1 {
            return (false, false);
        }

        let (changed, layout_changed) = self.update_frame(frame.is_some(), now);

        if force || changed || now - self.last_output_time > 1.0 {
            self.last_output_time = now;
            return (true, layout_changed);
        }

        (false, layout_changed)
    }

    fn sort_cameras(&self, cameras: &BTreeSet<String>) -> Vec<String> {
        let mut sorted: Vec<String> = cameras.iter().cloned().collect();
        sorted.sort_by_key(|c| {
            (
                self.camera_config.get(c).map_or(0, |c| c.birdseye_order),
                c.clone(),
            )
        });
        sorted
    }

    pub fn update_frame(&mut self, new_frame: bool, now: f64) -> (bool, bool) {
        let mut active: BTreeSet<String> = self
            .cameras
            .iter()
            .filter(|(name, state)| {
                self.camera_config
                    .get(*name)
                    .is_some_and(|c| c.birdseye && c.enabled)
                    && (state.live_active
                        || (state.last_active_frame > 0.0
                            && state.current_frame_time - state.last_active_frame
                                < self.config.inactivity_threshold))
            })
            .map(|(name, _)| name.clone())
            .collect();

        let mut refresh = false;

        if let Some(max) = self.config.max_cameras.filter(|m| *m > 0) {
            if self.active.len() == max
                && active.len() >= max
                && now - self.last_refresh_time < CAMERA_HOLD_SECONDS
            {
                active = self.active.clone();
            } else {
                let mut ranked: Vec<String> = active.into_iter().collect();
                ranked.sort_by(|a, b| {
                    let key = |c: &String| {
                        let s = &self.cameras[c];
                        if s.live_active {
                            0.0
                        } else {
                            s.current_frame_time - s.last_active_frame
                        }
                    };
                    key(a).total_cmp(&key(b))
                });
                active = ranked.into_iter().take(max).collect();
                refresh = true;
                self.last_refresh_time = now;
            }
        }

        let mut frame_changed = false;
        let mut layout_changed = false;

        if active.is_empty() {
            if self.layout.is_empty() {
                return (false, false);
            }

            self.layout.clear();
            self.active.clear();
            self.layout_order.clear();
            self.clear();
            return (true, true);
        }

        let mut reset = if self.active.len() == active.len() {
            (self.active.len() == 1 && self.active != active) || refresh
        } else {
            true
        };
        let sorted = self.sort_cameras(&active);

        if !reset && sorted != self.layout_order {
            debug!("Birdseye camera order changed");
            reset = true;
        }

        if reset {
            debug!("Resetting Birdseye layout...");
            self.clear();
            self.active = active.clone();
            self.layout_order = sorted.clone();
            layout_changed = true;

            if active.len() == 1 {
                let camera = &sorted[0];
                let s = &self.cameras[camera];
                let cw = self.width as f64;
                let scaled_width =
                    (self.canvas_height * s.width as f64 / s.height.max(1) as f64) as i64;
                let (coefficient, x_offset) = if (scaled_width as f64) < cw {
                    (1.0, ((cw - scaled_width as f64) / 2.0) as i64)
                } else {
                    let c = cw / scaled_width as f64;
                    (c, ((cw - scaled_width as f64 * c) / 2.0) as i64)
                };
                self.layout = vec![vec![(
                    camera.clone(),
                    Position {
                        x: x_offset,
                        y: 0,
                        width: (scaled_width as f64 * coefficient) as i64,
                        height: (self.canvas_height * coefficient) as i64,
                    },
                )]];
            } else {
                let count = active.len();
                let mut coefficient = *self
                    .coefficients
                    .get(&count)
                    .unwrap_or(&self.config.scaling_factor.max(1.0));

                let layout = loop {
                    match self.calculate_layout(&sorted, coefficient) {
                        Some(layout) => break layout,
                        None if coefficient < 10.0 => coefficient += 1.0,
                        None => {
                            error!("Error finding appropriate birdseye layout");
                            return (frame_changed, layout_changed);
                        }
                    }
                };
                self.coefficients.insert(count, coefficient);
                self.layout = layout;
            }

            frame_changed = true;
        }

        self.draw();

        if new_frame {
            frame_changed = true;
        }

        (frame_changed, layout_changed)
    }

    fn draw(&mut self) {
        let layout = self.layout.clone();

        for (camera, p) in layout.iter().flatten() {
            let Some(state) = self.cameras.get(camera) else {
                continue;
            };
            let (sw, sh) = (state.width as usize, state.height as usize);
            let Some(frame) = state.current_frame.clone() else {
                continue;
            };
            let cell = Rect {
                x: p.x.max(0) as usize,
                y: p.y.max(0) as usize,
                width: p.width.max(0) as usize,
                height: p.height.max(0) as usize,
            };
            fill_black(&mut self.frame, self.width, &cell);
            let fitted = fit(sw, sh, &cell);

            if let Err(e) = self
                .scaler
                .scale(&frame, sw, sh, &mut self.frame, self.width, &fitted)
            {
                debug!("Can't draw {camera} on Birdseye: {e}");
            }
        }
    }

    pub fn calculate_layout(&self, cameras: &[String], coefficient: f64) -> Option<Layout> {
        let canvas_width = self.width as i64;
        let canvas_height = self.canvas_height;

        let find_x = |current: i64, width: i64, reserved: &[(i64, i64)]| -> Option<i64> {
            let mut x = current;
            let mut sorted = reserved.to_vec();
            sorted.sort();

            for (start, end) in sorted {
                if x >= end {
                    continue;
                }

                if x + width <= start {
                    return Some(x);
                }

                x = x.max(end);
            }

            (x + width <= canvas_width).then_some(x)
        };

        let map_layout = |row_height: i64| -> (i64, i64, Option<Layout>) {
            let mut layout: Layout = Vec::new();
            let mut reserved: HashMap<i64, Vec<(i64, i64)>> = HashMap::new();
            let mut row: Vec<(String, Position)> = Vec::new();
            let (mut row_index, mut row_y, mut row_x) = (0i64, 0i64, 0i64);
            let (mut max_width, mut max_height) = (0i64, 0i64);

            for camera in cameras {
                let s = &self.cameras[camera];
                let (ax, ay) = reduced_aspect(s.width.max(1), s.height.max(1));
                let portrait = s.height > s.width;
                let scaled_height = if portrait { row_height * 2 } else { row_height };
                let scaled_width = (scaled_height as f64 * (ax as f64 / ay as f64)) as i64;

                loop {
                    let x = find_x(
                        row_x,
                        scaled_width,
                        reserved.get(&row_index).map_or(&[][..], |r| r.as_slice()),
                    );

                    if let Some(x) = x
                        && (row_y + scaled_height) as f64 <= canvas_height
                    {
                        row.push((
                            camera.clone(),
                            Position {
                                x,
                                y: row_y,
                                width: scaled_width,
                                height: scaled_height,
                            },
                        ));
                        row_x = x + scaled_width;
                        max_width = max_width.max(row_x);
                        max_height = max_height.max(row_y + scaled_height);

                        if portrait {
                            reserved.entry(row_index + 1).or_default().push((x, row_x));
                        }

                        break;
                    }

                    if !row.is_empty() {
                        layout.push(std::mem::take(&mut row));
                    }

                    row_index += 1;
                    row_y = row_index * row_height;
                    row_x = 0;

                    if (row_y + scaled_height) as f64 > canvas_height {
                        return (max_width.max(scaled_width), row_y + scaled_height, None);
                    }
                }
            }

            if !row.is_empty() {
                layout.push(row);
            }

            (max_width, max_height, Some(layout))
        };

        let mut row_height = ((canvas_height / coefficient) as i64).max(1);
        let (mut total_width, mut total_height, mut standard) = map_layout(row_height);

        if standard.is_none() {
            let scale_down =
                (total_width as f64 / canvas_width as f64).max(total_height as f64 / canvas_height);
            row_height = ((row_height as f64 / scale_down) as i64).max(1);
            (total_width, total_height, standard) = map_layout(row_height);
            standard.as_ref()?;
        }

        let standard = standard?;

        if total_width as f64 / canvas_width as f64 >= 0.99 {
            return Some(standard);
        }

        let scale_up = (1.0 / (total_width as f64 / canvas_width as f64))
            .min(1.0 / (total_height as f64 / canvas_height));
        row_height = ((row_height as f64 * scale_up) as i64).max(1);

        match map_layout(row_height) {
            (_, _, Some(scaled)) => Some(scaled),
            _ => Some(standard),
        }
    }
}

/// Clears a cell to black.
fn fill_black(frame: &mut [u8], width: usize, cell: &Rect) {
    let height = frame.len() * 2 / 3 / width.max(1);
    let (x0, y0) = (cell.x.min(width), cell.y.min(height));
    let (x1, y1) = (
        (cell.x + cell.width).min(width),
        (cell.y + cell.height).min(height),
    );

    for y in y0..y1 {
        frame[y * width + x0..y * width + x1].fill(16);
    }

    let (u, v) = (width * height, width * height * 5 / 4);
    let cw = width / 2;

    for y in y0 / 2..y1 / 2 {
        frame[u + y * cw + x0 / 2..u + y * cw + x1 / 2].fill(128);
        frame[v + y * cw + x0 / 2..v + y * cw + x1 / 2].fill(128);
    }
}

/// Where a `sw`x`sh` picture goes in a cell, keeping its aspect ratio, as
/// Frigate's `copy_yuv_to_position` placed it.
pub fn fit(sw: usize, sh: usize, cell: &Rect) -> Rect {
    let source = sw as f64 / sh.max(1) as f64;
    let dest = cell.width as f64 / cell.height.max(1) as f64;
    let (width, height) = if source <= dest {
        let h = cell.height / 4 * 4;
        (((h as f64 * source) as usize) / 4 * 4, h)
    } else {
        let w = cell.width / 4 * 4;
        (w, ((w as f64 / source) as usize) / 4 * 4)
    };

    Rect {
        x: cell.x + (cell.width - width) / 2 / 4 * 4,
        y: cell.y + (cell.height - height) / 4 / 4 * 4,
        width,
        height,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn camera(width: u32, height: u32, order: i64) -> CameraOutput {
        CameraOutput {
            enabled: true,
            width,
            height,
            live_width: width,
            live_height: height,
            live_quality: 8,
            record: false,
            preview_webp_quality: 80,
            preview_bit_rate: 0,
            preview_qmax: None,
            stationary_threshold: 50,
            birdseye: true,
            birdseye_modes: vec![BirdseyeMode::Motion],
            birdseye_order: order,
        }
    }

    fn manager(cameras: &[(&str, u32, u32)]) -> Birdseye {
        let mut birdseye = Birdseye::new(
            &BirdseyeConfig {
                enabled: true,
                width: 1280,
                height: 720,
                inactivity_threshold: 30.0,
                scaling_factor: 2.0,
                ..Default::default()
            },
            None,
        );
        let config = cameras
            .iter()
            .enumerate()
            .map(|(i, (name, w, h))| (name.to_string(), camera(*w, *h, i as i64 + 1)))
            .collect();
        birdseye.set_cameras(&config);
        birdseye
    }

    fn names(cameras: &[(&str, u32, u32)]) -> Vec<String> {
        cameras.iter().map(|c| c.0.to_string()).collect()
    }

    fn position(layout: &Layout, camera: &str) -> Position {
        layout
            .iter()
            .flatten()
            .find(|(c, _)| c == camera)
            .map(|(_, p)| *p)
            .unwrap()
    }

    fn assert_no_overlaps(layout: &Layout) {
        let rects: Vec<Position> = layout.iter().flatten().map(|(_, p)| *p).collect();

        for (i, a) in rects.iter().enumerate() {
            for b in &rects[i + 1..] {
                let overlap = a.x < b.x + b.width
                    && b.x < a.x + a.width
                    && a.y < b.y + b.height
                    && b.y < a.y + a.height;
                assert!(!overlap, "{a:?} overlaps {b:?}");
            }
        }
    }

    #[test]
    fn a_portrait_camera_does_not_overlap_the_next_row() {
        let cams = [
            ("cam_a", 1280, 720),
            ("cam_p", 360, 640),
            ("cam_b", 1280, 720),
            ("cam_c", 640, 480),
        ];
        let layout = manager(&cams).calculate_layout(&names(&cams), 3.0).unwrap();
        assert_no_overlaps(&layout);
        assert_eq!(position(&layout, "cam_c").x, 0);
    }

    #[test]
    fn a_portrait_reservation_only_applies_to_the_next_row() {
        let cams = [
            ("cam_a", 1280, 720),
            ("cam_p", 360, 640),
            ("cam_b", 1280, 720),
            ("cam_c", 1280, 720),
            ("cam_d", 1280, 720),
            ("cam_e", 1280, 720),
        ];
        let layout = manager(&cams).calculate_layout(&names(&cams), 3.0).unwrap();
        assert_no_overlaps(&layout);
        assert_eq!(position(&layout, "cam_e").x, 0);
    }

    #[test]
    fn several_portraits_reserve_distinct_ranges() {
        let cams = [
            ("cam_a", 640, 480),
            ("cam_p1", 360, 640),
            ("cam_p2", 360, 640),
            ("cam_b", 640, 480),
            ("cam_c", 1280, 720),
            ("cam_d", 640, 480),
        ];
        let layout = manager(&cams).calculate_layout(&names(&cams), 4.0).unwrap();
        assert_no_overlaps(&layout);
    }

    #[test]
    fn landscapes_after_a_portrait_line_up() {
        let cams = [
            ("cam_a", 1280, 720),
            ("cam_b", 1280, 720),
            ("cam_p", 360, 640),
            ("cam_c", 1280, 720),
            ("cam_d", 1280, 720),
        ];
        let layout = manager(&cams).calculate_layout(&names(&cams), 3.0).unwrap();
        assert_no_overlaps(&layout);
        let (c, d) = (position(&layout, "cam_c"), position(&layout, "cam_d"));
        assert_eq!(c.x, 0);
        assert_eq!(d.x, c.x + c.width);
    }

    fn motion() -> Activity {
        Activity {
            has_object: false,
            has_motion: true,
        }
    }

    #[test]
    fn active_cameras_are_laid_out_in_order_and_expire() {
        let cams = [("b_cam", 1280, 720), ("a_cam", 1280, 720)];
        let mut birdseye = manager(&cams);
        let frame = Some(std::sync::Arc::new(blank_i420(1280, 720, 100)));

        let (send, changed) = birdseye.update("b_cam", &motion(), 100.0, frame.clone(), 1.0);
        assert!(send && changed);
        assert_eq!(birdseye.layout_order, vec!["b_cam"]);
        assert!(birdseye.frame[360 * 1280 + 640] > 90, "the camera is drawn");

        birdseye.update("a_cam", &motion(), 100.5, frame.clone(), 2.0);
        assert_eq!(birdseye.layout_order, vec!["b_cam", "a_cam"]);

        let still = Activity {
            has_object: false,
            has_motion: false,
        };
        birdseye.update("b_cam", &still, 140.0, frame.clone(), 3.0);
        assert_eq!(birdseye.layout_order, vec!["a_cam"]);
    }

    #[test]
    fn alerts_show_a_camera_only_while_the_review_lasts() {
        let mut config = BTreeMap::new();
        let mut cam = camera(1280, 720, 1);
        cam.birdseye_modes = vec![BirdseyeMode::Alerts];
        config.insert("front".to_string(), cam);
        let mut birdseye = manager(&[]);
        birdseye.set_cameras(&config);
        let frame = Some(std::sync::Arc::new(blank_i420(1280, 720, 100)));

        birdseye.update("front", &motion(), 1.0, frame.clone(), 1.0);
        assert!(birdseye.layout.is_empty());

        birdseye.review_update(&serde_json::json!({
            "type": "new", "after": {"camera": "front", "severity": "alert"}
        }));
        birdseye.update("front", &motion(), 2.0, frame.clone(), 2.0);
        assert_eq!(birdseye.layout.len(), 1);

        birdseye.review_update(&serde_json::json!({
            "type": "end", "after": {"camera": "front", "severity": "alert"}
        }));
        birdseye.update("front", &motion(), 3.0, frame, 3.0);
        assert!(birdseye.layout.is_empty());
    }

    #[test]
    fn a_picture_keeps_its_aspect_in_its_cell() {
        let cell = Rect {
            x: 0,
            y: 0,
            width: 640,
            height: 640,
        };
        let fitted = fit(1280, 720, &cell);
        assert_eq!((fitted.width, fitted.height), (640, 360));
        assert_eq!(fitted.y, 68);
    }
}
