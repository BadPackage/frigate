//! The tracker's building blocks against results recorded from the Python
//! tracker and the OpenCV, NumPy and SciPy calls it made.
//!
//! The fixtures come from `gen_tracker_fixtures.py`, run in the Frigate image
//! against the last commit that had the Python tracker. Inputs are made
//! procedurally on both sides, so the fixtures hold only parameters and
//! results (large results as FNV hashes).

use std::path::Path;

use frigate_detector::track::contours::external_contours;
use frigate_detector::track::histogram::{correlation, histogram};
use frigate_detector::track::image::{Image, Interpolation, dilate3, gaussian_filter, resize};
use frigate_detector::track::numeric::{percentile, percentile_u8};
use frigate_detector::track::regions::{
    Detection, RegionGrid, cluster_candidates, cluster_region, cluster_region_from_grid,
    reduce_detections, startup_regions,
};
use frigate_detector::track::stationary::{MotionClassifier, ncc, y_crop};
use frigate_detector::track::tensor::{PixelFormat, tensor_input};
use serde::Deserialize;
use serde_json::Value;

fn fixture(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/tracker")
        .join(format!("{name}.json"));
    serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap()
}

fn cases<T: for<'de> Deserialize<'de>>(name: &str) -> Vec<T> {
    serde_json::from_value(fixture(name)).unwrap()
}

/// The per pixel hash `gen_tracker_fixtures.py` makes its inputs from.
fn hash_noise(width: usize, height: usize, t: u64) -> Vec<u32> {
    let salt = (t.wrapping_mul(83492791) & 0xFFFF_FFFF) as u32;
    let mut out = Vec::with_capacity(width * height);

    for y in 0..height as u32 {
        for x in 0..width as u32 {
            let mut h = x.wrapping_mul(73856093) ^ y.wrapping_mul(19349663) ^ salt;
            h ^= h >> 13;
            h = h.wrapping_mul(0x5BD1E995);
            h ^= h >> 15;
            out.push(h);
        }
    }

    out
}

fn noise(width: usize, height: usize, seed: u64) -> Vec<u8> {
    hash_noise(width, height, seed)
        .into_iter()
        .map(|h| (h & 0xFF) as u8)
        .collect()
}

fn smooth(width: usize, height: usize, seed: u64) -> Vec<u8> {
    let n = noise(width, height, seed);
    let mut out = Vec::with_capacity(width * height);

    for y in 0..height as i64 {
        for x in 0..width as i64 {
            let luma = (x * x / 53 + y * y / 71 + x * y / 97 + seed as i64 * 31) % 200 + 20;
            let v = luma + (n[y as usize * width + x as usize] as i64 % 7) - 3;
            out.push(v.clamp(0, 255) as u8);
        }
    }

    out
}

fn fnv(bytes: &[u8]) -> String {
    let mut value: u64 = 0xCBF29CE484222325;

    for &b in bytes {
        value ^= b as u64;
        value = value.wrapping_mul(0x100000001B3);
    }

    format!("{value:016x}")
}

fn base64(text: &str) -> Vec<u8> {
    let digit = |c: u8| -> u32 {
        match c {
            b'A'..=b'Z' => (c - b'A') as u32,
            b'a'..=b'z' => (c - b'a' + 26) as u32,
            b'0'..=b'9' => (c - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            _ => panic!("not base64: {c}"),
        }
    };
    let mut out = Vec::new();

    for chunk in text.trim_end_matches('=').as_bytes().chunks(4) {
        let mut acc = 0u32;

        for (i, &c) in chunk.iter().enumerate() {
            acc |= digit(c) << (18 - 6 * i);
        }

        for i in 0..chunk.len() - 1 {
            out.push((acc >> (16 - 8 * i)) as u8);
        }
    }

    out
}

#[derive(Deserialize)]
struct TensorCase {
    seed: u64,
    width: usize,
    height: usize,
    region: [i64; 4],
    model: usize,
    format: String,
    len: usize,
    fnv: String,
}

#[test]
fn tensors_match_create_tensor_input() {
    let all: Vec<TensorCase> = cases("tensors");
    assert!(all.len() > 20);

    for case in all {
        let frame = noise(case.width, case.height * 3 / 2, case.seed);
        let format = PixelFormat::parse(&case.format).unwrap();
        let tensor = tensor_input(
            &frame,
            case.width,
            case.height,
            case.region,
            case.model,
            case.model,
            format,
        )
        .unwrap_or_else(|e| panic!("seed {}: {e}", case.seed));
        assert_eq!(tensor.len(), case.len, "seed {}", case.seed);
        assert_eq!(fnv(&tensor), case.fnv, "seed {} {}", case.seed, case.format);
    }
}

#[derive(Deserialize)]
struct ResizeCase {
    seed: u64,
    mode: String,
    channels: usize,
    src: [usize; 2],
    dst: [usize; 2],
    fnv: String,
}

#[test]
fn resizes_match_opencv() {
    for case in cases::<ResizeCase>("resizes") {
        let [sw, sh] = case.src;
        let src = Image::from_data(
            sw,
            sh,
            case.channels,
            noise(sw * case.channels, sh, case.seed),
        );
        let mode = match case.mode.as_str() {
            "linear" => Interpolation::Linear,
            "nearest" => Interpolation::Nearest,
            _ => Interpolation::Area,
        };
        let dst = resize(&src, case.dst[0], case.dst[1], mode);
        assert_eq!(
            fnv(&dst.data),
            case.fnv,
            "seed {} {} {}x{}x{} to {}x{}",
            case.seed,
            case.mode,
            sw,
            sh,
            case.channels,
            case.dst[0],
            case.dst[1]
        );
    }
}

#[derive(Deserialize)]
struct ContourCase {
    seed: u64,
    width: usize,
    height: usize,
    density: u8,
    dilate: bool,
    ring: bool,
    contours: Vec<(f64, usize, usize, usize, usize)>,
}

#[test]
fn contours_match_find_contours() {
    for case in cases::<ContourCase>("contours") {
        let (w, h) = (case.width, case.height);
        let data = noise(w, h, case.seed)
            .into_iter()
            .map(|v| if v < case.density { 255 } else { 0 })
            .collect();
        let mut img = Image::gray(w, h, data);

        if case.dilate {
            img = dilate3(&img);
        }

        if case.ring {
            img.data.fill(0);
            let mut fill = |inset: usize, v: u8| {
                for y in inset..h - inset {
                    for x in inset..w - inset {
                        img.data[y * w + x] = v;
                    }
                }
            };
            fill(2, 255);

            if h > 8 && w > 8 {
                fill(4, 0);

                if h > 12 && w > 12 {
                    fill(6, 255);
                }
            }
        }

        let mut found: Vec<_> = external_contours(&img)
            .into_iter()
            .map(|c| (c.area, c.x, c.y, c.width, c.height))
            .collect();
        found.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(found, case.contours, "seed {}", case.seed);
    }
}

#[derive(Deserialize)]
struct GaussianCase {
    seed: u64,
    sigma: f64,
    width: usize,
    height: usize,
    output: String,
}

#[test]
fn gaussians_match_scipy() {
    for case in cases::<GaussianCase>("gaussians") {
        let img = Image::gray(
            case.width,
            case.height,
            noise(case.width, case.height, case.seed),
        );
        let radius = if case.sigma == 1.0 { Some(1) } else { None };
        let out = gaussian_filter(&img, case.sigma, radius);
        assert_eq!(out.data, base64(&case.output), "seed {}", case.seed);
    }
}

#[derive(Deserialize)]
struct PercentileCase {
    values: Vec<i64>,
    q: f64,
    result: f64,
}

#[derive(Deserialize)]
struct BytePercentileCase {
    seed: u64,
    len: usize,
    low: f64,
    high: f64,
}

#[test]
fn percentiles_match_numpy() {
    for case in cases::<PercentileCase>("percentiles") {
        assert_eq!(
            percentile(&case.values, case.q),
            case.result,
            "{:?}",
            case.values
        );
    }

    for case in cases::<BytePercentileCase>("byte_percentiles") {
        let values = noise(case.len, 1, case.seed);
        let mut hist = [0u32; 256];

        for &v in &values {
            hist[v as usize] += 1;
        }

        assert_eq!(
            percentile_u8(&hist, values.len(), 4.0),
            case.low,
            "seed {}",
            case.seed
        );
        assert_eq!(
            percentile_u8(&hist, values.len(), 96.0),
            case.high,
            "seed {}",
            case.seed
        );
    }
}

type RawDetection = (String, f64, [i64; 4], i64, f64, [i64; 4]);

fn detection(raw: &RawDetection) -> Detection {
    Detection {
        label: raw.0.clone(),
        score: raw.1,
        bbox: raw.2,
        area: raw.3,
        ratio: raw.4,
        region: raw.5,
    }
}

#[derive(Deserialize)]
struct ReductionCase {
    detections: Vec<RawDetection>,
    reduced: Vec<RawDetection>,
}

#[test]
fn reductions_match_reduce_detections() {
    for (i, case) in cases::<ReductionCase>("reductions").into_iter().enumerate() {
        let input = case.detections.iter().map(detection).collect();
        let expected: Vec<Detection> = case.reduced.iter().map(detection).collect();
        assert_eq!(reduce_detections((360, 640), input), expected, "case {i}");
    }
}

#[derive(Deserialize)]
struct ClusterCase {
    min_region: i64,
    boxes: Vec<[i64; 4]>,
    candidates: Vec<Vec<usize>>,
    regions: Vec<[i64; 4]>,
    grid_regions: Vec<[i64; 4]>,
}

#[derive(Deserialize)]
struct Clusters {
    grid: RegionGrid,
    cases: Vec<ClusterCase>,
    startup: Vec<[i64; 4]>,
}

#[test]
fn clusters_match_python() {
    let clusters: Clusters = serde_json::from_value(fixture("clusters")).unwrap();
    let frame = (360, 640);

    for (i, case) in clusters.cases.iter().enumerate() {
        let mut candidates = cluster_candidates(frame, case.min_region, &case.boxes);
        candidates.sort();
        assert_eq!(candidates, case.candidates, "case {i}");

        let mut regions: Vec<_> = candidates
            .iter()
            .map(|c| cluster_region(frame, case.min_region, c, &case.boxes))
            .collect();
        regions.sort();
        assert_eq!(regions, case.regions, "case {i}");

        let mut grid_regions: Vec<_> = candidates
            .iter()
            .map(|c| {
                cluster_region_from_grid(frame, case.min_region, c, &case.boxes, &clusters.grid)
            })
            .collect();
        grid_regions.sort();
        assert_eq!(grid_regions, case.grid_regions, "case {i}");
    }

    assert_eq!(
        startup_regions(frame, 160, &clusters.grid),
        clusters.startup
    );
}

#[derive(Deserialize)]
struct StationaryCase {
    seed: u64,
    jitter_seed: u64,
    #[serde(rename = "box")]
    bbox: [i64; 4],
    shift_by: [i64; 2],
    jitter: bool,
    anchor_fnv: String,
    current_fnv: String,
    ncc: f64,
    shift: [f64; 2],
}

#[test]
fn stationary_crops_match_the_classifier() {
    let (w, h) = (320usize, 240usize);
    let classifier = MotionClassifier::default();

    for case in cases::<StationaryCase>("stationary") {
        let mut base = vec![128u8; w * h * 3 / 2];
        base[..w * h].copy_from_slice(&smooth(w, h, case.seed));
        let mut moved = base.clone();
        let [dx, dy] = case.shift_by;

        for y in 0..h as i64 {
            for x in 0..w as i64 {
                let sy = (y - dy).rem_euclid(h as i64) as usize;
                let sx = (x - dx).rem_euclid(w as i64) as usize;
                moved[y as usize * w + x as usize] = base[sy * w + sx];
            }
        }

        if case.jitter {
            let jitter = noise(w, h, case.jitter_seed);

            for (v, j) in moved[..w * h].iter_mut().zip(jitter) {
                *v = (*v as i64 + j as i64 % 81 - 40).clamp(0, 255) as u8;
            }
        }

        let anchor = y_crop(&base, w, h, case.bbox);
        let current = y_crop(&moved, w, h, case.bbox);
        assert_eq!(
            fnv(&anchor.data),
            case.anchor_fnv,
            "seed {} anchor",
            case.seed
        );
        assert_eq!(
            fnv(&current.data),
            case.current_fnv,
            "seed {} current",
            case.seed
        );

        let score = ncc(&current, &anchor);
        assert!(
            (score - case.ncc).abs() < 1e-4,
            "seed {}: ncc {score}, Python {}",
            case.seed,
            case.ncc
        );

        let (sx, sy) = classifier.shift(&anchor, &current);
        assert!(
            (sx - case.shift[0]).abs() < 1e-3 && (sy - case.shift[1]).abs() < 1e-3,
            "seed {}: shift ({sx}, {sy}), Python {:?}",
            case.seed,
            case.shift
        );
    }
}

#[derive(Deserialize)]
struct HistogramCase {
    seed: u64,
    width: usize,
    height: usize,
    #[serde(rename = "box")]
    bbox: [i64; 4],
    histogram: Vec<f32>,
    correlation: f64,
}

#[test]
fn histograms_match_get_histogram() {
    for case in cases::<HistogramCase>("histograms") {
        let frame = noise(case.width, case.height * 3 / 2, case.seed);
        let hist = histogram(&frame, case.width, case.height, case.bbox);

        for (i, (a, e)) in hist.iter().zip(&case.histogram).enumerate() {
            assert!(
                (a - e).abs() < 1e-6,
                "seed {} bin {i}: {a}, Python {e}",
                case.seed
            );
        }

        let other = histogram(&frame, case.width, case.height, [10, 10, 90, 70]);
        let corr = correlation(&hist, &other);
        assert!(
            (corr - case.correlation).abs() < 1e-6,
            "seed {}: {corr}, Python {}",
            case.seed,
            case.correlation
        );
    }
}
