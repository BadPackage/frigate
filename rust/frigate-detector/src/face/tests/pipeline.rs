use std::collections::HashMap;

use crate::face::align::{FACE_TEMPLATE, FACE_TEMPLATE_SIZE, align_face};
use crate::face::crop::i420_crop_to_rgb;
use crate::face::detect::{box_area, postprocess_scrfd};
use crate::face::embedding::{
    DEFAULT_MAX_ITERS, DEFAULT_MIN_KEEP_FRAC, DEFAULT_OUTLIER_THRESHOLD, DEFAULT_TRIM,
    build_class_mean, classify_embedding, l2_normalize, similarity_to_confidence,
};
use crate::face::quality::{
    MAX_YAW, MIN_EDGE_BALANCE, compute_yaw, edge_balance, quality_issue_for_aligned, reflect_101,
};
use crate::track::image::{ColorOrder, Image, yuv420_to_rgb};

use super::scrfd_outputs;

#[test]
fn scrfd_decode_nms_scaling_and_clamping() {
    // 1280x960 image scales by 0.5 to 640x480.
    let outputs = scrfd_outputs(&[(200, 120, 0.9, 20.0)]);
    let faces = postprocess_scrfd(&outputs, 0.5, 0.5, 1280, 960).unwrap();
    assert_eq!(faces.len(), 1);
    assert_eq!(faces[0].face, [360, 200, 440, 280]);
    assert!((faces[0].landmarks[2][0] - 400.0).abs() < 1.0);
    assert!((faces[0].score - 0.9).abs() < 1e-5);

    // Threshold filtering drops low scores.
    let low = scrfd_outputs(&[(200, 120, 0.4, 20.0)]);
    assert!(
        postprocess_scrfd(&low, 0.5, 1.0, 640, 640)
            .unwrap()
            .is_empty()
    );

    // Overlapping duplicate is suppressed by NMS.
    let dup = scrfd_outputs(&[(200, 200, 0.9, 20.0), (208, 200, 0.8, 20.0)]);
    let faces = postprocess_scrfd(&dup, 0.5, 1.0, 640, 640).unwrap();
    assert_eq!(faces.len(), 1);
    assert!((faces[0].score - 0.9).abs() < 1e-5);

    // Edge face box is clamped while landmarks remain unclamped.
    let edge = scrfd_outputs(&[(0, 0, 0.9, 20.0)]);
    let faces = postprocess_scrfd(&edge, 0.5, 1.0, 640, 640).unwrap();
    assert_eq!(faces[0].face[0], 0);
    assert_eq!(faces[0].face[1], 0);
    assert!(faces[0].landmarks[0][0] < 0.0);

    // Largest face selection uses inclusive box area.
    let multi = scrfd_outputs(&[(100, 100, 0.95, 20.0), (400, 400, 0.8, 40.0)]);
    let faces = postprocess_scrfd(&multi, 0.5, 1.0, 640, 640).unwrap();
    let largest = faces.into_iter().max_by_key(|f| box_area(f.face)).unwrap();
    assert_eq!(largest.face, [360, 360, 440, 440]);
}

#[test]
fn align_face_warps_scaled_rotated_and_shifted_landmarks_onto_template() {
    for output_size in [112usize, 160] {
        let scale_out = output_size as f32 / FACE_TEMPLATE_SIZE;
        // Source landmarks: scaled 2x, rotated 15 degrees, shifted by (80, 30).
        let theta = 15.0f32.to_radians();
        let (sin_t, cos_t) = theta.sin_cos();
        let mut source = [[0.0f32; 2]; 5];
        for i in 0..5 {
            let x = FACE_TEMPLATE[i][0] * 2.0;
            let y = FACE_TEMPLATE[i][1] * 2.0;
            source[i] = [x * cos_t - y * sin_t + 80.0, x * sin_t + y * cos_t + 30.0];
        }

        let mut img = Image::new(360, 360, 3);
        for &[lx, ly] in &source {
            let cx = lx.round() as isize;
            let cy = ly.round() as isize;
            for dy in -4..=4 {
                for dx in -4..=4 {
                    if dx * dx + dy * dy <= 16 {
                        let px = (cx + dx) as usize;
                        let py = (cy + dy) as usize;
                        let idx = (py * img.width + px) * 3;
                        img.data[idx..idx + 3].copy_from_slice(&[255, 255, 255]);
                    }
                }
            }
        }

        let aligned = align_face(&img, &source, output_size).unwrap();
        assert_eq!(aligned.width, output_size);
        assert_eq!(aligned.height, output_size);

        for &[tx, ty] in &FACE_TEMPLATE {
            let gx = (tx * scale_out) as isize;
            let gy = (ty * scale_out) as isize;
            let mut peak = 0u8;
            for dy in -2..=2 {
                for dx in -2..=2 {
                    let x = (gx + dx).clamp(0, output_size as isize - 1) as usize;
                    let y = (gy + dy).clamp(0, output_size as isize - 1) as usize;
                    peak = peak.max(aligned.data[(y * output_size + x) * 3]);
                }
            }
            assert!(
                peak > 200,
                "landmark did not land near ({gx}, {gy}) at size {output_size}: peak={peak}"
            );
        }
    }

    // Degenerate collapsed landmarks return None.
    let img = Image::new(112, 112, 3);
    let collapsed = [[50.0, 50.0]; 5];
    assert!(align_face(&img, &collapsed, 112).is_none());
}

#[test]
fn yaw_and_directional_blur_quality_checks() {
    // Frontal template has near-zero yaw.
    assert!(compute_yaw(&FACE_TEMPLATE).abs() < 0.02);

    // Turned face (nose aligned with right eye) exceeds MAX_YAW.
    let mut turned = FACE_TEMPLATE;
    turned[2][0] = turned[1][0];
    assert!(compute_yaw(&turned) > MAX_YAW);
    let issue = quality_issue_for_aligned(&turned, None, true).unwrap();
    assert!(issue.contains("turned away"));

    // Flat constant image has zero edge balance and is rejected when filter is on.
    let flat = Image::from_data(112, 112, 3, vec![128u8; 112 * 112 * 3]);
    assert_eq!(edge_balance(&flat), 0.0);
    let issue = quality_issue_for_aligned(&FACE_TEMPLATE, Some(&flat), true).unwrap();
    assert!(issue.contains("blurry"));
    assert!(quality_issue_for_aligned(&FACE_TEMPLATE, Some(&flat), false).is_none());

    // Isotropic random texture passes with high edge balance.
    let mut state: u64 = 0x1234_5678_9abc_def0;
    let mut detailed = Image::new(112, 112, 3);
    for px in &mut detailed.data {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        *px = (state >> 56) as u8;
    }
    assert!(edge_balance(&detailed) > 0.8);
    assert!(quality_issue_for_aligned(&FACE_TEMPLATE, Some(&detailed), true).is_none());

    // Horizontally smeared image (15px box blur along X) is rejected as blurry.
    let mut smeared = Image::new(112, 112, 3);
    for y in 0..112 {
        for x in 0..112 {
            for c in 0..3 {
                let mut sum = 0u32;
                for k in -7..=7isize {
                    let sx = reflect_101(x as isize + k, 112);
                    sum += detailed.data[(y * 112 + sx) * 3 + c] as u32;
                }
                smeared.data[(y * 112 + x) * 3 + c] = (sum / 15) as u8;
            }
        }
    }
    assert!(edge_balance(&smeared) < MIN_EDGE_BALANCE);
    let issue = quality_issue_for_aligned(&FACE_TEMPLATE, Some(&smeared), true).unwrap();
    assert!(issue.contains("blurry"));
}

#[test]
fn build_class_mean_rejects_outliers_and_classifies_with_margin() {
    // 8 genuine embeddings around [1, 0, 0] plus 2 corrupted orthogonal/opposite ones.
    let mut embs: Vec<Vec<f32>> = (0..8)
        .map(|i| l2_normalize(&[1.0, (i as f32 - 3.5) * 0.02, 0.01]))
        .collect();
    embs.push(vec![0.0, 1.0, 0.0]);
    embs.push(vec![-1.0, 0.0, 0.0]);

    let centroid = build_class_mean(
        &embs,
        DEFAULT_TRIM,
        DEFAULT_OUTLIER_THRESHOLD,
        DEFAULT_MIN_KEEP_FRAC,
        DEFAULT_MAX_ITERS,
    );
    let norm: f32 = centroid.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-5);
    assert!(
        centroid[0] > 0.995,
        "outliers should be dropped: {centroid:?}"
    );

    // Fewer than 5 embeddings still computes unit-normalized trimmed mean.
    let small = build_class_mean(
        &[vec![1.0, 0.0, 0.0], vec![0.8, 0.6, 0.0]],
        DEFAULT_TRIM,
        DEFAULT_OUTLIER_THRESHOLD,
        DEFAULT_MIN_KEEP_FRAC,
        DEFAULT_MAX_ITERS,
    );
    assert!((small.iter().map(|v| v * v).sum::<f32>().sqrt() - 1.0).abs() < 1e-5);

    // Classification picks closest person and matches sigmoid formula.
    let mut centroids = HashMap::new();
    centroids.insert("tom".to_string(), vec![1.0, 0.0, 0.0]);
    centroids.insert("sam".to_string(), vec![0.0, 1.0, 0.0]);

    let q = l2_normalize(&[0.9, 0.1, 0.4]);
    let (name, score) = classify_embedding(&q, &centroids, 0.8).unwrap();
    assert_eq!(name, "tom");
    let expected = (similarity_to_confidence(q[0] as f64) * 100.0).round_ties_even() / 100.0;
    assert!((score - expected).abs() < 1e-6);

    // Ambiguous query equidistant between tom and sam is clamped to unknown_score.
    let ambig = l2_normalize(&[1.0, 1.0, 0.2]);
    let (_, ambig_score) = classify_embedding(&ambig, &centroids, 0.8).unwrap();
    assert!(ambig_score <= 0.8);

    // Single-person gallery does not apply the margin clamp.
    let mut single = HashMap::new();
    single.insert("tom".to_string(), vec![1.0, 0.0, 0.0]);
    let q_single = l2_normalize(&[1.0, 0.05, 0.0]);
    let (_, single_score) = classify_embedding(&q_single, &single, 0.8).unwrap();
    assert!(single_score > 0.99);
}

#[test]
fn i420_crop_matches_full_frame_conversion_pixel_for_pixel() {
    let w = 64usize;
    let h = 48usize;
    let mut i420 = vec![0u8; w * h * 3 / 2];
    for (i, b) in i420.iter_mut().enumerate() {
        *b = ((i * 37 + 13) % 256) as u8;
    }

    let full_rgb = yuv420_to_rgb(&i420, w, h, ColorOrder::Rgb);
    let bbox = [11, 7, 45, 39];
    let (crop, clamped) = i420_crop_to_rgb(&i420, w, h, bbox).unwrap();
    assert_eq!(clamped, bbox);
    assert_eq!(crop.width, 34);
    assert_eq!(crop.height, 32);

    for y in 0..crop.height {
        for x in 0..crop.width {
            let c_idx = (y * crop.width + x) * 3;
            let f_idx = ((y + 7) * w + (x + 11)) * 3;
            assert_eq!(
                &crop.data[c_idx..c_idx + 3],
                &full_rgb.data[f_idx..f_idx + 3],
                "mismatch at ({x}, {y})"
            );
        }
    }

    // Out-of-bounds bbox is clamped cleanly.
    let (edge_crop, edge_clamped) = i420_crop_to_rgb(&i420, w, h, [-5, -3, 10, 8]).unwrap();
    assert_eq!(edge_clamped, [0, 0, 10, 8]);
    assert_eq!((edge_crop.width, edge_crop.height), (10, 8));
}
