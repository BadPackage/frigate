use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use image::{ImageFormat, Rgb, RgbImage};

use crate::enrichment::{IoMeta, LoadModelResult, ModelRunner, NativeInput, NativeOutput};
use crate::face::embedding::ARCFACE_INPUT_SIZE;
use crate::face::engine::{FaceEngine, FaceRuntimeConfig, detect_in_crop};
use crate::face::params::{FaceConfigureParams, FaceProcessMode, FaceProcessShmParams};
use crate::track::image::Image;

use super::scrfd_outputs;

struct StubFaceRunner {
    next_id: AtomicU64,
    det_id: AtomicU64,
    emb_id: AtomicU64,
}

impl StubFaceRunner {
    fn new() -> Self {
        Self {
            next_id: AtomicU64::new(1),
            det_id: AtomicU64::new(0),
            emb_id: AtomicU64::new(0),
        }
    }
}

impl ModelRunner for StubFaceRunner {
    fn load_model(
        &self,
        _path: PathBuf,
        device: String,
        model_type: String,
    ) -> Result<LoadModelResult, String> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        if model_type == "scrfd" {
            self.det_id.store(id, Ordering::Relaxed);
        } else {
            self.emb_id.store(id, Ordering::Relaxed);
        }
        Ok(LoadModelResult {
            model_id: id,
            device: if device.is_empty() {
                "CPU".to_string()
            } else {
                device
            },
            inputs: vec![IoMeta {
                name: "input.1".to_string(),
                dtype: "f32".to_string(),
                shape: vec![Some(1), Some(3), Some(112), Some(112)],
            }],
            outputs: vec![],
        })
    }

    fn run_native(
        &self,
        model_id: u64,
        inputs: Vec<NativeInput>,
    ) -> Result<Vec<NativeOutput>, String> {
        if model_id == self.det_id.load(Ordering::Relaxed) {
            return Ok(scrfd_outputs(&[(320, 320, 0.95, 160.0)]));
        }

        let NativeInput::F32 { data, .. } = &inputs[0] else {
            return Err("expected f32 input".to_string());
        };
        let plane = ARCFACE_INPUT_SIZE * ARCFACE_INPUT_SIZE;
        let mean_r: f32 = data[..plane].iter().sum::<f32>() / plane as f32;
        let mean_b: f32 = data[2 * plane..3 * plane].iter().sum::<f32>() / plane as f32;
        let emb = if mean_r >= mean_b {
            vec![1.0, 0.0, 0.0, 0.0]
        } else {
            vec![0.0, 1.0, 0.0, 0.0]
        };
        Ok(vec![NativeOutput {
            name: "embedding".to_string(),
            shape: vec![1, 4],
            data: emb,
        }])
    }
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("frigate-face-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_textured_png(path: &Path, red_dominant: bool) {
    let mut img = RgbImage::new(160, 160);
    for y in 0..160u32 {
        for x in 0..160u32 {
            let checker = if ((x / 4) + (y / 4)) % 2 == 0 {
                40u8
            } else {
                0u8
            };
            let rgb = if red_dominant {
                Rgb([210 + checker, 40 + checker, 20 + checker])
            } else {
                Rgb([20 + checker, 40 + checker, 210 + checker])
            };
            img.put_pixel(x, y, rgb);
        }
    }
    img.save(path).unwrap();
}

fn encode_textured_png(red_dominant: bool) -> Vec<u8> {
    let mut img = RgbImage::new(160, 160);
    for y in 0..160u32 {
        for x in 0..160u32 {
            let checker = if ((x / 4) + (y / 4)) % 2 == 0 {
                40u8
            } else {
                0u8
            };
            let rgb = if red_dominant {
                Rgb([210 + checker, 40 + checker, 20 + checker])
            } else {
                Rgb([20 + checker, 40 + checker, 210 + checker])
            };
            img.put_pixel(x, y, rgb);
        }
    }
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, ImageFormat::Png).unwrap();
    buf.into_inner()
}

#[test]
fn face_engine_gallery_build_shm_crop_recognize_detect_and_reprocess() {
    let dir = temp_dir("engine");
    let shm_dir = dir.join("shm");
    let face_dir = dir.join("faces");
    std::fs::create_dir_all(&shm_dir).unwrap();
    std::fs::create_dir_all(face_dir.join("alice")).unwrap();
    std::fs::create_dir_all(face_dir.join("bob")).unwrap();
    std::fs::create_dir_all(face_dir.join("train")).unwrap();

    write_textured_png(&face_dir.join("alice/a1.png"), true);
    write_textured_png(&face_dir.join("bob/b1.png"), false);
    write_textured_png(&face_dir.join("train/ignored.png"), true);

    let runner = Arc::new(StubFaceRunner::new());
    let engine = FaceEngine::new(runner, shm_dir.clone());

    let cfg_res = engine
        .configure(FaceConfigureParams {
            detector_path: PathBuf::from("/models/scrfd.onnx"),
            detector_device: "CPU".to_string(),
            embedder_path: PathBuf::from("/models/arcface.onnx"),
            embedder_device: "CPU".to_string(),
            embedder_model_type: "arcface".to_string(),
            face_dir: face_dir.clone(),
            unknown_score: 0.8,
            blur_confidence_filter: true,
        })
        .unwrap();
    assert_eq!(cfg_res.detector_device, "CPU");
    assert_eq!(cfg_res.embedder_device, "CPU");

    let deadline = Instant::now() + Duration::from_secs(5);
    let alice_bytes = encode_textured_png(true);
    let rec = loop {
        let res = engine.recognize(&alice_bytes, 0.5).unwrap();
        if res.status != "building" || Instant::now() >= deadline {
            break res;
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    assert!(rec.found);
    assert_eq!(rec.face_name.as_deref(), Some("alice"));
    assert!(rec.score.unwrap() > 0.99);

    let crop_det = engine.detect_crop(&alice_bytes, 0.5).unwrap();
    assert!(crop_det.found);
    assert!(crop_det.bbox.is_some());

    let reproc = engine.reprocess(&face_dir.join("bob/b1.png"), 0.5).unwrap();
    assert!(reproc.found);
    assert_eq!(reproc.face_name.as_deref(), Some("bob"));

    let fw = 200usize;
    let fh = 200usize;
    let mut i420 = vec![0u8; fw * fh * 3 / 2];
    for y in 0..fh {
        for x in 0..fw {
            i420[y * fw + x] = if ((x / 4) + (y / 4)) % 2 == 0 {
                140
            } else {
                90
            };
        }
    }
    let y_len = fw * fh;
    let uv_len = (fw / 2) * (fh / 2);
    i420[y_len..y_len + uv_len].fill(60);
    i420[y_len + uv_len..].fill(220);

    let frame_time = 1700000123.5f64;
    std::fs::write(shm_dir.join("front_frame1"), &i420).unwrap();
    let mut ledger = Vec::new();
    ledger.extend_from_slice(&0.0f64.to_ne_bytes());
    ledger.extend_from_slice(&frame_time.to_ne_bytes());
    std::fs::write(shm_dir.join("front_frame_times"), &ledger).unwrap();

    let (shm_res, crop_bytes) = engine
        .process_shm(
            FaceProcessShmParams {
                shm_name: None,
                camera: Some("front".to_string()),
                frame_time: Some(frame_time),
                width: fw,
                height: fh,
                bbox: [20, 20, 180, 180],
                mode: FaceProcessMode::Manual,
                detection_threshold: 0.7,
                min_area: 100,
                return_crop: true,
                raw_rgb_bytes: 0,
                crop_width: 0,
                crop_height: 0,
            },
            &[],
        )
        .unwrap();
    assert_eq!(shm_res.status, "ok");
    assert_eq!(shm_res.face_name.as_deref(), Some("alice"));
    assert!(shm_res.crop_bytes > 0);
    assert_eq!(crop_bytes.len(), shm_res.crop_bytes);
    assert_eq!(
        crop_bytes.len(),
        shm_res.crop_width * shm_res.crop_height * 3
    );

    let (stale_res, _) = engine
        .process_shm(
            FaceProcessShmParams {
                shm_name: Some("front_frame1".to_string()),
                camera: Some("front".to_string()),
                frame_time: Some(frame_time + 1.0),
                width: fw,
                height: fh,
                bbox: [20, 20, 180, 180],
                mode: FaceProcessMode::Manual,
                detection_threshold: 0.7,
                min_area: 100,
                return_crop: false,
                raw_rgb_bytes: 0,
                crop_width: 0,
                crop_height: 0,
            },
            &[],
        )
        .unwrap();
    assert_eq!(stale_res.status, "frame_missing");

    let (small_res, _) = engine
        .process_shm(
            FaceProcessShmParams {
                shm_name: Some("front_frame1".to_string()),
                camera: Some("front".to_string()),
                frame_time: Some(frame_time),
                width: fw,
                height: fh,
                bbox: [20, 20, 180, 180],
                mode: FaceProcessMode::Manual,
                detection_threshold: 0.7,
                min_area: 999_999,
                return_crop: false,
                raw_rgb_bytes: 0,
                crop_width: 0,
                crop_height: 0,
            },
            &[],
        )
        .unwrap();
    assert_eq!(small_res.status, "too_small");

    let mut textured_rgb = vec![0u8; 80 * 80 * 3];
    for y in 0..80 {
        for x in 0..80 {
            let c = if ((x / 4) + (y / 4)) % 2 == 0 {
                220u8
            } else {
                40u8
            };
            let idx = (y * 80 + x) * 3;
            textured_rgb[idx] = c;
            textured_rgb[idx + 1] = 20;
            textured_rgb[idx + 2] = 10;
        }
    }
    let (attr_res, attr_crop) = engine
        .process_shm(
            FaceProcessShmParams {
                shm_name: None,
                camera: None,
                frame_time: None,
                width: 0,
                height: 0,
                bbox: [10, 10, 90, 90],
                mode: FaceProcessMode::Attribute,
                detection_threshold: 0.7,
                min_area: 100,
                return_crop: true,
                raw_rgb_bytes: textured_rgb.len(),
                crop_width: 80,
                crop_height: 80,
            },
            &textured_rgb,
        )
        .unwrap();
    assert_eq!(attr_res.status, "ok");
    assert_eq!(attr_res.face_name.as_deref(), Some("alice"));
    assert_eq!(attr_res.face_area, Some(80 * 80));
    assert_eq!(attr_crop.len(), 80 * 80 * 3);

    let flat_rgb = vec![128u8; 80 * 80 * 3];
    let (blur_res, _) = engine
        .process_shm(
            FaceProcessShmParams {
                shm_name: None,
                camera: None,
                frame_time: None,
                width: 0,
                height: 0,
                bbox: [10, 10, 90, 90],
                mode: FaceProcessMode::Attribute,
                detection_threshold: 0.7,
                min_area: 100,
                return_crop: false,
                raw_rgb_bytes: flat_rgb.len(),
                crop_width: 80,
                crop_height: 80,
            },
            &flat_rgb,
        )
        .unwrap();
    assert_eq!(blur_res.status, "quality_issue");
    assert!(blur_res.reason.as_deref().unwrap().contains("blurry"));

    engine.clear_gallery();
    let after_clear = engine.recognize(&alice_bytes, 0.5).unwrap();
    assert!(after_clear.status == "building" || after_clear.status == "ok");

    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn detect_in_crop_pads_by_half_and_subtracts_padding_from_results() {
    let runner = StubFaceRunner::new();
    runner
        .load_model(
            PathBuf::from("/scrfd.onnx"),
            "CPU".to_string(),
            "scrfd".to_string(),
        )
        .unwrap();
    let cfg = FaceRuntimeConfig {
        detector_model_id: 1,
        detector_input_name: "input.1".to_string(),
        embedder_model_id: 2,
        embedder_input_name: "input.1".to_string(),
        face_dir: PathBuf::new(),
        unknown_score: 0.8,
        blur_confidence_filter: true,
    };
    let crop = Image::new(80, 100, 3);
    let det = detect_in_crop(&runner, &cfg, &crop, 0.5).unwrap().unwrap();
    assert_eq!(det.face, [10, 0, 80, 100]);
    assert!((det.landmarks[2][0] - 60.0).abs() < 2.0);
    assert!((det.landmarks[2][1] - 64.0).abs() < 20.0);
}
