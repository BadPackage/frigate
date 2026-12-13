use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::train::Rng;
use super::*;
use crate::enrichment::{IoMeta, LoadModelResult, NativeOutput};

/// Stands in for the backbone: each image's features are its mean red, green
/// and blue, scaled to 0..1.
struct MeanColor {
    loads: AtomicUsize,
}

impl ModelRunner for MeanColor {
    fn load_model(
        &self,
        _path: PathBuf,
        device: String,
        _model_type: String,
    ) -> Result<LoadModelResult, String> {
        self.loads.fetch_add(1, Ordering::SeqCst);
        Ok(LoadModelResult {
            model_id: 7,
            device,
            inputs: vec![IoMeta {
                name: "pixels".to_string(),
                dtype: "float32".to_string(),
                shape: vec![None, Some(224), Some(224), Some(3)],
            }],
            outputs: Vec::new(),
        })
    }

    fn run_native(
        &self,
        _model_id: u64,
        inputs: Vec<NativeInput>,
    ) -> Result<Vec<NativeOutput>, String> {
        let NativeInput::F32 { shape, data, .. } = inputs.into_iter().next().unwrap() else {
            panic!("expected float pixels");
        };
        let count = shape[0];
        let per_image = data.len() / count;
        let mut features = Vec::new();
        for image in data.chunks(per_image) {
            for c in 0..3 {
                let sum: f32 = image.iter().skip(c).step_by(3).sum();
                features.push(sum / (per_image / 3) as f32 / 255.0);
            }
        }
        Ok(vec![NativeOutput {
            name: "features".to_string(),
            shape: vec![count, 3],
            data: features,
        }])
    }
}

fn engine(dir: &std::path::Path) -> ClassifyEngine {
    ClassifyEngine::new(
        Arc::new(MeanColor {
            loads: AtomicUsize::new(0),
        }),
        dir.join("shm"),
    )
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("frigate-classify-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_png(path: &std::path::Path, rgb: [u8; 3], size: u32) {
    let img = image::RgbImage::from_pixel(size, size, image::Rgb(rgb));
    img.save(path).unwrap();
}

#[test]
fn head_round_trips_through_its_file() {
    let dir = temp_dir("roundtrip");
    let features: Vec<Vec<f32>> = (0..8).map(|i| vec![i as f32, 1.0, -1.0]).collect();
    let labels: Vec<usize> = (0..8).map(|i| i % 3).collect();
    let head = train_head(&features, &labels, 3, 1, 5).unwrap();
    let path = dir.join(HEAD_FILE);
    head.save(&path).unwrap();
    assert_eq!(Head::load(&path).unwrap(), head);

    std::fs::write(&path, b"FRGHEAD1 short").unwrap();
    assert!(Head::load(&path).is_err());
}

#[test]
fn training_separates_classes() {
    let mut rng = Rng::new(3);
    let mut features = Vec::new();
    let mut labels = Vec::new();
    for i in 0..60 {
        let label = i % 3;
        let mut f = vec![0.0f32; 32];
        for v in f.iter_mut() {
            *v = rng.unit() * 0.3;
        }
        f[label * 4] += 1.0;
        features.push(f);
        labels.push(label);
    }

    let head = train_head(&features, &labels, 3, EPOCHS, 11).unwrap();
    for (f, &label) in features.iter().zip(&labels) {
        let probs = head.predict(f).unwrap();
        assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        let best = probs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(best, label);
    }

    // The same seed trains the same head
    assert_eq!(
        train_head(&features, &labels, 3, 2, 11),
        train_head(&features, &labels, 3, 2, 11)
    );
}

#[test]
fn training_rejects_mismatched_input() {
    assert!(train_head(&[], &[], 2, 1, 0).is_err());
    assert!(train_head(&[vec![1.0]], &[2], 2, 1, 0).is_err());
    assert!(train_head(&[vec![1.0], vec![1.0, 2.0]], &[0, 1], 2, 1, 0).is_err());
}

#[test]
fn trains_and_predicts_through_the_engine() {
    let dir = temp_dir("engine");
    let dataset = dir.join("dataset");
    for (class, color) in [("blue", [10, 20, 230]), ("red", [220, 30, 10])] {
        std::fs::create_dir_all(dataset.join(class)).unwrap();
        for i in 0..6 {
            write_png(&dataset.join(class).join(format!("{i}.png")), color, 40 + i);
        }
        std::fs::write(dataset.join(class).join("notes.txt"), "skip").unwrap();
    }
    std::fs::create_dir_all(dataset.join("empty")).unwrap();
    std::fs::write(dir.join("model.tflite"), b"old").unwrap();

    let engine = engine(&dir);
    let trained = engine
        .train(ClassifyTrainParams {
            dataset_dir: dataset.clone(),
            model_dir: dir.clone(),
            backbone_path: dir.join("backbone.onnx"),
            device: None,
        })
        .unwrap();
    assert_eq!(trained.classes, ["blue", "empty", "red"]);
    assert_eq!(trained.images, 12);
    assert!(dir.join(HEAD_FILE).exists());
    assert!(
        !dir.join("model.tflite").exists(),
        "the new head replaces the TFLite model"
    );

    let loaded = engine
        .load(ClassifyLoadParams {
            name: "colors".to_string(),
            kind: ClassifyKind::Custom,
            path: dir.clone(),
            backbone_path: Some(dir.join("backbone.onnx")),
            device: None,
        })
        .unwrap();
    assert_eq!(
        loaded,
        ClassifyLoadResult {
            classes: 3,
            device: "CPU".to_string()
        }
    );

    let red = vec![[200u8, 40, 20]; 30 * 50].concat();
    let result = engine
        .predict(
            ClassifyPredictParams {
                name: "colors".to_string(),
                shm_name: None,
                camera: None,
                frame_time: None,
                width: 0,
                height: 0,
                bbox: [0; 4],
                raw_rgb_bytes: red.len(),
                crop_width: 30,
                crop_height: 50,
            },
            &red,
        )
        .unwrap();
    assert_eq!(result.status, "ok");
    assert!(result.probs[2] > 0.5, "{:?}", result.probs);

    // A frame that is not in shared memory is reported, not an error
    let missing = engine
        .predict(
            ClassifyPredictParams {
                name: "colors".to_string(),
                shm_name: Some("cam_frame0".to_string()),
                camera: Some("cam".to_string()),
                frame_time: Some(1.0),
                width: 64,
                height: 64,
                bbox: [0, 0, 10, 10],
                raw_rgb_bytes: 0,
                crop_width: 0,
                crop_height: 0,
            },
            &[],
        )
        .unwrap();
    assert_eq!(missing.status, "frame_missing");

    engine.unload("colors");
    let err = engine
        .predict(
            ClassifyPredictParams {
                name: "colors".to_string(),
                shm_name: None,
                camera: None,
                frame_time: None,
                width: 0,
                height: 0,
                bbox: [0; 4],
                raw_rgb_bytes: red.len(),
                crop_width: 30,
                crop_height: 50,
            },
            &red,
        )
        .unwrap_err();
    assert!(err.contains("not loaded"), "{err}");
}

#[test]
fn training_needs_two_classes() {
    let dir = temp_dir("one-class");
    let dataset = dir.join("dataset");
    std::fs::create_dir_all(dataset.join("only")).unwrap();
    write_png(&dataset.join("only").join("a.png"), [1, 2, 3], 8);
    let err = engine(&dir)
        .train(ClassifyTrainParams {
            dataset_dir: dataset,
            model_dir: dir.clone(),
            backbone_path: dir.join("backbone.onnx"),
            device: None,
        })
        .unwrap_err();
    assert!(err.contains("at least 2 classes"), "{err}");
}

#[test]
fn legacy_reader_rejects_other_files() {
    assert!(read_head(b"").is_err());
    assert!(read_head(&[0u8; 64]).is_err());
    let dir = temp_dir("legacy");
    let err = load_head(&dir).unwrap_err();
    assert!(err.contains("no classification model"), "{err}");
}

/// Checks the head read from a real TFLite model that Frigate's old Keras
/// training wrote. Set FRIGATE_LEGACY_TFLITE to that `model.tflite`; it writes
/// the head beside it as `model.head` for comparing against Keras.
#[test]
#[ignore]
fn reads_a_keras_trained_tflite_head() {
    let path = PathBuf::from(std::env::var("FRIGATE_LEGACY_TFLITE").unwrap());
    let head = read_head(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!((head.inputs, head.hidden), (1280, HIDDEN));
    head.save(&path.with_file_name(HEAD_FILE)).unwrap();
}
