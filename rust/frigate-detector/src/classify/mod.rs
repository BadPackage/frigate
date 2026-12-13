//! Bird and custom image classification.
//!
//! Bird classification runs one whole ONNX model. Custom classification models
//! share one frozen MobileNetV2 backbone (one ONNX session for every model)
//! and each keeps only its small head, which runs here on the backbone's
//! features. Heads are trained here too (`train`), and heads of models
//! trained before as TFLite are read from their `model.tflite`.

mod head;
mod tflite;
mod train;

#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};

use serde::{Deserialize, Serialize};

pub use head::Head;
pub use tflite::read_head;
pub use train::{BATCH_SIZE, EPOCHS, HIDDEN, train_head};

use crate::enrichment::{ModelRunner, NativeInput};
use crate::face::{ShmCropReader, open_image_file_to_rgb};
use crate::track::image::{Image, Interpolation, resize};
use crate::{info, warning};

/// The models' square RGB input.
pub const INPUT_SIZE: usize = 224;
pub const HEAD_FILE: &str = "model.head";
pub const LEGACY_FILE: &str = "model.tflite";
const DEFAULT_DEVICE: &str = "CPU";
const IMAGE_EXTENSIONS: [&str; 4] = ["webp", "png", "jpg", "jpeg"];
const TRAIN_SEED: u64 = 0x0046_5249_4741_5445;

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ClassifyKind {
    /// A whole model that maps pixels to class probabilities.
    Model,
    /// A head on the shared backbone, loaded from a custom model directory.
    Custom,
}

#[derive(Debug, Deserialize)]
pub struct ClassifyLoadParams {
    pub name: String,
    pub kind: ClassifyKind,
    /// The ONNX file for `model`, the model directory for `custom`.
    pub path: PathBuf,
    #[serde(default)]
    pub backbone_path: Option<PathBuf>,
    #[serde(default)]
    pub device: Option<String>,
}

#[derive(Debug, Serialize, PartialEq, Eq)]
pub struct ClassifyLoadResult {
    pub classes: usize,
    pub device: String,
}

#[derive(Debug, Deserialize)]
pub struct ClassifyPredictParams {
    pub name: String,
    /// Shared memory frame, as in face recognition: by its segment name, or by
    /// camera and frame time.
    #[serde(default)]
    pub shm_name: Option<String>,
    #[serde(default)]
    pub camera: Option<String>,
    #[serde(default)]
    pub frame_time: Option<f64>,
    #[serde(default)]
    pub width: usize,
    #[serde(default)]
    pub height: usize,
    #[serde(default)]
    pub bbox: [i32; 4],
    /// Or an RGB crop sent as the payload.
    #[serde(default)]
    pub raw_rgb_bytes: usize,
    #[serde(default)]
    pub crop_width: usize,
    #[serde(default)]
    pub crop_height: usize,
}

#[derive(Debug, Serialize, PartialEq)]
pub struct ClassifyPredictResult {
    /// `ok`, `frame_missing` (the frame was overwritten) or `empty_crop`.
    pub status: &'static str,
    pub probs: Vec<f32>,
}

#[derive(Debug, Deserialize)]
pub struct ClassifyTrainParams {
    /// One directory of images per class.
    pub dataset_dir: PathBuf,
    /// Where `model.head` is written.
    pub model_dir: PathBuf,
    pub backbone_path: PathBuf,
    #[serde(default)]
    pub device: Option<String>,
}

#[derive(Debug, Serialize, PartialEq, Eq)]
pub struct ClassifyTrainResult {
    /// Class names in the head's output order.
    pub classes: Vec<String>,
    pub images: usize,
}

#[derive(Clone)]
struct Session {
    model_id: u64,
    input: String,
}

enum Classifier {
    Model(Session),
    Custom { backbone: Session, head: Arc<Head> },
}

pub struct ClassifyEngine {
    runner: Arc<dyn ModelRunner>,
    shm: Mutex<ShmCropReader>,
    models: RwLock<HashMap<String, Arc<Classifier>>>,
}

/// An RGB image resized to the model input, as float pixels in 0..255.
pub fn model_pixels(rgb: &Image) -> Vec<f32> {
    let resized = resize(rgb, INPUT_SIZE, INPUT_SIZE, Interpolation::Linear);
    resized.data.iter().map(|&v| v as f32).collect()
}

fn device_or_default(device: Option<String>) -> String {
    device
        .filter(|d| !d.is_empty())
        .unwrap_or_else(|| DEFAULT_DEVICE.to_string())
}

impl ClassifyEngine {
    pub fn new(runner: Arc<dyn ModelRunner>, shm_dir: PathBuf) -> Self {
        Self {
            runner,
            shm: Mutex::new(ShmCropReader::new(shm_dir)),
            models: RwLock::new(HashMap::new()),
        }
    }

    fn load_session(
        &self,
        path: &Path,
        device: &str,
        model_type: &str,
    ) -> Result<(Session, String), String> {
        let loaded = self.runner.load_model(
            path.to_path_buf(),
            device.to_string(),
            model_type.to_string(),
        )?;
        let input = loaded
            .inputs
            .first()
            .map(|i| i.name.clone())
            .ok_or_else(|| format!("{} has no input", path.display()))?;
        Ok((
            Session {
                model_id: loaded.model_id,
                input,
            },
            loaded.device,
        ))
    }

    fn backbone(&self, path: Option<&Path>, device: &str) -> Result<(Session, String), String> {
        let path = path.ok_or("custom classification needs the backbone model")?;
        self.load_session(path, device, "classification_backbone")
    }

    fn run(&self, session: &Session, pixels: Vec<f32>, count: usize) -> Result<Vec<f32>, String> {
        let outputs = self.runner.run_native(
            session.model_id,
            vec![NativeInput::F32 {
                name: session.input.clone(),
                shape: vec![count, INPUT_SIZE, INPUT_SIZE, 3],
                data: pixels,
            }],
        )?;
        outputs
            .into_iter()
            .next()
            .map(|o| o.data)
            .ok_or_else(|| "classification model returned no output".to_string())
    }

    pub fn load(&self, params: ClassifyLoadParams) -> Result<ClassifyLoadResult, String> {
        let device = device_or_default(params.device);
        let (classifier, classes, device) = match params.kind {
            ClassifyKind::Model => {
                let (session, device) =
                    self.load_session(&params.path, &device, "classification")?;
                // One blank image gives the class count and warms the session up
                let classes = self
                    .run(&session, vec![0.0; INPUT_SIZE * INPUT_SIZE * 3], 1)?
                    .len();
                (Classifier::Model(session), classes, device)
            }
            ClassifyKind::Custom => {
                let head = load_head(&params.path)?;
                let (backbone, device) = self.backbone(params.backbone_path.as_deref(), &device)?;
                let classes = head.classes;
                (
                    Classifier::Custom {
                        backbone,
                        head: Arc::new(head),
                    },
                    classes,
                    device,
                )
            }
        };

        self.models
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .insert(params.name, Arc::new(classifier));
        Ok(ClassifyLoadResult { classes, device })
    }

    pub fn unload(&self, name: &str) {
        self.models
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .remove(name);
    }

    fn crop(
        &self,
        params: &ClassifyPredictParams,
        raw_rgb: &[u8],
    ) -> Result<Option<Image>, String> {
        if params.raw_rgb_bytes > 0 {
            let (w, h) = (params.crop_width, params.crop_height);
            if w.checked_mul(h).and_then(|n| n.checked_mul(3)) != Some(raw_rgb.len()) {
                return Err(format!(
                    "raw RGB crop holds {} bytes, expected {w}x{h}x3",
                    raw_rgb.len()
                ));
            }
            return Ok(Some(Image::from_data(w, h, 3, raw_rgb.to_vec())));
        }

        let mut shm = self.shm.lock().unwrap_or_else(|p| p.into_inner());
        Ok(shm
            .read_crop(
                params.shm_name.as_deref(),
                params.camera.as_deref(),
                params.frame_time,
                params.width,
                params.height,
                params.bbox,
            )?
            .map(|(image, _)| image))
    }

    pub fn predict(
        &self,
        params: ClassifyPredictParams,
        raw_rgb: &[u8],
    ) -> Result<ClassifyPredictResult, String> {
        let classifier = self
            .models
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(&params.name)
            .cloned()
            .ok_or_else(|| format!("classification model {:?} is not loaded", params.name))?;

        let Some(crop) = self.crop(&params, raw_rgb)? else {
            return Ok(ClassifyPredictResult {
                status: "frame_missing",
                probs: Vec::new(),
            });
        };
        if crop.width == 0 || crop.height == 0 {
            return Ok(ClassifyPredictResult {
                status: "empty_crop",
                probs: Vec::new(),
            });
        }

        let pixels = model_pixels(&crop);
        let probs = match classifier.as_ref() {
            Classifier::Model(session) => self.run(session, pixels, 1)?,
            Classifier::Custom { backbone, head } => {
                head.predict(&self.run(backbone, pixels, 1)?)?
            }
        };
        Ok(ClassifyPredictResult {
            status: "ok",
            probs,
        })
    }

    pub fn train(&self, params: ClassifyTrainParams) -> Result<ClassifyTrainResult, String> {
        let (classes, images) = dataset(&params.dataset_dir)?;
        if classes.len() < 2 {
            return Err(format!(
                "training needs at least 2 classes, found {}",
                classes.len()
            ));
        }

        let device = device_or_default(params.device);
        let (backbone, _) = self.backbone(Some(&params.backbone_path), &device)?;
        let mut features = Vec::with_capacity(images.len());
        let mut labels = Vec::with_capacity(images.len());

        for batch in images.chunks(BATCH_SIZE) {
            let mut pixels = Vec::with_capacity(batch.len() * INPUT_SIZE * INPUT_SIZE * 3);
            let mut batch_labels = Vec::with_capacity(batch.len());

            for (path, label) in batch {
                match open_image_file_to_rgb(path) {
                    Ok(rgb) if rgb.width > 0 && rgb.height > 0 => {
                        pixels.extend(model_pixels(&rgb));
                        batch_labels.push(*label);
                    }
                    Ok(_) => warning!("Skipping empty training image {}", path.display()),
                    Err(e) => warning!("Skipping training image: {e}"),
                }
            }

            if batch_labels.is_empty() {
                continue;
            }

            let count = batch_labels.len();
            let output = self.run(&backbone, pixels, count)?;
            let width = output.len() / count;
            features.extend(output.chunks_exact(width).map(<[f32]>::to_vec));
            labels.extend(batch_labels);
        }

        if features.is_empty() {
            return Err("no readable training images".to_string());
        }

        let head = train_head(&features, &labels, classes.len(), EPOCHS, TRAIN_SEED)?;
        std::fs::create_dir_all(&params.model_dir)
            .map_err(|e| format!("can't create {}: {e}", params.model_dir.display()))?;
        head.save(&params.model_dir.join(HEAD_FILE))?;

        // The new head replaces a model trained before as TFLite
        let legacy = params.model_dir.join(LEGACY_FILE);
        if legacy.exists() {
            let _ = std::fs::remove_file(legacy);
        }

        info!(
            "Trained classification head in {} on {} images across {} classes",
            params.model_dir.display(),
            features.len(),
            classes.len()
        );
        Ok(ClassifyTrainResult {
            classes,
            images: features.len(),
        })
    }
}

/// The head of a custom model directory: `model.head`, or the head of a model
/// trained before as TFLite.
pub fn load_head(model_dir: &Path) -> Result<Head, String> {
    let head = model_dir.join(HEAD_FILE);
    if head.exists() {
        return Head::load(&head);
    }

    let legacy = model_dir.join(LEGACY_FILE);
    let data = std::fs::read(&legacy)
        .map_err(|e| format!("no classification model in {}: {e}", model_dir.display()))?;
    read_head(&data).map_err(|e| format!("{}: {e}", legacy.display()))
}

/// A training image and its class index.
pub type LabeledImage = (PathBuf, usize);

/// Class names (sorted directory names, as Keras ordered them) and the
/// `(image, class index)` pairs of a dataset directory.
pub fn dataset(dir: &Path) -> Result<(Vec<String>, Vec<LabeledImage>), String> {
    let read = |dir: &Path| {
        std::fs::read_dir(dir).map_err(|e| format!("can't read {}: {e}", dir.display()))
    };
    let mut classes: Vec<String> = read(dir)?
        .filter_map(Result::ok)
        .filter(|e| e.path().is_dir())
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    classes.sort();

    let mut images = Vec::new();
    for (label, class) in classes.iter().enumerate() {
        let mut files: Vec<PathBuf> = read(&dir.join(class))?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| {
                p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| IMAGE_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
            })
            .collect();
        files.sort();
        images.extend(files.into_iter().map(|p| (p, label)));
    }
    Ok((classes, images))
}
