//! The face engine: model configuration, the background gallery build, and
//! the detect, align, check and embed pipeline behind each RPC operation.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use crate::enrichment::{ModelRunner, NativeInput};
use crate::track::image::Image;
use crate::warning;

use super::align::align_face;
use super::crop::{ShmCropReader, crop_rgb, decode_image_bytes_to_rgb, open_image_file_to_rgb};
use super::detect::{
    CROP_PADDING, FaceDetection, SCRFD_INPUT_SIZE, box_area, pad_rgb_black, postprocess_scrfd,
    preprocess_scrfd,
};
use super::embedding::{
    ARCFACE_INPUT_SIZE, DEFAULT_MAX_ITERS, DEFAULT_MIN_KEEP_FRAC, DEFAULT_OUTLIER_THRESHOLD,
    DEFAULT_TRIM, build_class_mean, classify_embedding, l2_normalize, preprocess_arcface,
};
use super::log_debug;
use super::params::{
    FaceConfigureParams, FaceConfigureResult, FaceDetectCropResult, FaceMatchResult,
    FaceProcessMode, FaceProcessShmParams, FaceProcessShmResult,
};
use super::quality::{MAX_YAW, compute_yaw, quality_issue_for_aligned};

#[derive(Clone, Debug)]
pub(super) struct FaceRuntimeConfig {
    pub(super) detector_model_id: u64,
    pub(super) detector_input_name: String,
    pub(super) embedder_model_id: u64,
    pub(super) embedder_input_name: String,
    pub(super) face_dir: PathBuf,
    pub(super) unknown_score: f64,
    pub(super) blur_confidence_filter: bool,
}

enum GalleryState {
    Empty,
    Building {
        generation: u64,
    },
    Ready {
        generation: u64,
        centroids: Arc<HashMap<String, Vec<f32>>>,
    },
}

/// End-to-end native Rust face recognition engine sharing the ONNX [`ModelRunner`].
pub struct FaceEngine {
    runner: Arc<dyn ModelRunner>,
    shm: Mutex<ShmCropReader>,
    config: RwLock<Option<FaceRuntimeConfig>>,
    gallery: Arc<Mutex<GalleryState>>,
    gallery_gen: Arc<AtomicU64>,
}

impl FaceEngine {
    pub fn new(runner: Arc<dyn ModelRunner>, shm_dir: PathBuf) -> Self {
        Self {
            runner,
            shm: Mutex::new(ShmCropReader::new(shm_dir)),
            config: RwLock::new(None),
            gallery: Arc::new(Mutex::new(GalleryState::Empty)),
            gallery_gen: Arc::new(AtomicU64::new(1)),
        }
    }

    fn require_config(&self) -> Result<FaceRuntimeConfig, String> {
        let cfg = self.config.read().unwrap_or_else(|p| p.into_inner());
        cfg.clone()
            .ok_or_else(|| "face engine not configured".to_string())
    }

    /// Load SCRFD and ArcFace/MobileFaceNet models into the shared session store,
    /// store runtime settings, and trigger initial gallery build if needed.
    pub fn configure(&self, params: FaceConfigureParams) -> Result<FaceConfigureResult, String> {
        let det_loaded = self.runner.load_model(
            params.detector_path,
            params.detector_device,
            "scrfd".to_string(),
        )?;
        let emb_loaded = self.runner.load_model(
            params.embedder_path,
            params.embedder_device,
            params.embedder_model_type,
        )?;

        let detector_input_name = det_loaded
            .inputs
            .first()
            .map(|i| i.name.clone())
            .unwrap_or_else(|| "input.1".to_string());
        let embedder_input_name = emb_loaded
            .inputs
            .first()
            .map(|i| i.name.clone())
            .unwrap_or_else(|| "input.1".to_string());

        let new_cfg = FaceRuntimeConfig {
            detector_model_id: det_loaded.model_id,
            detector_input_name,
            embedder_model_id: emb_loaded.model_id,
            embedder_input_name,
            face_dir: params.face_dir,
            unknown_score: params.unknown_score,
            blur_confidence_filter: params.blur_confidence_filter,
        };

        let needs_rebuild = {
            let mut guard = self.config.write().unwrap_or_else(|p| p.into_inner());
            let changed = match guard.as_ref() {
                None => true,
                Some(prev) => {
                    prev.detector_model_id != new_cfg.detector_model_id
                        || prev.embedder_model_id != new_cfg.embedder_model_id
                        || prev.face_dir != new_cfg.face_dir
                        || prev.blur_confidence_filter != new_cfg.blur_confidence_filter
                }
            };
            *guard = Some(new_cfg.clone());
            changed
        };

        if needs_rebuild {
            self.clear_gallery();
            self.ensure_gallery_started(&new_cfg);
        }

        Ok(FaceConfigureResult {
            detector_model_id: det_loaded.model_id,
            detector_device: det_loaded.device,
            embedder_model_id: emb_loaded.model_id,
            embedder_device: emb_loaded.device,
        })
    }

    /// Clear cached gallery centroids so the next classification rebuilds them.
    pub fn clear_gallery(&self) {
        self.gallery_gen.fetch_add(1, Ordering::AcqRel);
        let mut state = self.gallery.lock().unwrap_or_else(|p| p.into_inner());
        *state = GalleryState::Empty;
    }

    /// Return ready centroids if available, or start a background build thread
    /// and return `None` if the gallery is still building.
    fn get_or_start_gallery(
        &self,
        cfg: &FaceRuntimeConfig,
    ) -> Option<Arc<HashMap<String, Vec<f32>>>> {
        let mut state = self.gallery.lock().unwrap_or_else(|p| p.into_inner());
        let current_gen = self.gallery_gen.load(Ordering::Acquire);

        match &*state {
            GalleryState::Ready {
                generation,
                centroids,
            } if *generation == current_gen => {
                return Some(centroids.clone());
            }
            GalleryState::Building { generation } if *generation == current_gen => {
                return None;
            }
            _ => {}
        }

        *state = GalleryState::Building {
            generation: current_gen,
        };
        drop(state);

        self.spawn_gallery_builder(cfg.clone(), current_gen);
        None
    }

    fn ensure_gallery_started(&self, cfg: &FaceRuntimeConfig) {
        let _ = self.get_or_start_gallery(cfg);
    }

    fn spawn_gallery_builder(&self, cfg: FaceRuntimeConfig, build_gen: u64) {
        let runner = self.runner.clone();
        let gallery = self.gallery.clone();
        let gallery_gen = self.gallery_gen.clone();

        let spawned = std::thread::Builder::new()
            .name("face:gallery".to_string())
            .spawn(move || {
                let centroids = build_gallery_sync(&*runner, &cfg);
                let mut state = gallery.lock().unwrap_or_else(|p| p.into_inner());
                if gallery_gen.load(Ordering::Acquire) == build_gen {
                    *state = GalleryState::Ready {
                        generation: build_gen,
                        centroids: Arc::new(centroids),
                    };
                }
            });

        if let Err(e) = spawned {
            warning!("Failed to spawn face gallery build thread: {e}");
            let mut state = self.gallery.lock().unwrap_or_else(|p| p.into_inner());
            if matches!(*state, GalleryState::Building { generation } if generation == build_gen) {
                *state = GalleryState::Empty;
            }
        }
    }

    /// Process a single tracked person/face crop from `/dev/shm` (or raw RGB bytes).
    pub fn process_shm(
        &self,
        params: FaceProcessShmParams,
        raw_rgb: &[u8],
    ) -> Result<(FaceProcessShmResult, Vec<u8>), String> {
        let cfg = self.require_config()?;

        let crop = if params.raw_rgb_bytes > 0 {
            let expected = params
                .crop_width
                .checked_mul(params.crop_height)
                .and_then(|v| v.checked_mul(3))
                .ok_or_else(|| "crop dimensions overflowed".to_string())?;
            if params.raw_rgb_bytes != expected || raw_rgb.len() != expected {
                return Err(format!(
                    "raw RGB payload length {} does not match {}x{}x3",
                    raw_rgb.len(),
                    params.crop_width,
                    params.crop_height
                ));
            }
            Image::from_data(params.crop_width, params.crop_height, 3, raw_rgb.to_vec())
        } else {
            let read = {
                let mut shm = self.shm.lock().unwrap_or_else(|p| p.into_inner());
                shm.read_crop(
                    params.shm_name.as_deref(),
                    params.camera.as_deref(),
                    params.frame_time,
                    params.width,
                    params.height,
                    params.bbox,
                )?
            };
            match read {
                Some((img, _)) => img,
                None => {
                    return Ok((
                        FaceProcessShmResult::status_only("frame_missing"),
                        Vec::new(),
                    ));
                }
            }
        };

        if crop.width == 0 || crop.height == 0 {
            return Ok((FaceProcessShmResult::status_only("no_face"), Vec::new()));
        }

        let (landmarks, face_box, save_box, face_area) = match params.mode {
            FaceProcessMode::Manual => {
                let Some(det) =
                    detect_largest(&*self.runner, &cfg, &crop, params.detection_threshold)?
                else {
                    return Ok((FaceProcessShmResult::status_only("no_face"), Vec::new()));
                };

                let area_check = box_area(det.face);
                if area_check < params.min_area {
                    let mut res = FaceProcessShmResult::status_only("too_small");
                    res.face_box = Some(det.face);
                    res.face_area = Some(area_check);
                    return Ok((res, Vec::new()));
                }

                let fw = (det.face[2] - det.face[0]).max(0) as i64;
                let fh = (det.face[3] - det.face[1]).max(0) as i64;
                if fw == 0 || fh == 0 {
                    return Ok((FaceProcessShmResult::status_only("no_face"), Vec::new()));
                }

                (det.landmarks, det.face, det.face, fw * fh)
            }
            FaceProcessMode::Attribute => {
                let area_check = box_area(params.bbox);
                if area_check < params.min_area {
                    let mut res = FaceProcessShmResult::status_only("too_small");
                    res.face_box = Some(params.bbox);
                    res.face_area = Some(area_check);
                    return Ok((res, Vec::new()));
                }

                let Some(det) =
                    detect_in_crop(&*self.runner, &cfg, &crop, params.detection_threshold)?
                else {
                    return Ok((FaceProcessShmResult::status_only("no_face"), Vec::new()));
                };

                let full_crop_box = [0, 0, crop.width as i32, crop.height as i32];
                let pixel_area = (crop.width * crop.height) as i64;
                (det.landmarks, params.bbox, full_crop_box, pixel_area)
            }
        };

        // Check yaw before warping so badly turned faces skip alignment cost.
        let turned = compute_yaw(&landmarks).abs();
        if turned > MAX_YAW {
            let mut res = FaceProcessShmResult::status_only("quality_issue");
            res.reason = Some(format!("turned away (yaw {turned:.2})"));
            res.face_box = Some(face_box);
            res.face_area = Some(face_area);
            return Ok((res, Vec::new()));
        }

        // Align once and reuse for both blur filtering and ArcFace embedding.
        let aligned = align_face(&crop, &landmarks, ARCFACE_INPUT_SIZE);
        if let Some(reason) =
            quality_issue_for_aligned(&landmarks, aligned.as_ref(), cfg.blur_confidence_filter)
        {
            let mut res = FaceProcessShmResult::status_only("quality_issue");
            res.reason = Some(reason);
            res.face_box = Some(face_box);
            res.face_area = Some(face_area);
            return Ok((res, Vec::new()));
        }
        let Some(aligned) = aligned else {
            let mut res = FaceProcessShmResult::status_only("quality_issue");
            res.reason = Some("could not be aligned".to_string());
            return Ok((res, Vec::new()));
        };

        let Some(centroids) = self.get_or_start_gallery(&cfg) else {
            return Ok((FaceProcessShmResult::status_only("building"), Vec::new()));
        };
        if centroids.is_empty() {
            return Ok((FaceProcessShmResult::status_only("building"), Vec::new()));
        }

        let emb = embed_aligned(&*self.runner, &cfg, &aligned)?;
        let Some((face_name, score)) = classify_embedding(&emb, &centroids, cfg.unknown_score)
        else {
            return Ok((FaceProcessShmResult::status_only("building"), Vec::new()));
        };

        let (crop_width, crop_height, crop_payload) = if params.return_crop {
            let face_crop = crop_rgb(&crop, save_box);
            (face_crop.width, face_crop.height, face_crop.data)
        } else {
            (0, 0, Vec::new())
        };

        let res = FaceProcessShmResult {
            status: "ok".to_string(),
            reason: None,
            face_name: Some(face_name),
            score: Some(score),
            face_box: Some(face_box),
            face_area: Some(face_area),
            crop_width,
            crop_height,
            crop_bytes: crop_payload.len(),
        };
        Ok((res, crop_payload))
    }

    /// Detect the largest face in an encoded image and classify it against the gallery.
    pub fn recognize(&self, image_bytes: &[u8], threshold: f32) -> Result<FaceMatchResult, String> {
        let cfg = self.require_config()?;
        let Ok(rgb) = decode_image_bytes_to_rgb(image_bytes) else {
            return Ok(FaceMatchResult {
                found: false,
                status: "invalid_image".to_string(),
                face_name: None,
                score: None,
            });
        };

        let Some(det) = detect_largest(&*self.runner, &cfg, &rgb, threshold)? else {
            return Ok(FaceMatchResult {
                found: false,
                status: "no_face".to_string(),
                face_name: None,
                score: None,
            });
        };

        let Some(centroids) = self.get_or_start_gallery(&cfg) else {
            return Ok(FaceMatchResult {
                found: false,
                status: "building".to_string(),
                face_name: None,
                score: None,
            });
        };
        if centroids.is_empty() {
            return Ok(FaceMatchResult {
                found: false,
                status: "building".to_string(),
                face_name: None,
                score: None,
            });
        }

        let Some(aligned) = align_face(&rgb, &det.landmarks, ARCFACE_INPUT_SIZE) else {
            return Ok(FaceMatchResult {
                found: false,
                status: "not_recognized".to_string(),
                face_name: None,
                score: None,
            });
        };

        let emb = embed_aligned(&*self.runner, &cfg, &aligned)?;
        let Some((face_name, score)) = classify_embedding(&emb, &centroids, cfg.unknown_score)
        else {
            return Ok(FaceMatchResult {
                found: false,
                status: "not_recognized".to_string(),
                face_name: None,
                score: None,
            });
        };

        Ok(FaceMatchResult {
            found: true,
            status: "ok".to_string(),
            face_name: Some(face_name),
            score: Some(score),
        })
    }

    /// Detect the largest face bbox in an encoded image (used by `register_face`).
    pub fn detect_crop(
        &self,
        image_bytes: &[u8],
        threshold: f32,
    ) -> Result<FaceDetectCropResult, String> {
        let cfg = self.require_config()?;
        let Ok(rgb) = decode_image_bytes_to_rgb(image_bytes) else {
            return Ok(FaceDetectCropResult {
                found: false,
                status: "invalid_image".to_string(),
                bbox: None,
                landmarks: None,
                score: None,
            });
        };

        let Some(det) = detect_largest(&*self.runner, &cfg, &rgb, threshold)? else {
            return Ok(FaceDetectCropResult {
                found: false,
                status: "no_face".to_string(),
                bbox: None,
                landmarks: None,
                score: None,
            });
        };

        Ok(FaceDetectCropResult {
            found: true,
            status: "ok".to_string(),
            bbox: Some(det.face),
            landmarks: Some(det.landmarks),
            score: Some(det.score),
        })
    }

    /// Reprocess an existing tight face crop file on disk via `detect_in_crop` + classify.
    pub fn reprocess(&self, image_path: &Path, threshold: f32) -> Result<FaceMatchResult, String> {
        let cfg = self.require_config()?;
        let Ok(rgb) = open_image_file_to_rgb(image_path) else {
            return Ok(FaceMatchResult {
                found: false,
                status: "invalid_image".to_string(),
                face_name: None,
                score: None,
            });
        };

        let Some(centroids) = self.get_or_start_gallery(&cfg) else {
            return Ok(FaceMatchResult {
                found: false,
                status: "building".to_string(),
                face_name: None,
                score: None,
            });
        };
        if centroids.is_empty() {
            return Ok(FaceMatchResult {
                found: false,
                status: "building".to_string(),
                face_name: None,
                score: None,
            });
        }

        let Some(det) = detect_in_crop(&*self.runner, &cfg, &rgb, threshold)? else {
            return Ok(FaceMatchResult {
                found: false,
                status: "no_face".to_string(),
                face_name: None,
                score: None,
            });
        };

        let Some(aligned) = align_face(&rgb, &det.landmarks, ARCFACE_INPUT_SIZE) else {
            return Ok(FaceMatchResult {
                found: false,
                status: "no_face".to_string(),
                face_name: None,
                score: None,
            });
        };

        let emb = embed_aligned(&*self.runner, &cfg, &aligned)?;
        let Some((face_name, score)) = classify_embedding(&emb, &centroids, cfg.unknown_score)
        else {
            return Ok(FaceMatchResult {
                found: false,
                status: "building".to_string(),
                face_name: None,
                score: None,
            });
        };

        Ok(FaceMatchResult {
            found: true,
            status: "ok".to_string(),
            face_name: Some(face_name),
            score: Some(score),
        })
    }
}

fn detect_all(
    runner: &dyn ModelRunner,
    cfg: &FaceRuntimeConfig,
    rgb: &Image,
    threshold: f32,
) -> Result<Vec<FaceDetection>, String> {
    let Some((tensor, scale)) = preprocess_scrfd(rgb) else {
        return Ok(Vec::new());
    };

    let inputs = vec![NativeInput::F32 {
        name: cfg.detector_input_name.clone(),
        shape: vec![1, 3, SCRFD_INPUT_SIZE, SCRFD_INPUT_SIZE],
        data: tensor,
    }];
    let outputs = runner.run_native(cfg.detector_model_id, inputs)?;
    postprocess_scrfd(&outputs, threshold, scale, rgb.width, rgb.height)
}

fn detect_largest(
    runner: &dyn ModelRunner,
    cfg: &FaceRuntimeConfig,
    rgb: &Image,
    threshold: f32,
) -> Result<Option<FaceDetection>, String> {
    let faces = detect_all(runner, cfg, rgb, threshold)?;
    Ok(faces.into_iter().max_by_key(|f| box_area(f.face)))
}

pub(super) fn detect_in_crop(
    runner: &dyn ModelRunner,
    cfg: &FaceRuntimeConfig,
    crop: &Image,
    threshold: f32,
) -> Result<Option<FaceDetection>, String> {
    if crop.width == 0 || crop.height == 0 {
        return Ok(None);
    }

    let pad_x = (crop.width as f64 * CROP_PADDING) as usize;
    let pad_y = (crop.height as f64 * CROP_PADDING) as usize;
    let padded = pad_rgb_black(crop, pad_x, pad_y);

    let Some(det) = detect_largest(runner, cfg, &padded, threshold)? else {
        return Ok(None);
    };

    let px = pad_x as i32;
    let py = pad_y as i32;
    let w = crop.width as i32;
    let h = crop.height as i32;

    let mut landmarks = [[0.0f32; 2]; 5];
    for i in 0..5 {
        landmarks[i] = [
            det.landmarks[i][0] - pad_x as f32,
            det.landmarks[i][1] - pad_y as f32,
        ];
    }

    Ok(Some(FaceDetection {
        face: [
            (det.face[0] - px).clamp(0, w),
            (det.face[1] - py).clamp(0, h),
            (det.face[2] - px).clamp(0, w),
            (det.face[3] - py).clamp(0, h),
        ],
        landmarks,
        score: det.score,
    }))
}

fn embed_aligned(
    runner: &dyn ModelRunner,
    cfg: &FaceRuntimeConfig,
    aligned_rgb: &Image,
) -> Result<Vec<f32>, String> {
    let tensor = preprocess_arcface(aligned_rgb)?;
    let inputs = vec![NativeInput::F32 {
        name: cfg.embedder_input_name.clone(),
        shape: vec![1, 3, ARCFACE_INPUT_SIZE, ARCFACE_INPUT_SIZE],
        data: tensor,
    }];
    let outputs = runner.run_native(cfg.embedder_model_id, inputs)?;
    let first = outputs
        .first()
        .ok_or_else(|| "face embedder returned no outputs".to_string())?;
    Ok(l2_normalize(&first.data))
}

fn build_gallery_sync(
    runner: &dyn ModelRunner,
    cfg: &FaceRuntimeConfig,
) -> HashMap<String, Vec<f32>> {
    let mut centroids = HashMap::new();
    let Ok(entries) = std::fs::read_dir(&cfg.face_dir) else {
        log_debug(&format!(
            "Face directory {} is not readable yet",
            cfg.face_dir.display()
        ));
        return centroids;
    };

    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Some(name) = entry.file_name().to_str().map(String::from) else {
            continue;
        };
        if name == "train" {
            continue;
        }

        let Ok(files) = std::fs::read_dir(&path) else {
            continue;
        };

        let mut usable: Vec<Vec<f32>> = Vec::new();
        let mut poor: Vec<Vec<f32>> = Vec::new();

        for file in files.flatten() {
            let file_path = file.path();
            if !file_path.is_file() {
                continue;
            }
            let Ok(rgb) = open_image_file_to_rgb(&file_path) else {
                continue;
            };
            let Ok(Some(det)) = detect_in_crop(runner, cfg, &rgb, 0.5) else {
                continue;
            };
            let Some(aligned) = align_face(&rgb, &det.landmarks, ARCFACE_INPUT_SIZE) else {
                continue;
            };
            let Ok(emb) = embed_aligned(runner, cfg, &aligned) else {
                continue;
            };

            if quality_issue_for_aligned(&det.landmarks, Some(&aligned), cfg.blur_confidence_filter)
                .is_none()
            {
                usable.push(emb);
            } else {
                poor.push(emb);
            }
        }

        if !usable.is_empty() && !poor.is_empty() {
            log_debug(&format!(
                "Leaving {} poor quality faces of {} out of the model",
                poor.len(),
                name
            ));
        }

        let chosen = if !usable.is_empty() { usable } else { poor };
        if !chosen.is_empty() {
            let centroid = build_class_mean(
                &chosen,
                DEFAULT_TRIM,
                DEFAULT_OUTLIER_THRESHOLD,
                DEFAULT_MIN_KEEP_FRAC,
                DEFAULT_MAX_ITERS,
            );
            centroids.insert(name, centroid);
        }
    }

    log_debug(&format!(
        "Finished building the face recognition gallery ({} people)",
        centroids.len()
    ));
    centroids
}
