//! Native Rust License Plate Recognition engine (YOLOv9-256 + PaddleOCR det/rec).

pub mod detect;
pub mod matcher;
pub mod ocr;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use image::RgbImage;

use crate::embeddings::downloader::{
    ensure_model_files, lpr_detector_urls, paddleocr_det_urls, paddleocr_rec_urls,
};
use crate::enrichment::{ModelRunner, NativeInput};

use self::detect::{LPR_EMBEDDING_SIZE, decode_yolov9, preprocess_yolov9};
use self::ocr::{
    CtcDecoder, boxes_from_bitmap, crop_license_plate, merge_nearby_boxes,
    preprocess_detection_image, preprocess_recognition_batch,
};

struct LoadedLprModels {
    yolov9_id: u64,
    det_id: u64,
    rec_id: u64,
    decoder: CtcDecoder,
    devices: Vec<(String, String, String)>,
}

pub struct LprEngine {
    runner: Arc<dyn ModelRunner>,
    model_cache_dir: PathBuf,
    model_size: String,
    device: String,
    models: Mutex<Option<LoadedLprModels>>,
}

impl LprEngine {
    pub fn new(
        runner: Arc<dyn ModelRunner>,
        model_cache_dir: PathBuf,
        model_size: String,
        device: String,
    ) -> Self {
        Self {
            runner,
            model_cache_dir,
            model_size,
            device,
            models: Mutex::new(None),
        }
    }

    pub fn ensure_loaded(&self) -> Result<Vec<(String, String, String)>, String> {
        let mut guard = self.models.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(m) = guard.as_ref() {
            return Ok(m.devices.clone());
        }

        let yolo_dir = self.model_cache_dir.join("yolov9_license_plate");
        let (yolo_file, yolo_urls) = lpr_detector_urls();
        ensure_model_files("yolov9_license_plate", &yolo_dir, &yolo_urls, None)?;

        let ocr_dir = self.model_cache_dir.join("paddleocr-onnx");
        let (det_file, det_urls) = paddleocr_det_urls(&self.model_size);
        ensure_model_files("paddleocr-onnx", &ocr_dir, &det_urls, None)?;
        let (rec_file, rec_urls) = paddleocr_rec_urls();
        ensure_model_files("paddleocr-onnx", &ocr_dir, &rec_urls, None)?;

        let yolo_path = yolo_dir.join(&yolo_file);
        let det_path = ocr_dir.join(&det_file);
        let rec_path = ocr_dir.join(&rec_file);
        let keys_path = ocr_dir.join("ppocr_keys_v1.txt");

        let yolo = self.runner.load_model(
            yolo_path.clone(),
            self.device.clone(),
            "yolov9_license_plate".to_string(),
        )?;
        let det = self.runner.load_model(
            det_path.clone(),
            self.device.clone(),
            "paddleocr".to_string(),
        )?;
        let rec = self.runner.load_model(
            rec_path.clone(),
            self.device.clone(),
            "paddleocr".to_string(),
        )?;

        let devices = vec![
            (
                yolo_path.to_string_lossy().into_owned(),
                "yolov9_license_plate".to_string(),
                yolo.device,
            ),
            (
                det_path.to_string_lossy().into_owned(),
                "paddleocr".to_string(),
                det.device,
            ),
            (
                rec_path.to_string_lossy().into_owned(),
                "paddleocr".to_string(),
                rec.device,
            ),
        ];

        *guard = Some(LoadedLprModels {
            yolov9_id: yolo.model_id,
            det_id: det.model_id,
            rec_id: rec.model_id,
            decoder: CtcDecoder::from_file(Some(&keys_path)),
            devices: devices.clone(),
        });
        Ok(devices)
    }

    /// Run YOLOv9-256 to locate a license plate inside `image`.
    pub fn detect_plate_box(
        &self,
        image: &RgbImage,
        threshold: f32,
    ) -> Result<Option<[i32; 4]>, String> {
        self.ensure_loaded()?;
        let model_id = {
            let guard = self.models.lock().unwrap_or_else(|e| e.into_inner());
            guard.as_ref().unwrap().yolov9_id
        };

        let (tensor, x_off, y_off, sx, sy) = preprocess_yolov9(image);
        let inputs = vec![NativeInput::F32 {
            name: "images".to_string(),
            shape: vec![
                1,
                3,
                LPR_EMBEDDING_SIZE as usize,
                LPR_EMBEDDING_SIZE as usize,
            ],
            data: tensor,
        }];

        let outputs = self.runner.run_native(model_id, inputs)?;
        let Some(first) = outputs.first() else {
            return Ok(None);
        };
        Ok(decode_yolov9(
            &first.data,
            image.width(),
            image.height(),
            x_off,
            y_off,
            sx,
            sy,
            threshold,
        ))
    }

    /// Run PaddleOCR detection + recognition on a license plate crop.
    /// Returns `(plate_text, per_char_confidences)`.
    pub fn recognize_plate_crop(
        &self,
        plate_crop: &RgbImage,
        enhancement: u32,
    ) -> Result<Option<(String, Vec<f64>)>, String> {
        self.ensure_loaded()?;
        let (det_id, rec_id) = {
            let guard = self.models.lock().unwrap_or_else(|e| e.into_inner());
            let m = guard.as_ref().unwrap();
            (m.det_id, m.rec_id)
        };

        let (det_tensor, rh, rw) = preprocess_detection_image(plate_crop, 960);
        let det_inputs = vec![NativeInput::F32 {
            name: "x".to_string(),
            shape: vec![1, 3, rh, rw],
            data: det_tensor,
        }];
        let det_outputs = self.runner.run_native(det_id, det_inputs)?;
        let Some(prob_out) = det_outputs.first() else {
            return Ok(None);
        };
        let map_h = prob_out.shape.get(2).copied().unwrap_or(rh);
        let map_w = prob_out.shape.get(3).copied().unwrap_or(rw);

        let raw_boxes = boxes_from_bitmap(
            &prob_out.data,
            map_h,
            map_w,
            0.3,
            0.6,
            1.5,
            3.0,
            plate_crop.width(),
            plate_crop.height(),
        );
        let merged = merge_nearby_boxes(raw_boxes, plate_crop.width() as f32);

        let mut text_crops: Vec<RgbImage> = merged
            .iter()
            .filter_map(|q| crop_license_plate(plate_crop, q))
            .collect();

        if text_crops.is_empty() {
            // Fall back to recognizing the whole plate crop directly.
            text_crops.push(plate_crop.clone());
        }

        let (rec_batch, rec_h, rec_w) = preprocess_recognition_batch(&text_crops, enhancement);
        let n = text_crops.len();
        let rec_inputs = vec![NativeInput::F32 {
            name: "x".to_string(),
            shape: vec![n, 3, rec_h, rec_w],
            data: rec_batch,
        }];
        let rec_outputs = self.runner.run_native(rec_id, rec_inputs)?;
        let Some(logits_out) = rec_outputs.first() else {
            return Ok(None);
        };
        let probs = &logits_out.data;
        let steps = logits_out.shape.get(1).copied().unwrap_or(0);
        let num_classes = logits_out.shape.get(2).copied().unwrap_or(0);
        if steps == 0 || num_classes == 0 {
            return Ok(None);
        }

        let guard = self.models.lock().unwrap_or_else(|e| e.into_inner());
        let decoder = &guard.as_ref().unwrap().decoder;
        let mut combined_text = String::new();
        let mut combined_confs = Vec::new();
        let stride = steps * num_classes;

        for i in 0..n {
            if (i + 1) * stride > probs.len() {
                break;
            }
            let (t, c) =
                decoder.decode_one(&probs[i * stride..(i + 1) * stride], steps, num_classes);
            combined_text.push_str(&t);
            combined_confs.extend(c);
        }

        let cleaned: String = combined_text
            .chars()
            .filter(|c| c.is_alphanumeric())
            .collect::<String>()
            .to_uppercase();
        if cleaned.is_empty() {
            return Ok(None);
        }
        Ok(Some((cleaned, combined_confs)))
    }
}
