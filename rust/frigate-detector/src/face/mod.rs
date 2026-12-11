//! Native Rust face recognition pipeline: SCRFD detection, 5-point LMEDS
//! similarity alignment, yaw and directional blur quality filtering,
//! ArcFace/MobileFaceNet embedding, robust trimmed-mean gallery, and
//! zero-copy `/dev/shm` I420 cropping.
//!
//! Layout:
//! - [`detect`]: SCRFD preprocessing, decoding and NMS
//! - [`align`]: LMEDS similarity fit and warp onto the ArcFace template
//! - [`quality`]: yaw and directional blur checks
//! - [`embedding`]: ArcFace preprocessing, class centroids and classification
//! - [`crop`]: `/dev/shm` I420 crops and image file decoding
//! - [`params`]: RPC request and result types
//! - [`engine`]: [`FaceEngine`], the gallery and the per-request pipeline

mod align;
mod crop;
mod detect;
mod embedding;
mod engine;
mod params;
mod quality;

#[cfg(test)]
mod tests;

pub use align::{
    FACE_TEMPLATE, FACE_TEMPLATE_SIZE, Similarity2D, align_face, estimate_similarity_lmeds,
};
pub use crop::i420_crop_to_rgb;
pub use detect::{
    CROP_PADDING, FaceDetection, NMS_THRESHOLD, RawDetection, SCRFD_ANCHORS_PER_POINT,
    SCRFD_INPUT_SIZE, SCRFD_STRIDES, box_area, decode_scrfd, nms_boxes, pad_rgb_black,
    postprocess_scrfd, preprocess_scrfd,
};
pub use embedding::{
    ARCFACE_INPUT_SIZE, DEFAULT_MAX_ITERS, DEFAULT_MIN_KEEP_FRAC, DEFAULT_OUTLIER_THRESHOLD,
    DEFAULT_TRIM, MIN_MARGIN, build_class_mean, classify_embedding, l2_normalize,
    preprocess_arcface, similarity_to_confidence, trim_mean_columns,
};
pub use engine::FaceEngine;
pub use params::{
    FaceConfigureParams, FaceConfigureResult, FaceDetectCropResult, FaceMatchResult,
    FaceProcessMode, FaceProcessShmParams, FaceProcessShmResult,
};
pub use quality::{
    MAX_YAW, MIN_EDGE_BALANCE, compute_yaw, edge_balance, quality_issue_for_aligned,
};

use crate::log::{self, Level};

fn log_debug(message: &str) {
    log::write(Level::Debug, message);
}
