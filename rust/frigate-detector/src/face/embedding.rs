//! ArcFace/MobileFaceNet input preprocessing, embedding math, robust
//! trimmed-mean class centroids and gallery classification.

use std::collections::HashMap;

use crate::track::image::Image;

use super::log_debug;

/// Side length of the ArcFace / MobileFaceNet input tensor.
pub const ARCFACE_INPUT_SIZE: usize = 112;

/// Minimum cosine similarity gap between top two people before clamping to unknown.
pub const MIN_MARGIN: f32 = 0.08;

/// Default per-dimension trim fraction for `build_class_mean`.
pub const DEFAULT_TRIM: f64 = 0.15;

/// Default vector-wise cosine outlier threshold for `build_class_mean`.
pub const DEFAULT_OUTLIER_THRESHOLD: f32 = 0.30;

/// Default minimum retained sample fraction for `build_class_mean`.
pub const DEFAULT_MIN_KEEP_FRAC: f64 = 0.7;

/// Default maximum outlier filtering iterations for `build_class_mean`.
pub const DEFAULT_MAX_ITERS: usize = 3;

/// Convert an aligned 112x112 RGB face into ArcFace's NCHW float32 tensor.
pub fn preprocess_arcface(aligned_rgb: &Image) -> Result<Vec<f32>, String> {
    if aligned_rgb.width != ARCFACE_INPUT_SIZE
        || aligned_rgb.height != ARCFACE_INPUT_SIZE
        || aligned_rgb.channels != 3
    {
        return Err(format!(
            "ArcFace expects 112x112x3 RGB image, got {}x{}x{}",
            aligned_rgb.width, aligned_rgb.height, aligned_rgb.channels
        ));
    }

    let plane = ARCFACE_INPUT_SIZE * ARCFACE_INPUT_SIZE;
    let mut out = vec![0.0f32; 3 * plane];

    for i in 0..plane {
        let s = i * 3;
        out[i] = aligned_rgb.data[s] as f32 / 127.5 - 1.0;
        out[plane + i] = aligned_rgb.data[s + 1] as f32 / 127.5 - 1.0;
        out[2 * plane + i] = aligned_rgb.data[s + 2] as f32 / 127.5 - 1.0;
    }

    Ok(out)
}

/// L2-normalize an embedding vector using `norm + 1e-9`.
pub fn l2_normalize(emb: &[f32]) -> Vec<f32> {
    let norm = emb.iter().map(|&v| v * v).sum::<f32>().sqrt();
    let denom = norm + 1e-9;
    emb.iter().map(|&v| v / denom).collect()
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Per-column trimmed mean matching `scipy.stats.trim_mean(arr, trim, axis=0)`.
pub fn trim_mean_columns(embs: &[&[f32]], trim: f64) -> Vec<f32> {
    if embs.is_empty() {
        return Vec::new();
    }
    let n = embs.len();
    let dim = embs[0].len();
    let lowercut = (trim * n as f64).floor() as usize;
    let uppercut = n.saturating_sub(lowercut);

    let mut col = Vec::with_capacity(n);
    let mut out = vec![0.0f32; dim];

    for d in 0..dim {
        col.clear();
        for e in embs {
            col.push(e[d] as f64);
        }
        col.sort_by(f64::total_cmp);
        let slice = if lowercut < uppercut {
            &col[lowercut..uppercut]
        } else {
            &col[..]
        };
        let mean = slice.iter().sum::<f64>() / slice.len() as f64;
        out[d] = mean as f32;
    }

    out
}

/// Two-layer robust trimmed-mean class centroid, returned unit-normalized.
///
/// Layer 1 iteratively drops whole embeddings whose cosine similarity to the
/// current centroid falls below `outlier_threshold` (while retaining at least
/// `max(5, ceil(min_keep_frac * n))` samples). Collections with fewer than 5
/// embeddings bypass Layer 1.
///
/// Layer 2 computes a per-dimension trimmed mean (`trim`) across retained
/// embeddings and L2-normalizes the final centroid.
pub fn build_class_mean(
    embs: &[Vec<f32>],
    trim: f64,
    outlier_threshold: f32,
    min_keep_frac: f64,
    max_iters: usize,
) -> Vec<f32> {
    if embs.is_empty() {
        return Vec::new();
    }

    let n = embs.len();
    if n < 5 {
        let refs: Vec<&[f32]> = embs.iter().map(Vec::as_slice).collect();
        let mean = trim_mean_columns(&refs, trim);
        return l2_normalize(&mean);
    }

    let e_norms: Vec<Vec<f32>> = embs.iter().map(|e| l2_normalize(e)).collect();
    let floor = 5usize
        .max((min_keep_frac * n as f64).ceil() as usize)
        .min(n);
    let mut keep = vec![true; n];

    for _ in 0..max_iters {
        let retained: Vec<&[f32]> = embs
            .iter()
            .zip(keep.iter())
            .filter_map(|(e, &k)| k.then_some(e.as_slice()))
            .collect();
        let mean = trim_mean_columns(&retained, trim);
        let m_norm = l2_normalize(&mean);

        let cos: Vec<f32> = e_norms.iter().map(|e| dot_f32(e, &m_norm)).collect();
        let mut new_keep: Vec<bool> = cos.iter().map(|&c| c >= outlier_threshold).collect();

        let kept_count = new_keep.iter().filter(|&&k| k).count();
        if kept_count < floor {
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| cos[b].total_cmp(&cos[a]).then_with(|| a.cmp(&b)));
            new_keep.fill(false);
            for &idx in order.iter().take(floor) {
                new_keep[idx] = true;
            }
        }

        if new_keep == keep {
            break;
        }
        keep = new_keep;
    }

    let retained: Vec<&[f32]> = embs
        .iter()
        .zip(keep.iter())
        .filter_map(|(e, &k)| k.then_some(e.as_slice()))
        .collect();
    let final_mean = trim_mean_columns(&retained, trim);
    l2_normalize(&final_mean)
}

/// Map cosine similarity to recognition confidence via Frigate's sigmoid.
pub fn similarity_to_confidence(cosine_similarity: f64) -> f64 {
    1.0 / (1.0 + (-20.0 * (cosine_similarity - 0.3)).exp())
}

/// Classify a unit-normalized embedding against person centroids.
///
/// Applies Frigate's ambiguity margin (`MIN_MARGIN`) when multiple people exist
/// and rounds confidence to 2 decimal places.
pub fn classify_embedding(
    embedding: &[f32],
    centroids: &HashMap<String, Vec<f32>>,
    unknown_score: f64,
) -> Option<(String, f64)> {
    if centroids.is_empty() {
        return None;
    }

    let mut sims: Vec<(f32, &str)> = centroids
        .iter()
        .map(|(name, mean)| (dot_f32(embedding, mean), name.as_str()))
        .collect();
    sims.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.cmp(a.1)));

    let (best_sim, best_name) = sims[0];
    let mut score = similarity_to_confidence(best_sim as f64);

    if sims.len() > 1 && (best_sim - sims[1].0) < MIN_MARGIN {
        log_debug(&format!(
            "Face is {:.2} from {} and {:.2} from {}, too close to tell apart",
            best_sim, best_name, sims[1].0, sims[1].1
        ));
        score = score.min(unknown_score);
    }

    let rounded = (score * 100.0).round_ties_even() / 100.0;
    Some((best_name.to_string(), rounded))
}
