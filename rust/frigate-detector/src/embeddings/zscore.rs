//! Z-score normalization and cosine distance for semantic search and triggers.

use std::path::Path;

use serde::{Deserialize, Serialize};

/// Online Welford z-score normalizer, matching Python's `ZScoreNormalization`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ZScoreNormalization {
    pub n: u64,
    pub mean: f64,
    pub m2: f64,
    #[serde(skip)]
    pub scale_factor: f64,
    #[serde(skip)]
    pub bias: f64,
}

impl Default for ZScoreNormalization {
    fn default() -> Self {
        Self::new(1.0, 0.0)
    }
}

impl ZScoreNormalization {
    pub fn new(scale_factor: f64, bias: f64) -> Self {
        Self {
            n: 0,
            mean: 0.0,
            m2: 0.0,
            scale_factor,
            bias,
        }
    }

    pub fn variance(&self) -> f64 {
        if self.n > 1 {
            self.m2 / (self.n - 1) as f64
        } else {
            0.0
        }
    }

    pub fn stddev(&self) -> f64 {
        let v = self.variance();
        if v > 0.0 { v.sqrt() } else { 0.0 }
    }

    pub fn normalize(&mut self, distances: &[f64], save_stats: bool) -> Vec<f64> {
        if save_stats {
            self.update(distances);
        }
        let sd = self.stddev();
        if sd == 0.0 {
            return distances.to_vec();
        }
        distances
            .iter()
            .map(|&x| (x - self.mean) / sd * self.scale_factor + self.bias)
            .collect()
    }

    pub fn update(&mut self, distances: &[f64]) {
        for &x in distances {
            self.n += 1;
            let delta = x - self.mean;
            self.mean += delta / self.n as f64;
            let delta2 = x - self.mean;
            self.m2 += delta * delta2;
        }
    }

    pub fn load_stats(&mut self, data: &ZScoreStats) {
        self.n = data.n;
        self.mean = data.mean;
        self.m2 = data.m2;
    }

    pub fn to_stats(&self) -> ZScoreStats {
        ZScoreStats {
            n: self.n,
            mean: self.mean,
            m2: self.m2,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct ZScoreStats {
    pub n: u64,
    pub mean: f64,
    pub m2: f64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SearchStatsFile {
    pub thumb_stats: ZScoreStats,
    pub desc_stats: ZScoreStats,
}

impl SearchStatsFile {
    pub fn load(config_dir: &Path) -> Option<Self> {
        let path = config_dir.join(".search_stats.json");
        let raw = std::fs::read_to_string(&path).ok()?;
        match serde_json::from_str::<Self>(&raw) {
            Ok(stats) => Some(stats),
            Err(err) => {
                crate::warning!("Failed to decode semantic search stats, clearing file: {err}");
                let _ = std::fs::write(&path, "");
                None
            }
        }
    }

    pub fn save(&self, config_dir: &Path) -> Result<(), String> {
        let path = config_dir.join(".search_stats.json");
        let raw = serde_json::to_string(self)
            .map_err(|e| format!("failed to serialize search stats: {e}"))?;
        std::fs::write(&path, raw).map_err(|e| format!("failed to write {}: {e}", path.display()))
    }
}

/// Cosine distance `1.0 - dot(a, b) / (||a|| * ||b||)`.
/// Returns `1.0` if either vector has zero norm or lengths differ.
pub fn cosine_distance(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 1.0;
    }
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom == 0.0 || !denom.is_finite() {
        return 1.0;
    }
    1.0 - (dot / denom)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zscore_matches_python_welford() {
        let mut z = ZScoreNormalization::new(1.0, 0.0);
        let out = z.normalize(&[1.0, 2.0, 3.0], true);
        assert_eq!(z.n, 3);
        assert!((z.mean - 2.0).abs() < 1e-12);
        assert!((z.stddev() - 1.0).abs() < 1e-12);
        assert!((out[0] - (-1.0)).abs() < 1e-12);
        assert!((out[1] - 0.0).abs() < 1e-12);
        assert!((out[2] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn zscore_single_value_returns_raw() {
        let mut z = ZScoreNormalization::new(0.2, 0.5);
        let out = z.normalize(&[0.42], true);
        assert_eq!(out, vec![0.42]);
    }

    #[test]
    fn cosine_distance_basic() {
        assert!((cosine_distance(&[1.0, 0.0], &[1.0, 0.0])).abs() < 1e-9);
        assert!((cosine_distance(&[1.0, 0.0], &[0.0, 1.0]) - 1.0).abs() < 1e-9);
        assert!((cosine_distance(&[1.0, 0.0], &[-1.0, 0.0]) - 2.0).abs() < 1e-9);
    }
}
