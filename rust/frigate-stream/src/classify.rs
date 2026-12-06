//! What audio detection makes of a chunk: its volume, the classes the model
//! heard in it and which of those count as detections, as Frigate's Python
//! audio detector computed them.

use std::path::Path;

use crate::config::AudioConfig;

/// Samples per chunk, 0.975 s at 16 kHz: YAMNet's input.
pub const CHUNK_SAMPLES: usize = 15600;
/// Full scale of 16-bit PCM.
pub const MAX_BIT_RANGE: f64 = 32768.0;
/// Scores below this are not reported at all.
pub const MIN_CONFIDENCE: f32 = 0.5;
/// The most classes reported for a chunk.
pub const MAX_HEARD: usize = 20;
/// The threshold of a listened label without a filter.
pub const DEFAULT_THRESHOLD: f64 = 0.8;
/// Classes in the model.
pub const CLASSES: usize = 521;

/// The RMS and dBFS of a chunk. Silence is 0 dBFS, as Frigate reported it.
pub fn levels(samples: &[i16]) -> (f64, f64) {
    if samples.is_empty() {
        return (0.0, 0.0);
    }

    let sum: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    let rms = (sum / samples.len() as f64).sqrt();
    let dbfs = if rms > 0.0 {
        20.0 * (rms / MAX_BIT_RANGE).log10()
    } else {
        0.0
    };

    (rms, dbfs)
}

/// The model input: samples scaled to [-1, 1).
pub fn waveform(samples: &[i16]) -> Vec<f32> {
    samples
        .iter()
        .map(|&s| (f64::from(s) / MAX_BIT_RANGE) as f32)
        .collect()
}

/// The model's class names, read like Frigate's `load_labels` with
/// `prefill=521`: one name per line, or `index name` lines, and "unknown"
/// for classes the file leaves out.
pub fn parse_labels(text: &str) -> Vec<String> {
    let mut labels = vec!["unknown".to_string(); CLASSES];
    let lines: Vec<&str> = text.lines().collect();
    let indexed = lines.first().is_some_and(|line| {
        let first = line.split(' ').next().unwrap_or("");
        !first.is_empty() && first.chars().all(|c| c.is_ascii_digit())
    });

    for (position, line) in lines.iter().enumerate() {
        let (index, label) = if indexed {
            let Some((index, label)) = line.split_once(' ') else {
                continue;
            };
            let Ok(index) = index.parse::<usize>() else {
                continue;
            };
            (index, label)
        } else {
            (position, *line)
        };

        if index >= labels.len() {
            labels.resize(index + 1, "unknown".to_string());
        }

        labels[index] = label.trim().to_string();
    }

    labels
}

pub fn load_labels(path: &Path) -> Result<Vec<String>, String> {
    std::fs::read_to_string(path)
        .map(|text| parse_labels(&text))
        .map_err(|e| format!("can't read {}: {e}", path.display()))
}

/// The labelmap with a camera's overrides merged over it.
pub fn merge_labels(
    labels: &[String],
    overrides: &std::collections::BTreeMap<usize, String>,
) -> Vec<String> {
    let mut merged = labels.to_vec();

    for (&index, label) in overrides {
        if index >= merged.len() {
            merged.resize(index + 1, "unknown".to_string());
        }

        merged[index] = label.clone();
    }

    merged
}

/// The labels the model heard, best first: the top classes scoring at least
/// [`MIN_CONFIDENCE`], each label once with its best score. Ties are broken
/// by class index.
pub fn heard(scores: &[f32], labels: &[String]) -> Vec<(String, f32)> {
    let mut classes: Vec<usize> = (0..scores.len())
        .filter(|&i| scores[i] >= MIN_CONFIDENCE)
        .collect();
    classes.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    classes.truncate(MAX_HEARD);

    let mut heard: Vec<(String, f32)> = Vec::new();

    for class in classes {
        let label = labels.get(class).map_or("unknown", String::as_str);

        if !heard.iter().any(|(seen, _)| seen == label) {
            heard.push((label.to_string(), scores[class]));
        }
    }

    heard
}

/// The heard labels the camera listens for, above their thresholds.
pub fn detections(heard: &[(String, f32)], config: &AudioConfig) -> Vec<(String, f32)> {
    heard
        .iter()
        .filter(|(label, score)| {
            config.listen.contains(label)
                && f64::from(*score)
                    > config
                        .thresholds
                        .get(label)
                        .copied()
                        .unwrap_or(DEFAULT_THRESHOLD)
        })
        .cloned()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_read_both_formats() {
        let plain = parse_labels("speech\nbark\n");
        assert_eq!(plain.len(), CLASSES);
        assert_eq!(&plain[..3], ["speech", "bark", "unknown"]);

        let indexed = parse_labels("0 speech\n5 fire alarm\n");
        assert_eq!(indexed[5], "fire alarm");
        assert_eq!(indexed[1], "unknown");
    }

    #[test]
    fn silence_is_zero_dbfs() {
        assert_eq!(levels(&[0; 100]), (0.0, 0.0));

        let (rms, dbfs) = levels(&[i16::MIN; 4]);
        assert_eq!(rms, 32768.0);
        assert_eq!(dbfs, 0.0);
    }

    #[test]
    fn a_label_is_heard_once_with_its_best_score() {
        let labels = merge_labels(
            &parse_labels("a\nb\nc\n"),
            &[(2, "a".to_string())].into_iter().collect(),
        );
        let mut scores = vec![0.0; CLASSES];
        scores[0] = 0.6;
        scores[1] = 0.4;
        scores[2] = 0.9;

        assert_eq!(heard(&scores, &labels), [("a".to_string(), 0.9)]);
    }
}
