//! Plate string similarity, clustering, filtering, and known-plate matching.

use std::collections::HashMap;

use regex::Regex;

/// Jaro-Winkler similarity in `[0.0, 1.0]`, matching Python's `jaro_winkler_similarity`.
pub fn jaro_winkler_similarity(s1: &str, s2: &str, prefix_weight: f64) -> f64 {
    if s1 == s2 {
        return 1.0;
    }
    let a: Vec<char> = s1.chars().collect();
    let b: Vec<char> = s2.chars().collect();
    let len1 = a.len();
    let len2 = b.len();
    if len1 == 0 || len2 == 0 {
        return 0.0;
    }

    let match_dist = (len1.max(len2) / 2).saturating_sub(1);
    let mut a_matched = vec![false; len1];
    let mut b_matched = vec![false; len2];
    let mut matches = 0usize;

    for i in 0..len1 {
        let start = i.saturating_sub(match_dist);
        let end = (i + match_dist + 1).min(len2);
        for j in start..end {
            if !b_matched[j] && a[i] == b[j] {
                a_matched[i] = true;
                b_matched[j] = true;
                matches += 1;
                break;
            }
        }
    }

    if matches == 0 {
        return 0.0;
    }

    let mut transpositions = 0usize;
    let mut k = 0usize;
    for i in 0..len1 {
        if !a_matched[i] {
            continue;
        }
        while !b_matched[k] {
            k += 1;
        }
        if a[i] != b[k] {
            transpositions += 1;
        }
        k += 1;
    }

    let m = matches as f64;
    let jaro = (m / len1 as f64 + m / len2 as f64 + (m - transpositions as f64 / 2.0) / m) / 3.0;

    let prefix_len = a
        .iter()
        .zip(b.iter())
        .take(4)
        .take_while(|(ca, cb)| ca == cb)
        .count();

    jaro + (prefix_len as f64) * prefix_weight * (1.0 - jaro)
}

/// Levenshtein edit distance between two strings.
pub fn levenshtein_distance(s1: &str, s2: &str) -> usize {
    let a: Vec<char> = s1.chars().collect();
    let b: Vec<char> = s2.chars().collect();
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }

    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0usize; b.len() + 1];

    for (i, &ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

#[derive(Clone, Debug)]
pub struct PlateObservation {
    pub plate: String,
    pub score: f64,
    pub char_scores: Vec<f64>,
    pub area: f64,
}

/// Cluster observed plate variants by Jaro-Winkler similarity (`>= cluster_threshold`)
/// and return `(best_plate, best_score, best_char_scores, cluster_size)`.
pub fn cluster_representative(
    plates: &[PlateObservation],
    cluster_threshold: f64,
) -> Option<(String, f64, Vec<f64>, usize)> {
    if plates.is_empty() {
        return None;
    }

    let mut clusters: Vec<Vec<&PlateObservation>> = Vec::new();
    for obs in plates {
        let mut placed = false;
        for cluster in &mut clusters {
            if jaro_winkler_similarity(&obs.plate, &cluster[0].plate, 0.1) >= cluster_threshold {
                cluster.push(obs);
                placed = true;
                break;
            }
        }
        if !placed {
            clusters.push(vec![obs]);
        }
    }

    let best_cluster = clusters.into_iter().max_by(|a, b| {
        let avg_a = a.iter().map(|p| p.score).sum::<f64>() / a.len() as f64;
        let avg_b = b.iter().map(|p| p.score).sum::<f64>() / b.len() as f64;
        a.len().cmp(&b.len()).then_with(|| avg_a.total_cmp(&avg_b))
    })?;

    let count = best_cluster.len();
    // Pick the highest-scoring observation (preferring frequency of exact string, then score).
    let mut freq: HashMap<&str, (usize, f64, &PlateObservation)> = HashMap::new();
    for obs in &best_cluster {
        let entry = freq
            .entry(obs.plate.as_str())
            .or_insert((0, obs.score, obs));
        entry.0 += 1;
        if obs.score > entry.1 {
            entry.1 = obs.score;
            entry.2 = obs;
        }
    }

    let (_, _, best) = freq
        .into_values()
        .max_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)))?;

    Some((
        best.plate.clone(),
        best.score,
        best.char_scores.clone(),
        count,
    ))
}

/// Apply configured character replacement rules (`pattern -> replacement`).
pub fn apply_replace_rules(plate: &str, rules: &[(String, String)]) -> String {
    let mut out = plate.to_string();
    for (pat, rep) in rules {
        if pat.is_empty() {
            continue;
        }
        if let Ok(re) = Regex::new(pat) {
            out = re.replace_all(&out, rep.as_str()).into_owned();
        } else {
            out = out.replace(pat, rep);
        }
    }
    out
}

/// Check `min_plate_length` and optional `format` regex.
pub fn passes_plate_filters(plate: &str, min_length: usize, format_regex: Option<&str>) -> bool {
    if plate.chars().count() < min_length {
        return false;
    }
    if let Some(pat) = format_regex
        && !pat.is_empty()
        && let Ok(re) = Regex::new(pat)
        && !re.is_match(plate)
    {
        return false;
    }
    true
}

/// Match a recognized plate against `known_plates` (`label -> [patterns]`).
/// Supports exact match, regex pattern match, and Levenshtein edit distance `<= match_distance`.
pub fn match_known_plate(
    plate: &str,
    known_plates: &HashMap<String, Vec<String>>,
    match_distance: usize,
) -> Option<String> {
    let mut best_match: Option<(usize, String)> = None;

    for (label, patterns) in known_plates {
        for pat in patterns {
            if pat == plate {
                return Some(label.clone());
            }
            if pat.contains('*') || pat.contains('[') || pat.contains('^') || pat.contains('$') {
                if let Ok(re) = Regex::new(pat)
                    && re.is_match(plate)
                {
                    return Some(label.clone());
                }
                continue;
            }
            let dist = levenshtein_distance(plate, pat);
            if dist <= match_distance {
                let replace = match &best_match {
                    None => true,
                    Some((best_d, _)) => dist < *best_d,
                };
                if replace {
                    best_match = Some((dist, label.clone()));
                }
            }
        }
    }

    best_match.map(|(_, label)| label)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jaro_winkler_and_levenshtein() {
        assert!((jaro_winkler_similarity("ABC123", "ABC123", 0.1) - 1.0).abs() < 1e-9);
        assert!(jaro_winkler_similarity("ABC123", "ABC124", 0.1) > 0.9);
        assert_eq!(levenshtein_distance("ABC123", "ABC124"), 1);
        assert_eq!(levenshtein_distance("KITTEN", "SITTING"), 3);
    }

    #[test]
    fn cluster_picks_dominant_variant() {
        let obs = vec![
            PlateObservation {
                plate: "ABC123".into(),
                score: 0.91,
                char_scores: vec![0.9; 6],
                area: 1000.0,
            },
            PlateObservation {
                plate: "ABC123".into(),
                score: 0.95,
                char_scores: vec![0.95; 6],
                area: 1200.0,
            },
            PlateObservation {
                plate: "XYZ999".into(),
                score: 0.99,
                char_scores: vec![0.99; 6],
                area: 1200.0,
            },
        ];
        let (plate, score, _, count) = cluster_representative(&obs, 0.85).unwrap();
        assert_eq!(plate, "ABC123");
        assert!((score - 0.95).abs() < 1e-9);
        assert_eq!(count, 2);
    }

    #[test]
    fn known_plate_matching() {
        let known = HashMap::from([
            ("Family Car".to_string(), vec!["ABC123".to_string()]),
            ("Delivery".to_string(), vec!["^DLV[0-9]{3}$".to_string()]),
        ]);
        assert_eq!(
            match_known_plate("ABC124", &known, 1).as_deref(),
            Some("Family Car")
        );
        assert_eq!(match_known_plate("ABC124", &known, 0), None);
        assert_eq!(
            match_known_plate("DLV456", &known, 0).as_deref(),
            Some("Delivery")
        );
    }
}
