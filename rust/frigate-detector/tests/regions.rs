//! The region and detection reduction cases Frigate's Python tests covered
//! (frigate/test/test_video.py), against the Rust tracker.

use frigate_detector::track::BoxI;
use frigate_detector::track::regions::{
    Detection, RegionGrid, cluster_candidates, cluster_region, reduce_detections, region_from_grid,
};

const FRAME: (usize, usize) = (1000, 2000);
const MIN_REGION: i64 = 160;

fn regions(boxes: &[BoxI]) -> (Vec<Vec<usize>>, Vec<BoxI>) {
    let candidates = cluster_candidates(FRAME, MIN_REGION, boxes);
    let regions = candidates
        .iter()
        .map(|c| cluster_region(FRAME, MIN_REGION, c, boxes))
        .collect();
    (candidates, regions)
}

#[test]
fn nearby_boxes_share_a_cluster() {
    let boxes = [
        [100, 100, 200, 200],
        [202, 150, 252, 200],
        [900, 900, 950, 950],
    ];
    let (candidates, regions) = regions(&boxes);
    assert_eq!(candidates.len(), 2);
    assert_eq!(regions.len(), 2);
}

#[test]
fn every_box_is_in_exactly_one_cluster() {
    let boxes = [
        [100, 100, 200, 200],
        [202, 150, 252, 200],
        [210, 160, 260, 210],
        [900, 900, 950, 950],
        [905, 905, 955, 955],
    ];
    let (candidates, _) = regions(&boxes);
    let mut assigned: Vec<usize> = candidates.into_iter().flatten().collect();
    assigned.sort_unstable();
    assert_eq!(assigned, (0..boxes.len()).collect::<Vec<_>>());
}

#[test]
fn a_small_box_next_to_a_large_one_gets_its_own_cluster() {
    let (candidates, regions) = regions(&[[100, 100, 600, 600], [655, 100, 700, 145]]);
    assert_eq!(candidates.len(), 2);
    assert_eq!(regions.len(), 2);
}

#[test]
fn distant_boxes_are_not_clustered() {
    let (candidates, regions) = regions(&[[100, 100, 200, 200], [305, 305, 415, 415]]);
    assert_eq!(candidates.len(), 2);
    assert!(candidates.iter().all(|c| c.len() == 1));
    assert_eq!(regions.len(), 2);
}

#[test]
fn touching_boxes_are_combined() {
    let (_, regions) = regions(&[[480, 0, 540, 128], [536, 0, 558, 99]]);
    assert_eq!(regions.len(), 1);
}

#[test]
fn smaller_boxes_apart_are_not_combined() {
    let (_, regions) = regions(&[[460, 0, 561, 144], [565, 0, 586, 71]]);
    assert_eq!(regions.len(), 2);
}

#[test]
fn boxes_apart_are_not_combined() {
    let (_, regions) = regions(&[[460, 0, 532, 129], [586, 0, 606, 46]]);
    assert_eq!(regions.len(), 2);
}

fn detection(
    label: &str,
    score: f64,
    bbox: BoxI,
    area: i64,
    ratio: f64,
    region: BoxI,
) -> Detection {
    Detection {
        label: label.to_string(),
        score,
        bbox,
        area,
        ratio,
        region,
    }
}

#[test]
fn an_object_at_a_region_edge_gives_way_to_one_inside_its_region() {
    let kept = detection(
        "car",
        0.81,
        [1209, 73, 1437, 163],
        20520,
        2.53333333,
        [1150, 0, 1500, 200],
    );
    let detections = vec![
        kept.clone(),
        detection(
            "car",
            0.88,
            [1238, 73, 1401, 171],
            15974,
            1.663265306122449,
            [1242, 0, 1602, 360],
        ),
    ];
    assert_eq!(reduce_detections((720, 2560), detections), vec![kept]);
}

#[test]
fn objects_apart_are_not_reduced() {
    let detections = vec![
        detection(
            "car",
            0.81,
            [1209, 73, 1437, 163],
            20520,
            2.53333333,
            [1150, 0, 1500, 200],
        ),
        detection(
            "car",
            0.83203125,
            [1121, 55, 1214, 100],
            4185,
            2.066666666666667,
            [922, 0, 1242, 320],
        ),
        detection(
            "car",
            0.85546875,
            [1414, 97, 1571, 186],
            13973,
            1.7640449438202248,
            [1248, 0, 1568, 320],
        ),
    ];
    assert_eq!(reduce_detections((720, 2560), detections).len(), 3);
}

#[test]
fn overlapping_objects_of_very_different_sizes_are_not_reduced() {
    let detections = vec![
        detection(
            "car",
            0.81,
            [164, 279, 816, 719],
            286880,
            1.48,
            [90, 0, 910, 820],
        ),
        detection(
            "car",
            0.83203125,
            [248, 340, 328, 385],
            3600,
            1.777,
            [0, 0, 460, 460],
        ),
    ];
    assert_eq!(reduce_detections((720, 2560), detections).len(), 2);
}

#[test]
fn vertically_stacked_cars_are_not_reduced() {
    let detections = vec![
        detection(
            "car",
            0.8,
            [954, 312, 1247, 475],
            498512,
            1.48,
            [800, 200, 1400, 600],
        ),
        detection(
            "car",
            0.85,
            [970, 380, 1273, 610],
            698752,
            1.56,
            [800, 200, 1400, 700],
        ),
    ];
    assert_eq!(reduce_detections((720, 1280), detections).len(), 2);
}

fn grid(cell: serde_json::Value) -> RegionGrid {
    serde_json::from_value(serde_json::json!([[], [], [], [{}, {}, {}, {}, {}, cell]])).unwrap()
}

#[test]
fn a_region_within_the_usual_sizes_stays_at_the_minimum() {
    let grid = grid(serde_json::json!({"sizes": [0.25], "mean": 0.26, "std_dev": 0.01}));
    let region = region_from_grid((720, 1280), [450, 450, 550, 550], 320, &grid);
    assert_eq!(region[2] - region[0], 320);
}

#[test]
fn a_region_outside_the_usual_sizes_is_enlarged() {
    let grid = grid(serde_json::json!({"sizes": [0.5], "mean": 0.5, "std_dev": 0.1}));
    let region = region_from_grid((720, 1280), [450, 450, 550, 550], 320, &grid);
    assert!(region[2] - region[0] > 320);
}
