//! Audio events from frigate-stream's detections (Python's `AudioActivityManager`).

use std::collections::HashMap;

use serde_json::{Map, Value, json};

use crate::api::auth::random_hex;
use crate::dispatcher::CoreDispatcher;

const DEFAULT_MAX_NOT_HEARD: f64 = 30.0;

struct Heard {
    id: String,
    score: f64,
    last_detection: f64,
}

#[derive(Default)]
pub struct AudioActivity {
    current: HashMap<String, HashMap<String, Heard>>,
}

fn now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

impl AudioActivity {
    fn snapshot(&self) -> Map<String, Value> {
        self.current
            .iter()
            .map(|(cam, labels)| {
                let labels: Map<String, Value> = labels
                    .iter()
                    .map(|(label, h)| {
                        (
                            label.clone(),
                            json!({"id": h.id, "score": h.score, "last_detection": h.last_detection}),
                        )
                    })
                    .collect();
                (cam.clone(), Value::Object(labels))
            })
            .collect()
    }

    fn end(disp: &CoreDispatcher, camera: &str, label: &str, id: &str, at: f64) {
        disp.publish(
            &format!("{camera}/audio/{label}"),
            json!("OFF"),
            false,
            false,
            false,
        );
        disp.publish_bus("event_metadata/manual_event_end", json!([id, at]));
    }

    pub fn update(
        &mut self,
        disp: &CoreDispatcher,
        payload: &Value,
        max_not_heard: impl Fn(&str) -> Option<f64>,
    ) {
        let Some(cams) = payload.as_object() else {
            return;
        };
        let now = now();
        for (camera, activity) in cams {
            let Some(limit) = max_not_heard(camera) else {
                continue;
            };
            let current = self.current.entry(camera.clone()).or_default();
            let mut changed = false;
            let detections = activity
                .get("detections")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            for det in &detections {
                let (Some(label), Some(score)) = (
                    det.get(0).and_then(Value::as_str),
                    det.get(1).and_then(Value::as_f64),
                ) else {
                    continue;
                };
                changed = true;
                if let Some(h) = current.get_mut(label) {
                    h.last_detection = now;
                    h.score = score;
                    continue;
                }
                let id = format!("{now:.6}-{}", random_hex(3));
                disp.publish(
                    &format!("{camera}/audio/{label}"),
                    json!("ON"),
                    false,
                    false,
                    false,
                );
                disp.publish_bus(
                    "event_metadata/manual_event_create",
                    json!([
                        now,
                        camera,
                        label,
                        id,
                        true,
                        score,
                        null,
                        null,
                        "audio",
                        {},
                        null
                    ]),
                );
                current.insert(
                    label.to_string(),
                    Heard {
                        id,
                        score,
                        last_detection: now,
                    },
                );
            }
            let expired: Vec<String> = current
                .iter()
                .filter(|(_, h)| now - h.last_detection > limit)
                .map(|(l, _)| l.clone())
                .collect();
            for label in expired {
                if let Some(h) = current.remove(&label) {
                    changed = true;
                    Self::end(disp, camera, &label, &h.id, now);
                }
            }
            if changed {
                let any = !current.is_empty();
                disp.publish(
                    &format!("{camera}/audio/all"),
                    json!(if any { "ON" } else { "OFF" }),
                    false,
                    false,
                    false,
                );
                self.publish_detections(disp);
            }
        }
    }

    pub fn expire_all(&mut self, disp: &CoreDispatcher, camera: &str) {
        let now = now();
        if let Some(current) = self.current.get_mut(camera) {
            for (label, h) in current.drain() {
                Self::end(disp, camera, &label, &h.id, now);
            }
        }
    }

    fn publish_detections(&self, disp: &CoreDispatcher) {
        let snap = self.snapshot();
        disp.snapshots.write().unwrap().audio_detections = snap.clone();
        disp.publish(
            "audio_detections",
            Value::String(Value::Object(snap).to_string()),
            false,
            false,
            false,
        );
    }
}

pub fn max_not_heard(cfg: &frigate_config::FrigateConfig, camera: &str) -> Option<f64> {
    let cam = cfg.cameras.get(camera)?;
    Some(
        cam.audio
            .extra
            .get("max_not_heard")
            .and_then(Value::as_f64)
            .unwrap_or(DEFAULT_MAX_NOT_HEARD),
    )
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, RwLock};

    use super::*;
    use crate::config::CoreConfig;

    #[test]
    fn audio_detections_start_and_expire_events() {
        let disp = CoreDispatcher::new(Arc::new(RwLock::new(CoreConfig::default())));
        let mut activity = AudioActivity::default();

        activity.update(
            &disp,
            &json!({"front": {"detections": [["bark", 0.8]]}}),
            |_| Some(30.0),
        );
        let id = activity.current["front"]["bark"].id.clone();
        activity.update(
            &disp,
            &json!({"front": {"detections": [["bark", 0.9]]}}),
            |_| Some(30.0),
        );
        assert_eq!(activity.current["front"]["bark"].id, id);
        assert_eq!(activity.current["front"]["bark"].score, 0.9);
        assert!(disp.snapshots.read().unwrap().audio_detections["front"]["bark"].is_object());

        std::thread::sleep(std::time::Duration::from_millis(5));
        activity.update(&disp, &json!({"front": {"detections": []}}), |_| Some(0.0));
        assert!(activity.current["front"].is_empty());

        activity.update(
            &disp,
            &json!({"back": {"detections": [["yell", 0.7]]}}),
            |cam| (cam == "back").then_some(30.0),
        );
        activity.expire_all(&disp, "back");
        assert!(activity.current["back"].is_empty());
        activity.update(
            &disp,
            &json!({"gone": {"detections": [["yell", 0.7]]}}),
            |_| None,
        );
        assert!(!activity.current.contains_key("gone"));
    }
}
