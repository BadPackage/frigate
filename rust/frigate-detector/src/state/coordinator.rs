//! StateRegistry (shared with EnrichmentServer RPC and camera threads) and
//! StateCoordinator (dedicated thread owning ZMQ proxy_pub/proxy_sub/comms_req,
//! CameraActivityManager, and event_metadata/* handling).

use std::collections::{BTreeMap, HashMap};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use base64::Engine as _;
use serde_json::{Value, json};

use super::activity::CameraActivityManager;
use super::camera_state::{CameraState, CameraStateOutputs};
use super::config::{CameraStateConfig, DrawOptions};
use super::ptz_math::{PtzAction, PtzRuntimeStatus};
use crate::track::BoxI;
use crate::track::image::Image;
use crate::{info, warning};

pub const DEFAULT_PROXY_PUB: &str = "ipc:///tmp/cache/proxy_pub";
pub const DEFAULT_PROXY_SUB: &str = "ipc:///tmp/cache/proxy_sub";
pub const DEFAULT_COMMS_ENDPOINT: &str = "ipc:///tmp/cache/comms";

#[derive(Debug, Clone)]
pub struct StateIpcEndpoints {
    pub proxy_pub: String,
    pub proxy_sub: String,
    pub comms: String,
}

impl Default for StateIpcEndpoints {
    fn default() -> Self {
        Self {
            proxy_pub: DEFAULT_PROXY_PUB.to_string(),
            proxy_sub: DEFAULT_PROXY_SUB.to_string(),
            comms: DEFAULT_COMMS_ENDPOINT.to_string(),
        }
    }
}

/// Shared camera state map accessed by camera worker threads, the
/// StateCoordinator (for `event/finalized` and `event_metadata/*`), and
/// `EnrichmentServer` RPC handlers (for `/latest.jpg`, ongoing snapshots, etc.).
#[derive(Default)]
pub struct StateRegistry {
    cameras: RwLock<HashMap<String, Arc<Mutex<CameraState>>>>,
}

impl StateRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&self, name: String, state: Arc<Mutex<CameraState>>) {
        self.cameras.write().unwrap().insert(name, state);
    }

    pub fn get(&self, name: &str) -> Option<Arc<Mutex<CameraState>>> {
        self.cameras.read().unwrap().get(name).cloned()
    }

    pub fn remove(&self, name: &str) -> Option<Arc<Mutex<CameraState>>> {
        self.cameras.write().unwrap().remove(name)
    }

    pub fn all(&self) -> Vec<(String, Arc<Mutex<CameraState>>)> {
        self.cameras
            .read()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    }

    pub fn current_frame(&self, camera: &str, draw_options: &DrawOptions) -> Option<(Image, f64)> {
        let state = self.get(camera)?;
        let guard = state.lock().unwrap();
        let img = guard.get_current_frame(draw_options);
        Some((img, guard.current_frame_time))
    }

    pub fn current_frame_time(&self, camera: &str) -> f64 {
        let Some(state) = self.get(camera) else {
            return 0.0;
        };
        state.lock().unwrap().current_frame_time
    }

    #[allow(clippy::too_many_arguments)]
    pub fn event_snapshot(
        &self,
        event_id: &str,
        ext: &str,
        timestamp: Option<bool>,
        bounding_box: Option<bool>,
        crop: Option<bool>,
        height: Option<u32>,
        quality: Option<u8>,
    ) -> Option<(String, Vec<u8>, f64)> {
        for (cam_name, state) in self.all() {
            let guard = state.lock().unwrap();
            if let Some(obj) = guard.tracked_objects.get(event_id) {
                let ts = timestamp.unwrap_or(guard.config.snapshots.timestamp);
                let bb = bounding_box.unwrap_or(guard.config.snapshots.bounding_box);
                let cr = crop.unwrap_or(guard.config.snapshots.crop);
                let h = height.or(guard.config.snapshots.height);
                let q = quality.or(Some(guard.config.snapshots.quality));
                if let Some((bytes, ft)) = guard.get_object_img_bytes(obj, ext, ts, bb, cr, h, q) {
                    return Some((cam_name, bytes, ft));
                }
            }
        }
        None
    }

    pub fn event_thumbnail(&self, event_id: &str, ext: &str) -> Option<(String, Vec<u8>)> {
        for (cam_name, state) in self.all() {
            let guard = state.lock().unwrap();
            if let Some(obj) = guard.tracked_objects.get(event_id)
                && let Some(bytes) = guard.get_object_thumbnail(obj, ext)
            {
                return Some((cam_name, bytes));
            }
        }
        None
    }

    pub fn event_clean_webp(&self, event_id: &str) -> Option<(String, Vec<u8>)> {
        for (cam_name, state) in self.all() {
            let guard = state.lock().unwrap();
            if let Some(obj) = guard.tracked_objects.get(event_id)
                && let Some(bytes) = guard.get_object_clean_webp(obj)
            {
                return Some((cam_name, bytes));
            }
        }
        None
    }

    pub fn has_tracked_object(&self, event_id: &str) -> Option<String> {
        for (cam_name, state) in self.all() {
            let guard = state.lock().unwrap();
            if guard.tracked_objects.contains_key(event_id) {
                return Some(cam_name);
            }
        }
        None
    }

    pub fn live_objects(&self, camera: &str) -> Option<(f64, Vec<Value>)> {
        let state = self.get(camera)?;
        let guard = state.lock().unwrap();
        let ft = guard.current_frame_time;
        let objs = guard
            .tracked_objects
            .values()
            .filter(|o| !o.false_positive && o.frame_time == ft)
            .map(|o| o.to_json_value())
            .collect();
        Some((ft, objs))
    }

    pub fn update_sub_label(&self, event_id: &str, sub_label: Option<String>, score: Option<f64>) {
        for (_, state) in self.all() {
            let mut guard = state.lock().unwrap();
            if let Some(obj) = guard.tracked_objects.get_mut(event_id) {
                obj.set_sub_label(sub_label, score);
                return;
            }
        }
    }

    pub fn update_attribute(
        &self,
        event_id: &str,
        field_name: &str,
        field_value: Value,
        score: Option<f64>,
    ) {
        for (_, state) in self.all() {
            let mut guard = state.lock().unwrap();
            if let Some(obj) = guard.tracked_objects.get_mut(event_id) {
                obj.set_attribute(field_name, field_value, score);
                return;
            }
        }
    }
}

/// Messages sent from camera worker threads / Host to the StateCoordinator thread.
pub enum CoordinatorMsg {
    CameraConfig {
        name: String,
        config: Box<CameraStateConfig>,
    },
    CameraRemoved {
        name: String,
    },
    FrameOutputs {
        camera: String,
        frame_name: String,
        frame_time: f64,
        motion_boxes: Vec<BoxI>,
        regions: Vec<BoxI>,
        outputs: CameraStateOutputs,
        ptz_actions: Vec<PtzAction>,
    },
    ForceEnded {
        camera: String,
        outputs: CameraStateOutputs,
        ptz_actions: Vec<PtzAction>,
    },
    Stop,
}

pub struct StateCoordinatorHandle {
    tx: SyncSender<CoordinatorMsg>,
    pub registry: Arc<StateRegistry>,
    thread: Option<JoinHandle<()>>,
}

impl StateCoordinatorHandle {
    pub fn spawn(
        endpoints: StateIpcEndpoints,
        registry: Arc<StateRegistry>,
    ) -> Result<Self, String> {
        let (tx, rx) = mpsc::sync_channel::<CoordinatorMsg>(512);
        let reg_clone = registry.clone();
        let thread = thread::Builder::new()
            .name("state_coordinator".to_string())
            .spawn(move || run_coordinator(endpoints, reg_clone, rx))
            .map_err(|e| format!("failed spawning state_coordinator: {e}"))?;
        Ok(Self {
            tx,
            registry,
            thread: Some(thread),
        })
    }

    pub fn send(&self, msg: CoordinatorMsg) {
        let _ = self.tx.try_send(msg);
    }

    pub fn send_blocking(&self, msg: CoordinatorMsg) {
        let _ = self.tx.send(msg);
    }

    pub fn stop(&mut self) {
        let _ = self.tx.send(CoordinatorMsg::Stop);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for StateCoordinatorHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

struct StateIpc {
    proxy_pub: zmq::Socket,
    proxy_sub: zmq::Socket,
    comms_req: zmq::Socket,
    comms_endpoint: String,
    ctx: zmq::Context,
}

impl StateIpc {
    fn connect(endpoints: &StateIpcEndpoints) -> Result<Self, String> {
        let ctx = zmq::Context::new();

        let proxy_pub = ctx
            .socket(zmq::PUB)
            .map_err(|e| format!("state proxy_pub socket: {e}"))?;
        let _ = proxy_pub.set_linger(0);
        proxy_pub
            .connect(&endpoints.proxy_pub)
            .map_err(|e| format!("state proxy_pub connect {}: {e}", endpoints.proxy_pub))?;

        let proxy_sub = ctx
            .socket(zmq::SUB)
            .map_err(|e| format!("state proxy_sub socket: {e}"))?;
        let _ = proxy_sub.set_linger(0);
        proxy_sub
            .connect(&endpoints.proxy_sub)
            .map_err(|e| format!("state proxy_sub connect {}: {e}", endpoints.proxy_sub))?;
        for prefix in ["event/finalized", "event_metadata/"] {
            proxy_sub
                .set_subscribe(prefix.as_bytes())
                .map_err(|e| format!("state proxy_sub subscribe {prefix}: {e}"))?;
        }

        let comms_req = Self::make_req(&ctx, &endpoints.comms)?;

        Ok(Self {
            proxy_pub,
            proxy_sub,
            comms_req,
            comms_endpoint: endpoints.comms.clone(),
            ctx,
        })
    }

    fn make_req(ctx: &zmq::Context, endpoint: &str) -> Result<zmq::Socket, String> {
        let req = ctx
            .socket(zmq::REQ)
            .map_err(|e| format!("state comms_req socket: {e}"))?;
        let _ = req.set_linger(0);
        let _ = req.set_rcvtimeo(5000);
        let _ = req.set_sndtimeo(5000);
        req.connect(endpoint)
            .map_err(|e| format!("state comms_req connect {endpoint}: {e}"))?;
        Ok(req)
    }

    fn publish_proxy(&self, topic: &str, payload: &Value) {
        if let Ok(json_str) = serde_json::to_string(payload) {
            let msg = format!("{topic} {json_str}");
            let _ = self.proxy_pub.send(&msg, zmq::DONTWAIT);
        }
    }

    fn send_comms(&mut self, topic: &str, payload: &Value) {
        let Ok(body) = serde_json::to_string(&json!([topic, payload])) else {
            return;
        };
        if self.comms_req.send(&body, 0).is_err() || self.comms_req.recv_bytes(0).is_err() {
            // Reconnect REQ socket on timeout/error to keep REQ/REP state machine valid
            if let Ok(fresh) = Self::make_req(&self.ctx, &self.comms_endpoint) {
                self.comms_req = fresh;
            }
        }
    }

    fn poll_sub(&self) -> Option<(String, Value)> {
        let raw = self.proxy_sub.recv_string(zmq::DONTWAIT).ok()?.ok()?;
        let (topic, body) = raw.split_once(' ')?;
        let val: Value = serde_json::from_str(body).ok()?;
        Some((topic.to_string(), val))
    }
}

fn run_coordinator(
    endpoints: StateIpcEndpoints,
    registry: Arc<StateRegistry>,
    rx: Receiver<CoordinatorMsg>,
) {
    let mut ipc = match StateIpc::connect(&endpoints) {
        Ok(ipc) => ipc,
        Err(e) => {
            warning!("StateCoordinator IPC init failed: {e}");
            return;
        }
    };

    let mut activity_mgr = CameraActivityManager::new();
    let mut last_activity_per_camera: BTreeMap<String, Value> = BTreeMap::new();
    let mut ongoing_manual_events: HashMap<String, String> = HashMap::new();

    info!("StateCoordinator started");

    loop {
        let mut did_work = false;

        // 1. Drain camera worker messages
        while let Ok(msg) = rx.try_recv() {
            did_work = true;
            match msg {
                CoordinatorMsg::Stop => {
                    info!("StateCoordinator exiting");
                    return;
                }
                CoordinatorMsg::CameraConfig { name, config } => {
                    activity_mgr.upsert_camera(&name, &config);
                }
                CoordinatorMsg::CameraRemoved { name } => {
                    activity_mgr.remove_camera(&name);
                    last_activity_per_camera.remove(&name);
                    let snapshot = Value::Object(
                        last_activity_per_camera
                            .iter()
                            .map(|(k, v)| (k.clone(), v.clone()))
                            .collect(),
                    );
                    ipc.send_comms("update_camera_activity_snapshot", &snapshot);
                }
                CoordinatorMsg::FrameOutputs {
                    camera,
                    frame_name,
                    frame_time,
                    motion_boxes,
                    regions,
                    outputs,
                    ptz_actions,
                } => {
                    dispatch_outputs(
                        &mut ipc,
                        &mut activity_mgr,
                        &mut last_activity_per_camera,
                        &camera,
                        Some((&frame_name, frame_time, &motion_boxes, &regions)),
                        outputs,
                        ptz_actions,
                    );
                }
                CoordinatorMsg::ForceEnded {
                    camera,
                    outputs,
                    ptz_actions,
                } => {
                    dispatch_outputs(
                        &mut ipc,
                        &mut activity_mgr,
                        &mut last_activity_per_camera,
                        &camera,
                        None,
                        outputs,
                        ptz_actions,
                    );
                }
            }
        }

        // 2. Drain inbound ZMQ proxy_sub (`event/finalized` and `event_metadata/*`)
        while let Some((topic, payload)) = ipc.poll_sub() {
            did_work = true;
            if topic == "event/finalized" {
                if let Some(arr) = payload.as_array()
                    && arr.len() >= 2
                    && let (Some(event_id), Some(camera)) = (arr[0].as_str(), arr[1].as_str())
                    && let Some(state) = registry.get(camera)
                {
                    state.lock().unwrap().finished(event_id);
                }
            } else if let Some(sub_topic) = topic.strip_prefix("event_metadata/") {
                handle_event_metadata(
                    sub_topic,
                    &payload,
                    &registry,
                    &mut ipc,
                    &mut ongoing_manual_events,
                );
            }
        }

        if !did_work {
            thread::sleep(Duration::from_millis(2));
        }
    }
}

fn dispatch_outputs(
    ipc: &mut StateIpc,
    activity_mgr: &mut CameraActivityManager,
    last_activity: &mut BTreeMap<String, Value>,
    camera: &str,
    video_frame: Option<(&str, f64, &[BoxI], &[BoxI])>,
    outputs: CameraStateOutputs,
    ptz_actions: Vec<PtzAction>,
) {
    // 1. ZMQ proxy_pub: event/update
    for evt in &outputs.event_updates {
        ipc.publish_proxy(
            "event/update",
            &json!([
                "tracked_object",
                evt.state,
                evt.camera,
                evt.frame_name,
                evt.obj_json,
                evt.frame_time,
            ]),
        );
    }

    // 2. ZMQ proxy_pub: detection/video
    if let Some((frame_name, frame_time, motion_boxes, regions)) = video_frame {
        ipc.publish_proxy(
            "detection/video",
            &json!([
                camera,
                frame_name,
                frame_time,
                outputs.detection_video_objects,
                motion_boxes,
                regions,
            ]),
        );
    }

    // 3. Batched Dispatcher publishes (MQTT + WS)
    let mut batch: Vec<Value> = Vec::new();

    for ev in &outputs.mqtt_events {
        if let Ok(payload_str) = serde_json::to_string(&json!({
            "before": ev.before,
            "after": ev.after,
            "type": ev.event_type,
        })) {
            batch.push(json!({
                "topic": "events",
                "payload": payload_str,
                "retain": false,
                "binary": false,
            }));
        }
    }

    for snap in &outputs.mqtt_snapshots {
        let b64 = base64::engine::general_purpose::STANDARD.encode(&snap.jpg_bytes);
        batch.push(json!({
            "topic": snap.topic,
            "payload": b64,
            "retain": true,
            "binary": true,
        }));
    }

    if let Some(motion_state) = outputs.mqtt_motion {
        batch.push(json!({
            "topic": format!("{camera}/motion"),
            "payload": motion_state,
            "retain": false,
            "binary": false,
        }));
    }

    // 4. CameraActivityManager diffing (per-camera & per-zone object counts)
    let activity_changed = last_activity.get(camera) != Some(&outputs.camera_activity);
    if activity_changed {
        last_activity.insert(camera.to_string(), outputs.camera_activity);
        let count_publishes = activity_mgr.update_activity(last_activity.clone());
        for (topic, count) in count_publishes {
            batch.push(json!({
                "topic": topic,
                "payload": count,
                "retain": false,
                "binary": false,
            }));
        }
    }

    if !batch.is_empty() {
        ipc.send_comms("publish_dispatcher_batch", &Value::Array(batch));
    }

    if activity_changed {
        let snapshot = Value::Object(
            last_activity
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
        );
        ipc.send_comms("update_camera_activity_snapshot", &snapshot);
    }

    // 5. PTZ autotrack actions to Python Onvif executor
    if !ptz_actions.is_empty() {
        ipc.send_comms(
            "ptz_autotrack_actions",
            &json!({
                "camera": camera,
                "actions": ptz_actions,
            }),
        );
    }
}

fn handle_event_metadata(
    sub_topic: &str,
    payload: &Value,
    registry: &StateRegistry,
    ipc: &mut StateIpc,
    ongoing_manual_events: &mut HashMap<String, String>,
) {
    let Some(arr) = payload.as_array() else {
        return;
    };

    match sub_topic {
        "sub_label" => {
            if arr.len() >= 3
                && let Some(event_id) = arr[0].as_str()
            {
                let sub_label = arr[1].as_str().map(ToString::to_string);
                let score = arr[2].as_f64();
                registry.update_sub_label(event_id, sub_label, score);
            }
        }
        "attribute" => {
            if arr.len() >= 4
                && let (Some(event_id), Some(field_name)) = (arr[0].as_str(), arr[1].as_str())
            {
                let field_value = arr[2].clone();
                let score = arr[3].as_f64();
                registry.update_attribute(event_id, field_name, field_value, score);
            }
        }
        "save_lpr_snapshot" => {
            if arr.len() >= 3
                && let (Some(b64), Some(event_id), Some(camera)) =
                    (arr[0].as_str(), arr[1].as_str(), arr[2].as_str())
                && let Some(state) = registry.get(camera)
                && let Ok(bytes) = base64::engine::general_purpose::STANDARD.decode(b64)
                && let Ok(dyn_img) = image::load_from_memory(&bytes)
            {
                let rgb = dyn_img.to_rgb8();
                let w = rgb.width() as usize;
                let h = rgb.height() as usize;
                let mut bgr_data = vec![0u8; w * h * 3];
                for (src, dst) in rgb
                    .as_raw()
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .zip(bgr_data.as_chunks_mut::<3>().0.iter_mut())
                {
                    dst[0] = src[2];
                    dst[1] = src[1];
                    dst[2] = src[0];
                }
                let bgr = Image::from_data(w, h, 3, bgr_data);
                state
                    .lock()
                    .unwrap()
                    .save_manual_event_image(Some(&bgr), event_id);
            }
        }
        "manual_event_create" => {
            if arr.len() < 11 {
                return;
            }
            let Some(frame_time) = arr[0].as_f64() else {
                return;
            };
            let Some(camera_name) = arr[1].as_str() else {
                return;
            };
            let Some(label) = arr[2].as_str() else {
                return;
            };
            let Some(event_id) = arr[3].as_str() else {
                return;
            };
            let include_recording = arr[4].as_bool().unwrap_or(false);
            let score = arr[5].clone();
            let sub_label = arr[6].clone();
            let duration = arr[7].as_f64();
            let source_type = arr[8].as_str().unwrap_or("api");
            let draw = arr[9].clone();
            let pre_capture = arr[10].as_f64();

            let Some(state) = registry.get(camera_name) else {
                return;
            };
            let (record_enabled, default_pre_capture) = {
                let guard = state.lock().unwrap();
                guard.save_manual_event_image(None, event_id);
                (
                    guard.config.record_enabled,
                    guard.config.record_event_pre_capture,
                )
            };

            let end_time = duration.map(|d| frame_time + d);
            let start_time = frame_time - pre_capture.unwrap_or(default_pre_capture);

            ipc.publish_proxy(
                "event/update",
                &json!([
                    "api",
                    "start",
                    camera_name,
                    "",
                    {
                        "id": event_id,
                        "label": label,
                        "sub_label": sub_label,
                        "score": score,
                        "camera": camera_name,
                        "start_time": start_time,
                        "end_time": end_time,
                        "has_clip": record_enabled && include_recording,
                        "has_snapshot": true,
                        "snapshot_clean": true,
                        "snapshot_frame_time": frame_time,
                        "type": source_type,
                        "draw": draw,
                    },
                    null,
                ]),
            );

            if source_type == "api" {
                ongoing_manual_events.insert(event_id.to_string(), camera_name.to_string());
                let state_str = if end_time.is_some() {
                    "complete"
                } else {
                    "start"
                };
                ipc.publish_proxy(
                    "detection/api",
                    &json!([
                        camera_name,
                        frame_time,
                        {
                            "state": state_str,
                            "label": label,
                            "sub_label": sub_label,
                            "event_id": event_id,
                            "end_time": end_time,
                        },
                    ]),
                );
            }
        }
        "lpr_event_create" => {
            if arr.len() < 8 {
                return;
            }
            let Some(frame_time) = arr[0].as_f64() else {
                return;
            };
            let Some(camera_name) = arr[1].as_str() else {
                return;
            };
            let Some(label) = arr[2].as_str() else {
                return;
            };
            let Some(event_id) = arr[3].as_str() else {
                return;
            };
            let include_recording = arr[4].as_bool().unwrap_or(false);
            let score = arr[5].clone();
            let sub_label = arr[6].clone();
            let plate = arr[7].clone();

            let Some(state) = registry.get(camera_name) else {
                return;
            };
            let (record_enabled, default_pre_capture) = {
                let guard = state.lock().unwrap();
                (
                    guard.config.record_enabled,
                    guard.config.record_event_pre_capture,
                )
            };

            ipc.publish_proxy(
                "event/update",
                &json!([
                    "api",
                    "start",
                    camera_name,
                    "",
                    {
                        "id": event_id,
                        "label": label,
                        "sub_label": sub_label,
                        "score": score,
                        "camera": camera_name,
                        "start_time": frame_time - default_pre_capture,
                        "end_time": null,
                        "has_clip": record_enabled && include_recording,
                        "has_snapshot": true,
                        "snapshot_clean": true,
                        "type": "api",
                        "recognized_license_plate": plate,
                        "recognized_license_plate_score": score,
                    },
                    null,
                ]),
            );

            ongoing_manual_events.insert(event_id.to_string(), camera_name.to_string());
            ipc.publish_proxy(
                "detection/lpr",
                &json!([
                    camera_name,
                    frame_time,
                    {
                        "state": "start",
                        "label": label,
                        "sub_label": sub_label,
                        "event_id": event_id,
                        "end_time": null,
                    },
                ]),
            );
        }
        "manual_event_end" => {
            if arr.len() < 2 {
                return;
            }
            let Some(event_id) = arr[0].as_str() else {
                return;
            };
            let end_time = arr[1].clone();

            ipc.publish_proxy(
                "event/update",
                &json!([
                    "api",
                    "end",
                    null,
                    "",
                    {"id": event_id, "end_time": end_time},
                    null,
                ]),
            );

            if let Some(cam) = ongoing_manual_events.remove(event_id) {
                ipc.publish_proxy(
                    "detection/api",
                    &json!([
                        cam,
                        end_time,
                        {
                            "state": "end",
                            "event_id": event_id,
                            "end_time": end_time,
                        },
                    ]),
                );
            }
        }
        _ => {}
    }
}

/// Runtime PTZ update sent from Python `PtzAutoTracker` when ONVIF setup,
/// calibration, or movement weight regression updates.
#[derive(Debug, Clone, serde::Deserialize, serde::Serialize)]
pub struct PtzRuntimeUpdate {
    pub name: String,
    pub status: PtzRuntimeStatus,
    #[serde(default)]
    pub clear_tracking: bool,
}
