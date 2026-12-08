//! A camera tracked end to end through the host: frames announced on a Unix
//! socket from shared memory files, results pushed over ZeroMQ, PTZ metrics
//! and stats shared through files, as Frigate and the stream server do it.

mod common;

use std::collections::HashMap;
use std::io::{Read, Write};
use std::os::unix::net::UnixListener;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use common::{FakeDetector, GroundTruth, frame_time, scenario, synth_frame};
use frigate_detector::host::{Command, DetectorFactory, Host, PTZ_SIZE, write_stats};
use frigate_detector::track::BoxI;
use frigate_detector::track::camera::{RegionDetection, RegionDetector};
use serde_json::{Value, json};

const FRAMES: usize = 60;

fn key(frame: &[u8]) -> u64 {
    frame[..8192].iter().fold(0xCBF29CE484222325u64, |h, &b| {
        (h ^ b as u64).wrapping_mul(0x100000001B3)
    })
}

/// The stand in detector, told which frame it looks at by its pixels.
struct Lookup {
    truths: Arc<HashMap<u64, Vec<GroundTruth>>>,
    inner: FakeDetector,
}

impl RegionDetector for Lookup {
    fn detect(&mut self, frame: &[u8], region: BoxI) -> Vec<RegionDetection> {
        self.inner.truth = self.truths[&key(frame)].clone();
        self.inner.detect(frame, region)
    }
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("frigate-host-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn a_camera_is_tracked_through_the_host() {
    let dir = temp_dir("single");
    let fixture = scenario("default");
    let raw: Value = serde_json::from_str(
        &std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/tracker/scenario-default.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let spec = &fixture.spec;

    let mut truths = HashMap::new();

    for t in 0..FRAMES {
        let frame = synth_frame(spec, t);
        truths.insert(key(&frame), spec.frames[t].clone());
        std::fs::write(dir.join(format!("cam_frame{t}")), frame).unwrap();
    }

    let mut ptz = vec![0u8; PTZ_SIZE];
    ptz[48] = 1;
    std::fs::write(dir.join("ptz_cam"), &ptz).unwrap();

    let socket_path = dir.join("frames_cam.sock");
    let listener = UnixListener::bind(&socket_path).unwrap();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();

        for t in 0..FRAMES {
            let mut message = (t as u32).to_le_bytes().to_vec();
            message.extend_from_slice(&frame_time(t).to_le_bytes());
            stream.write_all(&message).unwrap();
            let mut ack = [0u8; 1];
            stream.read_exact(&mut ack).unwrap();
        }

        stream
    });

    let endpoint = format!("ipc://{}", dir.join("objects").display());
    let context = zmq::Context::new();
    let pull = context.socket(zmq::PULL).unwrap();
    pull.bind(&endpoint).unwrap();
    pull.set_rcvtimeo(10_000).unwrap();

    let truths = Arc::new(truths);
    let factory: DetectorFactory = Arc::new(move |_| {
        Box::new(Lookup {
            truths: truths.clone(),
            inner: FakeDetector { truth: Vec::new() },
        })
    });
    let mut host = Host::single(factory, &endpoint, &dir);
    let command: Command = serde_json::from_value(json!({
        "command": "camera",
        "name": "cam",
        "config": raw["config"],
        "region_grid": raw["spec"]["grid"],
        "frame_socket": socket_path,
        "ptz_path": dir.join("ptz_cam"),
        "labelmap": {"0": "person"},
    }))
    .unwrap();
    host.handle(command).unwrap();

    for (t, expected) in fixture.results.iter().take(FRAMES).enumerate() {
        let message = pull.recv_bytes(0).expect("results for every frame");
        let item: Value = serde_json::from_slice(&message).unwrap();
        assert_eq!(item[0], "cam");
        assert_eq!(item[1], format!("cam_frame{t}"));
        assert_eq!(item[2], expected.frame_time);

        let mut got: Vec<(String, Value)> = item[3]
            .as_object()
            .unwrap()
            .values()
            .map(|o| (o["label"].as_str().unwrap().to_string(), o["box"].clone()))
            .collect();
        let mut want: Vec<(String, Value)> = expected
            .objects
            .iter()
            .map(|o| (o["label"].as_str().unwrap().to_string(), o["box"].clone()))
            .collect();
        got.sort_by_key(|o| o.1.to_string());
        want.sort_by_key(|o| o.1.to_string());
        assert_eq!(got, want, "frame {t}");
        assert_eq!(item[4], json!(expected.motion_boxes), "frame {t}");
    }

    let _stream = server.join().unwrap();

    // the tracker told the autotracker which frame it is at
    let ptz = std::fs::read(dir.join("ptz_cam")).unwrap();
    assert_eq!(
        f64::from_le_bytes(ptz[16..24].try_into().unwrap()),
        frame_time(FRAMES - 1)
    );

    // and keeps its stats
    let deadline = Instant::now() + Duration::from_secs(5);

    loop {
        let stats = host.stats.lock().unwrap().get("cam").cloned();

        if let Some(s) = stats
            && s.process_fps > 0.0
        {
            assert_eq!(s.detection_frame, frame_time(FRAMES - 1));
            assert!(s.detection_fps > 0.0);
            break;
        }

        assert!(Instant::now() < deadline, "no stats");
        std::thread::sleep(Duration::from_millis(50));
    }

    let path = dir.join("stats.json");
    write_stats(&path, &host.stats.lock().unwrap()).unwrap();
    let written: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert_eq!(written["pid"], std::process::id());
    assert!(written["cameras"]["cam"]["process_fps"].as_f64().unwrap() > 0.0);

    host.handle(
        serde_json::from_value(json!({"command": "remove_camera", "name": "cam"})).unwrap(),
    )
    .unwrap();
    assert!(host.cameras().is_empty());
    assert!(host.stats.lock().unwrap().is_empty());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn multi_runner_host_routes_and_switches_camera_runners() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let dir = temp_dir("multi");
    let fixture = scenario("default");
    let raw: Value = serde_json::from_str(
        &std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/tracker/scenario-default.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let spec = &fixture.spec;

    for t in 0..4 {
        let frame = synth_frame(spec, t);
        std::fs::write(dir.join(format!("cam_frame{t}")), frame).unwrap();
    }

    let socket_path = dir.join("frames_cam.sock");
    let listener = UnixListener::bind(&socket_path).unwrap();

    let endpoint = format!("ipc://{}", dir.join("objects").display());
    let context = zmq::Context::new();
    let pull = context.socket(zmq::PULL).unwrap();
    pull.bind(&endpoint).unwrap();
    pull.set_rcvtimeo(10_000).unwrap();

    struct CountingDetector {
        label: &'static str,
        calls: Arc<AtomicUsize>,
    }

    impl RegionDetector for CountingDetector {
        fn detect(&mut self, _frame: &[u8], _region: BoxI) -> Vec<RegionDetection> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            vec![RegionDetection {
                label: self.label.to_string(),
                score: 0.9,
                bbox: [0.1, 0.1, 0.5, 0.5],
            }]
        }
    }

    let calls_a = Arc::new(AtomicUsize::new(0));
    let calls_b = Arc::new(AtomicUsize::new(0));
    let calls_a_clone = calls_a.clone();
    let calls_b_clone = calls_b.clone();

    let mut factories: HashMap<String, DetectorFactory> = HashMap::new();
    factories.insert(
        "runner_a".to_string(),
        Arc::new(move |_| {
            Box::new(CountingDetector {
                label: "person",
                calls: calls_a_clone.clone(),
            })
        }),
    );
    factories.insert(
        "runner_b".to_string(),
        Arc::new(move |_| {
            Box::new(CountingDetector {
                label: "car",
                calls: calls_b_clone.clone(),
            })
        }),
    );

    let mut host = Host::new(factories, &endpoint, &dir);

    // Empty or unknown runner fails when multiple runners exist.
    let missing_runner: Command = serde_json::from_value(json!({
        "command": "camera",
        "name": "cam",
        "config": raw["config"],
        "region_grid": raw["spec"]["grid"],
        "frame_socket": socket_path,
        "labelmap": {"0": "person"},
    }))
    .unwrap();
    assert!(host.handle(missing_runner).is_err());

    let unknown_runner: Command = serde_json::from_value(json!({
        "command": "camera",
        "name": "cam",
        "runner": "nope",
        "config": raw["config"],
        "region_grid": raw["spec"]["grid"],
        "frame_socket": socket_path,
        "labelmap": {"0": "person"},
    }))
    .unwrap();
    assert!(host.handle(unknown_runner).is_err());

    // Assign camera to runner_a.
    let assign_a: Command = serde_json::from_value(json!({
        "command": "camera",
        "name": "cam",
        "runner": "runner_a",
        "config": raw["config"],
        "region_grid": raw["spec"]["grid"],
        "frame_socket": socket_path,
        "labelmap": {"0": "person"},
    }))
    .unwrap();
    host.handle(assign_a).unwrap();

    let (mut stream, _) = listener.accept().unwrap();

    // Feed two frames (frame 0 initializes motion baseline, frame 1 has motion).
    for t in 0..2 {
        let mut msg = (t as u32).to_le_bytes().to_vec();
        msg.extend_from_slice(&frame_time(t).to_le_bytes());
        stream.write_all(&msg).unwrap();
        let mut ack = [0u8; 1];
        stream.read_exact(&mut ack).unwrap();
        let _ = pull.recv_bytes(0).unwrap();
    }
    assert!(calls_a.load(Ordering::Relaxed) > 0);
    assert_eq!(calls_b.load(Ordering::Relaxed), 0);

    // Switch the camera to runner_b while running.
    let assign_b: Command = serde_json::from_value(json!({
        "command": "camera",
        "name": "cam",
        "runner": "runner_b",
        "config": raw["config"],
        "region_grid": raw["spec"]["grid"],
        "frame_socket": socket_path,
        "labelmap": {"0": "car"},
    }))
    .unwrap();
    host.handle(assign_b).unwrap();

    // Give the worker a moment to observe the update on its next loop turn.
    std::thread::sleep(Duration::from_millis(250));

    for t in 2..4 {
        let mut msg = (t as u32).to_le_bytes().to_vec();
        msg.extend_from_slice(&frame_time(t).to_le_bytes());
        stream.write_all(&msg).unwrap();
        let mut ack = [0u8; 1];
        stream.read_exact(&mut ack).unwrap();
        let _ = pull.recv_bytes(0).unwrap();
    }
    assert!(calls_b.load(Ordering::Relaxed) > 0);

    host.shutdown();
    std::fs::remove_dir_all(dir).unwrap();
}
