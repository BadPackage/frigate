//! Native semantic search and face recognition RPC round trips.

use std::io::Cursor;

use serde_json::json;

use super::*;
use crate::enrichment::server::EnrichmentServer;

#[test]
fn semantic_and_face_rpc_round_trip() {
    use std::time::{Duration, Instant};

    use image::{ImageFormat, Rgb, RgbImage};

    let (dir, sock) = temp_socket("native-ops");
    let shm_dir = dir.join("shm");
    let face_dir = dir.join("faces");
    std::fs::create_dir_all(&shm_dir).unwrap();
    std::fs::create_dir_all(face_dir.join("alice")).unwrap();

    let tok_path = dir.join("tokenizer.json");
    std::fs::write(
        &tok_path,
        serde_json::to_string(&json!({
            "version": "1.0",
            "truncation": null,
            "padding": {
                "strategy": {"Fixed": 8},
                "direction": "Right",
                "pad_to_multiple_of": null,
                "pad_id": 0,
                "pad_type_id": 0,
                "pad_token": "[PAD]"
            },
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {"[UNK]": 1, "hello": 2, "world": 3, "[PAD]": 0},
                "unk_token": "[UNK]"
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let cfg_path = dir.join("preprocessor_config.json");
    std::fs::write(
        &cfg_path,
        serde_json::to_string(&json!({
            "interpolation": "bicubic",
            "mean": [0.48145466, 0.4578275, 0.40821073],
            "resize_mode": "shortest",
            "size": 224,
            "std": [0.26862954, 0.26130258, 0.27577711]
        }))
        .unwrap(),
    )
    .unwrap();

    // Create a textured PNG for both semantic vision and face library/recognition.
    let mut img = RgbImage::new(160, 160);
    for y in 0..160u32 {
        for x in 0..160u32 {
            let c = if ((x / 4) + (y / 4)) % 2 == 0 {
                220u8
            } else {
                40u8
            };
            img.put_pixel(x, y, Rgb([c, c, c]));
        }
    }
    let alice_img_path = face_dir.join("alice/face1.png");
    img.save(&alice_img_path).unwrap();
    let mut png_bytes = Cursor::new(Vec::new());
    img.write_to(&mut png_bytes, ImageFormat::Png).unwrap();
    let png_bytes = png_bytes.into_inner();

    let registry = mock_registry(MockBackend::new(), shm_dir.clone());
    let mut server = EnrichmentServer::start(sock.clone(), registry).unwrap();
    let mut client = UnixStream::connect(&sock).unwrap();

    // semantic_load (Jina v2) + deduplication + text + images
    let (resp, _) = rpc_call(
        &mut client,
        &json!({
            "op": "semantic_load",
            "kind": "jina_v2",
            "model_path": "/models/jina_v2.onnx",
            "device": "CPU",
            "tokenizer_path": tok_path.display().to_string(),
            "preprocessor_config_path": null
        }),
        &[],
    );
    assert_eq!(resp["ok"], true);
    let v2_id = resp["model_id"].as_u64().unwrap();

    let (resp, payload) = rpc_call(
        &mut client,
        &json!({
            "op": "semantic_embed_text",
            "model_id": v2_id,
            "texts": ["hello", "hello world"]
        }),
        &[],
    );
    assert_eq!(resp["ok"], true);
    assert_eq!(resp["outputs"][0]["shape"], json!([2, 768]));
    assert_eq!(payload.len(), 2 * 768 * 4);

    let (resp, payload) = rpc_call(
        &mut client,
        &json!({
            "op": "semantic_embed_images",
            "model_id": v2_id,
            "lengths": [png_bytes.len()]
        }),
        &png_bytes,
    );
    assert_eq!(resp["ok"], true);
    assert_eq!(resp["outputs"][0]["shape"], json!([1, 768]));
    assert_eq!(payload.len(), 768 * 4);

    // semantic_load (Jina v1 vision)
    let (resp, _) = rpc_call(
        &mut client,
        &json!({
            "op": "semantic_load",
            "kind": "jina_v1_vision",
            "model_path": "/models/jina_v1_vis.onnx",
            "device": "CPU",
            "tokenizer_path": null,
            "preprocessor_config_path": cfg_path.display().to_string()
        }),
        &[],
    );
    assert_eq!(resp["ok"], true);
    let v1_vis_id = resp["model_id"].as_u64().unwrap();
    let (resp, payload) = rpc_call(
        &mut client,
        &json!({
            "op": "semantic_embed_images",
            "model_id": v1_vis_id,
            "lengths": [png_bytes.len()]
        }),
        &png_bytes,
    );
    assert_eq!(resp["ok"], true);
    assert_eq!(resp["outputs"][0]["shape"], json!([1, 768]));
    assert_eq!(payload.len(), 768 * 4);

    // face_configure + wait for gallery + face_recognize + face_detect_crop + face_reprocess + face_process_shm
    let (resp, _) = rpc_call(
        &mut client,
        &json!({
            "op": "face_configure",
            "detector_path": "/models/scrfd.onnx",
            "detector_device": "CPU",
            "embedder_path": "/models/arcface.onnx",
            "embedder_device": "CPU",
            "embedder_model_type": "arcface",
            "face_dir": face_dir.display().to_string(),
            "unknown_score": 0.8,
            "blur_confidence_filter": true
        }),
        &[],
    );
    assert_eq!(resp["ok"], true);
    assert_eq!(resp["detector_device"], "CPU");
    assert_eq!(resp["embedder_device"], "CPU");

    let deadline = Instant::now() + Duration::from_secs(5);
    let rec = loop {
        let (r, _) = rpc_call(
            &mut client,
            &json!({"op": "face_recognize", "image_bytes": png_bytes.len(), "threshold": 0.5}),
            &png_bytes,
        );
        if r["status"] != "building" || Instant::now() >= deadline {
            break r;
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    assert_eq!(rec["ok"], true);
    assert_eq!(rec["found"], true);
    assert_eq!(rec["face_name"], "alice");

    let (det_crop, _) = rpc_call(
        &mut client,
        &json!({"op": "face_detect_crop", "image_bytes": png_bytes.len(), "threshold": 0.5}),
        &png_bytes,
    );
    assert_eq!(det_crop["ok"], true);
    assert_eq!(det_crop["found"], true);
    assert!(det_crop["bbox"].is_array());

    let (reproc, _) = rpc_call(
        &mut client,
        &json!({
            "op": "face_reprocess",
            "image_path": alice_img_path.display().to_string(),
            "threshold": 0.5
        }),
        &[],
    );
    assert_eq!(reproc["ok"], true);
    assert_eq!(reproc["found"], true);
    assert_eq!(reproc["face_name"], "alice");

    // Write an I420 frame into shm_dir and run face_process_shm with return_crop=true.
    let (fw, fh) = (200usize, 200usize);
    let mut i420 = vec![128u8; fw * fh * 3 / 2];
    for y in 0..fh {
        for x in 0..fw {
            i420[y * fw + x] = if ((x / 4) + (y / 4)) % 2 == 0 {
                200
            } else {
                50
            };
        }
    }
    let ft = 1700000500.25f64;
    std::fs::write(shm_dir.join("cam_frame0"), &i420).unwrap();
    std::fs::write(shm_dir.join("cam_frame_times"), ft.to_ne_bytes()).unwrap();

    let (shm_resp, crop_payload) = rpc_call(
        &mut client,
        &json!({
            "op": "face_process_shm",
            "shm_name": "cam_frame0",
            "camera": "cam",
            "frame_time": ft,
            "width": fw,
            "height": fh,
            "bbox": [10, 10, 190, 190],
            "mode": "manual",
            "detection_threshold": 0.7,
            "min_area": 100,
            "return_crop": true
        }),
        &[],
    );
    assert_eq!(shm_resp["ok"], true);
    assert_eq!(shm_resp["status"], "ok");
    assert_eq!(shm_resp["face_name"], "alice");
    assert_eq!(
        crop_payload.len(),
        shm_resp["crop_bytes"].as_u64().unwrap() as usize
    );
    assert!(!crop_payload.is_empty());

    let (clear_resp, _) = rpc_call(&mut client, &json!({"op": "face_clear_gallery"}), &[]);
    assert_eq!(clear_resp, json!({"ok": true}));

    drop(client);
    server.shutdown();
    std::fs::remove_dir_all(dir).unwrap();
}
