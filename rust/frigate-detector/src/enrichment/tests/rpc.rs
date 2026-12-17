use std::io::Write;

use serde_json::json;

use super::*;
use crate::enrichment::protocol::MAX_HEADER_BYTES;
use crate::enrichment::server::EnrichmentServer;
use crate::enrichment::store::{ModelRunner, ModelStore, SessionStore};

#[test]
fn unix_socket_rpc_lifecycle_dedup_and_error_handling() {
    let (dir, sock) = temp_socket("lifecycle");
    let backend = MockBackend::new();
    let load_count = backend.load_count.clone();
    let dropped_flags = backend.dropped_flags.clone();

    let mut server =
        EnrichmentServer::start(sock.clone(), mock_registry(backend, dir.clone())).unwrap();
    let mut client = UnixStream::connect(&sock).unwrap();

    let (resp, payload) = rpc_call(&mut client, &json!({"op": "ping"}), &[]);
    assert_eq!(resp, json!({"ok": true}));
    assert!(payload.is_empty());

    let (resp, _) = rpc_call(&mut client, &json!({"op": "loaded_devices"}), &[]);
    assert_eq!(resp, json!({"ok": true, "models": []}));

    let (resp, _) = rpc_call(
        &mut client,
        &json!({
            "op": "load_model",
            "path": "/missing.onnx",
            "device": "CPU",
            "model_type": "jina_v1"
        }),
        &[],
    );
    assert_eq!(resp["ok"], false);
    assert!(resp["error"].as_str().unwrap().contains("/missing.onnx"));

    let (resp, _) = rpc_call(
        &mut client,
        &json!({
            "op": "load_model",
            "path": "/models/arcface.onnx",
            "device": "",
            "model_type": "arcface"
        }),
        &[],
    );
    assert_eq!(resp["ok"], true);
    let model_id = resp["model_id"].as_u64().unwrap();
    assert_eq!(resp["device"], "CUDA");
    assert_eq!(
        resp["inputs"],
        json!([{"name": "input", "dtype": "f32", "shape": [null, 4]}])
    );
    assert_eq!(load_count.load(Ordering::Relaxed), 1);

    let (resp2, _) = rpc_call(
        &mut client,
        &json!({
            "op": "load_model",
            "path": "/models/arcface.onnx",
            "device": "AUTO",
            "model_type": "arcface"
        }),
        &[],
    );
    assert_eq!(resp2["ok"], true);
    assert_eq!(resp2["model_id"].as_u64().unwrap(), model_id);
    assert_eq!(load_count.load(Ordering::Relaxed), 1);

    let input_vals = [1.5f32, -2.0, 3.25, 0.0];
    let mut input_bytes = Vec::new();
    for v in input_vals {
        input_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let (resp, out_payload) = rpc_call(
        &mut client,
        &json!({
            "op": "run",
            "model_id": model_id,
            "inputs": [{
                "name": "input",
                "dtype": "f32",
                "shape": [1, 4],
                "bytes": input_bytes.len()
            }]
        }),
        &input_bytes,
    );
    assert_eq!(resp["ok"], true);
    assert_eq!(resp["outputs"][0]["name"], "out_input");
    assert_eq!(resp["outputs"][0]["dtype"], "f32");
    assert_eq!(resp["outputs"][0]["shape"], json!([1, 4]));
    assert_eq!(resp["outputs"][0]["bytes"], 16);
    let out_vals: Vec<f32> = out_payload
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    assert_eq!(out_vals, vec![3.0, -4.0, 6.5, 0.0]);

    let (resp, _) = rpc_call(&mut client, &json!({"op": "loaded_devices"}), &[]);
    assert_eq!(
        resp,
        json!({
            "ok": true,
            "models": [{
                "model_id": model_id,
                "path": "/models/arcface.onnx",
                "model_type": "arcface",
                "device": "CUDA"
            }]
        })
    );

    let dropped_flag = dropped_flags.lock().unwrap()[0].clone();
    assert!(!dropped_flag.load(Ordering::Acquire));
    let (resp, _) = rpc_call(
        &mut client,
        &json!({"op": "unload_model", "model_id": model_id}),
        &[],
    );
    assert_eq!(resp, json!({"ok": true}));
    assert!(dropped_flag.load(Ordering::Acquire));

    let (resp, _) = rpc_call(&mut client, &json!({"op": "loaded_devices"}), &[]);
    assert_eq!(resp, json!({"ok": true, "models": []}));

    let (resp, _) = rpc_call(
        &mut client,
        &json!({
            "op": "run",
            "model_id": model_id,
            "inputs": [{
                "name": "input",
                "dtype": "f32",
                "shape": [1, 4],
                "bytes": input_bytes.len()
            }]
        }),
        &input_bytes,
    );
    assert_eq!(resp["ok"], false);
    assert!(resp["error"].as_str().unwrap().contains("unknown model_id"));

    let (resp, _) = rpc_call(&mut client, &json!({"op": "ping"}), &[]);
    assert_eq!(resp, json!({"ok": true}));

    {
        let mut bad_client = UnixStream::connect(&sock).unwrap();
        write_frame(&mut bad_client, b"not valid json", &[]).unwrap();
        let err_bytes = read_header_bytes(&mut bad_client).unwrap().unwrap();
        let err_val: Value = serde_json::from_slice(&err_bytes).unwrap();
        assert_eq!(err_val["ok"], false);
        assert!(
            err_val["error"]
                .as_str()
                .unwrap()
                .contains("invalid request")
        );
    }
    {
        let mut huge_client = UnixStream::connect(&sock).unwrap();
        let oversized = ((MAX_HEADER_BYTES as u32) + 1).to_le_bytes();
        huge_client.write_all(&oversized).unwrap();
        let err_bytes = read_header_bytes(&mut huge_client).unwrap().unwrap();
        let err_val: Value = serde_json::from_slice(&err_bytes).unwrap();
        assert_eq!(err_val["ok"], false);
        assert!(
            err_val["error"]
                .as_str()
                .unwrap()
                .contains("exceeds maximum")
        );
    }

    let (resp, _) = rpc_call(&mut client, &json!({"op": "ping"}), &[]);
    assert_eq!(resp, json!({"ok": true}));

    drop(client);
    server.shutdown();
    assert!(!sock.exists());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn slow_model_load_does_not_block_inference_on_other_models() {
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let mut backend = MockBackend::new();
    backend.slow_path = Some((
        PathBuf::from("/models/slow.onnx"),
        entered.clone(),
        release.clone(),
    ));

    let store = Arc::new(SessionStore::new(backend));
    let fast = store
        .load_model(
            PathBuf::from("/models/fast.onnx"),
            "CPU".to_string(),
            "scrfd".to_string(),
        )
        .unwrap();

    let store_bg = store.clone();
    let load_thread = std::thread::spawn(move || {
        store_bg
            .load_model(
                PathBuf::from("/models/slow.onnx"),
                "CPU".to_string(),
                "jina_v2".to_string(),
            )
            .unwrap()
    });

    entered.wait();

    let bytes = 4.0f32.to_le_bytes();
    let (outs, out_bytes) = store
        .run(
            fast.model_id,
            &[TensorSpec {
                name: "x".to_string(),
                dtype: "f32".to_string(),
                shape: vec![1],
                bytes: 4,
            }],
            &bytes,
        )
        .unwrap();
    assert_eq!(outs.len(), 1);
    assert_eq!(f32::from_le_bytes(out_bytes.try_into().unwrap()), 8.0f32);

    release.wait();
    let slow = load_thread.join().unwrap();
    assert_ne!(slow.model_id, fast.model_id);
    assert_eq!(store.loaded_devices().len(), 2);
}

#[test]
fn model_ids_from_a_previous_server_are_unknown_after_restart() {
    let input = TensorSpec {
        name: "x".to_string(),
        dtype: "f32".to_string(),
        shape: vec![1],
        bytes: 4,
    };
    let bytes = 1.0f32.to_le_bytes();

    let before_restart = SessionStore::new(MockBackend::new());
    let a = before_restart
        .load_model(
            PathBuf::from("/models/a.onnx"),
            "CPU".to_string(),
            "arcface".to_string(),
        )
        .unwrap();

    let after_restart = SessionStore::new(MockBackend::new());
    let b = after_restart
        .load_model(
            PathBuf::from("/models/b.onnx"),
            "CPU".to_string(),
            "arcface".to_string(),
        )
        .unwrap();
    assert_ne!(a.model_id, b.model_id);

    let err = after_restart
        .run(a.model_id, std::slice::from_ref(&input), &bytes)
        .unwrap_err();
    assert!(err.contains("unknown model_id"), "{err}");
    assert!(after_restart.run(b.model_id, &[input], &bytes).is_ok());
}
