//! Whisper transcription RPC round trips and payload validation.

use serde_json::json;

use super::*;
use crate::enrichment::server::EnrichmentServer;

#[test]
fn whisper_rpc_round_trip_and_validation() {
    let (dir, sock) = temp_socket("whisper-ops");
    let registry = mock_registry(MockBackend::new(), dir.clone());
    let mut server = EnrichmentServer::start(sock.clone(), registry).unwrap();
    let mut client = UnixStream::connect(&sock).unwrap();

    // Build a valid 16 kHz mono PCM16 WAV with 4 samples.
    let samples = [0i16, 16384, -16384, 8192];
    let mut wav = Vec::new();
    let data_len = (samples.len() * 2) as u32;
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_len).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&16000u32.to_le_bytes());
    wav.extend_from_slice(&32000u32.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    for s in samples {
        wav.extend_from_slice(&s.to_le_bytes());
    }

    // whisper_transcribe_wav with defaults (device="CPU", model_size="small").
    let (resp, payload) = rpc_call(
        &mut client,
        &json!({
            "op": "whisper_transcribe_wav",
            "wav_bytes": wav.len()
        }),
        &wav,
    );
    assert!(payload.is_empty());
    assert_eq!(resp["ok"], true);
    assert_eq!(resp["text"], "wav 4 samples");
    assert_eq!(resp["language"], "en");
    assert_eq!(resp["device"], "CPU");
    assert_eq!(resp["model_size"], "small");

    // whisper_transcribe_wav with explicit language, GPU, model_size, model_dir.
    let (resp, _) = rpc_call(
        &mut client,
        &json!({
            "op": "whisper_transcribe_wav",
            "language": "fr",
            "device": "GPU",
            "model_size": "tiny",
            "model_dir": "/custom/cache",
            "wav_bytes": wav.len()
        }),
        &wav,
    );
    assert_eq!(resp["ok"], true);
    assert_eq!(resp["text"], "wav 4 samples dir=/custom/cache");
    assert_eq!(resp["language"], "fr");
    assert_eq!(resp["device"], "CUDA");
    assert_eq!(resp["model_size"], "tiny");

    // Invalid WAV returns error without breaking the connection.
    let bad_wav = b"not a wav file";
    let (resp, _) = rpc_call(
        &mut client,
        &json!({
            "op": "whisper_transcribe_wav",
            "wav_bytes": bad_wav.len()
        }),
        bad_wav,
    );
    assert_eq!(resp["ok"], false);
    assert!(resp["error"].as_str().unwrap().contains("invalid WAV"));

    // whisper_transcribe_segments with defaults (device="CPU", model_size="auto" -> "tiny").
    let audio_samples = [0.25f32, -0.5, 0.75];
    let mut audio_bytes = Vec::with_capacity(audio_samples.len() * 4);
    for s in audio_samples {
        audio_bytes.extend_from_slice(&s.to_le_bytes());
    }
    let (resp, payload) = rpc_call(
        &mut client,
        &json!({
            "op": "whisper_transcribe_segments",
            "audio_bytes": audio_bytes.len()
        }),
        &audio_bytes,
    );
    assert!(payload.is_empty());
    assert_eq!(resp["ok"], true);
    assert_eq!(resp["language"], "en");
    assert_eq!(resp["device"], "CPU");
    assert_eq!(resp["model_size"], "tiny");
    assert_eq!(
        resp["segments"],
        json!([{
            "end": 1.5,
            "no_speech_prob": 0.05,
            "words": [[0.25, 1.5, " samples=3"]]
        }])
    );

    // whisper_transcribe_segments with prompt, GPU, auto -> small, explicit language.
    let (resp, _) = rpc_call(
        &mut client,
        &json!({
            "op": "whisper_transcribe_segments",
            "prompt": "prev",
            "language": "de",
            "device": "GPU",
            "model_size": "auto",
            "audio_bytes": audio_bytes.len()
        }),
        &audio_bytes,
    );
    assert_eq!(resp["ok"], true);
    assert_eq!(resp["language"], "de");
    assert_eq!(resp["device"], "CUDA");
    assert_eq!(resp["model_size"], "small");
    assert_eq!(resp["segments"][0]["words"][0][2], " prev:3");

    // Bad audio_bytes length (not a multiple of 4) returns error and keeps socket in sync.
    let odd_audio = [1u8, 2, 3, 4, 5];
    let (resp, _) = rpc_call(
        &mut client,
        &json!({
            "op": "whisper_transcribe_segments",
            "audio_bytes": odd_audio.len()
        }),
        &odd_audio,
    );
    assert_eq!(resp["ok"], false);
    assert!(resp["error"].as_str().unwrap().contains("multiple of 4"));

    // Connection stays synchronized for subsequent calls.
    let (resp, _) = rpc_call(&mut client, &json!({"op": "ping"}), &[]);
    assert_eq!(resp, json!({"ok": true}));

    drop(client);
    server.shutdown();
    std::fs::remove_dir_all(dir).unwrap();
}
