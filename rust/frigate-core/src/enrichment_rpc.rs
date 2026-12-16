//! Client for the `frigate-detector` enrichment socket: a little-endian u32
//! header length, the JSON header, then `bytes` of raw payload.

use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::time::Duration;

use serde_json::Value;

const MAX_HEADER_BYTES: usize = 16 * 1024 * 1024;
const MAX_PAYLOAD_BYTES: usize = 256 * 1024 * 1024;

pub fn socket_path() -> PathBuf {
    std::env::var("FRIGATE_ENRICHMENT_SOCKET")
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/cache/enrichment.sock"))
}

pub fn call(header: &Value, timeout: Duration) -> Result<(Value, Vec<u8>), String> {
    let path = socket_path();
    let mut sock =
        UnixStream::connect(&path).map_err(|e| format!("connect {}: {e}", path.display()))?;
    sock.set_read_timeout(Some(timeout))
        .map_err(|e| e.to_string())?;
    let body = serde_json::to_vec(header).map_err(|e| e.to_string())?;
    sock.write_all(&(body.len() as u32).to_le_bytes())
        .and_then(|()| sock.write_all(&body))
        .map_err(|e| format!("send: {e}"))?;

    let mut len = [0u8; 4];
    sock.read_exact(&mut len)
        .map_err(|e| format!("recv: {e}"))?;
    let len = u32::from_le_bytes(len) as usize;
    if len == 0 || len > MAX_HEADER_BYTES {
        return Err(format!("invalid response header length {len}"));
    }
    let mut buf = vec![0u8; len];
    sock.read_exact(&mut buf)
        .map_err(|e| format!("recv: {e}"))?;
    let reply: Value = serde_json::from_slice(&buf).map_err(|e| e.to_string())?;
    if reply.get("ok").and_then(Value::as_bool) != Some(true) {
        return Err(reply
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("enrichment server returned an error")
            .to_string());
    }

    let payload_len = reply.get("bytes").and_then(Value::as_u64).unwrap_or(0) as usize;
    if payload_len > MAX_PAYLOAD_BYTES {
        return Err(format!("invalid response payload length {payload_len}"));
    }
    let mut payload = vec![0u8; payload_len];
    sock.read_exact(&mut payload)
        .map_err(|e| format!("recv: {e}"))?;
    Ok((reply, payload))
}
