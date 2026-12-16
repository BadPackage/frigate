//! Minimal, spec-compliant MQTT 3.1.1 wire packet encoder/decoder.

use tokio::io::{AsyncRead, AsyncReadExt};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Will {
    pub topic: String,
    pub payload: Vec<u8>,
    pub qos: u8,
    pub retain: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Packet {
    Connect {
        client_id: String,
        keep_alive: u16,
        clean_session: bool,
        will: Option<Will>,
        username: Option<String>,
        password: Option<String>,
    },
    ConnAck {
        session_present: bool,
        return_code: u8,
    },
    Publish {
        dup: bool,
        qos: u8,
        retain: bool,
        topic: String,
        packet_id: Option<u16>,
        payload: Vec<u8>,
    },
    PubAck {
        packet_id: u16,
    },
    Subscribe {
        packet_id: u16,
        topic_filter: String,
        qos: u8,
    },
    SubAck {
        packet_id: u16,
        return_codes: Vec<u8>,
    },
    PingReq,
    PingResp,
    Disconnect,
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    buf.extend_from_slice(&(bytes.len() as u16).to_be_bytes());
    buf.extend_from_slice(bytes);
}

fn push_bytes(buf: &mut Vec<u8>, b: &[u8]) {
    buf.extend_from_slice(&(b.len() as u16).to_be_bytes());
    buf.extend_from_slice(b);
}

fn push_remaining_len(buf: &mut Vec<u8>, mut len: usize) {
    loop {
        let mut byte = (len % 128) as u8;
        len /= 128;
        if len > 0 {
            byte |= 0x80;
        }
        buf.push(byte);
        if len == 0 {
            break;
        }
    }
}

fn read_str(data: &[u8], pos: &mut usize) -> Result<String, String> {
    if *pos + 2 > data.len() {
        return Err("truncated MQTT string length".to_string());
    }
    let len = u16::from_be_bytes([data[*pos], data[*pos + 1]]) as usize;
    *pos += 2;
    if *pos + len > data.len() {
        return Err("truncated MQTT string body".to_string());
    }
    let s = String::from_utf8(data[*pos..*pos + len].to_vec())
        .map_err(|e| format!("invalid UTF-8 in MQTT string: {e}"))?;
    *pos += len;
    Ok(s)
}

pub fn encode(packet: &Packet) -> Vec<u8> {
    let mut out = Vec::new();
    match packet {
        Packet::Connect {
            client_id,
            keep_alive,
            clean_session,
            will,
            username,
            password,
        } => {
            let mut body = Vec::new();
            push_str(&mut body, "MQTT");
            body.push(4); // MQTT 3.1.1

            let mut flags = 0u8;
            if *clean_session {
                flags |= 0x02;
            }
            if let Some(w) = will {
                flags |= 0x04;
                flags |= (w.qos & 0x03) << 3;
                if w.retain {
                    flags |= 0x20;
                }
            }
            if username.is_some() {
                flags |= 0x80;
            }
            if password.is_some() {
                flags |= 0x40;
            }
            body.push(flags);
            body.extend_from_slice(&keep_alive.to_be_bytes());

            push_str(&mut body, client_id);
            if let Some(w) = will {
                push_str(&mut body, &w.topic);
                push_bytes(&mut body, &w.payload);
            }
            if let Some(u) = username {
                push_str(&mut body, u);
            }
            if let Some(p) = password {
                push_str(&mut body, p);
            }

            out.push(0x10);
            push_remaining_len(&mut out, body.len());
            out.extend_from_slice(&body);
        }
        Packet::ConnAck {
            session_present,
            return_code,
        } => {
            out.extend_from_slice(&[0x20, 0x02, u8::from(*session_present), *return_code]);
        }
        Packet::Publish {
            dup,
            qos,
            retain,
            topic,
            packet_id,
            payload,
        } => {
            let mut body = Vec::with_capacity(topic.len() + payload.len() + 4);
            push_str(&mut body, topic);
            if *qos > 0 {
                let id = packet_id.unwrap_or(1);
                body.extend_from_slice(&id.to_be_bytes());
            }
            body.extend_from_slice(payload);

            let mut header = 0x30u8;
            if *dup {
                header |= 0x08;
            }
            header |= (*qos & 0x03) << 1;
            if *retain {
                header |= 0x01;
            }
            out.push(header);
            push_remaining_len(&mut out, body.len());
            out.extend_from_slice(&body);
        }
        Packet::PubAck { packet_id } => {
            out.push(0x40);
            out.push(0x02);
            out.extend_from_slice(&packet_id.to_be_bytes());
        }
        Packet::Subscribe {
            packet_id,
            topic_filter,
            qos,
        } => {
            let mut body = Vec::new();
            body.extend_from_slice(&packet_id.to_be_bytes());
            push_str(&mut body, topic_filter);
            body.push(*qos & 0x03);
            out.push(0x82);
            push_remaining_len(&mut out, body.len());
            out.extend_from_slice(&body);
        }
        Packet::SubAck {
            packet_id,
            return_codes,
        } => {
            out.push(0x90);
            push_remaining_len(&mut out, 2 + return_codes.len());
            out.extend_from_slice(&packet_id.to_be_bytes());
            out.extend_from_slice(return_codes);
        }
        Packet::PingReq => out.extend_from_slice(&[0xC0, 0x00]),
        Packet::PingResp => out.extend_from_slice(&[0xD0, 0x00]),
        Packet::Disconnect => out.extend_from_slice(&[0xE0, 0x00]),
    }
    out
}

fn decode_body(header: u8, body: &[u8]) -> Result<Packet, String> {
    let ptype = header >> 4;
    match ptype {
        2 => {
            if body.len() < 2 {
                return Err("truncated CONNACK".to_string());
            }
            Ok(Packet::ConnAck {
                session_present: (body[0] & 0x01) != 0,
                return_code: body[1],
            })
        }
        3 => {
            let dup = (header & 0x08) != 0;
            let qos = (header >> 1) & 0x03;
            let retain = (header & 0x01) != 0;
            let mut pos = 0usize;
            let topic = read_str(body, &mut pos)?;
            let packet_id = if qos > 0 {
                if pos + 2 > body.len() {
                    return Err("truncated PUBLISH packet id".to_string());
                }
                let id = u16::from_be_bytes([body[pos], body[pos + 1]]);
                pos += 2;
                Some(id)
            } else {
                None
            };
            Ok(Packet::Publish {
                dup,
                qos,
                retain,
                topic,
                packet_id,
                payload: body[pos..].to_vec(),
            })
        }
        4 => {
            if body.len() < 2 {
                return Err("truncated PUBACK".to_string());
            }
            Ok(Packet::PubAck {
                packet_id: u16::from_be_bytes([body[0], body[1]]),
            })
        }
        9 => {
            if body.len() < 2 {
                return Err("truncated SUBACK".to_string());
            }
            Ok(Packet::SubAck {
                packet_id: u16::from_be_bytes([body[0], body[1]]),
                return_codes: body[2..].to_vec(),
            })
        }
        12 => Ok(Packet::PingReq),
        13 => Ok(Packet::PingResp),
        14 => Ok(Packet::Disconnect),
        other => Err(format!("unsupported MQTT packet type {other}")),
    }
}

/// Attempt to decode a single complete MQTT packet from the front of `buf`.
///
/// Returns `Ok(None)` without consuming any bytes when `buf` only holds a
/// partial packet. This makes buffered reading fully cancel-safe when paired
/// with `AsyncReadExt::read_buf` inside `tokio::select!`.
pub fn try_decode_packet(buf: &mut Vec<u8>) -> Result<Option<Packet>, String> {
    if buf.is_empty() {
        return Ok(None);
    }

    let header = buf[0];
    let mut pos = 1usize;
    let mut multiplier: usize = 1;
    let mut remaining: usize = 0;
    let mut length_complete = false;

    for _ in 0..4 {
        if pos >= buf.len() {
            return Ok(None);
        }
        let byte = buf[pos];
        pos += 1;
        remaining += ((byte & 0x7F) as usize) * multiplier;
        if (byte & 0x80) == 0 {
            length_complete = true;
            break;
        }
        multiplier *= 128;
    }

    if !length_complete {
        return Err("malformed MQTT remaining length (> 4 bytes)".to_string());
    }
    if remaining > 16 * 1024 * 1024 {
        return Err(format!("MQTT packet too large: {remaining} bytes"));
    }
    let total_len = pos + remaining;
    if buf.len() < total_len {
        return Ok(None);
    }

    let pkt = decode_body(header, &buf[pos..total_len])?;
    buf.drain(..total_len);
    Ok(Some(pkt))
}

/// Read the next packet from `reader` using a persistent byte buffer so any
/// bytes pipelined after this packet remain available for subsequent reads.
pub async fn read_packet_buffered<R: AsyncRead + Unpin>(
    reader: &mut R,
    buf: &mut Vec<u8>,
) -> Result<Packet, String> {
    loop {
        if let Some(pkt) = try_decode_packet(buf)? {
            return Ok(pkt);
        }
        if buf.capacity() - buf.len() < 4096 {
            buf.reserve(4096);
        }
        let n = reader
            .read_buf(buf)
            .await
            .map_err(|e| format!("MQTT read failed: {e}"))?;
        if n == 0 {
            return Err("MQTT stream closed (EOF)".to_string());
        }
    }
}

/// Stateless exact-byte packet reader for callers that do not keep a
/// persistent read buffer (not cancel-safe inside `tokio::select!`).
pub async fn read_packet<R: AsyncRead + Unpin>(reader: &mut R) -> Result<Packet, String> {
    let header = reader
        .read_u8()
        .await
        .map_err(|e| format!("MQTT read header failed: {e}"))?;

    let mut multiplier: usize = 1;
    let mut remaining: usize = 0;
    let mut complete = false;
    for _ in 0..4 {
        let byte = reader
            .read_u8()
            .await
            .map_err(|e| format!("MQTT read length failed: {e}"))?;
        remaining += ((byte & 0x7F) as usize) * multiplier;
        if (byte & 0x80) == 0 {
            complete = true;
            break;
        }
        multiplier *= 128;
    }
    if !complete {
        return Err("malformed MQTT remaining length (> 4 bytes)".to_string());
    }
    if remaining > 16 * 1024 * 1024 {
        return Err(format!("MQTT packet too large: {remaining} bytes"));
    }

    let mut body = vec![0u8; remaining];
    if remaining > 0 {
        reader
            .read_exact(&mut body)
            .await
            .map_err(|e| format!("MQTT read body failed: {e}"))?;
    }

    decode_body(header, &body)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn round_trip_publish_subscribe_and_connack() {
        let p = Packet::Publish {
            dup: false,
            qos: 1,
            retain: true,
            topic: "frigate/front/motion".to_string(),
            packet_id: Some(42),
            payload: b"ON".to_vec(),
        };
        let encoded = encode(&p);
        let mut cursor = std::io::Cursor::new(encoded);
        let decoded = read_packet(&mut cursor).await.unwrap();
        assert_eq!(decoded, p);

        let ca = Packet::ConnAck {
            session_present: false,
            return_code: 0,
        };
        let mut cursor = std::io::Cursor::new(encode(&ca));
        assert_eq!(read_packet(&mut cursor).await.unwrap(), ca);

        let sa = Packet::SubAck {
            packet_id: 7,
            return_codes: vec![1],
        };
        let mut cursor = std::io::Cursor::new(encode(&sa));
        assert_eq!(read_packet(&mut cursor).await.unwrap(), sa);
    }

    #[test]
    fn try_decode_packet_handles_partial_and_coalesced_frames() {
        let p1 = Packet::Publish {
            dup: false,
            qos: 1,
            retain: false,
            topic: "frigate/front/detect/set".to_string(),
            packet_id: Some(11),
            payload: b"OFF".to_vec(),
        };
        let p2 = Packet::PingResp;
        let mut wire = encode(&p1);
        wire.extend_from_slice(&encode(&p2));

        let mut buf = Vec::new();
        let mut decoded = Vec::new();
        for b in wire {
            buf.push(b);
            while let Some(pkt) = try_decode_packet(&mut buf).unwrap() {
                decoded.push(pkt);
            }
        }
        assert!(buf.is_empty());
        assert_eq!(decoded, vec![p1, p2]);
    }
}
