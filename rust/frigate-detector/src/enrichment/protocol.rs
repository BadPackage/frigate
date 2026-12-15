use std::io::{ErrorKind, Read, Write};
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::classify::{
    ClassifyLoadParams, ClassifyLoadResult, ClassifyPredictParams, ClassifyPredictResult,
    ClassifyTrainParams, ClassifyTrainResult,
};
use crate::face::{
    FaceConfigureParams, FaceConfigureResult, FaceDetectCropResult, FaceMatchResult,
    FaceProcessShmParams, FaceProcessShmResult,
};
use crate::semantic::SemanticKind;
use crate::state::config::DrawOptions;
use crate::whisper::{WhisperSegmentsResult, WhisperWavResult};

pub const MAX_HEADER_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_PAYLOAD_BYTES: usize = 256 * 1024 * 1024;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct IoMeta {
    pub name: String,
    pub dtype: String,
    /// Concrete non-negative dimensions, or `None` (`null`) for dynamic axes.
    pub shape: Vec<Option<i64>>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct TensorSpec {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub bytes: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct LoadModelResult {
    pub model_id: u64,
    pub device: String,
    pub inputs: Vec<IoMeta>,
    pub outputs: Vec<IoMeta>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct LoadedModelInfo {
    pub model_id: u64,
    pub path: String,
    pub model_type: String,
    pub device: String,
}

fn default_face_threshold() -> f32 {
    0.5
}

#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub(super) enum Request {
    Ping,
    LoadModel {
        path: PathBuf,
        #[serde(default)]
        device: Option<String>,
        #[serde(default)]
        model_type: Option<String>,
    },
    Run {
        model_id: u64,
        inputs: Vec<TensorSpec>,
    },
    UnloadModel {
        model_id: u64,
    },
    LoadedDevices,
    SemanticLoad {
        kind: SemanticKind,
        model_path: PathBuf,
        #[serde(default)]
        device: Option<String>,
        #[serde(default)]
        tokenizer_path: Option<PathBuf>,
        #[serde(default)]
        preprocessor_config_path: Option<PathBuf>,
    },
    SemanticEmbedText {
        model_id: u64,
        texts: Vec<String>,
    },
    SemanticEmbedImages {
        model_id: u64,
        lengths: Vec<usize>,
    },
    FaceConfigure(FaceConfigureParams),
    FaceProcessShm(FaceProcessShmParams),
    FaceRecognize {
        image_bytes: usize,
        #[serde(default = "default_face_threshold")]
        threshold: f32,
    },
    FaceDetectCrop {
        image_bytes: usize,
        #[serde(default = "default_face_threshold")]
        threshold: f32,
    },
    FaceReprocess {
        image_path: PathBuf,
        #[serde(default = "default_face_threshold")]
        threshold: f32,
    },
    FaceClearGallery,
    ClassifyLoad(ClassifyLoadParams),
    ClassifyUnload {
        name: String,
    },
    ClassifyPredict(ClassifyPredictParams),
    ClassifyTrain(ClassifyTrainParams),
    WhisperTranscribeWav {
        #[serde(default)]
        language: Option<String>,
        #[serde(default)]
        device: Option<String>,
        #[serde(default)]
        model_size: Option<String>,
        #[serde(default)]
        model_dir: Option<PathBuf>,
        wav_bytes: usize,
    },
    WhisperTranscribeSegments {
        #[serde(default)]
        prompt: Option<String>,
        #[serde(default)]
        language: Option<String>,
        #[serde(default)]
        device: Option<String>,
        #[serde(default)]
        model_size: Option<String>,
        #[serde(default)]
        model_dir: Option<PathBuf>,
        audio_bytes: usize,
    },
    StateCurrentFrame {
        camera: String,
        #[serde(default)]
        draw_options: DrawOptions,
    },
    StateCurrentFrameTime {
        camera: String,
    },
    StateEventSnapshot {
        event_id: String,
        ext: String,
        #[serde(default)]
        timestamp: Option<bool>,
        #[serde(default)]
        bounding_box: Option<bool>,
        #[serde(default)]
        crop: Option<bool>,
        #[serde(default)]
        height: Option<u32>,
        #[serde(default)]
        quality: Option<u8>,
    },
    StateEventThumbnail {
        event_id: String,
        ext: String,
    },
    StateEventCleanWebp {
        event_id: String,
    },
    StateHasTrackedObject {
        event_id: String,
    },
    StateLiveObjects {
        camera: String,
    },
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
pub(super) enum ResponseHeader {
    Ok {
        ok: bool,
    },
    Error {
        ok: bool,
        error: String,
    },
    LoadModel {
        ok: bool,
        #[serde(flatten)]
        result: LoadModelResult,
    },
    Run {
        ok: bool,
        outputs: Vec<TensorSpec>,
    },
    LoadedDevices {
        ok: bool,
        models: Vec<LoadedModelInfo>,
    },
    SemanticLoad {
        ok: bool,
        model_id: u64,
        device: String,
    },
    FaceConfigure {
        ok: bool,
        #[serde(flatten)]
        result: FaceConfigureResult,
    },
    FaceProcessShm {
        ok: bool,
        #[serde(flatten)]
        result: FaceProcessShmResult,
    },
    FaceMatch {
        ok: bool,
        #[serde(flatten)]
        result: FaceMatchResult,
    },
    FaceDetectCrop {
        ok: bool,
        #[serde(flatten)]
        result: FaceDetectCropResult,
    },
    ClassifyLoad {
        ok: bool,
        #[serde(flatten)]
        result: ClassifyLoadResult,
    },
    ClassifyPredict {
        ok: bool,
        #[serde(flatten)]
        result: ClassifyPredictResult,
    },
    ClassifyTrain {
        ok: bool,
        #[serde(flatten)]
        result: ClassifyTrainResult,
    },
    WhisperTranscribeWav {
        ok: bool,
        #[serde(flatten)]
        result: WhisperWavResult,
    },
    WhisperTranscribeSegments {
        ok: bool,
        #[serde(flatten)]
        result: WhisperSegmentsResult,
    },
    StateCurrentFrame {
        ok: bool,
        found: bool,
        frame_time: f64,
        width: usize,
        height: usize,
        channels: usize,
        bytes: usize,
    },
    StateCurrentFrameTime {
        ok: bool,
        frame_time: f64,
    },
    StateEventSnapshot {
        ok: bool,
        found: bool,
        camera: Option<String>,
        frame_time: f64,
        bytes: usize,
    },
    StateEventBinary {
        ok: bool,
        found: bool,
        camera: Option<String>,
        bytes: usize,
    },
    StateHasTrackedObject {
        ok: bool,
        camera: Option<String>,
    },
    StateLiveObjects {
        ok: bool,
        found: bool,
        frame_time: f64,
        objects: Vec<serde_json::Value>,
    },
}

#[derive(Debug)]
pub(super) enum FrameError {
    /// Framing violation where the connection can still be told the error
    /// before closing it.
    Protocol(String),
    /// Transport I/O failure or premature EOF.
    Fatal,
}

/// Write a single framed RPC message: `[u32 LE header_len][header_json][payload]`.
pub fn write_frame<W: Write>(
    writer: &mut W,
    header_json: &[u8],
    payload: &[u8],
) -> Result<(), String> {
    if header_json.len() > MAX_HEADER_BYTES {
        return Err(format!(
            "response header size {} exceeds maximum of {MAX_HEADER_BYTES} bytes",
            header_json.len()
        ));
    }

    if payload.len() > MAX_PAYLOAD_BYTES {
        return Err(format!(
            "response payload size {} exceeds maximum of {MAX_PAYLOAD_BYTES} bytes",
            payload.len()
        ));
    }

    let header_len = u32::try_from(header_json.len())
        .map_err(|_| "response header size exceeds u32".to_string())?;
    writer
        .write_all(&header_len.to_le_bytes())
        .map_err(|e| format!("failed to write frame header length: {e}"))?;
    writer
        .write_all(header_json)
        .map_err(|e| format!("failed to write frame header: {e}"))?;

    if !payload.is_empty() {
        writer
            .write_all(payload)
            .map_err(|e| format!("failed to write frame payload: {e}"))?;
    }

    writer
        .flush()
        .map_err(|e| format!("failed to flush frame: {e}"))
}

pub(super) fn read_exact_retry<R: Read>(reader: &mut R, mut buf: &mut [u8]) -> std::io::Result<()> {
    while !buf.is_empty() {
        match reader.read(buf) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    ErrorKind::UnexpectedEof,
                    "unexpected EOF",
                ));
            }
            Ok(n) => buf = &mut buf[n..],
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Read the next frame's JSON header bytes. Returns `Ok(None)` on a clean EOF
/// between messages.
pub(super) fn read_header_bytes<R: Read>(reader: &mut R) -> Result<Option<Vec<u8>>, FrameError> {
    let mut len_buf = [0u8; 4];
    let mut read = 0;

    while read < 4 {
        match reader.read(&mut len_buf[read..]) {
            Ok(0) if read == 0 => return Ok(None),
            Ok(0) => return Err(FrameError::Fatal),
            Ok(n) => read += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => return Err(FrameError::Fatal),
        }
    }

    let header_len = u32::from_le_bytes(len_buf) as usize;
    if header_len == 0 {
        return Err(FrameError::Protocol("empty frame header".to_string()));
    }

    if header_len > MAX_HEADER_BYTES {
        return Err(FrameError::Protocol(format!(
            "frame header size {header_len} exceeds maximum of {MAX_HEADER_BYTES} bytes"
        )));
    }

    let mut header = vec![0u8; header_len];
    read_exact_retry(reader, &mut header).map_err(|_| FrameError::Fatal)?;
    Ok(Some(header))
}

pub(super) fn total_tensor_bytes(specs: &[TensorSpec]) -> Result<usize, String> {
    let mut total = 0usize;
    for spec in specs {
        total = total
            .checked_add(spec.bytes)
            .ok_or_else(|| "total tensor payload size overflowed".to_string())?;
        if total > MAX_PAYLOAD_BYTES {
            return Err(format!(
                "tensor payload size {total} exceeds maximum of {MAX_PAYLOAD_BYTES} bytes"
            ));
        }
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn binary_frame_round_trip_and_limits() {
        let mut wire = Vec::new();
        let header = br#"{"op":"ping"}"#;
        let payload = [1u8, 2, 3, 4, 5];
        write_frame(&mut wire, header, &payload).unwrap();

        let mut cursor = Cursor::new(wire);
        let decoded_header = read_header_bytes(&mut cursor).unwrap().unwrap();
        assert_eq!(decoded_header, header);
        let mut decoded_payload = vec![0u8; payload.len()];
        read_exact_retry(&mut cursor, &mut decoded_payload).unwrap();
        assert_eq!(decoded_payload, payload);
        assert!(read_header_bytes(&mut cursor).unwrap().is_none());

        let oversized = ((MAX_HEADER_BYTES as u32) + 1).to_le_bytes();
        let mut cursor = Cursor::new(oversized.as_slice());
        assert!(matches!(
            read_header_bytes(&mut cursor),
            Err(FrameError::Protocol(_))
        ));

        let empty = 0u32.to_le_bytes();
        let mut cursor = Cursor::new(empty.as_slice());
        assert!(matches!(
            read_header_bytes(&mut cursor),
            Err(FrameError::Protocol(_))
        ));
    }

    #[test]
    fn oversized_total_tensor_payload_is_rejected() {
        let huge = [TensorSpec {
            name: "big".to_string(),
            dtype: "u8".to_string(),
            shape: vec![MAX_PAYLOAD_BYTES + 1],
            bytes: MAX_PAYLOAD_BYTES + 1,
        }];
        assert!(total_tensor_bytes(&huge).is_err());
    }
}
