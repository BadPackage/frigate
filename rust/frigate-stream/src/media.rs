//! The frames that flow from a source to every consumer of a stream.
//!
//! H.264 and H.265 frames hold NAL units with 4-byte length prefixes, as in
//! MP4. AAC frames are raw access units. Everything else is the RTP payload
//! as the camera sent it.

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use retina::codec::{AudioParameters, VideoParameters, VideoParametersCodec};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Codec {
    H264,
    H265,
    Aac,
    Opus,
    Pcma,
    Pcmu,
}

impl Codec {
    /// The codec of an RTP stream, from its SDP media type and encoding name.
    pub fn from_encoding(media: &str, encoding: &str) -> Option<Self> {
        match (media, encoding.to_ascii_lowercase().as_str()) {
            ("video", "h264") => Some(Codec::H264),
            ("video", "h265") => Some(Codec::H265),
            ("audio", "mpeg4-generic") => Some(Codec::Aac),
            ("audio", "opus") => Some(Codec::Opus),
            ("audio", "pcma") => Some(Codec::Pcma),
            ("audio", "pcmu") => Some(Codec::Pcmu),
            _ => None,
        }
    }

    pub fn is_video(self) -> bool {
        matches!(self, Codec::H264 | Codec::H265)
    }

    /// The name go2rtc gives the codec in a stream's media descriptions, which
    /// the web UI reads.
    pub fn name(self) -> &'static str {
        match self {
            Codec::H264 => "H264",
            Codec::H265 => "H265",
            Codec::Aac => "MPEG4-GENERIC",
            Codec::Opus => "OPUS",
            Codec::Pcma => "PCMA",
            Codec::Pcmu => "PCMU",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Track {
    pub codec: Codec,
    pub clock_rate: u32,
    pub channels: u16,
    /// Set for video, once the source sent its parameter sets.
    pub video: Option<VideoParameters>,
    /// Set for audio.
    pub audio: Option<AudioParameters>,
}

impl Track {
    /// go2rtc's description of the track, such as "video, recvonly, H264".
    pub fn media(&self) -> String {
        let kind = if self.codec.is_video() {
            "video"
        } else {
            "audio"
        };

        if self.codec.is_video() {
            format!("{kind}, recvonly, {}", self.codec.name())
        } else if self.channels > 1 {
            format!(
                "{kind}, recvonly, {}/{}/{}",
                self.codec.name(),
                self.clock_rate,
                self.channels
            )
        } else {
            format!(
                "{kind}, recvonly, {}/{}",
                self.codec.name(),
                self.clock_rate
            )
        }
    }

    /// The video's display size.
    pub fn dimensions(&self) -> Option<(u32, u32)> {
        self.video.as_ref().map(|v| v.pixel_dimensions())
    }

    /// The RFC 6381 codec string MSE needs, such as avc1.640029.
    pub fn rfc6381(&self) -> Option<String> {
        match self.codec {
            Codec::H264 | Codec::H265 => self.video.as_ref().map(|v| v.rfc6381_codec().to_string()),
            Codec::Aac => self
                .audio
                .as_ref()
                .and_then(|a| a.rfc6381_codec())
                .map(str::to_string),
            Codec::Opus => Some("opus".into()),
            Codec::Pcma | Codec::Pcmu => Some("flac".into()),
        }
    }

    /// The parameter set NAL units of an H.264 or H.265 track, without start
    /// codes: VPS (H.265 only), SPS, PPS.
    pub fn parameter_sets(&self) -> Vec<Bytes> {
        match self.video.as_ref().map(|v| v.codec_params()) {
            Some(VideoParametersCodec::H264 { sps, pps }) => vec![sps.clone(), pps.clone()],
            Some(VideoParametersCodec::H265 { vps, sps, pps }) => {
                vec![vps.clone(), sps.clone(), pps.clone()]
            }
            _ => Vec::new(),
        }
    }
}

/// The tracks of one connection to a source. A source that reconnects gets a
/// new session number, and its timestamps start over.
#[derive(Clone, Debug)]
pub struct Tracks {
    pub session: u64,
    pub video: Option<Track>,
    pub audio: Option<Track>,
}

impl Tracks {
    pub fn get(&self, kind: Kind) -> Option<&Track> {
        match kind {
            Kind::Video => self.video.as_ref(),
            Kind::Audio => self.audio.as_ref(),
        }
    }

    pub fn medias(&self) -> Vec<String> {
        self.video
            .iter()
            .chain(self.audio.iter())
            .map(Track::media)
            .collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Video,
    Audio,
}

#[derive(Debug)]
pub struct Frame {
    /// The tracks as of this frame. Video parameters can change mid-session,
    /// and then the frame that changes them points to a new `Tracks`.
    pub tracks: Arc<Tracks>,
    pub kind: Kind,
    /// Presentation time in the track's clock rate since the session started.
    pub pts: i64,
    /// A video frame decoding can start at. Always true for audio.
    pub key: bool,
    pub data: Bytes,
    /// Unix time the frame arrived.
    pub wall: f64,
}

impl Frame {
    pub fn track(&self) -> &Track {
        // a frame is only made for a track its Tracks has
        self.tracks
            .get(self.kind)
            .expect("frame of a missing track")
    }

    pub fn seconds(&self) -> f64 {
        self.pts as f64 / self.track().clock_rate as f64
    }
}

pub fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or_default()
}

/// The NAL units of a length-prefixed frame.
pub fn nal_units(data: &[u8]) -> impl Iterator<Item = &[u8]> {
    let mut rest = data;
    std::iter::from_fn(move || {
        if rest.len() < 4 {
            return None;
        }

        let len = u32::from_be_bytes([rest[0], rest[1], rest[2], rest[3]]) as usize;

        if rest.len() < 4 + len {
            return None;
        }

        let nal = &rest[4..4 + len];
        rest = &rest[4 + len..];
        Some(nal)
    })
}

/// A length-prefixed frame in Annex B, with `prefix` NAL units first.
pub fn to_annex_b(prefix: &[Bytes], data: &[u8]) -> Vec<u8> {
    let mut out =
        Vec::with_capacity(data.len() + prefix.iter().map(|p| p.len() + 4).sum::<usize>());

    for nal in prefix.iter().map(|p| &p[..]).chain(nal_units(data)) {
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(nal);
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn length_prefixed_nal_units_become_annex_b() {
        let data = [0, 0, 0, 2, 0x65, 0xaa, 0, 0, 0, 1, 0x06];
        let sps = Bytes::from_static(&[0x67, 1]);

        assert_eq!(
            to_annex_b(&[sps], &data),
            vec![
                0, 0, 0, 1, 0x67, 1, 0, 0, 0, 1, 0x65, 0xaa, 0, 0, 0, 1, 0x06
            ]
        );
    }

    #[test]
    fn a_truncated_nal_unit_ends_the_frame() {
        let data = [0, 0, 0, 1, 0x65, 0, 0, 0, 9, 1];

        assert_eq!(nal_units(&data).count(), 1);
    }
}
