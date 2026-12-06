//! Converts a source's audio in-process, for `ffmpeg:` sources the server
//! reads itself instead of relaying them through ffmpeg.
//!
//! An ffmpeg relay that copies video and re-encodes audio keeps its outputs
//! in step by timestamp, so a camera whose audio clock drifts holds the
//! video back by the drift, a delay that grows for as long as it runs.

use std::num::NonZeroU16;

use retina::codec::{AudioParameters, Depacketizer, ParametersRef};

use crate::av::{AudioDecoder, AudioEncoder};
use crate::media::{Codec, Track};

pub struct AudioConversion {
    decoder: AudioDecoder,
    encoder: AudioEncoder,
    /// The converted track.
    pub track: Track,
    source_rate: u32,
    /// The first source frame's time on the converted clock.
    offset: Option<i64>,
    samples: Vec<i16>,
}

impl AudioConversion {
    /// Re-encodes even audio already in the target codec, as go2rtc's
    /// `#audio=aac` did: some cameras send AAC that browsers can't decode.
    pub fn new(track: &Track, target: Codec) -> Result<Self, String> {
        let (rate, channels) = match target {
            Codec::Aac => (track.clock_rate, track.channels.clamp(1, 2)),
            Codec::Opus => (48000, 2),
            other => return Err(format!("can't convert audio to {}", other.name())),
        };
        let extradata = track
            .audio
            .as_ref()
            .map(|a| a.extra_data().to_vec())
            .unwrap_or_default();
        let decoder = AudioDecoder::new(
            track.codec,
            &extradata,
            track.clock_rate,
            track.channels,
            rate,
            channels,
        )?;
        let encoder = match target {
            Codec::Aac => AudioEncoder::aac(rate, channels)?,
            _ => AudioEncoder::opus(channels)?,
        };
        let parameters = parameters(target, rate, channels, &encoder.extradata())?;

        Ok(Self {
            decoder,
            encoder,
            track: Track {
                codec: target,
                clock_rate: rate,
                channels,
                video: None,
                audio: Some(parameters),
            },
            source_rate: track.clock_rate.max(1),
            offset: None,
            samples: Vec::new(),
        })
    }

    /// Converts one source frame, returning the frames completed with their
    /// pts on the converted track's clock.
    pub fn convert(&mut self, pts: i64, data: &[u8]) -> Result<Vec<(i64, Vec<u8>)>, String> {
        let rate = self.track.clock_rate as i64;
        let offset = *self
            .offset
            .get_or_insert(pts * rate / self.source_rate as i64);

        self.samples.clear();
        self.decoder.decode(data, &mut self.samples)?;

        Ok(self
            .encoder
            .encode(&self.samples)?
            .into_iter()
            .map(|(pts, packet)| (pts + offset, packet))
            .collect())
    }
}

/// The parameters of an encoder's output, as retina reports them for a
/// stream that announced it.
fn parameters(
    codec: Codec,
    rate: u32,
    channels: u16,
    extradata: &[u8],
) -> Result<AudioParameters, String> {
    let (encoding, fmtp) = match codec {
        Codec::Aac => {
            let config: String = extradata.iter().map(|b| format!("{b:02x}")).collect();
            (
                "mpeg4-generic",
                Some(format!(
                    "streamtype=5;profile-level-id=1;mode=AAC-hbr;sizelength=13;\
                     indexlength=3;indexdeltalength=3;config={config}"
                )),
            )
        }
        _ => ("opus", None),
    };
    let depacketizer = Depacketizer::new(
        "audio",
        encoding,
        rate,
        NonZeroU16::new(channels),
        fmtp.as_deref(),
    )?;

    match depacketizer.parameters() {
        Some(ParametersRef::Audio(parameters)) => Ok(parameters.clone()),
        _ => Err(format!("no parameters for {}", codec.name())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pcma() -> Track {
        let depacketizer =
            Depacketizer::new("audio", "pcma", 8000, NonZeroU16::new(1), None).unwrap();
        let Some(ParametersRef::Audio(parameters)) = depacketizer.parameters() else {
            panic!("no parameters");
        };

        Track {
            codec: Codec::Pcma,
            clock_rate: 8000,
            channels: 1,
            video: None,
            audio: Some(parameters.clone()),
        }
    }

    #[test]
    fn aac_is_reencoded() {
        // AAC from a camera, made here by encoding G.711
        let mut camera = AudioConversion::new(&pcma(), Codec::Aac).unwrap();
        let mut aac = Vec::new();
        for i in 0..80 {
            aac.extend(camera.convert(i * 160, &[0xd5; 160]).unwrap());
        }

        let mut conversion = AudioConversion::new(&camera.track, Codec::Aac).unwrap();
        let frames: Vec<_> = aac
            .iter()
            .flat_map(|(pts, data)| conversion.convert(*pts, data).unwrap())
            .collect();

        assert_eq!(conversion.track.codec, Codec::Aac);
        assert_eq!(conversion.track.clock_rate, 8000);
        assert!(frames.len() >= 6, "{} frames", frames.len());
        assert!(frames.windows(2).all(|w| w[1].0 - w[0].0 == 1024));
    }

    #[test]
    fn pcma_becomes_aac_on_the_source_clock() {
        let mut conversion = AudioConversion::new(&pcma(), Codec::Aac).unwrap();

        assert_eq!(conversion.track.codec, Codec::Aac);
        assert_eq!(conversion.track.clock_rate, 8000);
        let extra = conversion
            .track
            .audio
            .as_ref()
            .unwrap()
            .extra_data()
            .to_vec();
        // AAC LC (2) at 8 kHz (index 11), mono
        assert_eq!(&extra[..2], &[0x15, 0x88]);

        // 800 ms of silence from a source that started at 8 s
        let mut frames = Vec::new();
        for i in 0..40 {
            frames.extend(conversion.convert(64000 + i * 160, &[0xd5; 160]).unwrap());
        }

        assert!(frames.len() >= 4, "{} frames", frames.len());
        // the encoder's priming frame comes first, one frame early
        assert_eq!(frames[0].0, 64000 - 1024);
        assert!(frames.windows(2).all(|w| w[1].0 - w[0].0 == 1024));
    }

    #[test]
    fn opus_runs_at_48_khz_stereo() {
        let conversion = AudioConversion::new(&pcma(), Codec::Opus).unwrap();

        assert_eq!(conversion.track.clock_rate, 48000);
        assert_eq!(conversion.track.channels, 2);
    }
}
