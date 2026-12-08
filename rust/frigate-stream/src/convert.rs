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

/// Drift between incoming source PTS and the encoder's sample-counted clock
/// allowed before re-anchoring, in milliseconds. Keeps output PTS contiguous
/// through normal RTP jitter while preventing unbounded A/V divergence.
const MAX_DRIFT_MS: i64 = 80;

pub struct AudioConversion {
    decoder: AudioDecoder,
    encoder: AudioEncoder,
    /// The converted track.
    pub track: Track,
    source_rate: u32,
    /// Offset from the encoder's sample-counted clock to the output PTS clock.
    offset: Option<i64>,
    /// Last emitted packet PTS, used to guarantee strict monotonicity.
    last_pts: Option<i64>,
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
            last_pts: None,
            samples: Vec::new(),
        })
    }

    fn scale_pts(&self, pts: i64) -> i64 {
        (i128::from(pts) * i128::from(self.track.clock_rate) / i128::from(self.source_rate)) as i64
    }

    fn max_drift(&self) -> i64 {
        (i64::from(self.track.clock_rate) * MAX_DRIFT_MS / 1000).max(1)
    }

    /// Converts one source frame, returning the frames completed with their
    /// pts anchored to the source clock on the converted track's clock rate.
    pub fn convert(&mut self, pts: i64, data: &[u8]) -> Result<Vec<(i64, Vec<u8>)>, String> {
        self.samples.clear();
        self.decoder.decode(data, &mut self.samples)?;

        if self.samples.is_empty() {
            return Ok(Vec::new());
        }

        let in_pts = self.scale_pts(pts);
        let pos = self.encoder.stream_position();
        let mut offset = *self.offset.get_or_insert(in_pts - pos);
        let mut drift = in_pts - (pos + offset);
        let max_drift = self.max_drift();

        if drift > max_drift {
            // Source clock is ahead (forward clock skew or skipped/dropped
            // input packets): re-anchor immediately; forward shifts preserve
            // monotonicity.
            offset += drift;
            self.offset = Some(offset);
            drift = 0;
        }

        let encoded = self.encoder.encode(&self.samples)?;
        if encoded.is_empty() {
            return Ok(Vec::new());
        }

        let min_step = (self.encoder.frame_size() as i64 / 2).max(1);
        let mut out = Vec::with_capacity(encoded.len());

        for (pkt_pts, packet) in encoded {
            if drift < -max_drift {
                // Source clock is behind (slow camera audio crystal): step the
                // offset back gently across packets while keeping output PTS
                // strictly increasing.
                let candidate = pkt_pts + offset;
                let headroom = match self.last_pts {
                    Some(last) => (candidate - (last + min_step)).max(0),
                    None => -drift,
                };
                let step = (-drift).min(headroom);
                offset -= step;
                drift += step;
                self.offset = Some(offset);
            }

            let mapped = pkt_pts + offset;
            let out_pts = match self.last_pts {
                Some(last) if mapped <= last => last + 1,
                _ => mapped,
            };
            self.last_pts = Some(out_pts);
            out.push((out_pts, packet));
        }

        Ok(out)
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

    #[test]
    fn forward_clock_skew_does_not_accumulate_drift() {
        let mut baseline = AudioConversion::new(&pcma(), Codec::Aac).unwrap();
        let mut skewed = AudioConversion::new(&pcma(), Codec::Aac).unwrap();
        let max_drift = skewed.max_drift();

        // Source clock runs 5% fast (+8 samples per 160-sample packet): over
        // 2000 packets (40 s), unanchored sample counting would drift by 2.0 s (16000 ticks).
        let mut base_last_out = 0i64;
        let mut last_out = None;
        let mut base_in = 0i64;
        let mut skewed_in = 0i64;
        for i in 0..2000i64 {
            base_in = i * 160;
            skewed_in = i * 168;
            for (pts, _) in baseline.convert(base_in, &[0xd5; 160]).unwrap() {
                base_last_out = pts;
            }
            for (pts, _) in skewed.convert(skewed_in, &[0xd5; 160]).unwrap() {
                if let Some(prev) = last_out {
                    assert!(pts > prev, "pts went backward: {pts} <= {prev}");
                }
                last_out = Some(pts);
            }
        }

        let base_lag = base_in - base_last_out;
        let skewed_lag = skewed_in - last_out.expect("emitted packets");
        let residual_drift = (skewed_lag - base_lag).abs();
        assert!(
            residual_drift <= max_drift,
            "forward skew accumulated unbounded drift: residual={residual_drift}, max={max_drift}"
        );
    }

    #[test]
    fn backward_clock_skew_stays_monotonic_and_bounded() {
        let mut baseline = AudioConversion::new(&pcma(), Codec::Aac).unwrap();
        let mut skewed = AudioConversion::new(&pcma(), Codec::Aac).unwrap();
        let max_drift = skewed.max_drift();

        // Source clock runs 5% slow (-8 samples per 160-sample packet): over
        // 2000 packets (40 s), unanchored sample counting would overshoot by 2.0 s (16000 ticks).
        let mut base_last_out = 0i64;
        let mut last_out = None;
        let mut base_in = 0i64;
        let mut skewed_in = 0i64;
        for i in 0..2000i64 {
            base_in = i * 160;
            skewed_in = i * 152;
            for (pts, _) in baseline.convert(base_in, &[0xd5; 160]).unwrap() {
                base_last_out = pts;
            }
            for (pts, _) in skewed.convert(skewed_in, &[0xd5; 160]).unwrap() {
                if let Some(prev) = last_out {
                    assert!(pts > prev, "pts went backward: {pts} <= {prev}");
                }
                last_out = Some(pts);
            }
        }

        let base_lag = base_in - base_last_out;
        let skewed_lag = skewed_in - last_out.expect("emitted packets");
        let residual_drift = (skewed_lag - base_lag).abs();
        assert!(
            residual_drift <= max_drift,
            "backward skew accumulated unbounded drift: residual={residual_drift}, max={max_drift}"
        );
    }

    #[test]
    fn dropped_input_packets_reanchor_pts() {
        let mut baseline = AudioConversion::new(&pcma(), Codec::Aac).unwrap();
        let mut dropped = AudioConversion::new(&pcma(), Codec::Aac).unwrap();
        let max_drift = dropped.max_drift();

        let mut base_pts = Vec::new();
        let mut drop_pts = Vec::new();
        for i in 0..40i64 {
            base_pts.extend(
                baseline
                    .convert(i * 160, &[0xd5; 160])
                    .unwrap()
                    .into_iter()
                    .map(|(pts, _)| pts),
            );
            drop_pts.extend(
                dropped
                    .convert(i * 160, &[0xd5; 160])
                    .unwrap()
                    .into_iter()
                    .map(|(pts, _)| pts),
            );
        }

        // Simulate 2.0 s (16000 ticks at 8 kHz) of dropped/undecodable packets
        let drop_ticks = 16_000i64;
        for i in 40..80i64 {
            base_pts.extend(
                baseline
                    .convert(i * 160, &[0xd5; 160])
                    .unwrap()
                    .into_iter()
                    .map(|(pts, _)| pts),
            );
            drop_pts.extend(
                dropped
                    .convert(i * 160 + drop_ticks, &[0xd5; 160])
                    .unwrap()
                    .into_iter()
                    .map(|(pts, _)| pts),
            );
        }

        assert!(drop_pts.windows(2).all(|w| w[1] > w[0]));
        let shift = *drop_pts.last().unwrap() - *base_pts.last().unwrap();
        assert!(
            (shift - drop_ticks).abs() <= max_drift,
            "dropped packets did not reanchor PTS: shift={shift}, expected={drop_ticks}"
        );
    }
}
