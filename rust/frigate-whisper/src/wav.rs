//! Minimal 16 kHz PCM16 RIFF/WAVE decoder for Whisper transcription.

const EXPECTED_SAMPLE_RATE: u32 = 16_000;
const WAVE_FORMAT_PCM: u16 = 1;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;
/// KSDATAFORMAT_SUBTYPE_PCM GUID in little-endian wire layout.
const SUBTYPE_PCM_GUID: [u8; 16] = [
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

#[derive(Clone, Copy)]
struct WavFormat {
    channels: usize,
}

fn parse_fmt_chunk(body: &[u8]) -> Result<WavFormat, String> {
    if body.len() < 16 {
        return Err(format!(
            "WAV fmt chunk is too short ({} bytes, expected at least 16)",
            body.len()
        ));
    }

    let audio_format = u16::from_le_bytes([body[0], body[1]]);
    let channels = u16::from_le_bytes([body[2], body[3]]);
    let sample_rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
    let bits_per_sample = u16::from_le_bytes([body[14], body[15]]);

    match audio_format {
        WAVE_FORMAT_PCM => {}
        WAVE_FORMAT_EXTENSIBLE => {
            if body.len() < 40 {
                return Err(format!(
                    "WAV extensible fmt chunk is too short ({} bytes, expected at least 40)",
                    body.len()
                ));
            }
            if body[24..40] != SUBTYPE_PCM_GUID {
                return Err("unsupported WAV extensible subformat, expected PCM".to_string());
            }
        }
        other => {
            return Err(format!(
                "unsupported WAV audio format {other}, expected PCM (1)"
            ));
        }
    }

    if channels == 0 {
        return Err("WAV file has 0 channels".to_string());
    }

    if bits_per_sample != 16 {
        return Err(format!(
            "unsupported WAV bit depth {bits_per_sample}, expected 16-bit PCM"
        ));
    }

    if sample_rate != EXPECTED_SAMPLE_RATE {
        return Err(format!(
            "unsupported WAV sample rate {sample_rate} Hz, expected {EXPECTED_SAMPLE_RATE} Hz"
        ));
    }

    Ok(WavFormat {
        channels: channels as usize,
    })
}

/// Decodes a 16 kHz 16-bit little-endian PCM RIFF/WAVE buffer into mono `f32`
/// samples in `[-1.0, 1.0)`.
///
/// Multi-channel inputs are averaged to mono. Unpatched `0xFFFFFFFF` chunk
/// sizes (such as those produced by `ffmpeg` writing to a pipe) are handled by
/// reading through the end of `data`.
pub fn decode_wav_pcm16(data: &[u8]) -> Result<Vec<f32>, String> {
    if data.len() < 12 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err("invalid WAV header: expected RIFF/WAVE".to_string());
    }

    let mut fmt: Option<WavFormat> = None;
    let mut pcm: Option<&[u8]> = None;
    let mut pos = 12usize;

    while pos + 8 <= data.len() {
        let chunk_id = &data[pos..pos + 4];
        let raw_size =
            u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]]);
        let body_start = pos + 8;

        match chunk_id {
            b"fmt " => {
                if raw_size == u32::MAX {
                    return Err("WAV fmt chunk has unpatched size".to_string());
                }
                let size = raw_size as usize;
                let Some(body_end) = body_start.checked_add(size) else {
                    return Err("WAV fmt chunk size overflowed".to_string());
                };
                if body_end > data.len() {
                    return Err("truncated WAV fmt chunk".to_string());
                }
                fmt = Some(parse_fmt_chunk(&data[body_start..body_end])?);
            }
            b"data" => {
                let body_end = if raw_size == u32::MAX {
                    data.len()
                } else {
                    body_start.saturating_add(raw_size as usize).min(data.len())
                };
                pcm = Some(&data[body_start..body_end]);
                if raw_size == u32::MAX {
                    break;
                }
            }
            _ => {
                if raw_size == u32::MAX {
                    break;
                }
            }
        }

        let size = raw_size as usize;
        let padded = size.saturating_add(size & 1);
        pos = match body_start.checked_add(padded) {
            Some(next) => next,
            None => break,
        };
    }

    let fmt = fmt.ok_or_else(|| "WAV file has no fmt chunk".to_string())?;
    let pcm = pcm.ok_or_else(|| "WAV file has no data chunk".to_string())?;

    if fmt.channels == 1 {
        Ok(pcm
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| i16::from_le_bytes(*b) as f32 / 32768.0)
            .collect())
    } else {
        let frame_bytes = fmt.channels * 2;
        let scale = fmt.channels as f32 * 32768.0;
        Ok(pcm
            .chunks_exact(frame_bytes)
            .map(|frame| {
                let sum: f32 = frame
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| i16::from_le_bytes(*b) as f32)
                    .sum();
                sum / scale
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_wav(
        audio_format: u16,
        channels: u16,
        sample_rate: u32,
        bits_per_sample: u16,
        extra_chunks: &[(&[u8; 4], &[u8])],
        samples: &[i16],
        unpatched_sizes: bool,
    ) -> Vec<u8> {
        let mut fmt_body = Vec::new();
        fmt_body.extend_from_slice(&audio_format.to_le_bytes());
        fmt_body.extend_from_slice(&channels.to_le_bytes());
        fmt_body.extend_from_slice(&sample_rate.to_le_bytes());
        let byte_rate = sample_rate * channels as u32 * (bits_per_sample as u32 / 8);
        fmt_body.extend_from_slice(&byte_rate.to_le_bytes());
        let block_align = channels * (bits_per_sample / 8);
        fmt_body.extend_from_slice(&block_align.to_le_bytes());
        fmt_body.extend_from_slice(&bits_per_sample.to_le_bytes());

        let mut data_body = Vec::with_capacity(samples.len() * 2);
        for &s in samples {
            data_body.extend_from_slice(&s.to_le_bytes());
        }

        let mut body = Vec::new();
        body.extend_from_slice(b"WAVE");
        body.extend_from_slice(b"fmt ");
        body.extend_from_slice(&(fmt_body.len() as u32).to_le_bytes());
        body.extend_from_slice(&fmt_body);

        for (id, payload) in extra_chunks {
            body.extend_from_slice(*id);
            body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            body.extend_from_slice(payload);
            if payload.len() % 2 == 1 {
                body.push(0);
            }
        }

        body.extend_from_slice(b"data");
        let data_size = if unpatched_sizes {
            u32::MAX
        } else {
            data_body.len() as u32
        };
        body.extend_from_slice(&data_size.to_le_bytes());
        body.extend_from_slice(&data_body);

        let mut out = Vec::with_capacity(8 + body.len());
        out.extend_from_slice(b"RIFF");
        let riff_size = if unpatched_sizes {
            u32::MAX
        } else {
            body.len() as u32
        };
        out.extend_from_slice(&riff_size.to_le_bytes());
        out.extend_from_slice(&body);
        out
    }

    #[test]
    fn decodes_mono_16khz_pcm16() {
        let samples = [0i16, 16384, -16384, -32768, 32767];
        let wav = build_wav(1, 1, 16000, 16, &[], &samples, false);
        let decoded = decode_wav_pcm16(&wav).unwrap();

        assert_eq!(decoded.len(), samples.len());
        assert_eq!(decoded[0], 0.0);
        assert!((decoded[1] - 0.5).abs() < 1e-6);
        assert!((decoded[2] + 0.5).abs() < 1e-6);
        assert_eq!(decoded[3], -1.0);
        assert!((decoded[4] - (32767.0 / 32768.0)).abs() < 1e-6);
    }

    #[test]
    fn downmixes_stereo_and_multichannel_to_mono() {
        // Stereo: (16384, 0) -> 0.25, (-16384, 16384) -> 0.0, (-32768, -32768) -> -1.0
        let stereo = [16384i16, 0, -16384, 16384, -32768, -32768];
        let wav = build_wav(1, 2, 16000, 16, &[], &stereo, false);
        let decoded = decode_wav_pcm16(&wav).unwrap();
        assert_eq!(decoded.len(), 3);
        assert!((decoded[0] - 0.25).abs() < 1e-6);
        assert!(decoded[1].abs() < 1e-6);
        assert!((decoded[2] + 1.0).abs() < 1e-6);

        // 4 channels: (32768/2, 32768/2, 0, 0) -> 0.25
        let quad = [16384i16, 16384, 0, 0];
        let wav = build_wav(1, 4, 16000, 16, &[], &quad, false);
        let decoded = decode_wav_pcm16(&wav).unwrap();
        assert_eq!(decoded.len(), 1);
        assert!((decoded[0] - 0.25).abs() < 1e-6);
    }

    #[test]
    fn skips_extra_and_odd_length_chunks_before_data() {
        let samples = [8192i16, -8192];
        let wav = build_wav(
            1,
            1,
            16000,
            16,
            &[(b"LIST", b"odd"), (b"JUNK", b"01234567")],
            &samples,
            false,
        );
        let decoded = decode_wav_pcm16(&wav).unwrap();
        assert_eq!(decoded.len(), 2);
        assert!((decoded[0] - 0.25).abs() < 1e-6);
        assert!((decoded[1] + 0.25).abs() < 1e-6);
    }

    #[test]
    fn handles_unpatched_ffffffff_sizes() {
        let samples = [16384i16, -16384, 0];
        let wav = build_wav(1, 1, 16000, 16, &[(b"LIST", b"INFO1234")], &samples, true);
        let decoded = decode_wav_pcm16(&wav).unwrap();
        assert_eq!(decoded.len(), 3);
        assert!((decoded[0] - 0.5).abs() < 1e-6);
        assert!((decoded[1] + 0.5).abs() < 1e-6);
        assert_eq!(decoded[2], 0.0);
    }

    #[test]
    fn accepts_extensible_pcm_format() {
        let mut fmt_body = Vec::with_capacity(40);
        fmt_body.extend_from_slice(&WAVE_FORMAT_EXTENSIBLE.to_le_bytes());
        fmt_body.extend_from_slice(&1u16.to_le_bytes());
        fmt_body.extend_from_slice(&16000u32.to_le_bytes());
        fmt_body.extend_from_slice(&32000u32.to_le_bytes());
        fmt_body.extend_from_slice(&2u16.to_le_bytes());
        fmt_body.extend_from_slice(&16u16.to_le_bytes());
        fmt_body.extend_from_slice(&22u16.to_le_bytes()); // cbSize
        fmt_body.extend_from_slice(&16u16.to_le_bytes()); // wValidBitsPerSample
        fmt_body.extend_from_slice(&4u32.to_le_bytes()); // dwChannelMask
        fmt_body.extend_from_slice(&SUBTYPE_PCM_GUID);

        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&0u32.to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&(fmt_body.len() as u32).to_le_bytes());
        wav.extend_from_slice(&fmt_body);
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&2u32.to_le_bytes());
        wav.extend_from_slice(&16384i16.to_le_bytes());

        let decoded = decode_wav_pcm16(&wav).unwrap();
        assert_eq!(decoded.len(), 1);
        assert!((decoded[0] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn rejects_invalid_headers_and_unsupported_formats() {
        assert!(decode_wav_pcm16(b"short").is_err());
        assert!(decode_wav_pcm16(b"NOT_RIFFWAVE").is_err());
        assert!(decode_wav_pcm16(b"RIFF\x00\x00\x00\x00AVI ").is_err());

        // Unsupported sample rate (44100 Hz)
        let bad_rate = build_wav(1, 1, 44100, 16, &[], &[0], false);
        assert!(decode_wav_pcm16(&bad_rate).unwrap_err().contains("44100"));

        // Unsupported bit depth (8-bit)
        let bad_bits = build_wav(1, 1, 16000, 8, &[], &[0], false);
        assert!(decode_wav_pcm16(&bad_bits).unwrap_err().contains("8"));

        // Unsupported audio format (IEEE float = 3)
        let bad_fmt = build_wav(3, 1, 16000, 16, &[], &[0], false);
        assert!(decode_wav_pcm16(&bad_fmt).unwrap_err().contains("format 3"));

        // Zero channels
        let zero_ch = build_wav(1, 0, 16000, 16, &[], &[], false);
        assert!(decode_wav_pcm16(&zero_ch).is_err());

        // Missing data chunk
        let mut no_data = Vec::new();
        no_data.extend_from_slice(b"RIFF\x24\x00\x00\x00WAVEfmt ");
        no_data.extend_from_slice(&16u32.to_le_bytes());
        no_data.extend_from_slice(&1u16.to_le_bytes());
        no_data.extend_from_slice(&1u16.to_le_bytes());
        no_data.extend_from_slice(&16000u32.to_le_bytes());
        no_data.extend_from_slice(&32000u32.to_le_bytes());
        no_data.extend_from_slice(&2u16.to_le_bytes());
        no_data.extend_from_slice(&16u16.to_le_bytes());
        assert!(decode_wav_pcm16(&no_data).unwrap_err().contains("no data"));
    }
}
