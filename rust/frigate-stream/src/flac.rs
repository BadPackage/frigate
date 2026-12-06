//! G.711 audio as FLAC, which MSE plays and MP4 can carry, as go2rtc does.
//!
//! The FLAC frames are verbatim (uncompressed): the point is the container,
//! not the size, and G.711 is tiny anyway.

/// A-law byte to 16-bit linear PCM (ITU-T G.711).
pub fn alaw_to_linear(byte: u8) -> i16 {
    let a = byte ^ 0x55;
    let mut t = ((a & 0x0f) as i16) << 4;
    let segment = (a & 0x70) >> 4;

    match segment {
        0 => t += 8,
        1 => t += 0x108,
        _ => {
            t += 0x108;
            t <<= segment - 1;
        }
    }

    if a & 0x80 != 0 { t } else { -t }
}

/// µ-law byte to 16-bit linear PCM (ITU-T G.711).
pub fn ulaw_to_linear(byte: u8) -> i16 {
    let u = !byte;
    let mut t = (((u & 0x0f) as i16) << 3) + 0x84;
    t <<= (u & 0x70) >> 4;

    if u & 0x80 != 0 { 0x84 - t } else { t - 0x84 }
}

/// The 34 byte STREAMINFO block for 16-bit audio of unknown length.
pub fn stream_info(rate: u32, channels: u16) -> [u8; 34] {
    let mut out = [0u8; 34];
    out[0..2].copy_from_slice(&16u16.to_be_bytes()); // min block size
    out[2..4].copy_from_slice(&65535u16.to_be_bytes()); // max block size
    // min and max frame size (bytes 4..10) unknown
    // 20 bits rate, 3 bits channels - 1, 5 bits bits per sample - 1, 36 bits
    // total samples (unknown)
    let packed: u64 =
        ((rate as u64 & 0xfffff) << 44) | (((channels as u64 - 1) & 0x7) << 41) | (15 << 36);
    out[10..18].copy_from_slice(&packed.to_be_bytes());
    // MD5 (bytes 18..34) unknown
    out
}

fn crc8(data: &[u8]) -> u8 {
    let mut crc = 0u8;

    for byte in data {
        crc ^= byte;

        for _ in 0..8 {
            crc = if crc & 0x80 != 0 {
                (crc << 1) ^ 0x07
            } else {
                crc << 1
            };
        }
    }

    crc
}

fn crc16(data: &[u8]) -> u16 {
    let mut crc = 0u16;

    for byte in data {
        crc ^= (*byte as u16) << 8;

        for _ in 0..8 {
            crc = if crc & 0x8000 != 0 {
                (crc << 1) ^ 0x8005
            } else {
                crc << 1
            };
        }
    }

    crc
}

/// FLAC's UTF-8 like coding of a frame's first sample number.
fn coded_number(out: &mut Vec<u8>, n: u64) {
    if n < 0x80 {
        out.push(n as u8);
        return;
    }

    let mut bytes = 2;

    while bytes < 7 && n >= 1u64 << (5 * bytes + 1) {
        bytes += 1;
    }

    let lead_mask = !(0xffu8 >> bytes);
    out.push(lead_mask | (n >> (6 * (bytes - 1))) as u8);

    for i in (0..bytes - 1).rev() {
        out.push(0x80 | ((n >> (6 * i)) & 0x3f) as u8);
    }
}

/// One FLAC frame of interleaved 16-bit samples, starting at sample `first`.
pub fn frame(samples: &[i16], channels: u16, first: u64) -> Vec<u8> {
    let channels = channels.max(1) as usize;
    let block = samples.len() / channels;
    let mut out = Vec::with_capacity(samples.len() * 2 + 16);

    // sync, variable block size; block size in 16 bits at the end, rate
    // from STREAMINFO; independent channels, 16 bits per sample
    out.extend_from_slice(&[0xff, 0xf9, 0x70, (((channels - 1) as u8) << 4) | 0x08]);
    coded_number(&mut out, first);
    out.extend_from_slice(&((block.max(1) - 1) as u16).to_be_bytes());
    out.push(crc8(&out));

    for channel in 0..channels {
        out.push(0x02); // verbatim subframe

        for i in 0..block {
            out.extend_from_slice(&samples[i * channels + channel].to_be_bytes());
        }
    }

    let crc = crc16(&out);
    out.extend_from_slice(&crc.to_be_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g711_decodes_to_the_reference_values() {
        assert_eq!(alaw_to_linear(0xd5), 8);
        assert_eq!(alaw_to_linear(0x55), -8);
        assert_eq!(alaw_to_linear(0xaa), 32256);
        assert_eq!(ulaw_to_linear(0xff), 0);
        assert_eq!(ulaw_to_linear(0x80), 32124);
        assert_eq!(ulaw_to_linear(0x00), -32124);
    }

    #[test]
    fn sample_numbers_use_utf8_coding() {
        let mut out = Vec::new();
        coded_number(&mut out, 0x7f);
        coded_number(&mut out, 0x80);
        coded_number(&mut out, 0x800);

        assert_eq!(out, vec![0x7f, 0xc2, 0x80, 0xe0, 0xa0, 0x80]);
    }

    #[test]
    fn crcs_match_flacs_polynomials() {
        // CRC-8/SMBUS and CRC-16/UMTS (FLAC's) of "123456789"
        assert_eq!(crc8(b"123456789"), 0xf4);
        assert_eq!(crc16(b"123456789"), 0xfee8);
    }

    #[test]
    fn stream_info_packs_rate_and_channels() {
        let info = stream_info(8000, 1);
        // 8000 = 0x01f40 in the top 20 bits of bytes 10..
        assert_eq!(&info[10..13], &[0x01, 0xf4, 0x00]);
        assert_eq!(info[12] & 0x0f, 0); // one channel
        assert_eq!(info[13] >> 4, 0xf); // 16 bits per sample
    }
}
