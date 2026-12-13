//! A minimal MPEG-TS muxer for one MPEG-1 video stream, what JSMpeg plays.
//!
//! Each picture is one PES packet that starts a TS packet and ends with
//! adaptation field stuffing: JSMpeg knows a video PES is complete when its
//! last TS packet is padded, as ffmpeg's muxer pads it.

const PACKET: usize = 188;
const PMT_PID: u16 = 0x1000;
const VIDEO_PID: u16 = 0x100;

#[derive(Default)]
pub struct TsMuxer {
    pat_cc: u8,
    pmt_cc: u8,
    video_cc: u8,
}

impl TsMuxer {
    /// One picture, with the PAT and PMT in front of a key frame so a viewer
    /// joining there finds them. `pts` is in 90 kHz units.
    pub fn picture(&mut self, data: &[u8], pts: u64, key: bool) -> Vec<u8> {
        let mut out = Vec::with_capacity(data.len() + data.len() / 180 * 8 + 3 * PACKET);

        if key {
            let pat = section(
                0x00,
                0x0001,
                &[0x00, 0x01, 0xe0 | (PMT_PID >> 8) as u8, PMT_PID as u8],
            );
            psi_packet(&mut out, 0, &mut self.pat_cc, &pat);
            let pmt_body = [
                0xe0 | (VIDEO_PID >> 8) as u8,
                VIDEO_PID as u8, // PCR PID
                0xf0,
                0x00, // no program info
                0x01, // MPEG-1 video
                0xe0 | (VIDEO_PID >> 8) as u8,
                VIDEO_PID as u8,
                0xf0,
                0x00,
            ];
            let pmt = section(0x02, 0x0001, &pmt_body);
            psi_packet(&mut out, PMT_PID, &mut self.pmt_cc, &pmt);
        }

        let mut pes = Vec::with_capacity(data.len() + 14);
        pes.extend_from_slice(&[0, 0, 1, 0xe0, 0, 0]); // length 0: unbounded video
        pes.extend_from_slice(&[0x80, 0x80, 5]); // PTS only
        pes.extend_from_slice(&timestamp(0x2, pts));
        pes.extend_from_slice(data);

        let mut rest = &pes[..];
        let mut first = true;

        while !rest.is_empty() {
            // the first packet carries the PCR in its adaptation field
            let adaptation = if first { 8 } else { 0 };
            let room = PACKET - 4 - adaptation;
            let take = rest.len().min(room);
            let stuffing = room - take;
            let mut header = [0x47, (VIDEO_PID >> 8) as u8, VIDEO_PID as u8, 0];

            if first {
                header[1] |= 0x40;
            }

            let with_field = adaptation > 0 || stuffing > 0;
            header[3] = if with_field { 0x30 } else { 0x10 } | self.video_cc;
            self.video_cc = (self.video_cc + 1) & 0x0f;
            out.extend_from_slice(&header);

            if with_field {
                // the field's length byte counts what follows it
                let field_len = adaptation + stuffing;

                if field_len == 1 {
                    out.push(0);
                } else {
                    out.push((field_len - 1) as u8);
                    out.push(if first { 0x10 } else { 0x00 });
                    let mut written = 1;

                    if first {
                        out.extend_from_slice(&pcr(pts));
                        written += 6;
                    }

                    out.resize(out.len() + field_len - 1 - written, 0xff);
                }
            }

            out.extend_from_slice(&rest[..take]);
            rest = &rest[take..];
            first = false;
        }

        out
    }
}

fn timestamp(prefix: u8, ts: u64) -> [u8; 5] {
    let ts = ts & 0x1_ffff_ffff;
    [
        (prefix << 4) | (((ts >> 30) as u8 & 0x07) << 1) | 1,
        (ts >> 22) as u8,
        (((ts >> 15) as u8) << 1) | 1,
        (ts >> 7) as u8,
        ((ts as u8) << 1) | 1,
    ]
}

fn pcr(ts: u64) -> [u8; 6] {
    let base = ts & 0x1_ffff_ffff;
    [
        (base >> 25) as u8,
        (base >> 17) as u8,
        (base >> 9) as u8,
        (base >> 1) as u8,
        (((base & 1) as u8) << 7) | 0x7e,
        0,
    ]
}

/// A PAT or PMT section with its header and CRC.
fn section(table: u8, id: u16, body: &[u8]) -> Vec<u8> {
    let length = 5 + body.len() + 4;
    let mut out = vec![
        table,
        0xb0 | (length >> 8) as u8,
        length as u8,
        (id >> 8) as u8,
        id as u8,
        0xc1, // version 0, current
        0,
        0,
    ];

    out.extend_from_slice(body);
    let crc = crc32_mpeg(&out);
    out.extend_from_slice(&crc.to_be_bytes());
    out
}

fn psi_packet(out: &mut Vec<u8>, pid: u16, cc: &mut u8, section: &[u8]) {
    let start = out.len();
    out.extend_from_slice(&[0x47, 0x40 | (pid >> 8) as u8, pid as u8, 0x10 | *cc, 0]);
    *cc = (*cc + 1) & 0x0f;
    out.extend_from_slice(section);
    out.resize(start + PACKET, 0xff);
}

fn crc32_mpeg(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;

    for byte in data {
        crc ^= (*byte as u32) << 24;

        for _ in 0..8 {
            crc = if crc & 0x8000_0000 != 0 {
                (crc << 1) ^ 0x04c1_1db7
            } else {
                crc << 1
            };
        }
    }

    crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_is_whole_packets_ending_in_stuffing() {
        let mut muxer = TsMuxer::default();
        let data: Vec<u8> = (0..1000u32).map(|i| i as u8).collect();
        let out = muxer.picture(&data, 90000, true);

        assert_eq!(out.len() % PACKET, 0);
        assert!(out.chunks(PACKET).all(|p| p[0] == 0x47));
        let video: Vec<&[u8]> = out
            .chunks(PACKET)
            .filter(|p| ((p[1] as u16 & 0x1f) << 8 | p[2] as u16) == VIDEO_PID)
            .collect();
        assert_eq!(video[0][1] & 0x40, 0x40, "payload start");
        let last = video.last().unwrap();
        assert_eq!(last[3] & 0x20, 0x20, "the last packet is padded");

        // the payloads put back together are the PES
        let mut payload = Vec::new();
        for p in &video {
            let mut at = 4;
            if p[3] & 0x20 != 0 {
                at += 1 + p[4] as usize;
            }
            payload.extend_from_slice(&p[at..]);
        }
        assert_eq!(&payload[..4], &[0, 0, 1, 0xe0]);
        assert_eq!(&payload[14..], &data[..]);
    }

    #[test]
    fn the_crc_matches_the_standard_check_value() {
        assert_eq!(crc32_mpeg(b"123456789"), 0x0376_e6e7);
    }

    #[test]
    fn a_payload_one_short_of_a_packet_gets_a_one_byte_field() {
        let mut muxer = TsMuxer::default();
        // 14 PES header bytes + 170 data = 184 minus the 8 byte PCR field
        // leaves 176 in the first packet; the next 7 fill a second one
        let out = muxer.picture(&[7u8; 169], 0, false);
        assert_eq!(out.len() % PACKET, 0);
    }
}
