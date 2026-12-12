//! Reading the sample tables of a progressive MP4 recording.
//!
//! Only the first video and the first audio track matter. Edit lists are
//! ignored: recordings start at zero, and the playlist timeline comes from
//! the mapping, not from the file.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Video,
    Audio,
}

#[derive(Debug)]
pub struct Sample {
    pub dts: u64,
    pub duration: u32,
    /// Composition offset (pts - dts)
    pub cts: i32,
    pub size: u32,
    pub offset: u64,
    pub sync: bool,
}

#[derive(Debug)]
pub struct Track {
    pub kind: Kind,
    pub timescale: u32,
    /// The first sample entry of the stsd, as stored
    pub entry: Vec<u8>,
    pub samples: Vec<Sample>,
}

#[derive(Debug, Default)]
pub struct Movie {
    pub video: Option<Track>,
    pub audio: Option<Track>,
}

impl Movie {
    pub fn track(&self, kind: Kind) -> Option<&Track> {
        match kind {
            Kind::Video => self.video.as_ref(),
            Kind::Audio => self.audio.as_ref(),
        }
    }

    pub fn open(path: &Path) -> io::Result<Self> {
        let mut file = File::open(path)?;
        let moov = find_moov(&mut file)?;
        Self::parse(&moov)
    }

    /// Parses the body of a moov box.
    pub fn parse(moov: &[u8]) -> io::Result<Self> {
        let mut movie = Movie::default();

        for (kind, body) in Boxes(moov) {
            if &kind != b"trak" {
                continue;
            }

            let Some(track) = parse_trak(body)? else {
                continue;
            };
            let slot = match track.kind {
                Kind::Video => &mut movie.video,
                Kind::Audio => &mut movie.audio,
            };

            if slot.is_none() {
                *slot = Some(track);
            }
        }

        Ok(movie)
    }
}

fn bad(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what.to_string())
}

/// Reads the moov body of a file, wherever it sits.
fn find_moov(file: &mut File) -> io::Result<Vec<u8>> {
    let len = file.metadata()?.len();
    let mut pos = 0u64;

    while pos + 8 <= len {
        file.seek(SeekFrom::Start(pos))?;
        let mut header = [0u8; 16];
        file.read_exact(&mut header[..8])?;
        let mut size = u32::from_be_bytes(header[0..4].try_into().unwrap()) as u64;
        let mut header_len = 8;

        if size == 1 {
            file.read_exact(&mut header[8..16])?;
            size = u64::from_be_bytes(header[8..16].try_into().unwrap());
            header_len = 16;
        } else if size == 0 {
            size = len - pos;
        }

        if size < header_len || pos + size > len {
            break;
        }

        if &header[4..8] == b"moov" {
            let body_len = usize::try_from(size - header_len).map_err(|_| bad("moov too big"))?;

            // recordings are minutes long; a moov this size is not one
            if body_len > 64 << 20 {
                return Err(bad("moov too big"));
            }

            let mut body = vec![0; body_len];
            file.read_exact(&mut body)?;
            return Ok(body);
        }

        pos += size;
    }

    Err(bad("no moov"))
}

/// Iterates the child boxes of a box body as (type, body).
struct Boxes<'a>(&'a [u8]);

impl<'a> Iterator for Boxes<'a> {
    type Item = ([u8; 4], &'a [u8]);

    fn next(&mut self) -> Option<Self::Item> {
        let data = self.0;

        if data.len() < 8 {
            return None;
        }

        let mut size = u32::from_be_bytes(data[0..4].try_into().unwrap()) as usize;
        let kind: [u8; 4] = data[4..8].try_into().unwrap();
        let mut header = 8;

        if size == 1 {
            if data.len() < 16 {
                return None;
            }
            size = u64::from_be_bytes(data[8..16].try_into().unwrap()) as usize;
            header = 16;
        } else if size == 0 {
            size = data.len();
        }

        if size < header || size > data.len() {
            self.0 = &[];
            return None;
        }

        self.0 = &data[size..];
        Some((kind, &data[header..size]))
    }
}

fn child<'a>(body: &'a [u8], kind: &[u8; 4]) -> Option<&'a [u8]> {
    Boxes(body).find(|(k, _)| k == kind).map(|(_, b)| b)
}

fn be32(data: &[u8], at: usize) -> io::Result<u32> {
    data.get(at..at + 4)
        .map(|b| u32::from_be_bytes(b.try_into().unwrap()))
        .ok_or_else(|| bad("short box"))
}

fn be64(data: &[u8], at: usize) -> io::Result<u64> {
    data.get(at..at + 8)
        .map(|b| u64::from_be_bytes(b.try_into().unwrap()))
        .ok_or_else(|| bad("short box"))
}

/// The entries of a full box table: entry count at byte 4, entries after it.
fn table(body: &[u8], entry_size: usize) -> io::Result<(usize, &[u8])> {
    let count = be32(body, 4)? as usize;
    let entries = body
        .get(8..)
        .filter(|e| e.len() / entry_size >= count)
        .ok_or_else(|| bad("short table"))?;
    Ok((count, entries))
}

fn parse_trak(trak: &[u8]) -> io::Result<Option<Track>> {
    let mdia = child(trak, b"mdia").ok_or_else(|| bad("no mdia"))?;
    let hdlr = child(mdia, b"hdlr").ok_or_else(|| bad("no hdlr"))?;
    let kind = match hdlr.get(8..12) {
        Some(b"vide") => Kind::Video,
        Some(b"soun") => Kind::Audio,
        _ => return Ok(None),
    };
    let mdhd = child(mdia, b"mdhd").ok_or_else(|| bad("no mdhd"))?;
    let timescale = if mdhd.first() == Some(&1) {
        be32(mdhd, 20)?
    } else {
        be32(mdhd, 12)?
    };

    if timescale == 0 {
        return Err(bad("zero timescale"));
    }

    let stbl = child(mdia, b"minf")
        .and_then(|m| child(m, b"stbl"))
        .ok_or_else(|| bad("no stbl"))?;
    let stsd = child(stbl, b"stsd").ok_or_else(|| bad("no stsd"))?;
    let entry = stsd.get(8..).ok_or_else(|| bad("empty stsd"))?;
    let entry_len = be32(entry, 0)? as usize;
    let entry = entry
        .get(..entry_len)
        .filter(|e| e.len() >= 8)
        .ok_or_else(|| bad("short sample entry"))?
        .to_vec();

    let samples = parse_samples(stbl)?;
    Ok(Some(Track {
        kind,
        timescale,
        entry,
        samples,
    }))
}

fn parse_samples(stbl: &[u8]) -> io::Result<Vec<Sample>> {
    // sizes
    let stsz = child(stbl, b"stsz").ok_or_else(|| bad("no stsz"))?;
    let uniform = be32(stsz, 4)?;
    let count = be32(stsz, 8)? as usize;
    let mut samples: Vec<Sample> = Vec::with_capacity(count.min(1 << 20));

    for i in 0..count {
        let size = if uniform != 0 {
            uniform
        } else {
            be32(stsz, 12 + i * 4)?
        };
        samples.push(Sample {
            dts: 0,
            duration: 0,
            cts: 0,
            size,
            offset: 0,
            sync: true,
        });
    }

    // decode times
    let stts = child(stbl, b"stts").ok_or_else(|| bad("no stts"))?;
    let (entries, data) = table(stts, 8)?;
    let mut i = 0;
    let mut dts = 0u64;

    for e in 0..entries {
        let n = be32(data, e * 8)? as usize;
        let delta = be32(data, e * 8 + 4)?;

        for _ in 0..n {
            let Some(s) = samples.get_mut(i) else { break };
            s.dts = dts;
            s.duration = delta;
            dts += delta as u64;
            i += 1;
        }
    }

    // composition offsets; version 0 offsets are signed in practice too
    if let Some(ctts) = child(stbl, b"ctts") {
        let (entries, data) = table(ctts, 8)?;
        let mut i = 0;

        for e in 0..entries {
            let n = be32(data, e * 8)? as usize;
            let offset = be32(data, e * 8 + 4)? as i32;

            for _ in 0..n {
                let Some(s) = samples.get_mut(i) else { break };
                s.cts = offset;
                i += 1;
            }
        }
    }

    // sync samples; no stss means every sample is one
    if let Some(stss) = child(stbl, b"stss") {
        samples.iter_mut().for_each(|s| s.sync = false);
        let (entries, data) = table(stss, 4)?;

        for e in 0..entries {
            let n = be32(data, e * 4)? as usize;
            if let Some(s) = n.checked_sub(1).and_then(|n| samples.get_mut(n)) {
                s.sync = true;
            }
        }
    }

    // chunk offsets, and which samples each chunk holds
    let chunks: Vec<u64> = if let Some(stco) = child(stbl, b"stco") {
        let (entries, data) = table(stco, 4)?;
        (0..entries)
            .map(|e| be32(data, e * 4).map(u64::from))
            .collect::<io::Result<_>>()?
    } else if let Some(co64) = child(stbl, b"co64") {
        let (entries, data) = table(co64, 8)?;
        (0..entries)
            .map(|e| be64(data, e * 8))
            .collect::<io::Result<_>>()?
    } else {
        return Err(bad("no chunk offsets"));
    };
    let stsc = child(stbl, b"stsc").ok_or_else(|| bad("no stsc"))?;
    let (entries, data) = table(stsc, 12)?;
    let mut i = 0;

    for e in 0..entries {
        let first = be32(data, e * 12)? as usize;
        let per_chunk = be32(data, e * 12 + 4)? as usize;
        let next_first = if e + 1 < entries {
            be32(data, (e + 1) * 12)? as usize
        } else {
            chunks.len() + 1
        };

        for chunk in first.max(1)..next_first.max(first) {
            let Some(&base) = chunks.get(chunk - 1) else {
                break;
            };
            let mut offset = base;

            for _ in 0..per_chunk {
                let Some(s) = samples.get_mut(i) else { break };
                s.offset = offset;
                offset += s.size as u64;
                i += 1;
            }
        }
    }

    if i < samples.len() {
        samples.truncate(i);
    }

    Ok(samples)
}

impl Track {
    /// The sample entry's four character code, e.g. avc1 or mp4a.
    pub fn fourcc(&self) -> &str {
        std::str::from_utf8(&self.entry[4..8]).unwrap_or("????")
    }

    /// Width and height of a visual sample entry.
    pub fn dimensions(&self) -> Option<(u16, u16)> {
        let e = &self.entry;
        let w = u16::from_be_bytes(e.get(32..34)?.try_into().ok()?);
        let h = u16::from_be_bytes(e.get(34..36)?.try_into().ok()?);
        Some((w, h))
    }

    /// The child boxes of the sample entry (avcC, esds, ...).
    fn entry_children(&self) -> &[u8] {
        let skip = match self.kind {
            Kind::Video => 86,
            Kind::Audio => {
                // version 1 and 2 sound entries carry more fields
                match self.entry.get(16..18) {
                    Some([0, 1]) => 52,
                    Some([0, 2]) => 72,
                    _ => 36,
                }
            }
        };
        self.entry.get(skip..).unwrap_or(&[])
    }

    /// The RFC 6381 codec string for the HLS CODECS attribute.
    pub fn codec(&self) -> String {
        let fourcc = self.fourcc();
        let children = self.entry_children();

        match fourcc {
            "avc1" | "avc3" => match child(children, b"avcC") {
                Some(c) if c.len() >= 4 => {
                    format!("{fourcc}.{:02x}{:02x}{:02x}", c[1], c[2], c[3])
                }
                _ => fourcc.to_string(),
            },
            "hvc1" | "hev1" => match child(children, b"hvcC") {
                Some(c) if c.len() >= 13 => hevc_codec(fourcc, c),
                _ => fourcc.to_string(),
            },
            "mp4a" => format!(
                "mp4a.40.{}",
                child(children, b"esds")
                    .and_then(aac_object_type)
                    .unwrap_or(2)
            ),
            "Opus" => "opus".to_string(),
            other => other.to_string(),
        }
    }

    /// The shortest sample duration among the first ones, for the frame rate.
    pub fn frame_rate(&self) -> Option<f64> {
        let min = self
            .samples
            .iter()
            .take(64)
            .map(|s| s.duration)
            .filter(|d| *d > 0)
            .min()?;
        Some(self.timescale as f64 / min as f64)
    }

    /// Average bits per second over the whole track.
    pub fn bitrate(&self) -> u64 {
        let duration: u64 = self.samples.iter().map(|s| s.duration as u64).sum();
        let bytes: u64 = self.samples.iter().map(|s| s.size as u64).sum();

        if duration == 0 {
            return 0;
        }

        bytes * 8 * self.timescale as u64 / duration
    }
}

/// ISO/IEC 14496-15 annex E: hvc1.<space><profile>.<compat>.<tier><level>.<constraints>
fn hevc_codec(fourcc: &str, c: &[u8]) -> String {
    let space = ["", "A", "B", "C"][(c[1] >> 6) as usize];
    let tier = if c[1] & 0x20 != 0 { 'H' } else { 'L' };
    let profile = c[1] & 0x1f;
    let compat = u32::from_be_bytes(c[2..6].try_into().unwrap()).reverse_bits();
    let mut out = format!("{fourcc}.{space}{profile}.{compat:X}.{tier}{}", c[12]);
    let constraints = &c[6..12];
    let used = constraints
        .iter()
        .rposition(|b| *b != 0)
        .map_or(0, |i| i + 1);

    for b in &constraints[..used] {
        out.push_str(&format!(".{b:X}"));
    }

    out
}

/// The AAC audio object type from an esds box's DecoderSpecificInfo.
fn aac_object_type(esds: &[u8]) -> Option<u32> {
    // descriptor: tag, length in up to four 7-bit bytes, body
    fn descriptor(data: &[u8]) -> Option<(u8, &[u8], &[u8])> {
        let tag = *data.first()?;
        let mut len = 0usize;
        let mut at = 1;

        loop {
            let b = *data.get(at)?;
            len = (len << 7) | (b & 0x7f) as usize;
            at += 1;
            if b & 0x80 == 0 || at > 4 {
                break;
            }
        }

        let body = data.get(at..at + len)?;
        Some((tag, body, &data[at + len..]))
    }

    let (tag, es, _) = descriptor(esds.get(4..)?)?;
    if tag != 3 {
        return None;
    }

    let flags = *es.get(2)?;
    let mut at = 3;
    if flags & 0x80 != 0 {
        at += 2;
    }
    if flags & 0x40 != 0 {
        at += 1 + *es.get(at)? as usize;
    }
    if flags & 0x20 != 0 {
        at += 2;
    }

    let (tag, config, _) = descriptor(es.get(at..)?)?;
    if tag != 4 {
        return None;
    }

    let (tag, info, _) = descriptor(config.get(13..)?)?;
    if tag != 5 || info.is_empty() {
        return None;
    }

    let aot = (info[0] >> 3) as u32;
    if aot == 31 {
        let ext = ((info[0] & 0x07) as u32) << 3 | (*info.get(1)? >> 5) as u32;
        return Some(32 + ext);
    }

    Some(aot)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hevc_codec_strings_follow_annex_e() {
        // Main profile, main tier, level 3.1, progressive source flag only
        let mut c = vec![1, 0x01, 0x60, 0, 0, 0, 0x90, 0, 0, 0, 0, 0, 93];
        c.resize(23, 0);
        assert_eq!(hevc_codec("hvc1", &c), "hvc1.1.6.L93.90");
    }
}
