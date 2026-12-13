use crate::media::{Codec, Track};

pub fn write_box(out: &mut Vec<u8>, kind: &[u8; 4], body: impl FnOnce(&mut Vec<u8>)) {
    let start = out.len();
    out.extend_from_slice(&[0, 0, 0, 0]);
    out.extend_from_slice(kind);
    body(out);
    let size = (out.len() - start) as u32;
    out[start..start + 4].copy_from_slice(&size.to_be_bytes());
}

pub fn write_full_box(
    out: &mut Vec<u8>,
    kind: &[u8; 4],
    version: u8,
    flags: u32,
    body: impl FnOnce(&mut Vec<u8>),
) {
    write_box(out, kind, |out| {
        out.push(version);
        out.extend_from_slice(&flags.to_be_bytes()[1..]);
        body(out);
    });
}

fn u16be(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_be_bytes());
}

fn u32be(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_be_bytes());
}

fn u64be(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_be_bytes());
}

const MATRIX: [u32; 9] = [0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000];

/// The sample entry (stsd child) of a track, or None if MP4 can't carry it.
/// G.711 becomes FLAC, which `flac` encodes.
pub fn sample_entry(track: &Track) -> Option<Vec<u8>> {
    match track.codec {
        Codec::H264 | Codec::H265 => track.video.as_ref()?.mp4_sample_entry().build().ok(),
        Codec::Aac => track.audio.as_ref()?.mp4_sample_entry().build().ok(),
        Codec::Opus => {
            let mut out = Vec::new();
            write_box(&mut out, b"Opus", |out| {
                audio_sample_entry_fields(out, track.channels.max(1), 48000);
                write_box(out, b"dOps", |out| {
                    out.push(0); // version
                    out.push(track.channels.max(1) as u8);
                    u16be(out, 312); // pre-skip, 6.5 ms at 48 kHz as libopus uses
                    u32be(out, 48000);
                    u16be(out, 0); // output gain
                    out.push(0); // channel mapping family
                });
            });
            Some(out)
        }
        Codec::Pcma | Codec::Pcmu => {
            let mut out = Vec::new();
            write_box(&mut out, b"fLaC", |out| {
                audio_sample_entry_fields(out, track.channels.max(1), track.clock_rate);
                write_full_box(out, b"dfLa", 0, 0, |out| {
                    // the STREAMINFO block, flagged as the last metadata block
                    out.push(0x80);
                    out.extend_from_slice(&34u32.to_be_bytes()[1..]);
                    out.extend_from_slice(&crate::flac::stream_info(
                        track.clock_rate,
                        track.channels.max(1),
                    ));
                });
            });
            Some(out)
        }
    }
}

/// An mp4a sample entry for AAC with the given AudioSpecificConfig, for
/// audio encoded here rather than received.
pub fn aac_sample_entry(config: &[u8], channels: u16, rate: u32) -> Vec<u8> {
    // MPEG-4 descriptors: tag, then the length in one byte (they're small)
    fn descriptor(out: &mut Vec<u8>, tag: u8, body: &[u8]) {
        out.push(tag);
        out.push(body.len() as u8);
        out.extend_from_slice(body);
    }

    let mut decoder_specific = Vec::new();
    descriptor(&mut decoder_specific, 0x05, config);

    let mut decoder_config = vec![0x40, 0x15, 0, 0, 0];
    decoder_config.extend_from_slice(&0u32.to_be_bytes()); // max bitrate
    decoder_config.extend_from_slice(&0u32.to_be_bytes()); // average bitrate
    decoder_config.extend_from_slice(&decoder_specific);

    let mut es = vec![0, 0, 0]; // ES_ID, flags
    descriptor(&mut es, 0x04, &decoder_config);
    descriptor(&mut es, 0x06, &[0x02]);

    let mut out = Vec::new();
    write_box(&mut out, b"mp4a", |out| {
        audio_sample_entry_fields(out, channels, rate);
        write_full_box(out, b"esds", 0, 0, |out| descriptor(out, 0x03, &es));
    });
    out
}

fn audio_sample_entry_fields(out: &mut Vec<u8>, channels: u16, rate: u32) {
    out.extend_from_slice(&[0; 6]); // reserved
    u16be(out, 1); // data_reference_index
    out.extend_from_slice(&[0; 8]); // reserved
    u16be(out, channels);
    u16be(out, 16); // sample size
    out.extend_from_slice(&[0; 4]); // pre_defined, reserved
    // 16.16 fixed point, which can't hold rates over 65535
    u32be(out, rate.min(65535) << 16);
}

pub fn timescale(track: &Track) -> u32 {
    match track.codec {
        Codec::Opus => 48000,
        _ => track.clock_rate,
    }
}

fn write_ftyp(out: &mut Vec<u8>, fragmented: bool) {
    write_box(out, b"ftyp", |out| {
        out.extend_from_slice(if fragmented { b"iso5" } else { b"isom" });
        u32be(out, 512);
        out.extend_from_slice(b"isomiso2iso5avc1mp41");
    });
}

/// Seconds from the MP4 epoch (1904) to the Unix epoch.
const MP4_EPOCH_OFFSET: u64 = 2_082_844_800;

/// `created` is a Unix time in seconds, 0 for none.
fn write_mvhd(out: &mut Vec<u8>, duration: u64, next_track: u32, created: f64) {
    let created = if created > 0.0 {
        created as u64 + MP4_EPOCH_OFFSET
    } else {
        0
    };

    write_full_box(out, b"mvhd", 1, 0, |out| {
        u64be(out, created); // creation time
        u64be(out, created); // modification time
        u32be(out, 1000); // timescale
        u64be(out, duration);
        u32be(out, 0x10000); // rate
        u16be(out, 0x100); // volume
        out.extend_from_slice(&[0; 10]);
        MATRIX.iter().for_each(|v| u32be(out, *v));
        out.extend_from_slice(&[0; 24]);
        u32be(out, next_track);
    });
}

fn write_tkhd(out: &mut Vec<u8>, id: u32, track: &Track, duration: u64) {
    write_tkhd_fields(
        out,
        id,
        track.codec.is_video(),
        track.dimensions().unwrap_or((0, 0)),
        duration,
    );
}

fn write_tkhd_fields(out: &mut Vec<u8>, id: u32, video: bool, (w, h): (u32, u32), duration: u64) {
    write_full_box(out, b"tkhd", 1, 3, |out| {
        u64be(out, 0);
        u64be(out, 0);
        u32be(out, id);
        u32be(out, 0);
        u64be(out, duration);
        out.extend_from_slice(&[0; 8]);
        u16be(out, 0); // layer
        u16be(out, if video { 0 } else { 1 }); // alternate group
        u16be(out, if video { 0 } else { 0x100 }); // volume
        u16be(out, 0);
        MATRIX.iter().for_each(|v| u32be(out, *v));
        u32be(out, w << 16);
        u32be(out, h << 16);
    });
}

fn write_mdhd_hdlr(out: &mut Vec<u8>, track: &Track, timescale: u32, duration: u64) {
    write_mdhd_hdlr_fields(out, track.codec.is_video(), timescale, duration);
}

fn write_mdhd_hdlr_fields(out: &mut Vec<u8>, video: bool, timescale: u32, duration: u64) {
    write_full_box(out, b"mdhd", 1, 0, |out| {
        u64be(out, 0);
        u64be(out, 0);
        u32be(out, timescale);
        u64be(out, duration);
        u16be(out, 0x55c4); // "und"
        u16be(out, 0);
    });
    write_full_box(out, b"hdlr", 0, 0, |out| {
        u32be(out, 0);
        out.extend_from_slice(if video { b"vide" } else { b"soun" });
        out.extend_from_slice(&[0; 12]);
        out.extend_from_slice(if video {
            b"VideoHandler\0"
        } else {
            b"SoundHandler\0"
        });
    });
}

fn write_media_header(out: &mut Vec<u8>, video: bool) {
    if video {
        write_full_box(out, b"vmhd", 0, 1, |out| out.extend_from_slice(&[0; 8]));
    } else {
        write_full_box(out, b"smhd", 0, 0, |out| out.extend_from_slice(&[0; 4]));
    }

    write_box(out, b"dinf", |out| {
        write_full_box(out, b"dref", 0, 0, |out| {
            u32be(out, 1);
            write_full_box(out, b"url ", 0, 1, |_| {});
        });
    });
}

pub struct InitTrack<'a> {
    pub video: bool,
    pub timescale: u32,
    /// The stsd sample entry
    pub entry: &'a [u8],
    pub dimensions: (u32, u32),
}

/// The init segment of a fragmented MP4 holding `tracks`, which get ids 1, 2...
pub fn init_segment(tracks: &[&Track]) -> Option<Vec<u8>> {
    let entries: Vec<Vec<u8>> = tracks
        .iter()
        .map(|t| sample_entry(t))
        .collect::<Option<_>>()?;
    let init: Vec<InitTrack> = tracks
        .iter()
        .zip(&entries)
        .map(|(t, entry)| InitTrack {
            video: t.codec.is_video(),
            timescale: timescale(t),
            entry,
            dimensions: t.dimensions().unwrap_or((0, 0)),
        })
        .collect();
    Some(init_segment_of(&init))
}

/// The init segment of a fragmented MP4 with these tracks, ids 1, 2...
pub fn init_segment_of(tracks: &[InitTrack]) -> Vec<u8> {
    let mut out = Vec::new();
    write_ftyp(&mut out, true);
    write_box(&mut out, b"moov", |out| {
        write_mvhd(out, 0, tracks.len() as u32 + 1, 0.0);

        for (i, track) in tracks.iter().enumerate() {
            write_box(out, b"trak", |out| {
                write_tkhd_fields(out, i as u32 + 1, track.video, track.dimensions, 0);
                write_box(out, b"mdia", |out| {
                    write_mdhd_hdlr_fields(out, track.video, track.timescale, 0);
                    write_box(out, b"minf", |out| {
                        write_media_header(out, track.video);
                        write_box(out, b"stbl", |out| {
                            write_full_box(out, b"stsd", 0, 0, |out| {
                                u32be(out, 1);
                                out.extend_from_slice(track.entry);
                            });
                            for kind in [b"stts", b"stsc", b"stco"] {
                                write_full_box(out, kind, 0, 0, |out| u32be(out, 0));
                            }
                            write_full_box(out, b"stsz", 0, 0, |out| {
                                u32be(out, 0);
                                u32be(out, 0);
                            });
                        });
                    });
                });
            });
        }

        write_box(out, b"mvex", |out| {
            for i in 0..tracks.len() {
                write_full_box(out, b"trex", 0, 0, |out| {
                    u32be(out, i as u32 + 1);
                    u32be(out, 1); // sample description index
                    u32be(out, 0);
                    u32be(out, 0);
                    u32be(out, 0);
                });
            }
        });
    });
    out
}

pub struct Sample<'a> {
    pub track_id: u32,
    /// Decode time in the track's timescale.
    pub time: u64,
    pub duration: u32,
    /// Presentation minus decode time, negative for a B-frame.
    pub cts: i32,
    pub key: bool,
    pub data: &'a [u8],
}

/// A moof and mdat holding one sample.
pub fn fragment(sequence: u32, sample: &Sample) -> Vec<u8> {
    let mut out = Vec::with_capacity(sample.data.len() + 128);
    let mut data_offset_at = 0;
    write_box(&mut out, b"moof", |out| {
        write_full_box(out, b"mfhd", 0, 0, |out| u32be(out, sequence));
        write_box(out, b"traf", |out| {
            // default-base-is-moof
            write_full_box(out, b"tfhd", 0, 0x020000, |out| u32be(out, sample.track_id));
            write_full_box(out, b"tfdt", 1, 0, |out| u64be(out, sample.time));
            // data offset, sample duration, size, flags and composition offset
            let (version, flags) = if sample.cts != 0 {
                (1, 0x000f01)
            } else {
                (0, 0x000701)
            };
            write_full_box(out, b"trun", version, flags, |out| {
                u32be(out, 1);
                data_offset_at = out.len();
                u32be(out, 0);
                u32be(out, sample.duration);
                u32be(out, sample.data.len() as u32);
                // sync samples don't depend on others; the rest do and aren't sync
                u32be(out, if sample.key { 0x02000000 } else { 0x01010000 });

                if sample.cts != 0 {
                    out.extend_from_slice(&sample.cts.to_be_bytes());
                }
            });
        });
    });
    let data_offset = (out.len() + 8) as u32;
    out[data_offset_at..data_offset_at + 4].copy_from_slice(&data_offset.to_be_bytes());
    write_box(&mut out, b"mdat", |out| out.extend_from_slice(sample.data));
    out
}

#[derive(Clone, Copy, Debug)]
pub struct SampleInfo {
    pub offset: u64,
    pub size: u32,
    pub time: i64,
    pub key: bool,
}

/// The ftyp and the header of an mdat that runs to the end of the file, with
/// its 64-bit size filled in by `moov`'s caller once the size is known.
pub fn progressive_header() -> Vec<u8> {
    let mut out = Vec::new();
    write_ftyp(&mut out, false);
    u32be(&mut out, 1); // size in the largesize field
    out.extend_from_slice(b"mdat");
    u64be(&mut out, 0);
    out
}

pub fn progressive_mdat_size_offset() -> u64 {
    (progressive_header().len() - 16) as u64 + 8
}

/// Durations between decode times, the last one lasting until `end` if
/// given, else repeating the one before it.
fn durations(times: &[i64], end: Option<i64>) -> Vec<u32> {
    let mut out: Vec<u32> = times
        .windows(2)
        .map(|w| (w[1] - w[0]).clamp(0, u32::MAX as i64) as u32)
        .collect();
    let last = match (end, times.last()) {
        (Some(end), Some(&last)) if end > last => (end - last).min(u32::MAX as i64) as u32,
        _ => out.last().copied().unwrap_or(0),
    };
    out.push(last);
    out
}

/// Decode times of samples whose `time` is their presentation, the decode
/// timeline's shift, and composition offsets when B-frames are reordered.
fn timing(samples: &[SampleInfo]) -> (Vec<i64>, i64, Option<Vec<i32>>) {
    let times: Vec<i64> = samples.iter().map(|s| s.time).collect();

    if times.windows(2).all(|w| w[1] > w[0]) {
        return (times, 0, None);
    }

    let mut sorted = times.clone();
    sorted.sort_unstable();
    let base = sorted[0];
    let mut decode: Vec<i64> = Vec::with_capacity(sorted.len());

    for time in sorted {
        let time = match decode.last() {
            Some(&last) if time - base <= last => last + 1,
            _ => time - base,
        };
        decode.push(time);
    }

    let offsets = times
        .iter()
        .zip(&decode)
        .map(|(p, d)| (p - d).clamp(i32::MIN as i64, i32::MAX as i64) as i32)
        .collect();
    (decode, base, Some(offsets))
}

/// Track, sample entry, timescale, samples and optional end time.
pub type TrackSamples<'a> = (&'a Track, &'a [u8], u32, &'a [SampleInfo], Option<i64>);

/// A track's length in its timescale: the sum of its sample durations, the
/// last one lasting until `end` if given.
pub fn track_duration(samples: &[SampleInfo], end: Option<i64>) -> u64 {
    if samples.is_empty() {
        return 0;
    }

    let (decode, base, _) = timing(samples);
    durations(&decode, end.map(|end| end - base))
        .iter()
        .map(|d| *d as u64)
        .sum()
}

/// The moov of a progressive MP4 whose samples were written at their
/// offsets, each track with its sample entry and timescale. `created` is the
/// movie's Unix creation time in seconds, 0 for none.
pub fn moov(tracks: &[TrackSamples], created: f64) -> Vec<u8> {
    let entries: Vec<&[u8]> = tracks.iter().map(|(_, entry, _, _, _)| *entry).collect();
    let timings: Vec<(Vec<u32>, Option<Vec<i32>>)> = tracks
        .iter()
        .map(|(_, _, _, samples, end)| {
            let (decode, base, offsets) = timing(samples);
            (durations(&decode, end.map(|end| end - base)), offsets)
        })
        .collect();
    let tracks: Vec<(&Track, u32, &[SampleInfo])> = tracks
        .iter()
        .map(|(t, _, scale, samples, _)| (*t, *scale, *samples))
        .collect();
    let movie_duration = tracks
        .iter()
        .zip(&timings)
        .map(|((_, scale, _), (durations, _))| {
            let total: u64 = durations.iter().map(|d| *d as u64).sum();
            total * 1000 / (*scale).max(1) as u64
        })
        .max()
        .unwrap_or(0);

    let mut out = Vec::new();
    write_box(&mut out, b"moov", |out| {
        write_mvhd(out, movie_duration, tracks.len() as u32 + 1, created);

        for (i, (((track, scale, samples), entry), (durations, offsets))) in
            tracks.iter().zip(&entries).zip(&timings).enumerate()
        {
            let duration: u64 = durations.iter().map(|d| *d as u64).sum();
            write_box(out, b"trak", |out| {
                write_tkhd(
                    out,
                    i as u32 + 1,
                    track,
                    duration * 1000 / (*scale).max(1) as u64,
                );
                write_box(out, b"mdia", |out| {
                    write_mdhd_hdlr(out, track, *scale, duration);
                    write_box(out, b"minf", |out| {
                        write_media_header(out, track.codec.is_video());
                        write_box(out, b"stbl", |out| {
                            write_full_box(out, b"stsd", 0, 0, |out| {
                                u32be(out, 1);
                                out.extend_from_slice(entry);
                            });
                            write_stts(out, durations);

                            if let Some(offsets) = offsets {
                                write_ctts(out, offsets);
                            }

                            if track.codec.is_video() {
                                write_full_box(out, b"stss", 0, 0, |out| {
                                    let keys: Vec<u32> = samples
                                        .iter()
                                        .enumerate()
                                        .filter(|(_, s)| s.key)
                                        .map(|(i, _)| i as u32 + 1)
                                        .collect();
                                    u32be(out, keys.len() as u32);
                                    keys.iter().for_each(|k| u32be(out, *k));
                                });
                            }

                            // one sample per chunk keeps the tables simple
                            write_full_box(out, b"stsc", 0, 0, |out| {
                                u32be(out, 1);
                                u32be(out, 1);
                                u32be(out, 1);
                                u32be(out, 1);
                            });
                            write_full_box(out, b"stsz", 0, 0, |out| {
                                u32be(out, 0);
                                u32be(out, samples.len() as u32);
                                samples.iter().for_each(|s| u32be(out, s.size));
                            });

                            if samples.last().is_some_and(|s| s.offset > u32::MAX as u64) {
                                write_full_box(out, b"co64", 0, 0, |out| {
                                    u32be(out, samples.len() as u32);
                                    samples.iter().for_each(|s| u64be(out, s.offset));
                                });
                            } else {
                                write_full_box(out, b"stco", 0, 0, |out| {
                                    u32be(out, samples.len() as u32);
                                    samples.iter().for_each(|s| u32be(out, s.offset as u32));
                                });
                            }
                        });
                    });
                });
            });
        }
    });
    out
}

/// Version 1: B-frames before their anchor get negative offsets.
fn write_ctts(out: &mut Vec<u8>, offsets: &[i32]) {
    let mut runs: Vec<(u32, i32)> = Vec::new();

    for o in offsets {
        match runs.last_mut() {
            Some((count, offset)) if offset == o => *count += 1,
            _ => runs.push((1, *o)),
        }
    }

    write_full_box(out, b"ctts", 1, 0, |out| {
        u32be(out, runs.len() as u32);

        for (count, offset) in runs {
            u32be(out, count);
            out.extend_from_slice(&offset.to_be_bytes());
        }
    });
}

fn write_stts(out: &mut Vec<u8>, durations: &[u32]) {
    let mut runs: Vec<(u32, u32)> = Vec::new();

    for d in durations {
        match runs.last_mut() {
            Some((count, duration)) if duration == d => *count += 1,
            _ => runs.push((1, *d)),
        }
    }

    write_full_box(out, b"stts", 0, 0, |out| {
        u32be(out, runs.len() as u32);

        for (count, duration) in runs {
            u32be(out, count);
            u32be(out, duration);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boxes_carry_their_size() {
        let mut out = Vec::new();
        write_box(&mut out, b"free", |out| out.extend_from_slice(&[1, 2, 3]));

        assert_eq!(out, vec![0, 0, 0, 11, b'f', b'r', b'e', b'e', 1, 2, 3]);
    }

    #[test]
    fn a_fragment_points_at_its_data() {
        let sample = Sample {
            track_id: 1,
            time: 9000,
            duration: 3000,
            cts: 0,
            key: true,
            data: &[0xaa, 0xbb],
        };
        let out = fragment(7, &sample);
        let moof_len = u32::from_be_bytes(out[0..4].try_into().unwrap()) as usize;
        let at = out.windows(4).position(|w| w == b"trun").unwrap() + 4 + 4 + 4;
        let offset = u32::from_be_bytes(out[at..at + 4].try_into().unwrap()) as usize;

        assert_eq!(offset, moof_len + 8);
        assert_eq!(&out[offset..], &[0xaa, 0xbb]);
    }

    #[test]
    fn equal_durations_share_an_stts_run() {
        let samples: Vec<SampleInfo> = [0, 3000, 6000, 9000, 13000]
            .iter()
            .map(|t| SampleInfo {
                offset: 0,
                size: 1,
                time: *t,
                key: false,
            })
            .collect();

        let (decode, base, offsets) = timing(&samples);
        assert!(offsets.is_none());
        assert_eq!(base, 0);
        assert_eq!(durations(&decode, None), vec![3000, 3000, 3000, 4000, 4000]);
        let mut out = Vec::new();
        write_stts(&mut out, &durations(&decode, None));
        assert_eq!(u32::from_be_bytes(out[12..16].try_into().unwrap()), 2);
    }

    #[test]
    fn the_last_frame_lasts_until_the_next_segment() {
        assert_eq!(
            durations(&[0, 3000, 6000], Some(20000)),
            vec![3000, 3000, 14000]
        );
        assert_eq!(
            durations(&[0, 3000, 6000], Some(6000)),
            vec![3000, 3000, 3000]
        );
    }

    #[test]
    fn a_b_frame_fragment_carries_its_composition_offset() {
        let sample = Sample {
            track_id: 1,
            time: 9001,
            duration: 3000,
            cts: -6001,
            key: false,
            data: &[0xaa],
        };
        let out = fragment(1, &sample);
        let trun = out.windows(4).position(|w| w == b"trun").unwrap() + 4;

        assert_eq!(out[trun], 1, "a signed offset needs version 1");
        assert_eq!(&out[trun + 1..trun + 4], &[0x00, 0x0f, 0x01]);
        let at = trun + 4 + 4 + 4 + 4 + 4 + 4;
        assert_eq!(
            i32::from_be_bytes(out[at..at + 4].try_into().unwrap()),
            -6001
        );
        let moof_len = u32::from_be_bytes(out[0..4].try_into().unwrap()) as usize;
        assert_eq!(&out[moof_len + 8..], &[0xaa]);
    }

    #[test]
    fn b_frames_get_decode_times_and_composition_offsets() {
        // presentation times in decode order: I P B B P B B
        let presented = [0, 9000, 3000, 6000, 18000, 12000, 15000];
        let samples: Vec<SampleInfo> = presented
            .iter()
            .map(|t| SampleInfo {
                offset: 0,
                size: 1,
                time: *t,
                key: *t == 0,
            })
            .collect();

        let (decode, base, offsets) = timing(&samples);
        let offsets = offsets.unwrap();
        assert_eq!(decode, vec![0, 3000, 6000, 9000, 12000, 15000, 18000]);
        assert_eq!(durations(&decode, None), vec![3000; 7]);
        assert_eq!(durations(&decode, Some(21000 - base)), vec![3000; 7]);

        for i in 0..presented.len() {
            assert_eq!(decode[i] + offsets[i] as i64, presented[i]);
        }

        let mut out = Vec::new();
        write_ctts(&mut out, &offsets);
        assert_eq!(&out[4..9], b"ctts\x01");
        assert_eq!(u32::from_be_bytes(out[12..16].try_into().unwrap()), 5);
        assert_eq!(i32::from_be_bytes(out[28..32].try_into().unwrap()), 6000);
    }
}
