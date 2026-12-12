//! Init and media segments of a VOD playlist, from the recordings' samples.
//!
//! Each track keeps its file's timescale (in a continuous playlist, the
//! timescale of the clip the init segment comes from). A clip starts at its
//! first keyframe at or after its clipFrom and fills exactly its timeline
//! slot: the last video frame runs to the end of the slot and audio past it
//! is cut, so the next clip starts where the timeline says.

use crate::mp4::{InitTrack, init_segment_of, write_box, write_full_box};
use crate::vod::movie::{Kind, Movie, Track};
use crate::vod::plan::{Clip, Plan, Segment};

/// Playlist boundaries come from keyframe times in whole milliseconds;
/// a keyframe this close before a boundary still starts the segment.
const CUT_TOLERANCE_MS: u64 = 2;

/// The tracks a playlist serves, in output order (track ids 1, 2).
pub fn served_kinds(plan: &Plan, movie: &Movie) -> Vec<Kind> {
    let mut kinds = Vec::new();

    if movie.video.is_some() {
        kinds.push(Kind::Video);
    }

    if movie.audio.is_some() && !plan.video_only {
        kinds.push(Kind::Audio);
    }

    kinds
}

pub fn init_segment(plan: &Plan, movie: &Movie) -> Option<Vec<u8>> {
    let tracks: Vec<InitTrack> = served_kinds(plan, movie)
        .into_iter()
        .filter_map(|kind| movie.track(kind))
        .map(|t| InitTrack {
            video: t.kind == Kind::Video,
            timescale: t.timescale,
            entry: &t.entry,
            dimensions: t.dimensions().map_or((0, 0), |(w, h)| (w as u32, h as u32)),
        })
        .collect();

    if tracks.is_empty() {
        return None;
    }

    Some(init_segment_of(&tracks))
}

/// Where a clip's samples sit relative to its start.
struct Layout {
    /// First sample of the clip in the track
    first: usize,
    /// Local decode times (track ticks) of the clip's samples
    times: Vec<u64>,
    /// The first sample's composition offset, removed from all of them
    /// so the clip's first frame shows at its start
    cts_base: i32,
}

/// Lays out a clip's video samples: from the first keyframe at or after
/// clipFrom until the clip's duration is reached.
fn video_layout(clip: &Clip, track: &Track) -> Option<Layout> {
    let ts = track.timescale as u64;
    let from = clip.clip_from.saturating_sub(1);
    let first = track.samples.iter().position(|s| {
        let pts = (s.dts as i64 + s.cts as i64).max(0) as u64;
        s.sync && pts * 1000 / ts >= from
    })?;
    let start = track.samples[first].dts;
    let times = track.samples[first..]
        .iter()
        .map(|s| s.dts - start)
        .take_while(|t| t * 1000 < clip.duration * ts)
        .collect();
    Some(Layout {
        first,
        times,
        cts_base: track.samples[first].cts,
    })
}

/// Lays out a clip's audio from the first sample at or after the video's
/// start, keeping its offset to the video.
fn audio_layout(clip: &Clip, track: &Track, video: Option<(&Track, &Layout)>) -> Option<Layout> {
    let ts = track.timescale as u64;
    // the clip's start in audio ticks
    let origin = match video {
        Some((v, layout)) => v.samples[layout.first].dts as u128 * ts as u128 / v.timescale as u128,
        None => clip.clip_from as u128 * ts as u128 / 1000,
    } as u64;
    let first = track.samples.iter().position(|s| s.dts >= origin)?;
    let times = track.samples[first..]
        .iter()
        .map(|s| s.dts - origin)
        .take_while(|t| t * 1000 < clip.duration * ts)
        .collect();
    Some(Layout {
        first,
        times,
        cts_base: 0,
    })
}

/// A sample placed on the output timeline.
struct Placed {
    dts: u64,
    duration: u32,
    cts: i32,
    sync: bool,
    offset: u64,
    size: u32,
}

/// One output track's samples in a segment, with the files they come from.
struct OutTrack {
    kind: Kind,
    timescale: u32,
    base: u64,
    samples: Vec<(usize, Placed)>,
}

fn rescale(value: u64, from: u32, to: u32) -> u64 {
    if from == to {
        return value;
    }

    ((value as u128 * to as u128 + from as u128 / 2) / from as u128) as u64
}

fn rescale_signed(value: i64, from: u32, to: u32) -> i64 {
    let magnitude = rescale(value.unsigned_abs(), from, to) as i64;
    if value < 0 { -magnitude } else { magnitude }
}

/// The samples of `clip` inside the segment, placed on the timeline in
/// the output timescale `out_ts`.
fn place(
    clip: &Clip,
    track: &Track,
    layout: &Layout,
    cut: (usize, usize),
    out_ts: u32,
    stretch_last: bool,
) -> Vec<Placed> {
    let ts = track.timescale;
    let clip_start = rescale(clip.start, 1000, out_ts);
    let clip_end = rescale(clip.end(), 1000, out_ts);
    let (from, to) = cut;
    let mut out = Vec::with_capacity(to.saturating_sub(from));

    for i in from..to {
        let sample = &track.samples[layout.first + i];
        let dts = clip_start + rescale(layout.times[i], ts, out_ts);
        let next = match layout.times.get(i + 1) {
            Some(t) => clip_start + rescale(*t, ts, out_ts),
            None if stretch_last => clip_end,
            None => (dts + rescale(sample.duration as u64, ts, out_ts)).min(clip_end),
        };
        out.push(Placed {
            dts,
            duration: next.saturating_sub(dts).max(1) as u32,
            cts: rescale_signed(sample.cts as i64 - layout.cts_base as i64, ts, out_ts) as i32,
            sync: sample.sync,
            offset: sample.offset,
            size: sample.size,
        });
    }

    out
}

/// The video samples [from, to) of a clip for a segment: cuts sit on the
/// first keyframe at or after each boundary.
fn video_cut(clip: &Clip, segment: &Segment, track: &Track, layout: &Layout) -> (usize, usize) {
    let ts = track.timescale as u64;
    let n = layout.times.len();
    let cut = |boundary: u64| -> usize {
        if boundary <= clip.start {
            return 0;
        }

        if boundary >= clip.end() {
            return n;
        }

        let local = boundary - clip.start - CUT_TOLERANCE_MS.min(boundary - clip.start);
        (0..n)
            .find(|&i| track.samples[layout.first + i].sync && layout.times[i] * 1000 >= local * ts)
            .unwrap_or(n)
    };
    (cut(segment.start), cut(segment.end))
}

/// The audio samples of a clip between the video cut times.
fn audio_cut(
    clip: &Clip,
    segment: &Segment,
    track: &Track,
    layout: &Layout,
    video: Option<(&Track, &Layout, (usize, usize))>,
) -> (usize, usize) {
    let ts = track.timescale as u128;
    let n = layout.times.len();
    // a boundary as a fraction (ticks, timescale) of the clip's local time
    let boundary = |ms: u64, video_index: Option<usize>| -> Option<(u128, u128)> {
        if ms <= clip.start {
            return Some((0, 1));
        }

        if ms >= clip.end() {
            return None;
        }

        match (video, video_index) {
            (Some((v, vl, _)), Some(i)) => {
                vl.times.get(i).map(|t| (*t as u128, v.timescale as u128))
            }
            _ => Some(((ms - clip.start) as u128, 1000)),
        }
    };
    let index = |b: Option<(u128, u128)>| -> usize {
        match b {
            None => n,
            Some((t, scale)) => (0..n)
                .find(|&i| layout.times[i] as u128 * scale >= t * ts)
                .unwrap_or(n),
        }
    };
    let (vs, ve) = match video {
        Some((_, _, (s, e))) => (Some(s), Some(e)),
        None => (None, None),
    };
    (
        index(boundary(segment.start, vs)),
        index(boundary(segment.end, ve)),
    )
}

/// The clips a segment touches, as indices into the plan.
pub fn segment_clips(plan: &Plan, segment: &Segment) -> Vec<usize> {
    plan.clips
        .iter()
        .enumerate()
        .filter(|(_, c)| c.start < segment.end && c.end() > segment.start)
        .map(|(i, _)| i)
        .collect()
}

/// What a media segment needs read from which file.
pub struct Fragment {
    tracks: Vec<OutTrack>,
}

/// Plans media segment `index`. `movies` holds the movie of every clip the
/// segment touches (see `segment_clips`) and `init` the init segment's.
///
/// With `key_frames_only` the video keeps just its keyframes, each shown
/// until the next: fast playback, where a browser can't decode every frame
/// of a high resolution stream in time and stalls.
pub fn fragment(
    plan: &Plan,
    index: usize,
    init: &Movie,
    movies: &[(usize, &Movie)],
    key_frames_only: bool,
) -> Option<Fragment> {
    let segment = plan.segments.get(index)?;
    let mut tracks: Vec<OutTrack> = served_kinds(plan, init)
        .into_iter()
        .filter_map(|kind| {
            let t = init.track(kind)?;
            Some(OutTrack {
                kind,
                timescale: t.timescale,
                base: rescale(segment.start, 1000, t.timescale),
                samples: Vec::new(),
            })
        })
        .collect();

    for &(clip_index, movie) in movies {
        let clip = &plan.clips[clip_index];
        let video = movie
            .video
            .as_ref()
            .and_then(|t| video_layout(clip, t).map(|l| (t, l)));
        let video_cut = video
            .as_ref()
            .map(|(t, l)| (*t, l, video_cut(clip, segment, t, l)));

        for out in &mut tracks {
            let placed = match out.kind {
                Kind::Video => match &video_cut {
                    Some((t, l, cut)) => place(clip, t, l, *cut, out.timescale, true),
                    None => continue,
                },
                Kind::Audio => {
                    let Some(track) = movie.audio.as_ref() else {
                        continue;
                    };
                    let Some(layout) =
                        audio_layout(clip, track, video.as_ref().map(|(t, l)| (*t, l)))
                    else {
                        continue;
                    };
                    let cut = audio_cut(clip, segment, track, &layout, video_cut);
                    place(clip, track, &layout, cut, out.timescale, false)
                }
            };
            out.samples
                .extend(placed.into_iter().map(|p| (clip_index, p)));
        }
    }

    for out in &mut tracks {
        if key_frames_only && out.kind == Kind::Video {
            out.samples = key_frames(std::mem::take(&mut out.samples));
        }

        if let Some((_, first)) = out.samples.first() {
            out.base = first.dts;
        }
    }

    Some(Fragment { tracks })
}

/// The keyframes of placed video samples, each lasting until the next, so
/// the track still fills the same time.
fn key_frames(samples: Vec<(usize, Placed)>) -> Vec<(usize, Placed)> {
    let mut out: Vec<(usize, Placed)> = Vec::new();

    for (clip, sample) in samples {
        if sample.sync {
            out.push((clip, sample));
        } else if let Some((_, last)) = out.last_mut() {
            last.duration = (sample.dts + sample.duration as u64 - last.dts) as u32;
        }
    }

    out
}

impl Fragment {
    /// The byte ranges to read, per clip, in mdat order.
    pub fn reads(&self) -> Vec<(usize, u64, u32)> {
        self.tracks
            .iter()
            .flat_map(|t| t.samples.iter().map(|(c, p)| (*c, p.offset, p.size)))
            .collect()
    }

    pub fn is_empty(&self) -> bool {
        self.tracks.iter().all(|t| t.samples.is_empty())
    }

    /// The moof and mdat, with `data` holding the samples of `reads()`
    /// back to back.
    pub fn write(&self, sequence: u32, data: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(data.len() + 1024);
        let mut offset_fields = Vec::new();

        write_box(&mut out, b"moof", |out| {
            write_full_box(out, b"mfhd", 0, 0, |out| {
                out.extend_from_slice(&sequence.to_be_bytes())
            });

            for (i, track) in self.tracks.iter().enumerate() {
                let video = track.kind == Kind::Video;
                write_box(out, b"traf", |out| {
                    // default-base-is-moof
                    write_full_box(out, b"tfhd", 0, 0x020000, |out| {
                        out.extend_from_slice(&(i as u32 + 1).to_be_bytes())
                    });
                    write_full_box(out, b"tfdt", 1, 0, |out| {
                        out.extend_from_slice(&track.base.to_be_bytes())
                    });
                    // data offset, duration, size, and for video flags and
                    // signed composition offsets
                    let flags = if video { 0x000f01 } else { 0x000301 };
                    write_full_box(out, b"trun", u8::from(video), flags, |out| {
                        out.extend_from_slice(&(track.samples.len() as u32).to_be_bytes());
                        offset_fields.push(out.len());
                        out.extend_from_slice(&[0; 4]);

                        for (_, s) in &track.samples {
                            out.extend_from_slice(&s.duration.to_be_bytes());
                            out.extend_from_slice(&s.size.to_be_bytes());

                            if video {
                                let flags: u32 = if s.sync { 0x02000000 } else { 0x01010000 };
                                out.extend_from_slice(&flags.to_be_bytes());
                                out.extend_from_slice(&s.cts.to_be_bytes());
                            }
                        }
                    });
                });
            }
        });

        // each trun points at its track's run of mdat bytes
        let mut at = out.len() as u32 + 8;

        for (field, track) in offset_fields.iter().zip(&self.tracks) {
            out[*field..*field + 4].copy_from_slice(&at.to_be_bytes());
            at += track.samples.iter().map(|(_, s)| s.size).sum::<u32>();
        }

        write_box(&mut out, b"mdat", |out| out.extend_from_slice(data));
        out
    }
}
