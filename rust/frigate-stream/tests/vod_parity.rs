//! VOD playlists built from the fixture mappings of `gen_vod_fixtures.py`.
//!
//! The packager is not a copy of nginx-vod, so its bytes differ. What has to
//! hold is what Frigate relies on: every clip fills exactly its declared
//! duration, segments tile the timeline and start on keyframes, the samples
//! are the recordings' own, and the result decodes. nginx-vod's recorded
//! output still serves as a reference for the timeline and the frames served.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use frigate_stream::vod::plan::Plan;
use frigate_stream::vod::{Request, Vod};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/vod")
}

fn cases() -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(fixtures().join("mappings"))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

/// The mapping with its paths pointing at the fixture media.
fn mapping(case: &str) -> Vec<u8> {
    let json = std::fs::read_to_string(fixtures().join("mappings").join(case)).unwrap();
    json.replace("\"/fixtures/", &format!("\"{}/", fixtures().display()))
        .into_bytes()
}

fn boxes(data: &[u8]) -> Vec<([u8; 4], &[u8])> {
    let mut out = Vec::new();
    let mut at = 0;

    while at + 8 <= data.len() {
        let size = u32::from_be_bytes(data[at..at + 4].try_into().unwrap()) as usize;
        let kind: [u8; 4] = data[at + 4..at + 8].try_into().unwrap();
        assert!(size >= 8 && at + size <= data.len(), "bad box at {at}");
        out.push((kind, &data[at + 8..at + size]));
        at += size;
    }

    out
}

fn be32(d: &[u8], at: usize) -> u32 {
    u32::from_be_bytes(d[at..at + 4].try_into().unwrap())
}

#[derive(Debug, Default, Clone)]
struct Run {
    base: u64,
    durations: Vec<u32>,
    sizes: Vec<u32>,
    sync: Vec<bool>,
}

/// The samples of every track of a media segment, by track id.
fn fragment(data: &[u8]) -> BTreeMap<u32, Run> {
    let mut out = BTreeMap::new();

    for (kind, moof) in boxes(data) {
        if &kind != b"moof" {
            continue;
        }

        for (kind, traf) in boxes(moof) {
            if &kind != b"traf" {
                continue;
            }

            let mut id = 0;
            let mut run = Run::default();

            for (kind, b) in boxes(traf) {
                match &kind {
                    b"tfhd" => id = be32(b, 4),
                    b"tfdt" => {
                        run.base = if b[0] == 1 {
                            u64::from_be_bytes(b[4..12].try_into().unwrap())
                        } else {
                            be32(b, 4) as u64
                        }
                    }
                    b"trun" => {
                        let flags = be32(b, 0) & 0xffffff;
                        let count = be32(b, 4) as usize;
                        let mut at = 8;
                        if flags & 1 != 0 {
                            at += 4;
                        }
                        if flags & 4 != 0 {
                            at += 4;
                        }
                        for _ in 0..count {
                            if flags & 0x100 != 0 {
                                run.durations.push(be32(b, at));
                                at += 4;
                            }
                            if flags & 0x200 != 0 {
                                run.sizes.push(be32(b, at));
                                at += 4;
                            }
                            if flags & 0x400 != 0 {
                                run.sync.push(be32(b, at) & 0x00010000 == 0);
                                at += 4;
                            }
                            if flags & 0x800 != 0 {
                                at += 4;
                            }
                        }
                    }
                    _ => {}
                }
            }

            let entry: &mut Run = out.entry(id).or_default();
            if entry.durations.is_empty() {
                entry.base = run.base;
            }
            entry.durations.extend(run.durations);
            entry.sizes.extend(run.sizes);
            entry.sync.extend(run.sync);
        }
    }

    out
}

/// Timescale and handler of each track of an init segment, by track id.
fn init_tracks(data: &[u8]) -> Vec<(u32, [u8; 4])> {
    let moov = boxes(data)
        .into_iter()
        .find(|(k, _)| k == b"moov")
        .unwrap()
        .1;
    boxes(moov)
        .into_iter()
        .filter(|(k, _)| k == b"trak")
        .map(|(_, trak)| {
            let mdia = boxes(trak)
                .into_iter()
                .find(|(k, _)| k == b"mdia")
                .unwrap()
                .1;
            let children = boxes(mdia);
            let mdhd = children.iter().find(|(k, _)| k == b"mdhd").unwrap().1;
            let hdlr = children.iter().find(|(k, _)| k == b"hdlr").unwrap().1;
            let timescale = if mdhd[0] == 1 {
                be32(mdhd, 20)
            } else {
                be32(mdhd, 12)
            };
            (timescale, hdlr[8..12].try_into().unwrap())
        })
        .collect()
}

fn playlist_files(text: &str) -> Vec<String> {
    let mut out = Vec::new();

    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("#EXT-X-MAP:URI=\"") {
            out.push(rest.trim_end_matches('"').to_string());
        } else if !line.starts_with('#') && !line.is_empty() {
            out.push(line.to_string());
        }
    }

    out
}

fn extinf_total_ms(text: &str) -> u64 {
    text.lines()
        .filter_map(|l| l.strip_prefix("#EXTINF:"))
        .map(|v| {
            let (s, ms) = v.trim_end_matches(',').split_once('.').unwrap();
            s.parse::<u64>().unwrap() * 1000 + ms.parse::<u64>().unwrap()
        })
        .sum()
}

/// Video frames nginx-vod served for a case.
fn golden_video_frames(case: &str) -> Option<usize> {
    let dir = fixtures().join("golden").join(case);
    let index = std::fs::read_dir(&dir)
        .ok()?
        .map(|e| e.unwrap().path())
        .find(|p| p.to_string_lossy().contains("index"))?;
    let text = std::fs::read_to_string(index).ok()?;
    let mut frames = 0;

    for name in playlist_files(&text) {
        if name.ends_with(".m4s") {
            let data = std::fs::read(dir.join(&name)).ok()?;
            frames += fragment(&data).get(&1).map_or(0, |r| r.durations.len());
        }
    }

    Some(frames)
}

fn golden_total_ms(case: &str) -> Option<u64> {
    let dir = fixtures().join("golden").join(case);
    let index = std::fs::read_dir(&dir)
        .ok()?
        .map(|e| e.unwrap().path())
        .find(|p| p.to_string_lossy().contains("index"))?;
    Some(extinf_total_ms(&std::fs::read_to_string(index).ok()?))
}

#[test]
fn playlists_tile_the_timeline_on_keyframes() {
    let vod = Vod::new();

    for case in cases() {
        let plan: Plan = Plan::from_json(&mapping(&case)).unwrap();
        let get = |request| vod.respond(&plan, request, "").unwrap();
        let master = String::from_utf8(get(Request::Master)).unwrap();
        assert!(master.contains("CODECS=\""), "{case}: {master}");
        let index = String::from_utf8(get(Request::Index)).unwrap();

        // every clip fills its declared duration
        let total: u64 = plan.clips.iter().map(|c| c.duration).sum();
        assert_eq!(extinf_total_ms(&index), total, "{case}");
        if let Some(golden) = golden_total_ms(&case) {
            assert_eq!(golden, total, "{case}: nginx-vod's timeline");
        }

        let mut timescales = Vec::new();
        let mut next_dts: BTreeMap<u32, u64> = BTreeMap::new();
        let mut video_frames = 0;
        let mut stream = Vec::new();

        for name in playlist_files(&index) {
            let request = Request::parse(&name).unwrap();
            let data = get(request);

            if let Request::Init(_) = request {
                timescales = init_tracks(&data);
                stream.extend_from_slice(&data);
                continue;
            }

            let Request::Segment(n) = request else {
                panic!("{case}: unexpected {name}")
            };
            let segment = &plan.segments[n];
            let tracks = fragment(&data);

            for (id, run) in &tracks {
                let (timescale, handler) = timescales[*id as usize - 1];

                if &handler == b"vide" {
                    assert!(
                        run.sync.first().copied().unwrap_or(true),
                        "{case} {name}: starts on a non-keyframe"
                    );
                    // video starts where the segment does, give or take the
                    // millisecond rounding of keyframe times
                    let start = segment.start as i64 * timescale as i64 / 1000;
                    assert!(
                        (run.base as i64 - start).abs() <= timescale as i64 * 3 / 1000,
                        "{case} {name}: video at {} for a segment at {start}",
                        run.base
                    );
                    video_frames += run.durations.len();
                }

                // each track continues where the previous segment left off
                if let Some(expected) = next_dts.get(id)
                    && &handler == b"vide"
                {
                    assert_eq!(run.base, *expected, "{case} {name}: gap in track {id}");
                }
                if !run.durations.is_empty() {
                    let end = run.base + run.durations.iter().map(|d| *d as u64).sum::<u64>();
                    next_dts.insert(*id, end);
                }
            }

            stream.extend_from_slice(&data);
        }

        // the video runs to the end of the timeline exactly
        if let Some((timescale, _)) = timescales.iter().find(|(_, h)| h == b"vide") {
            let end = next_dts[&1];
            assert_eq!(end, total * *timescale as u64 / 1000, "{case}: video end");
        }

        if let Some(golden) = golden_video_frames(&case) {
            assert_eq!(video_frames, golden, "{case}: frames served by nginx-vod");
        }

        check_decodes(&case, &plan, &stream);
    }
}

/// The init segment and media segments of a single-init playlist decode
/// without errors, when ffprobe is at hand.
fn check_decodes(case: &str, plan: &Plan, stream: &[u8]) {
    if plan.discontinuity {
        return;
    }

    let path = std::env::temp_dir().join(format!("frigate-vod-{case}-{}.mp4", std::process::id()));
    std::fs::write(&path, stream).unwrap();
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-count_frames",
            "-show_entries",
            "stream=codec_type,nb_read_frames",
            "-of",
            "csv=p=0",
        ])
        .arg(&path)
        .output();
    let _ = std::fs::remove_file(&path);
    let Ok(output) = output else { return };
    let errors = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && errors.trim().is_empty(),
        "{case}: {errors}"
    );
}

/// Keyframes-only segments start and end where the full ones do, with
/// every video sample a keyframe, and still decode.
#[test]
fn key_frame_segments_fill_the_same_time() {
    let vod = Vod::new();

    for case in cases() {
        let plan: Plan = Plan::from_json(&mapping(&case)).unwrap();
        let index = String::from_utf8(vod.respond(&plan, Request::Index, "").unwrap()).unwrap();
        let mut stream = Vec::new();
        let mut thinned = false;

        for name in playlist_files(&index) {
            let request = Request::parse(&name).unwrap();

            if let Request::Init(_) = request {
                stream.extend_from_slice(&vod.respond(&plan, request, "").unwrap());
                continue;
            }

            let full = fragment(&vod.respond(&plan, request, "").unwrap());
            let data = vod.respond(&plan, request, "keyframes=1").unwrap();
            let keys = fragment(&data);
            // track 1 is video in every case with video
            let (Some(full), Some(keys)) = (full.get(&1), keys.get(&1)) else {
                continue;
            };
            if full.sync.iter().all(|s| !s) {
                continue;
            }

            let span = |run: &Run| run.base + run.durations.iter().map(|d| *d as u64).sum::<u64>();
            assert!(
                keys.sync.iter().all(|s| *s),
                "{case} {name}: a non-keyframe"
            );
            assert_eq!(keys.base, full.base, "{case} {name}: start");
            assert_eq!(span(keys), span(full), "{case} {name}: end");
            thinned |= keys.durations.len() < full.durations.len();
            stream.extend_from_slice(&data);
        }

        assert!(thinned, "{case}: no segment lost a frame");
        check_decodes(&case, &plan, &stream);
    }
}

#[test]
fn unknown_files_are_not_found() {
    let vod = Vod::new();
    let plan = Plan::from_json(&mapping("continuous")).unwrap();
    assert!(vod.respond(&plan, Request::Segment(999), "").is_err());
    assert!(vod.respond(&plan, Request::Init(Some(5)), "").is_err());
}
