//! The playlist plan of a VOD mapping: where every clip sits on the
//! timeline and where the segments are cut.
//!
//! The mapping comes from Frigate's API (`frigate/api/media.py`). Each clip
//! takes exactly its declared duration on the timeline, clips follow each
//! other without gaps, and segments are cut at the keyframes the mapping
//! declares, so a playlist needs no file reads at all.

use serde::Deserialize;

/// Nominal segment lengths: short ones first so playback (and every seek,
/// which starts a new playlist) begins quickly, then the regular length.
const LADDER_MS: [u64; 3] = [1000, 2000, 4000];
const SEGMENT_MS: u64 = 10_000;

#[derive(Deserialize)]
struct MappingJson {
    #[serde(default)]
    cache: Option<bool>,
    #[serde(default)]
    discontinuity: bool,
    #[serde(default)]
    durations: Vec<u64>,
    #[serde(default)]
    sequences: Vec<SequenceJson>,
}

#[derive(Deserialize)]
struct SequenceJson {
    #[serde(default)]
    clips: Vec<ClipJson>,
}

#[derive(Deserialize)]
struct ClipJson {
    path: String,
    #[serde(rename = "clipFrom", default)]
    clip_from: Option<u64>,
    #[serde(rename = "keyFrameDurations", default)]
    key_frame_durations: Option<Vec<i64>>,
    #[serde(rename = "firstKeyFrameOffset", default)]
    first_key_frame_offset: Option<u64>,
    #[serde(default)]
    tracks: Option<String>,
}

#[derive(Debug, Clone)]
pub struct Clip {
    pub path: String,
    /// Where in the file the clip starts (ms); the first keyframe at or
    /// after it starts the clip
    pub clip_from: u64,
    /// Timeline position and length (ms)
    pub start: u64,
    pub duration: u64,
    /// Clip-relative keyframe times (ms), first one included
    pub keyframes: Vec<u64>,
}

impl Clip {
    pub fn end(&self) -> u64 {
        self.start + self.duration
    }
}

#[derive(Debug, Clone)]
pub struct Segment {
    /// Timeline range (ms)
    pub start: u64,
    pub end: u64,
    /// Starts a new clip in a discontinuity playlist
    pub discontinuity: bool,
    /// The clip whose init segment applies
    pub init_clip: usize,
}

#[derive(Debug)]
pub struct Plan {
    pub clips: Vec<Clip>,
    pub discontinuity: bool,
    pub video_only: bool,
    /// Whether the mapping may be reused (it covers finished recordings)
    pub cacheable: bool,
    pub segments: Vec<Segment>,
}

impl Plan {
    pub fn from_json(json: &[u8]) -> Result<Self, String> {
        let mapping: MappingJson =
            serde_json::from_slice(json).map_err(|e| format!("invalid mapping: {e}"))?;
        let clips_json: Vec<ClipJson> = mapping
            .sequences
            .into_iter()
            .next()
            .map(|s| s.clips)
            .unwrap_or_default();

        if clips_json.is_empty() {
            return Err("the mapping has no clips".into());
        }

        if mapping.durations.len() != clips_json.len() {
            return Err(format!(
                "the mapping has {} durations for {} clips",
                mapping.durations.len(),
                clips_json.len()
            ));
        }

        let video_only = clips_json
            .iter()
            .any(|c| c.tracks.as_deref().is_some_and(|t| !t.contains('a')));
        let mut clips = Vec::with_capacity(clips_json.len());
        let mut start = 0;

        for (c, &duration) in clips_json.into_iter().zip(&mapping.durations) {
            if duration == 0 {
                continue;
            }

            let mut keyframes = vec![0];
            let mut at = c.first_key_frame_offset.unwrap_or(0);

            for d in c.key_frame_durations.unwrap_or_default() {
                if at > 0 && at < duration {
                    keyframes.push(at);
                }
                at = at.saturating_add(d.max(0) as u64);
            }

            if at > 0 && at < duration {
                keyframes.push(at);
            }

            keyframes.dedup();
            clips.push(Clip {
                path: c.path,
                clip_from: c.clip_from.unwrap_or(0),
                start,
                duration,
                keyframes,
            });
            start += duration;
        }

        if clips.is_empty() {
            return Err("the mapping's clips are all empty".into());
        }

        let segments = if mapping.discontinuity {
            discontinuous_segments(&clips)
        } else {
            continuous_segments(&clips)
        };

        Ok(Plan {
            clips,
            discontinuity: mapping.discontinuity,
            video_only,
            cacheable: mapping.cache.unwrap_or(true),
            segments,
        })
    }

    pub fn duration(&self) -> u64 {
        self.clips.last().map_or(0, Clip::end)
    }
}

fn nominal(index: usize) -> u64 {
    LADDER_MS.get(index).copied().unwrap_or(SEGMENT_MS)
}

/// Cuts at the first cut point at or after each nominal length.
fn cut(cuts: &[u64], from: u64, end: u64, first_index: usize, out: &mut Vec<(u64, u64)>) {
    let mut start = from;

    while start < end {
        let target = start + nominal(first_index + out.len());
        let next = cuts
            .iter()
            .copied()
            .find(|c| *c >= target && *c < end)
            .unwrap_or(end);
        out.push((start, next));
        start = next;
    }
}

/// One timeline: segments may span clips, and every clip start is a cut
/// point since clips start on a keyframe.
fn continuous_segments(clips: &[Clip]) -> Vec<Segment> {
    let cuts: Vec<u64> = clips
        .iter()
        .flat_map(|c| c.keyframes.iter().map(move |k| c.start + k))
        .collect();
    let end = clips.last().map_or(0, Clip::end);
    let mut ranges = Vec::new();
    cut(&cuts, 0, end, 0, &mut ranges);
    ranges
        .into_iter()
        .map(|(start, end)| Segment {
            start,
            end,
            discontinuity: false,
            init_clip: 0,
        })
        .collect()
}

/// Every clip on its own, behind a discontinuity and its own init segment.
fn discontinuous_segments(clips: &[Clip]) -> Vec<Segment> {
    let mut out = Vec::new();

    for (i, clip) in clips.iter().enumerate() {
        let cuts: Vec<u64> = clip.keyframes.iter().map(|k| clip.start + k).collect();
        let mut ranges = Vec::new();
        cut(&cuts, clip.start, clip.end(), out.len(), &mut ranges);

        for (n, (start, end)) in ranges.into_iter().enumerate() {
            out.push(Segment {
                start,
                end,
                discontinuity: i > 0 && n == 0,
                init_clip: i,
            });
        }
    }

    out
}

fn seconds(ms: u64) -> String {
    format!("{}.{:03}", ms / 1000, ms % 1000)
}

/// The query of the playlist request, carried to every URL in it (Home
/// Assistant signs its requests with one).
fn with_query(name: &str, query: &str) -> String {
    if query.is_empty() {
        name.to_string()
    } else {
        format!("{name}?{query}")
    }
}

pub fn init_name(plan: &Plan, clip: usize) -> String {
    if plan.discontinuity {
        format!("init-c{}.mp4", clip + 1)
    } else {
        "init.mp4".to_string()
    }
}

/// The media playlist.
pub fn index_playlist(plan: &Plan, query: &str) -> String {
    let longest = plan
        .segments
        .iter()
        .map(|s| s.end - s.start)
        .max()
        .unwrap_or(0);
    // EXTINF rounded to the nearest second must not exceed it (RFC 8216)
    let target = ((longest + 500) / 1000).max(SEGMENT_MS / 1000);
    let mut out = format!(
        "#EXTM3U\n#EXT-X-VERSION:6\n#EXT-X-TARGETDURATION:{target}\n\
         #EXT-X-MEDIA-SEQUENCE:1\n#EXT-X-PLAYLIST-TYPE:VOD\n\
         #EXT-X-INDEPENDENT-SEGMENTS\n"
    );

    for (i, segment) in plan.segments.iter().enumerate() {
        if segment.discontinuity {
            out.push_str("#EXT-X-DISCONTINUITY\n");
        }

        if i == 0 || segment.discontinuity {
            let init = with_query(&init_name(plan, segment.init_clip), query);
            out.push_str(&format!("#EXT-X-MAP:URI=\"{init}\"\n"));
        }

        out.push_str(&format!(
            "#EXTINF:{},\n{}\n",
            seconds(segment.end - segment.start),
            with_query(&format!("seg-{}.m4s", i + 1), query)
        ));
    }

    out.push_str("#EXT-X-ENDLIST\n");
    out
}

/// What the master playlist says about the stream.
pub struct StreamInfo {
    pub bandwidth: u64,
    pub dimensions: Option<(u16, u16)>,
    pub frame_rate: Option<f64>,
    pub codecs: Vec<String>,
}

pub fn master_playlist(info: &StreamInfo, query: &str) -> String {
    let mut inf = format!("#EXT-X-STREAM-INF:BANDWIDTH={}", info.bandwidth.max(1));

    if let Some((w, h)) = info.dimensions {
        inf.push_str(&format!(",RESOLUTION={w}x{h}"));
    }

    if let Some(rate) = info.frame_rate {
        inf.push_str(&format!(",FRAME-RATE={rate:.3}"));
    }

    inf.push_str(&format!(
        ",CODECS=\"{}\",AVERAGE-BANDWIDTH={}",
        info.codecs.join(","),
        info.bandwidth.max(1)
    ));
    format!(
        "#EXTM3U\n#EXT-X-VERSION:6\n#EXT-X-INDEPENDENT-SEGMENTS\n\n{inf}\n{}\n",
        with_query("index.m3u8", query)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(json: &str) -> Plan {
        Plan::from_json(json.as_bytes()).unwrap()
    }

    #[test]
    fn segments_start_short_then_run_to_the_keyframe_after_ten_seconds() {
        let p = plan(
            r#"{"durations":[30000],"sequences":[{"clips":[
                {"path":"/a.mp4","keyFrameDurations":[2000,2000,2000,2000,2000,2000,2000,2000,2000,2000,2000,2000,2000,2000]}]}]}"#,
        );
        let lengths: Vec<u64> = p.segments.iter().map(|s| s.end - s.start).collect();
        assert_eq!(lengths, vec![2000, 2000, 4000, 10000, 10000, 2000]);
    }

    #[test]
    fn clip_starts_are_cut_points_without_a_keyframe_index() {
        let p = plan(
            r#"{"durations":[10000,10000,10000],"sequences":[{"clips":[
                {"path":"/a.mp4","keyFrameDurations":[10000]},
                {"path":"/b.mp4","keyFrameDurations":[10000]},
                {"path":"/c.mp4","keyFrameDurations":[10000]}]}]}"#,
        );
        let ranges: Vec<(u64, u64)> = p.segments.iter().map(|s| (s.start, s.end)).collect();
        assert_eq!(ranges, vec![(0, 10000), (10000, 20000), (20000, 30000)]);
    }

    #[test]
    fn discontinuity_playlists_give_every_clip_its_init_segment() {
        let p = plan(
            r#"{"discontinuity":true,"durations":[4000,3000],"sequences":[{"clips":[
                {"path":"/a.mp4","keyFrameDurations":[2000]},
                {"path":"/b.mp4","keyFrameDurations":[3000],"tracks":"v"}]}]}"#,
        );
        let text = index_playlist(&p, "authSig=x");
        assert!(p.video_only);
        assert!(text.contains(
            "#EXT-X-MAP:URI=\"init-c1.mp4?authSig=x\"\n#EXTINF:2.000,\nseg-1.m4s?authSig=x\n"
        ));
        assert!(text.contains("#EXT-X-DISCONTINUITY\n#EXT-X-MAP:URI=\"init-c2.mp4?authSig=x\"\n#EXTINF:3.000,\nseg-3.m4s"));
        assert!(text.ends_with("#EXT-X-ENDLIST\n"));
    }

    #[test]
    fn a_first_keyframe_offset_shifts_the_keyframes() {
        let p = plan(
            r#"{"durations":[9000],"sequences":[{"clips":[
                {"path":"/a.mp4","firstKeyFrameOffset":500,"keyFrameDurations":[3000,3000]}]}]}"#,
        );
        assert_eq!(p.clips[0].keyframes, vec![0, 500, 3500, 6500]);
    }
}
