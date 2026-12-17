use std::collections::{BTreeSet, HashSet};

use rusqlite::{Connection, params};
use serde_json::{Map, Value, json};

const MAX_SEGMENT_DURATION: f64 = 600.0;
const MIN_INTERVAL_S: f64 = 0.1;

#[derive(Debug, Clone, Default)]
pub struct Row {
    pub path: String,
    pub start_time: f64,
    pub end_time: f64,
    pub duration: f64,
    pub has_audio: Option<bool>,
    pub audio_rate: Option<i64>,
    pub audio_codec: Option<String>,
    pub video_codec: Option<String>,
    pub segment_size: Option<f64>,
    pub keyframes: Option<Vec<i64>>,
    pub audio_duration: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Interval {
    pub start_time: f64,
    pub end_time: f64,
    pub main: Option<usize>,
    pub sub: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Span {
    pub is_main: bool,
    pub row: usize,
    pub start: f64,
    pub end: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ClipPlan {
    pub clip_from_ms: Option<i64>,
    pub duration_ms: i64,
    pub skipped: bool,
    pub key_frame_durations: Option<Vec<i64>>,
    pub first_key_frame_offset_ms: i64,
}

impl ClipPlan {
    fn skipped() -> Self {
        Self {
            clip_from_ms: None,
            duration_ms: 0,
            skipped: true,
            key_frame_durations: None,
            first_key_frame_offset_ms: 0,
        }
    }
}

#[derive(Debug, Default)]
pub struct Coverage {
    pub main: Vec<Row>,
    pub sub: Vec<Row>,
    pub intervals: Vec<Interval>,
}

fn parse_keyframes(raw: Option<String>) -> Option<Vec<i64>> {
    let values: Vec<f64> = serde_json::from_str(raw.as_deref()?).ok()?;
    Some(values.into_iter().map(|v| v as i64).collect())
}

fn load_rows(
    conn: &Connection,
    camera: &str,
    after: f64,
    before: f64,
    stream_type: &str,
) -> rusqlite::Result<Vec<Row>> {
    let mut stmt = conn.prepare_cached(
        "SELECT path, start_time, end_time, duration, has_audio, audio_rate, audio_codec,
                video_codec, segment_size, keyframes, audio_duration
         FROM recordings
         WHERE camera = ?1 AND stream_type = ?2
           AND end_time > ?3 AND start_time < ?4 AND start_time > ?5
         ORDER BY start_time ASC",
    )?;
    let rows = stmt.query_map(
        params![
            camera,
            stream_type,
            after,
            before,
            after - MAX_SEGMENT_DURATION
        ],
        |r| {
            Ok(Row {
                path: r.get(0)?,
                start_time: r.get(1)?,
                end_time: r.get(2)?,
                duration: r.get::<_, Option<f64>>(3)?.unwrap_or(0.0),
                has_audio: r.get(4)?,
                audio_rate: r.get(5)?,
                audio_codec: r.get(6)?,
                video_codec: r.get(7)?,
                segment_size: r.get(8)?,
                keyframes: parse_keyframes(r.get(9)?),
                audio_duration: r.get(10)?,
            })
        },
    )?;
    rows.collect()
}

fn covering(rows: &[Row], idx: &mut usize, start: f64, end: f64) -> Option<usize> {
    while *idx < rows.len() && rows[*idx].end_time <= start {
        *idx += 1;
    }
    (*idx < rows.len() && rows[*idx].start_time <= start && rows[*idx].end_time >= end)
        .then_some(*idx)
}

impl Coverage {
    pub fn load(
        conn: &Connection,
        camera: &str,
        after: f64,
        before: f64,
    ) -> rusqlite::Result<Self> {
        let main = load_rows(conn, camera, after, before, "main")?;
        let sub = load_rows(conn, camera, after, before, "sub")?;
        Ok(Self::resolve(main, sub, after, before))
    }

    pub fn resolve(main: Vec<Row>, sub: Vec<Row>, after: f64, before: f64) -> Self {
        let mut boundaries: Vec<f64> = main
            .iter()
            .chain(sub.iter())
            .flat_map(|r| [r.start_time.max(after), r.end_time.min(before)])
            .collect();
        boundaries.sort_by(f64::total_cmp);
        boundaries.dedup();

        let mut intervals = Vec::new();
        let (mut main_idx, mut sub_idx) = (0, 0);
        for pair in boundaries.windows(2) {
            let (start, end) = (pair[0], pair[1]);
            if end - start < MIN_INTERVAL_S {
                continue;
            }
            let m = covering(&main, &mut main_idx, start, end);
            let s = covering(&sub, &mut sub_idx, start, end);
            if m.is_none() && s.is_none() {
                continue;
            }
            intervals.push(Interval {
                start_time: start,
                end_time: end,
                main: m,
                sub: s,
            });
        }
        Self {
            main,
            sub,
            intervals,
        }
    }

    pub fn row(&self, is_main: bool, idx: usize) -> &Row {
        if is_main {
            &self.main[idx]
        } else {
            &self.sub[idx]
        }
    }

    fn interval_rows(&self, i: &Interval) -> impl Iterator<Item = &Row> {
        i.main
            .map(|m| &self.main[m])
            .into_iter()
            .chain(i.sub.map(|s| &self.sub[s]))
    }

    pub fn known_video_codecs(&self) -> HashSet<&str> {
        self.intervals
            .iter()
            .flat_map(|i| self.interval_rows(i))
            .filter_map(|r| r.video_codec.as_deref())
            .collect()
    }

    pub fn stream_media_summary(&self) -> Map<String, Value> {
        let mut summary = Map::new();
        for is_main in [true, false] {
            let used: BTreeSet<usize> = self
                .intervals
                .iter()
                .filter_map(|i| if is_main { i.main } else { i.sub })
                .collect();
            if used.is_empty() {
                continue;
            }
            let rows: Vec<&Row> = used.iter().map(|&i| self.row(is_main, i)).collect();
            let mut newest_first = rows.clone();
            newest_first.sort_by(|a, b| b.start_time.total_cmp(&a.start_time));

            let video_codec = newest_first.iter().find_map(|r| r.video_codec.clone());
            let audio_rate = newest_first.iter().find_map(|r| r.audio_rate);
            let audio_codec = newest_first.iter().find_map(|r| r.audio_codec.clone());
            let has_audio = newest_first.iter().find_map(|r| r.has_audio);

            let (mut total_bytes, mut total_seconds) = (0.0, 0.0);
            for r in &rows {
                if let Some(size) = r.segment_size
                    && size > 0.0
                    && r.duration > 0.0
                {
                    total_bytes += size * 1024.0 * 1024.0;
                    total_seconds += r.duration;
                }
            }
            let bitrate = (total_seconds > 0.0).then(|| (total_bytes * 8.0 / total_seconds) as i64);

            summary.insert(
                if is_main { "main" } else { "sub" }.to_string(),
                json!({
                    "video_codec": video_codec,
                    "audio_rate": audio_rate,
                    "audio_codec": audio_codec,
                    "has_audio": has_audio,
                    "bitrate": bitrate,
                }),
            );
        }
        summary
    }

    pub fn spans_json(&self) -> Vec<Value> {
        let mut spans: Vec<(f64, f64, Vec<&'static str>)> = Vec::new();
        for i in &self.intervals {
            let mut streams = Vec::new();
            if i.main.is_some() {
                streams.push("main");
            }
            if i.sub.is_some() {
                streams.push("sub");
            }
            if let Some(last) = spans.last_mut()
                && last.1 == i.start_time
                && last.2 == streams
            {
                last.1 = i.end_time;
            } else {
                spans.push((i.start_time, i.end_time, streams));
            }
        }
        spans
            .into_iter()
            .map(|(s, e, streams)| json!({ "start_time": s, "end_time": e, "streams": streams }))
            .collect()
    }

    fn stream_has_audio(&self, is_main: bool) -> bool {
        self.intervals.iter().any(|i| {
            (if is_main { i.main } else { i.sub })
                .is_some_and(|idx| self.row(is_main, idx).has_audio == Some(true))
        })
    }

    pub fn null_audio_glitches(&self) -> Vec<Interval> {
        let main_audio = self.stream_has_audio(true);
        let sub_audio = self.stream_has_audio(false);
        self.intervals
            .iter()
            .filter_map(|i| {
                let main = i
                    .main
                    .filter(|&m| !(main_audio && self.main[m].has_audio == Some(false)));
                let sub = i
                    .sub
                    .filter(|&s| !(sub_audio && self.sub[s].has_audio == Some(false)));
                (main.is_some() || sub.is_some()).then_some(Interval { main, sub, ..*i })
            })
            .collect()
    }

    pub fn build_spans(&self, intervals: &[Interval], stream: Option<&str>) -> Vec<Span> {
        let mut spans: Vec<Span> = Vec::new();
        for i in intervals {
            let (row, is_main) = match stream {
                Some("main") => (i.main, true),
                Some("sub") => (i.sub, false),
                _ if i.main.is_some() => (i.main, true),
                _ => (i.sub, false),
            };
            let Some(row) = row else { continue };
            if let Some(last) = spans.last_mut()
                && last.is_main == is_main
                && last.row == row
            {
                last.end = i.end_time;
                continue;
            }
            let mut start = i.start_time;
            let row_start = self.row(is_main, row).start_time;
            if let Some(last) = spans.last_mut()
                && last.is_main == is_main
                && last.start < row_start
                && row_start <= last.end
            {
                last.end = row_start;
                start = row_start;
            }
            spans.push(Span {
                is_main,
                row,
                start,
                end: i.end_time,
            });
        }
        spans
    }

    pub fn sequence_needs_audio(&self, spans: &[Span]) -> bool {
        spans.len() > 1
            && spans
                .iter()
                .all(|s| self.row(s.is_main, s.row).has_audio != Some(false))
    }

    fn realized_timeline(&self, intervals: &[Interval], stream: Option<&str>) -> Vec<Value> {
        let spans = self.build_spans(intervals, stream);
        let needs_audio = self.sequence_needs_audio(&spans);
        spans
            .iter()
            .map(|s| {
                let plan = plan_clip(self.row(s.is_main, s.row), s.start, s.end, needs_audio);
                json!({ "start_time": s.start, "end_time": s.end, "duration": plan.duration_ms })
            })
            .collect()
    }

    pub fn realized_timelines(&self) -> Value {
        let nulled = self.null_audio_glitches();
        json!({
            "auto": self.realized_timeline(&nulled, None),
            "main": self.realized_timeline(&nulled, Some("main")),
            "sub": self.realized_timeline(&nulled, Some("sub")),
        })
    }
}

fn keyframe_before(keyframes: Option<&[i64]>, offset_ms: i64) -> Option<i64> {
    keyframes?.iter().copied().filter(|&k| k <= offset_ms).max()
}

fn clip_key_frames(
    keyframes: Option<&[i64]>,
    clip_from: Option<i64>,
    duration: i64,
) -> (Option<Vec<i64>>, i64) {
    let Some(keyframes) = keyframes.filter(|k| !k.is_empty()) else {
        return (None, 0);
    };
    let clip_start = clip_from.unwrap_or(0);
    let relative: Vec<i64> = keyframes
        .iter()
        .filter(|&&k| clip_start <= k && k < clip_start + duration)
        .map(|&k| k - clip_start)
        .collect();
    if relative.len() < 2 {
        return (None, 0);
    }
    (
        Some(relative.windows(2).map(|w| w[1] - w[0]).collect()),
        relative[0],
    )
}

pub fn plan_clip(row: &Row, start: f64, end: f64, needs_audio: bool) -> ClipPlan {
    let max_duration_ms = (MAX_SEGMENT_DURATION * 1000.0) as i64;
    let full_ms = (row.duration * 1000.0) as i64;
    let tail_trim = if row.end_time > end {
        ((row.end_time - end) * 1000.0) as i64
    } else {
        0
    };
    let keyframes = row.keyframes.as_deref();

    let mut duration = full_ms - tail_trim;
    let inpoint = if start > row.start_time {
        ((start - row.start_time) * 1000.0) as i64
    } else {
        0
    };
    let mut clip_from = None;
    if inpoint > 0 {
        duration -= inpoint;
        match keyframe_before(keyframes, inpoint) {
            Some(k) => {
                duration += inpoint - k;
                clip_from = Some(k);
            }
            None => duration = full_ms - tail_trim,
        }
    }

    if duration < 100 {
        return ClipPlan::skipped();
    }
    if needs_audio
        && row.has_audio == Some(true)
        && row
            .audio_duration
            .is_some_and(|a| clip_from.unwrap_or(0) >= (a * 1000.0) as i64)
    {
        return ClipPlan::skipped();
    }
    if duration >= max_duration_ms {
        warning!("Recording clip is missing or empty: {}", row.path);
        return ClipPlan::skipped();
    }

    let (key_frame_durations, first_key_frame_offset_ms) =
        clip_key_frames(keyframes, clip_from, duration);
    ClipPlan {
        clip_from_ms: clip_from,
        duration_ms: duration,
        skipped: false,
        key_frame_durations,
        first_key_frame_offset_ms,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(path: &str, start: f64, end: f64) -> Row {
        Row {
            path: path.to_string(),
            start_time: start,
            end_time: end,
            duration: end - start,
            ..Default::default()
        }
    }

    #[test]
    fn spans_report_stream_lists() {
        let cov = Coverage::resolve(
            vec![row("m1", 0.0, 10.0)],
            vec![row("s1", 5.0, 20.0)],
            0.0,
            30.0,
        );
        let spans = cov.spans_json();
        assert_eq!(
            spans,
            vec![
                json!({"start_time": 0.0, "end_time": 5.0, "streams": ["main"]}),
                json!({"start_time": 5.0, "end_time": 10.0, "streams": ["main", "sub"]}),
                json!({"start_time": 10.0, "end_time": 20.0, "streams": ["sub"]}),
            ]
        );
    }

    #[test]
    fn auto_spans_prefer_main_and_fill_with_sub() {
        let cov = Coverage::resolve(
            vec![row("m1", 0.0, 10.0)],
            vec![row("s1", 5.0, 20.0)],
            0.0,
            30.0,
        );
        let spans = cov.build_spans(&cov.intervals, None);
        assert_eq!(spans.len(), 2);
        assert!(spans[0].is_main && spans[0].start == 0.0 && spans[0].end == 10.0);
        assert!(!spans[1].is_main && spans[1].start == 10.0 && spans[1].end == 20.0);
    }

    #[test]
    fn plan_clip_snaps_back_to_keyframe() {
        let mut r = row("m1", 100.0, 110.0);
        r.keyframes = Some(vec![0, 2000, 4000, 6000, 8000]);
        let plan = plan_clip(&r, 103.5, 110.0, false);
        assert_eq!(plan.clip_from_ms, Some(2000));
        assert_eq!(plan.duration_ms, 8000);
        assert_eq!(plan.key_frame_durations, Some(vec![2000, 2000, 2000]));
        assert_eq!(plan.first_key_frame_offset_ms, 0);
    }

    #[test]
    fn plan_clip_without_index_serves_whole_file() {
        let r = row("m1", 100.0, 110.0);
        let plan = plan_clip(&r, 103.5, 108.0, false);
        assert_eq!(plan.clip_from_ms, None);
        assert_eq!(plan.duration_ms, 8000);
        assert_eq!(plan.key_frame_durations, None);
    }

    #[test]
    fn audio_glitch_rows_are_dropped() {
        let mut a = row("m1", 0.0, 10.0);
        a.has_audio = Some(true);
        let mut b = row("m2", 10.0, 10.5);
        b.has_audio = Some(false);
        let cov = Coverage::resolve(vec![a, b], vec![], 0.0, 30.0);
        let nulled = cov.null_audio_glitches();
        assert_eq!(nulled.len(), 1);
        assert_eq!(nulled[0].main, Some(0));
    }
}
