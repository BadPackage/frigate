//! Recording segments: MP4 files in the cache directory, cut at the first
//! key frame after the segment time, as ffmpeg's segment muxer did.
//!
//! A segment is written under a hidden name and renamed to
//! `{camera}@{date}.mp4` (`{camera}@sub@{date}.mp4` for the sub stream) once
//! it is complete, so the recording maintainer only sees finished files.

use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use tokio::sync::watch;

use crate::config::{RecordAudio, RecordOutput};
use crate::convert::AudioConversion;
use crate::hub::{RecvError, Stream};
use crate::media::{Codec, Frame, Kind, Track};
use crate::mp4::{self, SampleInfo};
use crate::stats::RecordStats;
use crate::{debug, error, info, warning};

const OUTAGE_CLOSE: Duration = Duration::from_secs(5);

/// The cache file name of a segment starting at `wall`, in local time as
/// ffmpeg's strftime wrote it.
pub fn segment_name(camera: &str, tag: &str, wall: f64) -> String {
    let date = jiff::Timestamp::from_second(wall as i64)
        .map(|t| {
            t.to_zoned_datetime(jiff::tz::TimeZone::system())
                .strftime("%Y%m%d%H%M%S%z")
                .to_string()
        })
        .unwrap_or_else(|_| "19700101000000+0000".into());
    format!("{camera}{tag}@{date}.mp4")
}

enum AudioPlan {
    None,
    Copy {
        entry: Vec<u8>,
        timescale: u32,
    },
    Transcode {
        conversion: Box<AudioConversion>,
        entry: Vec<u8>,
    },
}

impl AudioPlan {
    fn for_track(track: Option<&Track>, mode: RecordAudio, camera: &str) -> Self {
        let Some(track) = track else {
            return AudioPlan::None;
        };

        let copyable = matches!(track.codec, Codec::Aac | Codec::Opus);

        match mode {
            RecordAudio::None => AudioPlan::None,
            RecordAudio::Copy | RecordAudio::Aac
                if track.codec == Codec::Aac || (copyable && mode == RecordAudio::Copy) =>
            {
                match mp4::sample_entry(track) {
                    Some(entry) => AudioPlan::Copy {
                        entry,
                        timescale: mp4::timescale(track),
                    },
                    None => AudioPlan::None,
                }
            }
            RecordAudio::Copy => {
                warning!(
                    "{camera}: MP4 can't hold {} audio, so it isn't recorded; use the audio-aac record preset to convert it",
                    track.codec.name()
                );
                AudioPlan::None
            }
            RecordAudio::Aac => {
                let made = AudioConversion::new(track, Codec::Aac).and_then(|conversion| {
                    let entry = mp4::sample_entry(&conversion.track)
                        .ok_or("no MP4 sample entry for the AAC")?;
                    Ok((conversion, entry))
                });

                match made {
                    Ok((conversion, entry)) => AudioPlan::Transcode {
                        conversion: Box::new(conversion),
                        entry,
                    },
                    Err(e) => {
                        warning!(
                            "{camera}: can't convert {} audio to AAC: {e}",
                            track.codec.name()
                        );
                        AudioPlan::None
                    }
                }
            }
        }
    }
}

struct Segment {
    tag: &'static str,
    file: BufWriter<File>,
    temp: PathBuf,
    path: PathBuf,
    offset: u64,
    session: u64,
    video_track: Track,
    video_entry: Vec<u8>,
    video: Vec<SampleInfo>,
    start_pts: i64,
    start_wall: f64,
    audio: Vec<SampleInfo>,
    audio_start: Option<i64>,
}

impl Segment {
    fn create(dir: &Path, name: &str, tag: &'static str, frame: &Frame) -> Result<Self, String> {
        let track = frame.track().clone();
        let entry = mp4::sample_entry(&track).ok_or("no MP4 sample entry for the video")?;
        let path = dir.join(name);
        let temp = dir.join(format!(".{name}.part"));
        let file =
            File::create(&temp).map_err(|e| format!("can't create {}: {e}", temp.display()))?;
        let mut file = BufWriter::with_capacity(1 << 20, file);
        let header = mp4::progressive_header();
        file.write_all(&header).map_err(|e| e.to_string())?;

        Ok(Self {
            tag,
            file,
            temp,
            path,
            offset: header.len() as u64,
            session: frame.tracks.session,
            video_track: track,
            video_entry: entry,
            video: Vec::new(),
            start_pts: frame.pts,
            start_wall: frame.wall,
            audio: Vec::new(),
            audio_start: None,
        })
    }

    fn write(&mut self, data: &[u8]) -> Result<u64, String> {
        let at = self.offset;
        self.file.write_all(data).map_err(|e| e.to_string())?;
        self.offset += data.len() as u64;
        Ok(at)
    }

    fn add_video(&mut self, frame: &Frame) -> Result<(), String> {
        let offset = self.write(&frame.data)?;
        self.video.push(SampleInfo {
            offset,
            size: frame.data.len() as u32,
            time: frame.pts + frame.cts - self.start_pts,
            key: frame.key,
        });
        Ok(())
    }

    fn add_audio(&mut self, pts: i64, data: &[u8]) -> Result<(), String> {
        let start = *self.audio_start.get_or_insert(pts);
        let offset = self.write(data)?;
        self.audio.push(SampleInfo {
            offset,
            size: data.len() as u32,
            time: pts - start,
            key: true,
        });
        Ok(())
    }

    fn seconds(&self, pts: i64) -> f64 {
        (pts - self.start_pts) as f64 / self.video_track.clock_rate as f64
    }

    /// Finishes the segment as a faststart MP4 (moov before mdat), so
    /// keeping it is a plain copy. `end` is the next segment's start, which
    /// sets the last frame's duration.
    fn finish(
        mut self,
        audio: Option<(&Track, &[u8], u32)>,
        end: Option<i64>,
    ) -> Result<SegmentReport, String> {
        if self.video.len() < 2 {
            let _ = std::fs::remove_file(&self.temp);
            return Err("too short to keep".into());
        }

        self.file.flush().map_err(|e| e.to_string())?;
        let end = end.map(|pts| pts - self.start_pts);
        let audio = audio.filter(|_| !self.audio.is_empty());
        let header_len = mp4::progressive_header().len() as u64;
        let payload = self.offset - header_len;

        // the moov goes in front of the media, which moves every sample by
        // its size; that size only grows if the shift needs 64-bit offsets
        let mut shift = 0;
        let moov = loop {
            let video = shifted(&self.video, shift);
            let audio_samples = shifted(&self.audio, shift);
            let mut tracks: Vec<mp4::TrackSamples> = vec![(
                &self.video_track,
                &self.video_entry,
                self.video_track.clock_rate,
                &video,
                end,
            )];

            if let Some((track, entry, timescale)) = audio {
                tracks.push((track, entry, timescale, &audio_samples, None));
            }

            let moov = mp4::moov(&tracks, self.start_wall);

            if moov.len() as u64 == shift {
                break moov;
            }

            shift = moov.len() as u64;
        };

        let fast = self.temp.with_extension("fast");
        let written = (|| -> std::io::Result<()> {
            let mut out = BufWriter::with_capacity(1 << 20, File::create(&fast)?);
            let header = mp4::progressive_header();
            out.write_all(&header[..header.len() - 16])?;
            out.write_all(&moov)?;
            out.write_all(&1u32.to_be_bytes())?;
            out.write_all(b"mdat")?;
            out.write_all(&(payload + 16).to_be_bytes())?;
            let mut media = File::open(&self.temp)?;
            media.seek(SeekFrom::Start(header_len))?;
            let copied = std::io::copy(&mut (&mut media).take(payload), &mut out)?;

            if copied != payload {
                return Err(std::io::Error::other("the segment's media is short"));
            }

            out.flush()
        })();
        let _ = std::fs::remove_file(&self.temp);

        if let Err(e) = written {
            let _ = std::fs::remove_file(&fast);
            return Err(format!("can't write {}: {e}", fast.display()));
        }

        let clock = self.video_track.clock_rate.max(1) as f64;
        let video_seconds = mp4::track_duration(&self.video, end) as f64 / clock;
        let audio_seconds = match audio {
            Some((_, _, timescale)) => {
                mp4::track_duration(&self.audio, None) as f64 / timescale.max(1) as f64
            }
            None => 0.0,
        };
        let report = SegmentReport {
            name: self
                .path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
            start: self.start_wall,
            duration: video_seconds.max(audio_seconds),
            video_codec: codec_name(self.video_track.codec),
            audio_codec: audio.map(|(track, _, _)| codec_name(track.codec)),
            audio_rate: audio.map(|(track, _, timescale)| match track.codec {
                Codec::Opus => 48000,
                _ => timescale,
            }),
            audio_duration: audio_seconds,
            keyframes: self
                .video
                .iter()
                .filter(|s| s.key)
                .map(|s| (s.time as f64 * 1000.0 / clock) as i64)
                .collect(),
        };

        // Frigate gets the facts before it can see the file, so it never
        // probes a segment it is told about
        report.send(self.tag);
        std::fs::rename(&fast, &self.path)
            .map_err(|e| format!("can't rename {}: {e}", fast.display()))?;
        Ok(report)
    }
}

fn shifted(samples: &[SampleInfo], by: u64) -> Vec<SampleInfo> {
    samples
        .iter()
        .map(|s| SampleInfo {
            offset: s.offset + by,
            ..*s
        })
        .collect()
}

/// FFmpeg's name for a codec, as ffprobe reported it to Frigate.
fn codec_name(codec: Codec) -> &'static str {
    match codec {
        Codec::H264 => "h264",
        Codec::H265 => "hevc",
        Codec::Aac => "aac",
        Codec::Opus => "opus",
        Codec::Pcma => "pcm_alaw",
        Codec::Pcmu => "pcm_mulaw",
    }
}

/// What the recording maintainer would otherwise probe the cache file for.
#[derive(Debug, serde::Serialize)]
pub struct SegmentReport {
    pub name: String,
    pub start: f64,
    pub duration: f64,
    pub video_codec: &'static str,
    pub audio_codec: Option<&'static str>,
    pub audio_rate: Option<u32>,
    pub audio_duration: f64,
    /// Presentation times of the key frames, in ms from the segment start.
    pub keyframes: Vec<i64>,
}

impl SegmentReport {
    fn send(&self, tag: &str) {
        let stream_type = if tag.is_empty() { "main" } else { "sub" };

        match serde_json::to_value(self) {
            Ok(mut value) => {
                value["stream_type"] = stream_type.into();
                crate::log::report("SEGMENT", &value.to_string());
            }
            Err(e) => warning!("Can't report segment {}: {e}", self.name),
        }
    }
}

pub struct Recorder {
    pub camera: String,
    /// "" for the main stream, "@sub" for the sub stream.
    pub tag: &'static str,
    pub output: RecordOutput,
    pub dir: PathBuf,
}

impl Recorder {
    pub fn run(&self, stream: Arc<Stream>, stats: &RecordStats, stop: &mut watch::Receiver<bool>) {
        let label = format!("record {}{}", self.camera, self.tag);
        self.remove_stale_parts();
        let mut sub = stream.subscribe(&label);
        let mut segment: Option<Segment> = None;
        let mut audio_plan = AudioPlan::None;
        let mut audio_track: Option<Track> = None;
        let mut planned_for: Option<u64> = None;
        let mut timescale = 0;
        let mut last_video = Instant::now();

        while !*stop.borrow() {
            let frame = sub.recv_blocking(Duration::from_secs(1), stop);

            // finish the footage from before an outage now: a part left open
            // can't be recovered if the server dies
            if segment.is_some() && last_video.elapsed() > OUTAGE_CLOSE {
                warning!("{label} got no video for {OUTAGE_CLOSE:?}; closing the segment");
                self.close(
                    &mut segment,
                    &audio_plan,
                    audio_track.as_ref(),
                    timescale,
                    stats,
                );
            }

            let frame = match frame {
                None => continue,
                Some(Ok(frame)) => frame,
                Some(Err(RecvError::Lagged(n))) => {
                    warning!("{label} fell {n} frames behind; starting a new segment");
                    self.close(
                        &mut segment,
                        &audio_plan,
                        audio_track.as_ref(),
                        timescale,
                        stats,
                    );
                    continue;
                }
                Some(Err(RecvError::Closed)) => break,
            };

            if frame.kind == Kind::Video {
                last_video = Instant::now();
            }

            if planned_for != Some(frame.tracks.session) {
                self.close(
                    &mut segment,
                    &audio_plan,
                    audio_track.as_ref(),
                    timescale,
                    stats,
                );
                audio_track = frame.tracks.audio.clone();
                audio_plan =
                    AudioPlan::for_track(audio_track.as_ref(), self.output.audio, &self.camera);
                timescale = match &audio_plan {
                    AudioPlan::Copy { timescale, .. } => *timescale,
                    AudioPlan::Transcode { conversion, .. } => conversion.track.clock_rate,
                    AudioPlan::None => 0,
                };
                planned_for = Some(frame.tracks.session);
            }

            let result = match frame.kind {
                Kind::Video => self.video(
                    &mut segment,
                    &frame,
                    &audio_plan,
                    audio_track.as_ref(),
                    timescale,
                    stats,
                ),
                Kind::Audio => match &mut segment {
                    Some(seg) => Self::audio(seg, &frame, &mut audio_plan),
                    None => Ok(()),
                },
            };

            if let Err(e) = result {
                error!("{label}: {e}");

                if let Some(seg) = segment.take() {
                    let _ = std::fs::remove_file(&seg.temp);
                }

                stats.writing.store(false, Ordering::Relaxed);
            }
        }

        self.close(
            &mut segment,
            &audio_plan,
            audio_track.as_ref(),
            timescale,
            stats,
        );
    }

    /// Parts left by a run that was killed can't be finished: their index
    /// was never written.
    fn remove_stale_parts(&self) {
        let prefix = format!(".{}{}@", self.camera, self.tag);
        let Ok(entries) = std::fs::read_dir(&self.dir) else {
            return;
        };

        for entry in entries.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy();

            // "@" ends the prefix, so "front" doesn't take "front@sub" parts
            if name.starts_with(&prefix)
                && (name.ends_with(".part") || name.ends_with(".fast"))
                && name[prefix.len()..].find('@').is_none()
            {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }

    fn video(
        &self,
        segment: &mut Option<Segment>,
        frame: &Frame,
        plan: &AudioPlan,
        audio_track: Option<&Track>,
        timescale: u32,
        stats: &RecordStats,
    ) -> Result<(), String> {
        if let Some(seg) = segment {
            let changed = seg.session != frame.tracks.session
                || frame
                    .tracks
                    .video
                    .as_ref()
                    .and_then(|v| v.video.as_ref())
                    .map(|v| v.extra_data())
                    != seg.video_track.video.as_ref().map(|v| v.extra_data());
            let full = frame.key && seg.seconds(frame.pts) >= self.output.segment_time as f64;

            if changed || frame.pts < seg.start_pts {
                self.close(segment, plan, audio_track, timescale, stats);
            } else if full {
                let end = frame.pts + frame.cts;
                self.close_at(segment, plan, audio_track, timescale, stats, Some(end));
            }
        }

        if segment.is_none() {
            if !frame.key {
                return Ok(());
            }

            let name = segment_name(&self.camera, self.tag, frame.wall);
            *segment = Some(Segment::create(&self.dir, &name, self.tag, frame)?);
            stats.current_segment.set(frame.wall);
            stats.writing.store(true, Ordering::Relaxed);
        }

        segment.as_mut().expect("created above").add_video(frame)
    }

    fn audio(seg: &mut Segment, frame: &Frame, plan: &mut AudioPlan) -> Result<(), String> {
        match plan {
            AudioPlan::None => Ok(()),
            AudioPlan::Copy { .. } => seg.add_audio(frame.pts, &frame.data),
            AudioPlan::Transcode { conversion, .. } => {
                let packets = match conversion.convert(frame.pts, &frame.data) {
                    Ok(packets) => packets,
                    Err(e) => {
                        debug!("Skipped unconvertible audio: {e}");
                        return Ok(());
                    }
                };

                for (pts, packet) in packets {
                    seg.add_audio(pts, &packet)?;
                }

                Ok(())
            }
        }
    }

    fn close(
        &self,
        segment: &mut Option<Segment>,
        plan: &AudioPlan,
        audio_track: Option<&Track>,
        timescale: u32,
        stats: &RecordStats,
    ) {
        self.close_at(segment, plan, audio_track, timescale, stats, None);
    }

    fn close_at(
        &self,
        segment: &mut Option<Segment>,
        plan: &AudioPlan,
        audio_track: Option<&Track>,
        timescale: u32,
        stats: &RecordStats,
        end: Option<i64>,
    ) {
        let Some(seg) = segment.take() else { return };
        stats.writing.store(false, Ordering::Relaxed);
        let audio = match (plan, audio_track) {
            (AudioPlan::Copy { entry, .. }, Some(track))
            | (AudioPlan::Transcode { entry, .. }, Some(track)) => {
                Some((track, entry.as_slice(), timescale))
            }
            _ => None,
        };
        let name = seg
            .path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();

        match seg.finish(audio, end) {
            Ok(report) => {
                debug!("Wrote {name}");
                stats.last_segment.set(report.start);
                stats.segments.fetch_add(1, Ordering::Relaxed);
            }
            Err(e) => info!("Dropped segment {name}: {e}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segment_names_match_frigates_cache_format() {
        let name = segment_name("front", "@sub", 1_700_000_000.4);

        assert!(name.starts_with("front@sub@2023111"), "{name}");
        assert!(name.ends_with(".mp4"));
        let date = &name["front@sub@".len()..name.len() - 4];
        assert_eq!(date.len(), 19, "{date}");
        assert!(matches!(&date[14..15], "+" | "-"));
    }

    #[test]
    fn a_finished_segment_is_faststart_and_reports_its_facts() {
        use std::io::Read;

        let dir = std::env::temp_dir().join(format!("record-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let track = Track {
            codec: Codec::H264,
            clock_rate: 90000,
            channels: 0,
            video: None,
            audio: None,
        };
        let temp = dir.join(".front@x.mp4.part");
        let mut file = BufWriter::new(File::create(&temp).unwrap());
        let header = mp4::progressive_header();
        file.write_all(&header).unwrap();
        let mut seg = Segment {
            tag: "",
            file,
            temp: temp.clone(),
            path: dir.join("front@x.mp4"),
            offset: header.len() as u64,
            session: 1,
            video_track: track,
            video_entry: b"\0\0\0\x08avc1".to_vec(),
            video: Vec::new(),
            start_pts: 0,
            start_wall: 1_700_000_000.25,
            audio: Vec::new(),
            audio_start: None,
        };

        for (i, key) in [true, false, true].into_iter().enumerate() {
            let at = seg.write(&[i as u8 + 1; 5]).unwrap();
            seg.video.push(SampleInfo {
                offset: at,
                size: 5,
                time: i as i64 * 90000,
                key,
            });
        }

        let report = seg.finish(None, Some(270000)).unwrap();
        assert!(!temp.exists());
        assert_eq!(report.duration, 3.0);
        assert_eq!(report.keyframes, vec![0, 2000]);
        assert_eq!(report.video_codec, "h264");
        assert_eq!(report.audio_codec, None);

        let path = dir.join("front@x.mp4");
        let mut bytes = Vec::new();
        File::open(&path).unwrap().read_to_end(&mut bytes).unwrap();
        let moov = bytes.windows(4).position(|w| w == b"moov").unwrap();
        let mdat = bytes.windows(4).position(|w| w == b"mdat").unwrap();
        assert!(moov < mdat, "moov must come first");
        let movie = crate::vod::movie::Movie::open(&path).unwrap();
        let video = movie.video.unwrap();
        assert_eq!(video.samples.len(), 3);

        for (i, sample) in video.samples.iter().enumerate() {
            let at = sample.offset as usize;
            assert_eq!(&bytes[at..at + 5], &[i as u8 + 1; 5]);
        }

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
