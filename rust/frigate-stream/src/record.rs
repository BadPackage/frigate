//! Recording segments: MP4 files in the cache directory, cut at the first
//! key frame after the segment time, as ffmpeg's segment muxer did.
//!
//! A segment is written under a hidden name and renamed to
//! `{camera}@{date}.mp4` (`{camera}@sub@{date}.mp4` for the sub stream) once
//! it is complete, so the recording maintainer only sees finished files.

use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::av::{AudioDecoder, AudioEncoder};
use crate::config::{RecordAudio, RecordOutput};
use crate::hub::{RecvError, Stream};
use crate::media::{Codec, Frame, Kind, Track};
use crate::mp4::{self, SampleInfo};
use crate::stats::RecordStats;
use crate::{debug, error, info, warning};

/// How long without frames before the open segment is finished.
const OUTAGE_CLOSE: Duration = Duration::from_secs(5);

/// The cache file name of a segment starting at `wall`, in local time as
/// ffmpeg's strftime wrote it.
pub fn segment_name(camera: &str, tag: &str, wall: f64) -> String {
    let date = jiff::Timestamp::from_second(wall as i64)
        .map(|t| {
            t.to_zoned(jiff::tz::TimeZone::system())
                .strftime("%Y%m%d%H%M%S%z")
                .to_string()
        })
        .unwrap_or_else(|_| "19700101000000+0000".into());
    format!("{camera}{tag}@{date}.mp4")
}

/// How a segment's audio is made.
enum AudioPlan {
    None,
    Copy {
        entry: Vec<u8>,
        timescale: u32,
    },
    Transcode {
        decoder: AudioDecoder,
        encoder: AudioEncoder,
        entry: Vec<u8>,
        rate: u32,
        samples: Vec<i16>,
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
                let extradata = track
                    .audio
                    .as_ref()
                    .map(|a| a.extra_data().to_vec())
                    .unwrap_or_default();
                let rate = track.clock_rate;
                let channels = track.channels.clamp(1, 2);
                let made = AudioDecoder::new(
                    track.codec,
                    &extradata,
                    rate,
                    track.channels,
                    rate,
                    channels,
                )
                .and_then(|decoder| Ok((decoder, AudioEncoder::aac(rate, channels)?)));

                match made {
                    Ok((decoder, encoder)) => AudioPlan::Transcode {
                        entry: mp4::aac_sample_entry(&encoder.extradata(), channels, rate),
                        decoder,
                        encoder,
                        rate,
                        samples: Vec::new(),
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
    fn create(dir: &Path, name: &str, frame: &Frame) -> Result<Self, String> {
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
            time: frame.pts - self.start_pts,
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

    /// Writes the index and gives the file its real name. Returns the
    /// segment's start time.
    fn finish(mut self, audio: Option<(&Track, &[u8], u32)>) -> Result<f64, String> {
        if self.video.len() < 2 {
            let _ = std::fs::remove_file(&self.temp);
            return Err("too short to keep".into());
        }

        let mdat_size = self.offset - (mp4::progressive_header().len() as u64 - 16);
        let mut tracks: Vec<(&Track, &[u8], u32, &[SampleInfo])> = vec![(
            &self.video_track,
            &self.video_entry,
            self.video_track.clock_rate,
            &self.video,
        )];

        if let Some((track, entry, timescale)) = audio
            && !self.audio.is_empty()
        {
            tracks.push((track, entry, timescale, &self.audio));
        }

        let moov = mp4::moov(&tracks);
        self.file.write_all(&moov).map_err(|e| e.to_string())?;
        self.file
            .seek(SeekFrom::Start(mp4::progressive_mdat_size_offset()))
            .map_err(|e| e.to_string())?;
        self.file
            .write_all(&mdat_size.to_be_bytes())
            .map_err(|e| e.to_string())?;
        self.file.flush().map_err(|e| e.to_string())?;
        std::fs::rename(&self.temp, &self.path)
            .map_err(|e| format!("can't rename {}: {e}", self.temp.display()))?;
        Ok(self.start_wall)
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
    /// Records until `stop` is set or the stream is removed.
    pub fn run(&self, stream: Arc<Stream>, stats: &RecordStats, stop: &AtomicBool) {
        let label = format!("record {}{}", self.camera, self.tag);
        self.remove_stale_parts();
        let mut sub = stream.subscribe(&label);
        let mut segment: Option<Segment> = None;
        let mut audio_plan = AudioPlan::None;
        let mut audio_track: Option<Track> = None;
        let mut planned_for: Option<u64> = None;
        let mut timescale = 0;
        let mut last_frame = Instant::now();

        while !stop.load(Ordering::Relaxed) {
            let frame = match sub.recv_blocking(Duration::from_secs(1)) {
                None => {
                    // finish the footage from before an outage now: a part
                    // left open can't be recovered if the server dies
                    if segment.is_some() && last_frame.elapsed() > OUTAGE_CLOSE {
                        warning!("{label} got no frames for {OUTAGE_CLOSE:?}; closing the segment");
                        self.close(
                            &mut segment,
                            &audio_plan,
                            audio_track.as_ref(),
                            timescale,
                            stats,
                        );
                    }
                    continue;
                }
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
            last_frame = Instant::now();

            if planned_for != Some(frame.tracks.session) {
                audio_track = frame.tracks.audio.clone();
                audio_plan =
                    AudioPlan::for_track(audio_track.as_ref(), self.output.audio, &self.camera);
                timescale = match &audio_plan {
                    AudioPlan::Copy { timescale, .. } => *timescale,
                    AudioPlan::Transcode { rate, .. } => *rate,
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
                && name.ends_with(".part")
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

            if changed || full || frame.pts < seg.start_pts {
                self.close(segment, plan, audio_track, timescale, stats);
            }
        }

        if segment.is_none() {
            if !frame.key {
                return Ok(());
            }

            let name = segment_name(&self.camera, self.tag, frame.wall);
            *segment = Some(Segment::create(&self.dir, &name, frame)?);
            stats.current_segment.set(frame.wall);
            stats.writing.store(true, Ordering::Relaxed);
        }

        segment.as_mut().expect("created above").add_video(frame)
    }

    fn audio(seg: &mut Segment, frame: &Frame, plan: &mut AudioPlan) -> Result<(), String> {
        match plan {
            AudioPlan::None => Ok(()),
            AudioPlan::Copy { .. } => seg.add_audio(frame.pts, &frame.data),
            AudioPlan::Transcode {
                decoder,
                encoder,
                samples,
                ..
            } => {
                samples.clear();

                if let Err(e) = decoder.decode(&frame.data, samples) {
                    debug!("Skipped undecodable audio: {e}");
                    return Ok(());
                }

                for (pts, packet) in encoder.encode(samples)? {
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

        match seg.finish(audio) {
            Ok(start) => {
                debug!("Wrote {name}");
                stats.last_segment.set(start);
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
        // %Y%m%d%H%M%S%z: 14 digits, then a sign and 4 digits
        let date = &name["front@sub@".len()..name.len() - 4];
        assert_eq!(date.len(), 19, "{date}");
        assert!(matches!(&date[14..15], "+" | "-"));
    }
}
