//! Preview frames and movies, as Frigate's `PreviewRecorder` wrote them: a
//! small WebP of the detect frame at 1 fps (2 with an active car) while
//! there is motion or activity, at least every 30 s, saved under
//! `preview_frames` in the cache; every hour they become one H.264 movie in
//! `clips/previews/<camera>`, and a `Previews` row is requested for it.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use super::video::{EncoderSettings, I420Scaler, Rect, VideoEncoder, blank_i420, decode_webp};
use crate::config::CameraOutput;
use crate::hub::lock;
use crate::ipc::Ipc;
use crate::mp4::{self, SampleInfo};
use crate::{debug, error, warning};

pub const FOLDER: &str = "preview_frames";
const HEIGHT: u32 = 180;
const KEYFRAME_INTERVAL: i32 = 40;
const HOUR: f64 = 3600.0;
/// The holdover folder in clips that keeps frames over a restart.
const HOLDOVER: &str = "preview_restart_cache";
const CONVERTERS: usize = 2;
/// How long shutdown keeps starting queued preview movies before leaving the
/// rest so holdover finishes within Docker/Podman's default stop grace period.
const SHUTDOWN_DRAIN_BUDGET: Duration = Duration::from_secs(4);

/// A time as Python's `str(float)` writes it, which the frame and movie
/// names carry.
pub fn py_float(value: f64) -> String {
    let text = format!("{value}");

    if text.contains('.') || text.contains('e') || text.contains("inf") || text.contains("NaN") {
        text
    } else {
        format!("{text}.0")
    }
}

fn next_hour(time: f64) -> f64 {
    ((time / HOUR).floor() + 1.0) * HOUR
}

/// The preview size for a detect size, as Frigate computed it.
pub fn preview_size(width: u32, height: u32) -> (u32, u32) {
    if width > height {
        let w = ((width as f64 / height as f64) * HEIGHT as f64) as u32 / 4 * 4;
        (w, HEIGHT)
    } else {
        let h = ((height as f64 / width as f64) * HEIGHT as f64) as u32 / 4 * 4;
        (HEIGHT, h)
    }
}

/// Objects that make a frame worth keeping: moving, in this frame, real.
pub fn active_objects(objects: &[Value], frame_time: f64, threshold: i64) -> Vec<&Value> {
    objects
        .iter()
        .filter(|o| {
            o["motionless_count"].as_i64().unwrap_or(0) < threshold
                && o["position_changes"].as_i64().unwrap_or(0) > 0
                && o["frame_time"].as_f64() == Some(frame_time)
                && !o["false_positive"].as_bool().unwrap_or(false)
        })
        .collect()
}

pub struct Previews {
    frames_dir: PathBuf,
    clips_dir: PathBuf,
    ipc: Arc<Ipc>,
    recorders: HashMap<String, Recorder>,
    converters: Converters,
}

struct Converters {
    queue: Option<Sender<Movie>>,
    deadline: Arc<Mutex<Option<Instant>>>,
    threads: Vec<JoinHandle<()>>,
}

impl Converters {
    fn start() -> Self {
        let (queue, movies) = channel::<Movie>();
        let movies = Arc::new(Mutex::new(movies));
        let deadline = Arc::new(Mutex::new(None));
        let threads = (0..CONVERTERS)
            .filter_map(|i| {
                let movies = movies.clone();
                let deadline = deadline.clone();
                std::thread::Builder::new()
                    .name(format!("preview:{i}"))
                    .spawn(move || convert(&movies, &deadline))
                    .map_err(|e| error!("Can't start a preview converter: {e}"))
                    .ok()
            })
            .collect();

        Self {
            queue: Some(queue),
            deadline,
            threads,
        }
    }

    fn send(&self, movie: Movie) {
        if self.threads.is_empty() {
            movie.run();
        } else if let Some(Err(e)) = self.queue.as_ref().map(|q| q.send(movie)) {
            e.0.run();
        }
    }
}

fn convert(movies: &Mutex<Receiver<Movie>>, deadline: &Mutex<Option<Instant>>) {
    loop {
        if lock(deadline).is_some_and(|limit| Instant::now() >= limit) {
            return;
        }

        let movie = lock(movies).recv();

        match movie {
            Ok(movie) => {
                if lock(deadline).is_some_and(|limit| Instant::now() >= limit) {
                    warning!(
                        "Skipping queued preview movie for {} during shutdown",
                        movie.camera
                    );
                    return;
                }
                movie.run();
            }
            Err(_) => return,
        }
    }
}

impl Drop for Converters {
    fn drop(&mut self) {
        *lock(&self.deadline) = Some(Instant::now() + SHUTDOWN_DRAIN_BUDGET);
        self.queue = None;

        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

struct Recorder {
    camera: String,
    config: CameraOutput,
    start_time: f64,
    last_output_time: f64,
    offline: bool,
    output_frames: Vec<f64>,
    segment_end: f64,
    encoder: Option<VideoEncoder>,
    scaler: I420Scaler,
    small: Vec<u8>,
}

impl Previews {
    pub fn new(cache_dir: &Path, clips_dir: &Path, ipc: Arc<Ipc>) -> Self {
        let frames_dir = cache_dir.join(FOLDER);
        let _ = std::fs::create_dir_all(&frames_dir);
        Self {
            frames_dir,
            clips_dir: clips_dir.to_path_buf(),
            ipc,
            recorders: HashMap::new(),
            converters: Converters::start(),
        }
    }

    pub fn frame_path(&self, camera: &str, time: f64) -> PathBuf {
        self.frames_dir
            .join(format!("preview_{camera}-{}.webp", py_float(time)))
    }

    /// Adds, changes or (with None) removes a camera's recorder.
    pub fn set(&mut self, camera: &str, config: Option<&CameraOutput>, now: f64) {
        let Some(config) = config else {
            self.recorders.remove(camera);
            return;
        };

        if let Some(recorder) = self.recorders.get_mut(camera) {
            if (
                recorder.config.width,
                recorder.config.height,
                recorder.config.preview_webp_quality,
            ) != (config.width, config.height, config.preview_webp_quality)
            {
                recorder.encoder = None;
            }

            recorder.config = config.clone();
            return;
        }

        let mut recorder = Recorder {
            camera: camera.to_string(),
            config: config.clone(),
            start_time: 0.0,
            last_output_time: 0.0,
            offline: false,
            output_frames: Vec::new(),
            segment_end: next_hour(now),
            encoder: None,
            scaler: I420Scaler::area(),
            small: Vec::new(),
        };
        let _ = std::fs::create_dir_all(self.clips_dir.join("previews").join(camera));
        self.resume(&mut recorder, now);
        self.recorders.insert(camera.to_string(), recorder);
    }

    /// Requeue unfinished hours before resuming the current recording.
    fn resume(&self, recorder: &mut Recorder, now: f64) {
        let hour_start = next_hour(now) - HOUR;
        let Ok(entries) = std::fs::read_dir(&self.frames_dir) else {
            return;
        };
        let mut times: Vec<f64> = entries
            .flatten()
            .filter_map(|entry| frame_time(&entry.file_name().to_string_lossy(), &recorder.camera))
            .filter(|time| time.is_finite())
            .collect();
        times.sort_by(f64::total_cmp);

        let split = times.partition_point(|&time| time < hour_start);
        let (past, current) = times.split_at(split);
        for hour in past.chunk_by(|a, b| next_hour(*a) == next_hour(*b)) {
            let mut frames = hour.to_vec();
            // Only share a boundary frame with the live recorder. Other queued
            // movies can finish first and delete their own starting frames.
            if next_hour(hour[0]) == hour_start
                && let Some(&first) = current.first()
            {
                frames.push(first);
            }
            self.make_movie(recorder, frames);
        }

        if let Some(&first) = current.first() {
            recorder.start_time = first;
            recorder.last_output_time = current[current.len() - 1];
            recorder.output_frames.extend_from_slice(current);
        }
    }

    pub fn cameras(&self) -> impl Iterator<Item = &String> {
        self.recorders.keys()
    }

    /// A tracked frame. `frame` reads its pixels, only if one is written.
    pub fn write_data(
        &mut self,
        camera: &str,
        objects: &[Value],
        motion: bool,
        frame_time: f64,
        frame: &mut dyn FnMut() -> Option<Arc<Vec<u8>>>,
    ) {
        let Some(mut recorder) = self.recorders.remove(camera) else {
            return;
        };
        recorder.offline = false;
        let record = recorder.config.record;

        if recorder.start_time == 0.0 {
            recorder.start_time = frame_time;

            if record && let Some(pixels) = frame() {
                recorder.output_frames.push(frame_time);
                self.write_frame(&mut recorder, frame_time, &pixels);
            }
        } else if frame_time >= recorder.segment_end {
            if !recorder.output_frames.is_empty() {
                // the hour's last frame keeps the movie's length right
                if record && let Some(pixels) = frame() {
                    recorder.output_frames.push(frame_time);
                    self.write_frame(&mut recorder, frame_time, &pixels);
                }

                let frames = std::mem::take(&mut recorder.output_frames);
                self.make_movie(&recorder, frames);
            } else {
                debug!("No preview for {camera}: no frames were saved this hour");
            }

            recorder.reset(frame_time);

            if record && let Some(pixels) = frame() {
                recorder.output_frames.push(frame_time);
                self.write_frame(&mut recorder, frame_time, &pixels);
            }
        } else if recorder.should_write(objects, motion, frame_time)
            && let Some(pixels) = frame()
        {
            recorder.output_frames.push(frame_time);
            self.write_frame(&mut recorder, frame_time, &pixels);
        }

        self.recorders.insert(camera.to_string(), recorder);
    }

    /// A disabled camera: one black frame, and the hour's movie on time.
    pub fn flag_offline(&mut self, camera: &str, now: f64) {
        let Some(mut recorder) = self.recorders.remove(camera) else {
            return;
        };

        if !recorder.offline {
            let (w, h) = (
                recorder.config.width as usize,
                recorder.config.height as usize,
            );
            let blank = blank_i420(w, h, 0);
            self.write_frame(&mut recorder, now, &blank);
            recorder.offline = true;
        }

        if now >= recorder.segment_end {
            if let Some(&last) = recorder.output_frames.last() {
                let _ = std::fs::copy(self.frame_path(camera, last), self.frame_path(camera, now));
                recorder.output_frames.push(now);
                let frames = std::mem::take(&mut recorder.output_frames);
                self.make_movie(&recorder, frames);
            }

            recorder.reset(now);
        }

        self.recorders.insert(camera.to_string(), recorder);
    }

    fn write_frame(&self, recorder: &mut Recorder, time: f64, frame: &[u8]) {
        let (w, h) = (
            recorder.config.width as usize,
            recorder.config.height as usize,
        );
        let (pw, ph) = preview_size(recorder.config.width, recorder.config.height);

        if recorder.encoder.is_none() {
            let quality = std::ffi::CString::new(recorder.config.preview_webp_quality.to_string())
                .unwrap_or_default();
            let options = [(c"quality", quality.as_c_str())];
            match VideoEncoder::open(&EncoderSettings {
                name: c"libwebp",
                width: pw,
                height: ph,
                rate: 1,
                fps: None,
                gop: 1,
                bit_rate: 0,
                qscale: None,
                qmax: None,
                global_header: false,
                options: &options,
            }) {
                Ok(encoder) => recorder.encoder = Some(encoder),
                Err(e) => {
                    error!("Can't write preview frames for {}: {e}", recorder.camera);
                    return;
                }
            }
        }

        recorder.small.resize(pw as usize * ph as usize * 3 / 2, 0);
        let to = Rect {
            x: 0,
            y: 0,
            width: pw as usize,
            height: ph as usize,
        };

        if let Err(e) = recorder
            .scaler
            .scale(frame, w, h, &mut recorder.small, pw as usize, &to)
        {
            error!("Can't scale a preview frame for {}: {e}", recorder.camera);
            return;
        }

        let Some(encoder) = recorder.encoder.as_mut() else {
            return;
        };
        let path = self.frame_path(&recorder.camera, time);
        let written = encoder.encode(&recorder.small, 0).and_then(|packets| {
            let packet = packets.into_iter().next().ok_or("no picture")?;
            write_atomically(&path, &packet.data).map_err(|e| e.to_string())
        });

        if let Err(e) = written {
            error!("Failed to write preview frame to {}: {e}", path.display());
        }
    }

    fn make_movie(&self, recorder: &Recorder, frames: Vec<f64>) {
        let movie = Movie {
            camera: recorder.camera.clone(),
            paths: frames
                .iter()
                .map(|t| self.frame_path(&recorder.camera, *t))
                .collect(),
            times: frames,
            dir: self.clips_dir.join("previews").join(&recorder.camera),
            bit_rate: recorder.config.preview_bit_rate,
            qmax: recorder.config.preview_qmax,
            ipc: self.ipc.clone(),
        };

        self.converters.send(movie);
    }

    /// Moves preview frames into the holdover in clips (`to_clips`) or back
    /// into the cache, one frame at a time so each arrives whole.
    pub fn move_frames(cache_dir: &Path, clips_dir: &Path, to_clips: bool) {
        let cache = cache_dir.join(FOLDER);
        let holdover = clips_dir.join(HOLDOVER);
        let (src, dst) = if to_clips {
            (cache, holdover)
        } else {
            (holdover, cache)
        };

        let Ok(entries) = std::fs::read_dir(&src) else {
            return;
        };

        if let Err(e) = std::fs::create_dir_all(&dst) {
            error!(
                "Failed to move the preview restart cache to {}: {e}",
                dst.display()
            );
            return;
        }

        let mut failed = 0;

        for entry in entries.flatten() {
            let name = entry.file_name();
            let moved = if name.to_string_lossy().starts_with('.') {
                std::fs::remove_file(entry.path())
            } else {
                move_file(&entry.path(), &dst.join(&name))
            };

            if moved.is_err() {
                failed += 1;
            }
        }

        if failed > 0 {
            error!(
                "Failed to move {failed} preview frames from {} to {}",
                src.display(),
                dst.display()
            );
        } else {
            let _ = std::fs::remove_dir(&src);
        }
    }
}

impl Recorder {
    fn reset(&mut self, frame_time: f64) {
        self.segment_end = next_hour(frame_time);
        self.start_time = frame_time;
        self.last_output_time = frame_time;
        self.output_frames.clear();
    }

    fn should_write(&mut self, objects: &[Value], motion: bool, frame_time: f64) -> bool {
        if !self.config.record {
            return false;
        }

        let active = active_objects(objects, frame_time, self.config.stationary_threshold);
        let fps = if active.iter().any(|o| o["label"] == "car") {
            2.0
        } else {
            1.0
        };

        if frame_time - self.last_output_time < 1.0 / fps {
            return false;
        }

        // at least two frames a minute
        if !active.is_empty() || motion || frame_time - self.last_output_time > 30.0 {
            self.last_output_time = frame_time;
            return true;
        }

        false
    }
}

/// The time in a camera's preview frame name, `preview_<camera>-<time>.webp`.
fn frame_time(name: &str, camera: &str) -> Option<f64> {
    let rest = name.strip_suffix(".webp")?;
    let (prefix, time) = rest.rsplit_once('-')?;

    // camera names may hold "-", so the prefix must match whole
    if prefix != format!("preview_{camera}") {
        return None;
    }

    time.parse().ok()
}

fn write_atomically(path: &Path, data: &[u8]) -> std::io::Result<()> {
    write_parts_atomically(path, &[data])
}

fn write_parts_atomically(path: &Path, parts: &[&[u8]]) -> std::io::Result<()> {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let temp = path.with_file_name(format!(".{name}.tmp"));
    let written = File::create(&temp).and_then(|mut file| {
        for part in parts {
            file.write_all(part)?;
        }

        Ok(())
    });

    written
        .and_then(|()| std::fs::rename(&temp, path))
        .inspect_err(|_| {
            let _ = std::fs::remove_file(&temp);
        })
}

fn move_file(src: &Path, dst: &Path) -> std::io::Result<()> {
    match std::fs::rename(src, dst) {
        Ok(()) => Ok(()),
        Err(e) if e.raw_os_error() == Some(libc::EXDEV) => {
            let name = dst
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let temp = dst.with_file_name(format!(".{name}.tmp"));
            std::fs::copy(src, &temp)?;
            std::fs::rename(&temp, dst)?;
            std::fs::remove_file(src)
        }
        Err(e) => Err(e),
    }
}

/// Whether a WebP file was written whole: its RIFF size fits the file.
fn complete_webp(path: &Path) -> bool {
    let mut header = [0u8; 12];
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let Ok(len) = file.metadata().map(|m| m.len()) else {
        return false;
    };

    if file.read_exact(&mut header).is_err()
        || &header[0..4] != b"RIFF"
        || &header[8..12] != b"WEBP"
    {
        return false;
    }

    let size = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as u64;
    len >= size + 8
}

struct Movie {
    camera: String,
    times: Vec<f64>,
    paths: Vec<PathBuf>,
    dir: PathBuf,
    bit_rate: i64,
    qmax: Option<i32>,
    ipc: Arc<Ipc>,
}

impl Movie {
    fn run(self) {
        let frames: Vec<(f64, &Path)> = self
            .times
            .iter()
            .zip(&self.paths)
            .filter(|(_, p)| complete_webp(p))
            .map(|(t, p)| (*t, p.as_path()))
            .collect();
        let skipped = self.times.len() - frames.len();

        if skipped > 0 {
            warning!(
                "Skipping {skipped} incomplete preview frame(s) for {}",
                self.camera
            );
        }

        if frames.is_empty() {
            warning!(
                "No complete preview frames for {}, skipping this preview",
                self.camera
            );
        } else {
            let (start, end) = (frames[0].0, frames[frames.len() - 1].0);
            let path = self
                .dir
                .join(format!("{}-{}.mp4", py_float(start), py_float(end)));

            match self.encode(&frames, &path) {
                Ok(()) => {
                    debug!("Saved the preview {}", path.display());
                    self.ipc.request(
                        "insert_preview",
                        json!({
                            "id": format!("{}_{}", self.camera, py_float(end)),
                            "camera": self.camera,
                            "path": path.to_string_lossy(),
                            "start_time": start,
                            "end_time": end,
                            "duration": end - start,
                        }),
                    );
                }
                Err(e) => {
                    let _ = std::fs::remove_file(&path);
                    error!("Error saving preview for {} :: {e}", self.camera);
                }
            }
        }

        // A recovered hour may have no shared frame at the next boundary.
        let shared = self
            .times
            .last()
            .is_some_and(|&last| last >= next_hour(self.times[0]));
        for path in self
            .paths
            .iter()
            .take(self.paths.len() - usize::from(shared))
        {
            let _ = std::fs::remove_file(path);
        }
    }

    fn encode(&self, frames: &[(f64, &Path)], path: &Path) -> Result<(), String> {
        let mut pictures = frames.iter().filter_map(|(t, p)| {
            let picture = std::fs::read(p)
                .map_err(|e| e.to_string())
                .and_then(|data| decode_webp(&data));

            match picture {
                Ok(picture) => Some((*t, picture)),
                Err(e) => {
                    debug!("Skipping an unreadable preview frame: {e}");
                    None
                }
            }
        });
        let (first_time, (w, h, first)) = pictures.next().ok_or("no readable frames")?;
        let mut encoder = VideoEncoder::open(&EncoderSettings {
            name: c"libx264",
            width: w as u32,
            height: h as u32,
            rate: 1000,
            fps: Some(1),
            gop: KEYFRAME_INTERVAL,
            bit_rate: self.bit_rate,
            qscale: None,
            qmax: self.qmax,
            global_header: true,
            options: &[(c"profile", c"baseline"), (c"preset", c"ultrafast")],
        })?;
        let track = super::video::h264_track(&encoder.extradata())?;
        let entry = mp4::sample_entry(&track).ok_or("no sample entry for the preview")?;
        let mut media = Vec::new();
        let mut samples = Vec::new();
        let mut scaler = I420Scaler::bilinear();
        let mut scaled = Vec::new();
        let mut last_pts = -1i64;
        let mut take = |packets: Vec<super::video::Packet>, media: &mut Vec<u8>| {
            for packet in packets {
                let data = super::video::length_prefixed(&packet.data);
                samples.push(SampleInfo {
                    offset: media.len() as u64,
                    size: data.len() as u32,
                    time: packet.pts * 90,
                    key: packet.key,
                });
                media.extend_from_slice(&data);
            }
        };

        for (time, (pw, ph, picture)) in
            std::iter::once((first_time, (w, h, first))).chain(pictures)
        {
            // timestamps must rise, even for frames saved in the same ms
            let pts = (((time - first_time) * 1000.0).round() as i64).max(last_pts + 1);
            last_pts = pts;

            let input: &[u8] = if (pw, ph) == (w, h) {
                &picture
            } else {
                scaled.resize(w * h * 3 / 2, 0);
                let to = Rect {
                    x: 0,
                    y: 0,
                    width: w,
                    height: h,
                };
                scaler.scale(&picture, pw, ph, &mut scaled, w, &to)?;
                &scaled
            };

            take(encoder.encode(input, pts)?, &mut media);
        }

        take(encoder.flush()?, &mut media);
        let end = samples.last().map(|s| s.time + 90_000);
        write_faststart_mp4(path, &track, &entry, &samples, end, &media, first_time)
    }
}

/// A faststart MP4 of one video track whose samples are in `media`.
fn write_faststart_mp4(
    path: &Path,
    track: &crate::media::Track,
    entry: &[u8],
    samples: &[SampleInfo],
    end: Option<i64>,
    media: &[u8],
    created: f64,
) -> Result<(), String> {
    let header = mp4::progressive_header();
    let ftyp = &header[..header.len() - 16];
    let mut shift = 0u64;
    let moov = loop {
        let placed: Vec<SampleInfo> = samples
            .iter()
            .map(|s| SampleInfo {
                offset: s.offset + ftyp.len() as u64 + shift + 16,
                ..*s
            })
            .collect();
        let moov = mp4::moov(&[(track, entry, track.clock_rate, &placed, end)], created);

        if moov.len() as u64 == shift {
            break moov;
        }

        shift = moov.len() as u64;
    };

    let mut mdat = [0u8; 16];
    mdat[..4].copy_from_slice(&1u32.to_be_bytes());
    mdat[4..8].copy_from_slice(b"mdat");
    mdat[8..].copy_from_slice(&(media.len() as u64 + 16).to_be_bytes());

    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }

    write_parts_atomically(path, &[ftyp, &moov, &mdat, media]).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_are_named_as_python_writes_floats() {
        assert_eq!(py_float(1712345678.901234), "1712345678.901234");
        assert_eq!(py_float(1712345600.0), "1712345600.0");
    }

    #[test]
    fn the_preview_keeps_the_aspect_on_a_multiple_of_four() {
        assert_eq!(preview_size(1280, 720), (320, 180));
        assert_eq!(preview_size(640, 480), (240, 180));
        assert_eq!(preview_size(720, 1280), (180, 320));
    }

    #[test]
    fn frame_names_belong_to_one_camera() {
        assert_eq!(frame_time("preview_front-12.5.webp", "front"), Some(12.5));
        assert_eq!(frame_time("preview_front-door-12.5.webp", "front"), None);
        assert_eq!(
            frame_time("preview_front-door-12.5.webp", "front-door"),
            Some(12.5)
        );
    }

    fn camera() -> CameraOutput {
        CameraOutput {
            enabled: true,
            width: 64,
            height: 36,
            live_width: 64,
            live_height: 36,
            live_quality: 8,
            record: true,
            preview_webp_quality: 80,
            preview_bit_rate: 7168,
            preview_qmax: None,
            stationary_threshold: 50,
            birdseye: true,
            birdseye_modes: Vec::new(),
            birdseye_order: 0,
        }
    }

    fn test_ipc(root: &Path) -> Arc<Ipc> {
        let ipc_dir = root.join("ipc");
        std::fs::create_dir_all(&ipc_dir).unwrap();
        Arc::new(Ipc::start(&crate::config::IpcConfig {
            requests: format!("ipc://{}/req", ipc_dir.display()),
            detections: format!("ipc://{}/pub", ipc_dir.display()),
            subscriptions: format!("ipc://{}/sub", ipc_dir.display()),
        }))
    }

    #[test]
    fn restart_recovers_each_pending_hour_and_keeps_current_frames() {
        let root = std::env::temp_dir().join(format!("preview-resume-{}", std::process::id()));
        let (cache, clips) = (root.join("cache"), root.join("clips"));
        let ipc = test_ipc(&root);
        let mut previews = Previews::new(&cache, &clips, ipc.clone());
        previews.set("front", Some(&camera()), 10.0);
        let frame = Arc::new(blank_i420(64, 36, 120));
        previews.write_data("front", &[], true, 10.0, &mut || Some(frame.clone()));
        let original = previews.frame_path("front", 10.0);
        for time in [20.0, 3610.0, 7199.0, 7200.5, 7202.0] {
            std::fs::copy(&original, previews.frame_path("front", time)).unwrap();
        }
        drop(previews);
        Previews::move_frames(&cache, &clips, true);
        Previews::move_frames(&cache, &clips, false);

        let mut previews = Previews::new(&cache, &clips, ipc);
        previews.set("front", Some(&camera()), 7203.0);
        assert_eq!(previews.recorders["front"].output_frames, [7200.5, 7202.0]);
        let boundary = previews.frame_path("front", 7200.5);
        drop(previews);

        for (name, count) in [("10.0-20.0.mp4", 2), ("3610.0-7200.5.mp4", 3)] {
            let path = clips.join("previews/front").join(name);
            let movie = crate::vod::movie::Movie::open(&path).unwrap();
            assert_eq!(movie.video.unwrap().samples.len(), count);
        }
        assert!(boundary.exists());
        assert_eq!(std::fs::read_dir(cache.join(FOLDER)).unwrap().count(), 2);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn frames_are_written_at_the_preview_rate_and_an_hour_becomes_a_movie() {
        let root = std::env::temp_dir().join(format!("preview-test-{}", std::process::id()));
        let (cache, clips) = (root.join("cache"), root.join("clips"));
        let mut previews = Previews::new(&cache, &clips, test_ipc(&root));
        let hour = 1_700_000_000.0 - 1_700_000_000.0 % HOUR;
        previews.set("front", Some(&camera()), hour + 10.0);
        let frame = Arc::new(blank_i420(64, 36, 120));
        let mut reads = 0;

        for i in 0..20 {
            let t = hour + 10.0 + i as f64 * 0.25;
            previews.write_data("front", &[], true, t, &mut || {
                reads += 1;
                Some(frame.clone())
            });
        }

        // the first frame, the next (its write sets no output time, as in
        // Frigate), then one a second with motion
        assert_eq!(reads, 6);
        let end = hour + HOUR + 1.0;
        previews.write_data("front", &[], false, end, &mut || Some(frame.clone()));

        let movie_dir = clips.join("previews/front");
        let movie = (0..200).find_map(|_| {
            std::thread::sleep(std::time::Duration::from_millis(20));
            std::fs::read_dir(&movie_dir)
                .ok()?
                .flatten()
                .find(|e| e.file_name().to_string_lossy().ends_with(".mp4"))
        });
        let movie = movie.expect("no movie was written").path();
        let parsed = crate::vod::movie::Movie::open(&movie).unwrap();
        assert_eq!(parsed.video.unwrap().samples.len(), 7);

        std::fs::remove_dir_all(&root).unwrap();
    }
}
