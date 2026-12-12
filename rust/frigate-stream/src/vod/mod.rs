//! HLS playback of recordings, in place of nginx-vod-module.
//!
//! A playlist URL is `/vod/<mapping path>/<file>`: Frigate's API answers
//! `/vod/<mapping path>` with a mapping (the recordings and the time each
//! one covers), and `<file>` picks what to build from it: `master.m3u8`,
//! `index.m3u8`, an init segment (`init.mp4`, or `init-c<N>.mp4` per clip
//! in a discontinuity playlist) or a media segment (`seg-<N>.m4s`). A media
//! segment asked for with `keyframes=1` carries only the video's keyframes.

pub mod movie;
pub mod package;
pub mod plan;

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use movie::Movie;
use plan::{Plan, StreamInfo};

/// Parsed recordings kept for later segments of the same playlist.
const MOVIE_CACHE: usize = 512;
/// Mappings of finished recordings never change; they're reused this long.
const MAPPING_TTL: Duration = Duration::from_secs(600);
const MAPPING_CACHE: usize = 256;
/// Mappings that still grow (the current hour) are rebuilt for every
/// playlist, but the segments and init segments a playlist lists are cut
/// from the plan that playlist was built from: reusing it for this long
/// spares a Frigate API call per segment, which at 16x playback comes
/// every 0.6 s.
const GROWING_MAPPING_TTL: Duration = Duration::from_secs(120);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Request {
    Master,
    Index,
    /// The init segment of a clip (0-based), for discontinuity playlists
    Init(Option<usize>),
    /// A media segment (0-based)
    Segment(usize),
}

/// Leading number of `s`, e.g. 12 of "12-v1".
fn leading_number(s: &str) -> Option<usize> {
    let end = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
    s[..end].parse().ok()
}

impl Request {
    /// The request a playlist file name stands for. nginx-vod's names
    /// (index-v1-a1.m3u8, seg-3-v1-a1-x3.m4s, init-c2-v1-x3.mp4) still work.
    pub fn parse(name: &str) -> Option<Self> {
        if let Some(stem) = name.strip_suffix(".m3u8") {
            return if stem.starts_with("master") {
                Some(Request::Master)
            } else if stem.starts_with("index") {
                Some(Request::Index)
            } else {
                None
            };
        }

        if let Some(rest) = name
            .strip_prefix("seg-")
            .and_then(|n| n.strip_suffix(".m4s"))
        {
            return leading_number(rest)
                .and_then(|n| n.checked_sub(1))
                .map(Request::Segment);
        }

        if let Some(rest) = name
            .strip_prefix("init")
            .and_then(|n| n.strip_suffix(".mp4"))
        {
            return match rest.strip_prefix("-c") {
                Some(clip) => leading_number(clip)
                    .and_then(|n| n.checked_sub(1))
                    .map(|c| Request::Init(Some(c))),
                None => Some(Request::Init(None)),
            };
        }

        None
    }

    pub fn content_type(self) -> &'static str {
        match self {
            Request::Master | Request::Index => "application/vnd.apple.mpegurl",
            Request::Init(_) | Request::Segment(_) => "video/mp4",
        }
    }
}

#[derive(Debug)]
pub enum VodError {
    /// The playlist has no such file
    NotFound,
    /// A recording couldn't be read
    Io(String),
}

impl std::fmt::Display for VodError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VodError::NotFound => write!(f, "not found"),
            VodError::Io(e) => write!(f, "{e}"),
        }
    }
}

type MovieKey = (PathBuf, SystemTime, u64);

struct Cache<K, V> {
    map: HashMap<K, V>,
    order: VecDeque<K>,
}

impl<K, V> Default for Cache<K, V> {
    fn default() -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
        }
    }
}

impl<K: std::hash::Hash + Eq + Clone, V: Clone> Cache<K, V> {
    fn get(&self, key: &K) -> Option<V> {
        self.map.get(key).cloned()
    }

    fn insert(&mut self, key: K, value: V, limit: usize) {
        if self.map.insert(key.clone(), value).is_none() {
            self.order.push_back(key);
        }

        while self.order.len() > limit {
            if let Some(old) = self.order.pop_front() {
                self.map.remove(&old);
            }
        }
    }
}

#[derive(Default)]
pub struct Vod {
    movies: Mutex<Cache<MovieKey, Arc<Movie>>>,
    mappings: Mutex<Cache<String, (Instant, Arc<Plan>)>>,
    growing: Mutex<Cache<String, (Instant, Arc<Plan>)>>,
}

impl Vod {
    pub fn new() -> Self {
        Self::default()
    }

    /// A plan cached for this mapping path, if still fresh.
    pub fn cached_plan(&self, mapping: &str, request: Request) -> Option<Arc<Plan>> {
        let key = mapping.to_string();

        if let Some((at, plan)) = self.mappings.lock().unwrap().get(&key)
            && at.elapsed() < MAPPING_TTL
        {
            return Some(plan);
        }

        // a growing mapping's playlists always come fresh, so they list
        // what was recorded since
        let (at, plan) = self.growing.lock().unwrap().get(&key)?;
        let listed = match request {
            Request::Master | Request::Index => false,
            Request::Init(clip) => clip.unwrap_or(0) < plan.clips.len(),
            Request::Segment(index) => index < plan.segments.len(),
        };

        (listed && at.elapsed() < GROWING_MAPPING_TTL).then_some(plan)
    }

    /// Builds the plan of a mapping, cached when the mapping allows it.
    pub fn plan(&self, mapping: &str, json: &[u8]) -> Result<Arc<Plan>, String> {
        let plan = Arc::new(Plan::from_json(json)?);

        let cache = if plan.cacheable {
            &self.mappings
        } else {
            &self.growing
        };
        cache.lock().unwrap().insert(
            mapping.to_string(),
            (Instant::now(), plan.clone()),
            MAPPING_CACHE,
        );

        Ok(plan)
    }

    fn movie(&self, path: &str) -> Result<Arc<Movie>, VodError> {
        let path = Path::new(path);
        let meta = std::fs::metadata(path).map_err(|e| io_error(path, e))?;
        let key = (
            path.to_path_buf(),
            meta.modified().unwrap_or(SystemTime::UNIX_EPOCH),
            meta.len(),
        );

        if let Some(movie) = self.movies.lock().unwrap().get(&key) {
            return Ok(movie);
        }

        let movie = Arc::new(Movie::open(path).map_err(|e| io_error(path, e))?);
        self.movies
            .lock()
            .unwrap()
            .insert(key, movie.clone(), MOVIE_CACHE);
        Ok(movie)
    }

    /// Builds a playlist file. Blocking: reads recordings.
    pub fn respond(&self, plan: &Plan, request: Request, query: &str) -> Result<Vec<u8>, VodError> {
        match request {
            Request::Index => Ok(plan::index_playlist(plan, query).into_bytes()),
            Request::Master => {
                let movie = self.movie(&plan.clips[0].path)?;
                let mut info = stream_info(plan, &movie);
                // BANDWIDTH is a peak, which players size their buffers by,
                // and a recording's bitrate varies from clip to clip: the
                // middle and last clips are sampled too
                let last = plan.clips.len() - 1;
                for clip in [last / 2, last] {
                    if clip > 0
                        && let Ok(movie) = self.movie(&plan.clips[clip].path)
                    {
                        info.bandwidth = info.bandwidth.max(stream_info(plan, &movie).bandwidth);
                    }
                }
                Ok(plan::master_playlist(&info, query).into_bytes())
            }
            Request::Init(clip) => {
                let clip = match (clip, plan.discontinuity) {
                    (None, _) => 0,
                    (Some(c), true) if c < plan.clips.len() => c,
                    (Some(0), false) => 0,
                    _ => return Err(VodError::NotFound),
                };
                let movie = self.movie(&plan.clips[clip].path)?;
                package::init_segment(plan, &movie).ok_or(VodError::NotFound)
            }
            Request::Segment(index) => self.segment(plan, index, key_frames_only(query)),
        }
    }

    fn segment(
        &self,
        plan: &Plan,
        index: usize,
        key_frames_only: bool,
    ) -> Result<Vec<u8>, VodError> {
        let segment = plan.segments.get(index).ok_or(VodError::NotFound)?;
        let init = self.movie(&plan.clips[segment.init_clip].path)?;
        let clips = package::segment_clips(plan, segment);
        let movies: Vec<(usize, Arc<Movie>)> = clips
            .iter()
            .map(|&c| self.movie(&plan.clips[c].path).map(|m| (c, m)))
            .collect::<Result<_, _>>()?;
        let refs: Vec<(usize, &Movie)> = movies.iter().map(|(c, m)| (*c, m.as_ref())).collect();
        let fragment = package::fragment(plan, index, &init, &refs, key_frames_only)
            .ok_or(VodError::NotFound)?;

        if fragment.is_empty() {
            return Err(VodError::NotFound);
        }

        let data = read_samples(plan, &fragment.reads())?;
        Ok(fragment.write(index as u32 + 1, &data))
    }
}

/// Whether a request's query asks for keyframes only (`keyframes=1`), which
/// the player does at playback rates its decoder can't keep up with.
fn key_frames_only(query: &str) -> bool {
    query.split('&').any(|pair| pair == "keyframes=1")
}

fn io_error(path: &Path, e: io::Error) -> VodError {
    VodError::Io(format!("{}: {e}", path.display()))
}

/// Reads sample bytes in order, merging adjacent ranges of a file.
fn read_samples(plan: &Plan, reads: &[(usize, u64, u32)]) -> Result<Vec<u8>, VodError> {
    let total: usize = reads.iter().map(|(_, _, size)| *size as usize).sum();
    let mut out = vec![0u8; total];
    let mut files: HashMap<usize, File> = HashMap::new();
    let mut at = 0usize;
    let mut i = 0;

    while i < reads.len() {
        let (clip, offset, mut len) = (reads[i].0, reads[i].1, reads[i].2 as usize);
        let mut j = i + 1;

        while j < reads.len() && reads[j].0 == clip && reads[j].1 == offset + len as u64 {
            len += reads[j].2 as usize;
            j += 1;
        }

        let path = Path::new(&plan.clips[clip].path);
        let file = match files.entry(clip) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(File::open(path).map_err(|err| io_error(path, err))?)
            }
        };
        file.read_exact_at(&mut out[at..at + len], offset)
            .map_err(|e| io_error(path, e))?;
        at += len;
        i = j;
    }

    Ok(out)
}

fn stream_info(plan: &Plan, movie: &Movie) -> StreamInfo {
    let kinds = package::served_kinds(plan, movie);
    let tracks: Vec<&movie::Track> = kinds.iter().filter_map(|k| movie.track(*k)).collect();
    let video = movie.video.as_ref();
    StreamInfo {
        bandwidth: tracks.iter().map(|t| t.bitrate()).sum(),
        dimensions: video.and_then(|v| v.dimensions()),
        frame_rate: video.and_then(|v| v.frame_rate()),
        codecs: tracks.iter().map(|t| t.codec()).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_names_old_and_new_are_understood() {
        assert_eq!(Request::parse("master.m3u8"), Some(Request::Master));
        assert_eq!(Request::parse("index-v1-a1.m3u8"), Some(Request::Index));
        assert_eq!(Request::parse("seg-3.m4s"), Some(Request::Segment(2)));
        assert_eq!(
            Request::parse("seg-3-v1-a1-x3.m4s"),
            Some(Request::Segment(2))
        );
        assert_eq!(Request::parse("init.mp4"), Some(Request::Init(None)));
        assert_eq!(
            Request::parse("init-v1-a1-x3.mp4"),
            Some(Request::Init(None))
        );
        assert_eq!(
            Request::parse("init-c2-v1-x3.mp4"),
            Some(Request::Init(Some(1)))
        );
        assert_eq!(Request::parse("seg-0.m4s"), None);
        assert_eq!(Request::parse("nothing.txt"), None);
    }

    #[test]
    fn a_growing_mapping_serves_its_segments_but_not_its_playlists() {
        let vod = Vod::new();
        let json = br#"{"cache":false,"durations":[10000,10000],"sequences":[{"clips":[
            {"path":"/a.mp4","keyFrameDurations":[10000]},
            {"path":"/b.mp4","keyFrameDurations":[10000]}]}]}"#;
        let built = vod.plan("m", json).unwrap();
        let segments = built.segments.len();

        assert!(vod.cached_plan("m", Request::Segment(0)).is_some());
        assert!(
            vod.cached_plan("m", Request::Segment(segments - 1))
                .is_some()
        );
        assert!(vod.cached_plan("m", Request::Init(None)).is_some());
        // listed by a newer playlist than the one the plan came from
        assert!(vod.cached_plan("m", Request::Segment(segments)).is_none());
        assert!(vod.cached_plan("m", Request::Index).is_none());
        assert!(vod.cached_plan("m", Request::Master).is_none());
        assert!(vod.cached_plan("other", Request::Segment(0)).is_none());
    }

    #[test]
    fn a_finished_mapping_serves_everything() {
        let vod = Vod::new();
        let json = br#"{"durations":[10000],"sequences":[{"clips":[
            {"path":"/a.mp4","keyFrameDurations":[10000]}]}]}"#;
        vod.plan("m", json).unwrap();

        assert!(vod.cached_plan("m", Request::Index).is_some());
        assert!(vod.cached_plan("m", Request::Segment(0)).is_some());
    }
}
