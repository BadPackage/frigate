//! Shared memory the trackers read frames from and the detector writes its
//! stats to.
//!
//! Python's SharedMemory segments are files in /dev/shm on Linux, so they are
//! mapped as files. Tests point the directory somewhere else.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::ptr;

use memmap2::{Mmap, MmapMut};

/// Frame segments by name, mapped on first use.
pub struct Frames {
    dir: PathBuf,
    maps: HashMap<String, (u64, Mmap)>,
}

impl Frames {
    pub fn new(dir: &Path) -> Self {
        Self {
            dir: dir.to_path_buf(),
            maps: HashMap::new(),
        }
    }

    /// The segment `camera` (a frame slot's name), holding at least `len`
    /// bytes.
    ///
    /// A camera removed and added again may get a new, larger segment under
    /// the same name, so the mapping is redone when the file changes.
    pub fn get(&mut self, camera: &str, len: usize) -> Result<&[u8], String> {
        if camera.is_empty() || camera.contains('/') || camera.starts_with('.') {
            return Err(format!("invalid camera name {camera:?}"));
        }

        let path = self.dir.join(camera);
        let inode = std::fs::metadata(&path)
            .map_err(|e| format!("can't open the frame segment {}: {e}", path.display()))?
            .ino();

        let stale = self
            .maps
            .get(camera)
            .is_none_or(|(mapped, _)| *mapped != inode);

        if stale {
            let file = File::open(&path)
                .map_err(|e| format!("can't open the frame segment {}: {e}", path.display()))?;
            // SAFETY: the stream server writes a slot again only after it went
            // round all the camera's slots, long after its frame was tracked
            let map = unsafe { Mmap::map(&file) }
                .map_err(|e| format!("can't map {}: {e}", path.display()))?;
            self.maps.insert(camera.to_string(), (inode, map));
        }

        let (_, map) = &self.maps[camera];

        if map.len() < len {
            return Err(format!(
                "the frame segment of {camera} holds {} bytes, the model needs {len}",
                map.len()
            ));
        }

        Ok(&map[..len])
    }
}

/// Seconds on the clock Python's time.monotonic() reads, so the supervisor can
/// compare a detection's start against its own clock.
pub fn monotonic() -> f64 {
    #[cfg(target_os = "macos")]
    const CLOCK: libc::clockid_t = libc::CLOCK_UPTIME_RAW;
    #[cfg(not(target_os = "macos"))]
    const CLOCK: libc::clockid_t = libc::CLOCK_MONOTONIC;

    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: ts is a valid timespec for clock_gettime to fill
    unsafe { libc::clock_gettime(CLOCK, &mut ts) };
    ts.tv_sec as f64 + ts.tv_nsec as f64 / 1e9
}

/// Two little endian f64s the supervisor reads: when the running detection
/// started (0 when idle) and the average inference time, both in seconds.
pub struct Stats {
    map: Option<MmapMut>,
    average: Option<f64>,
}

pub const STATS_SIZE: usize = 16;

impl Stats {
    /// Map the stats file, or keep the stats to ourselves without one.
    pub fn open(path: Option<&Path>) -> Result<Self, String> {
        let map = match path {
            None => None,
            Some(path) => {
                let file = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(path)
                    .map_err(|e| format!("can't open the stats file {}: {e}", path.display()))?;
                // SAFETY: the file is only written by this process
                let map = unsafe { MmapMut::map_mut(&file) }
                    .map_err(|e| format!("can't map {}: {e}", path.display()))?;

                if map.len() < STATS_SIZE {
                    return Err(format!("the stats file {} is too small", path.display()));
                }

                Some(map)
            }
        };

        Ok(Self { map, average: None })
    }

    fn write(&mut self, offset: usize, value: f64) {
        if let Some(map) = self.map.as_mut() {
            // SAFETY: offset is 0 or 8 within a page aligned map of at least 16
            // bytes, so the aligned 8 byte store can't tear for the reader
            unsafe {
                ptr::write_volatile(
                    map.as_mut_ptr().add(offset).cast::<u64>(),
                    value.to_bits().to_le(),
                )
            };
        }
    }

    /// A detection started at `start` (see [`monotonic`]).
    pub fn start(&mut self, start: f64) {
        self.write(0, start);
    }

    /// The detection finished after `seconds`.
    pub fn finish(&mut self, seconds: f64) -> f64 {
        let average = match self.average {
            None => seconds,
            Some(average) => (average * 9.0 + seconds) / 10.0,
        };
        self.average = Some(average);
        self.write(8, average);
        self.write(0, 0.0);
        average
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("frigate-detector-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn frames_follow_a_replaced_segment() {
        let dir = temp_dir("frames");
        std::fs::write(dir.join("front"), [1u8; 12]).unwrap();
        let mut frames = Frames::new(&dir);
        assert_eq!(frames.get("front", 12).unwrap(), &[1u8; 12]);
        assert!(frames.get("front", 13).is_err());

        // recreated larger under the same name
        std::fs::remove_file(dir.join("front")).unwrap();
        std::fs::write(dir.join("front"), [2u8; 24]).unwrap();
        assert_eq!(frames.get("front", 24).unwrap(), &[2u8; 24]);

        assert!(frames.get("../front", 1).is_err());
        assert!(frames.get("missing", 1).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn stats_keep_a_moving_average() {
        let dir = temp_dir("stats");
        let path = dir.join("stats");
        std::fs::write(&path, [0u8; STATS_SIZE]).unwrap();
        let mut stats = Stats::open(Some(&path)).unwrap();

        stats.start(123.5);
        let read = |i: usize| {
            let bytes = std::fs::read(&path).unwrap();
            f64::from_le_bytes(bytes[i * 8..i * 8 + 8].try_into().unwrap())
        };
        assert_eq!(read(0), 123.5);

        assert_eq!(stats.finish(0.01), 0.01);
        assert!((stats.finish(0.02) - 0.011).abs() < 1e-12);
        assert_eq!(read(0), 0.0);
        assert!((read(1) - 0.011).abs() < 1e-12);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn monotonic_moves_forward() {
        let a = monotonic();
        assert!(a > 0.0);
        assert!(monotonic() >= a);
    }
}
