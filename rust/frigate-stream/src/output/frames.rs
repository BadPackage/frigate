//! Reads detect frames back from the shared memory slots this server writes
//! (see [`crate::detect`]), as `SharedMemoryFrameManager.get` did: a frame
//! is only taken if its slot still holds the frame time it was announced
//! with, before and after the copy.

use std::collections::HashMap;
use std::fs::File;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering, fence};

use memmap2::Mmap;

pub struct FrameReader {
    shm_dir: PathBuf,
    maps: HashMap<String, Mmap>,
}

impl FrameReader {
    pub fn new(shm_dir: PathBuf) -> Self {
        Self {
            shm_dir,
            maps: HashMap::new(),
        }
    }

    /// Drops a camera's maps: its slots were made again.
    pub fn forget(&mut self, camera: &str) {
        self.maps.retain(|name, _| {
            name.strip_prefix(camera)
                .is_none_or(|rest| !rest.starts_with("_frame"))
        });
    }

    fn map(&mut self, name: &str) -> Option<&Mmap> {
        if !self.maps.contains_key(name) {
            let file = File::open(self.shm_dir.join(name)).ok()?;
            // SAFETY: the stream server's detector writes these under the
            // ledger's seqlock, which `read` checks around the copy
            let map = unsafe { Mmap::map(&file) }.ok()?;
            self.maps.insert(name.to_string(), map);
        }

        self.maps.get(name)
    }

    fn slot_time(times: &Mmap, slot: usize) -> Option<&AtomicU64> {
        if slot * 8 + 8 > times.len() {
            return None;
        }

        // SAFETY: in bounds and 8 byte aligned in a page aligned map
        Some(unsafe { &*times.as_ptr().add(slot * 8).cast::<AtomicU64>() })
    }

    /// Copies the frame `{camera}_frame{slot}` of `size` bytes into `out` if
    /// its slot still holds `time`.
    pub fn read(
        &mut self,
        camera: &str,
        frame_name: &str,
        time: f64,
        size: usize,
        out: &mut Vec<u8>,
    ) -> bool {
        let Some(slot) = frame_name
            .strip_prefix(camera)
            .and_then(|rest| rest.strip_prefix("_frame"))
            .and_then(|n| n.parse::<usize>().ok())
        else {
            return false;
        };

        let times_name = format!("{camera}_frame_times");

        if self.map(&times_name).is_none() || self.map(frame_name).is_none() {
            return false;
        }

        let (Some(times), Some(frame)) = (self.maps.get(&times_name), self.maps.get(frame_name))
        else {
            return false;
        };

        if frame.len() < size {
            // a slot of an older, smaller detect size
            self.forget(camera);
            return false;
        }

        let Some(ledger) = Self::slot_time(times, slot) else {
            return false;
        };

        if ledger.load(Ordering::Acquire) != time.to_bits() {
            return false;
        }

        out.clear();
        out.extend_from_slice(&frame[..size]);
        fence(Ordering::Acquire);
        ledger.load(Ordering::Relaxed) == time.to_bits()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_is_read_only_while_its_slot_holds_its_time() {
        let dir = std::env::temp_dir().join(format!("frames-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("front_frame1"), [7u8; 6]).unwrap();
        let mut times = vec![0u8; 16];
        times[8..].copy_from_slice(&12.5f64.to_bits().to_le_bytes());
        std::fs::write(dir.join("front_frame_times"), &times).unwrap();

        let mut reader = FrameReader::new(dir.clone());
        let mut out = Vec::new();
        assert!(reader.read("front", "front_frame1", 12.5, 6, &mut out));
        assert_eq!(out, vec![7u8; 6]);
        assert!(!reader.read("front", "front_frame1", 13.0, 6, &mut out));
        assert!(!reader.read("front", "front_frame0", 12.5, 6, &mut out));
        assert!(!reader.read("front", "back_frame1", 12.5, 6, &mut out));

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn frame_times_survive_json_bit_for_bit() {
        let mut time = 1_765_000_000.0f64;

        for _ in 0..10_000 {
            time += 0.033_367;
            let text = format!("[{time}]");
            let parsed: serde_json::Value = serde_json::from_str(&text).unwrap();
            assert_eq!(
                parsed[0].as_f64().unwrap().to_bits(),
                time.to_bits(),
                "{text}"
            );
        }
    }
}
