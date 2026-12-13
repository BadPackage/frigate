use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering, fence};

use memmap2::Mmap;

use crate::shm::Frames;
use crate::track::image::Image;

// OpenCV fixed-point BT.601 YUV420 -> RGB coefficients (matching track::image).
const CY: i32 = 1220542;
const CUB: i32 = 2116026;
const CUG: i32 = -409993;
const CVG: i32 = -852492;
const CVR: i32 = 1673527;
const SHIFT: i32 = 20;

/// Convert ONLY the cropped `[x1, y1, x2, y2]` region of an I420 frame directly
/// to RGB, using OpenCV's fixed-point BT.601 coefficients.
///
/// Returns `(rgb_crop, clamped_bbox)`.
pub fn i420_crop_to_rgb(
    i420: &[u8],
    frame_w: usize,
    frame_h: usize,
    bbox: [i32; 4],
) -> Result<(Image, [i32; 4]), String> {
    if frame_w == 0 || frame_h == 0 || !frame_w.is_multiple_of(2) || !frame_h.is_multiple_of(2) {
        return Err(format!("invalid I420 frame dimensions {frame_w}x{frame_h}"));
    }

    let expected = frame_w * frame_h * 3 / 2;
    if i420.len() < expected {
        return Err(format!(
            "I420 buffer holds {} bytes, expected at least {expected} for {frame_w}x{frame_h}",
            i420.len()
        ));
    }

    let cx1 = bbox[0].clamp(0, frame_w as i32) as usize;
    let cy1 = bbox[1].clamp(0, frame_h as i32) as usize;
    let cx2 = bbox[2].clamp(0, frame_w as i32) as usize;
    let cy2 = bbox[3].clamp(0, frame_h as i32) as usize;
    let clamped = [cx1 as i32, cy1 as i32, cx2 as i32, cy2 as i32];

    if cx2 <= cx1 || cy2 <= cy1 {
        return Ok((Image::new(0, 0, 3), clamped));
    }

    let cw = cx2 - cx1;
    let ch = cy2 - cy1;
    let mut out = Image::new(cw, ch, 3);

    let y_len = frame_w * frame_h;
    let uv_w = frame_w / 2;
    let uv_len = uv_w * (frame_h / 2);
    let y_plane = &i420[..y_len];
    let u_plane = &i420[y_len..y_len + uv_len];
    let v_plane = &i420[y_len + uv_len..y_len + 2 * uv_len];

    for dy in 0..ch {
        let y = cy1 + dy;
        let y_row = y * frame_w;
        let uv_row = (y / 2) * uv_w;
        let dst_row = dy * cw * 3;
        for dx in 0..cw {
            let x = cx1 + dx;
            let uv = uv_row + (x / 2);
            let u = u_plane[uv] as i32 - 128;
            let v = v_plane[uv] as i32 - 128;
            let ruv = (1 << (SHIFT - 1)) + CVR * v;
            let guv = (1 << (SHIFT - 1)) + CVG * v + CUG * u;
            let buv = (1 << (SHIFT - 1)) + CUB * u;
            let yy = (y_plane[y_row + x] as i32 - 16).max(0) * CY;
            let r = ((yy + ruv) >> SHIFT).clamp(0, 255) as u8;
            let g = ((yy + guv) >> SHIFT).clamp(0, 255) as u8;
            let b = ((yy + buv) >> SHIFT).clamp(0, 255) as u8;
            let p = dst_row + dx * 3;
            out.data[p] = r;
            out.data[p + 1] = g;
            out.data[p + 2] = b;
        }
    }

    Ok((out, clamped))
}

pub(super) fn crop_rgb(src: &Image, bbox: [i32; 4]) -> Image {
    let x1 = bbox[0].clamp(0, src.width as i32) as usize;
    let y1 = bbox[1].clamp(0, src.height as i32) as usize;
    let x2 = bbox[2].clamp(0, src.width as i32) as usize;
    let y2 = bbox[3].clamp(0, src.height as i32) as usize;
    if x2 <= x1 || y2 <= y1 {
        return Image::new(0, 0, 3);
    }

    let cw = x2 - x1;
    let ch = y2 - y1;
    let mut out = Image::new(cw, ch, 3);
    let row_bytes = cw * 3;
    let x_off = x1 * 3;

    for y in 0..ch {
        let s = src.row(y1 + y);
        let d = y * row_bytes;
        out.data[d..d + row_bytes].copy_from_slice(&s[x_off..x_off + row_bytes]);
    }
    out
}

pub(super) fn decode_image_bytes_to_rgb(bytes: &[u8]) -> Result<Image, String> {
    let dyn_img =
        image::load_from_memory(bytes).map_err(|e| format!("failed to decode image: {e}"))?;
    let rgb = dyn_img.to_rgb8();
    let (w, h) = rgb.dimensions();
    Ok(Image::from_data(w as usize, h as usize, 3, rgb.into_raw()))
}

pub(crate) fn open_image_file_to_rgb(path: &Path) -> Result<Image, String> {
    let dyn_img =
        image::open(path).map_err(|e| format!("failed to open image {}: {e}", path.display()))?;
    let rgb = dyn_img.to_rgb8();
    let (w, h) = rgb.dimensions();
    Ok(Image::from_data(w as usize, h as usize, 3, rgb.into_raw()))
}

pub(crate) struct ShmCropReader {
    dir: PathBuf,
    frames: Frames,
    ledgers: HashMap<String, (u64, Mmap)>,
}

impl ShmCropReader {
    pub(crate) fn new(dir: PathBuf) -> Self {
        Self {
            frames: Frames::new(&dir),
            dir,
            ledgers: HashMap::new(),
        }
    }

    fn valid_segment_name(name: &str) -> bool {
        !name.is_empty() && !name.contains('/') && !name.starts_with('.')
    }

    fn map_ledger(&mut self, camera: &str) -> Option<&[u8]> {
        if !Self::valid_segment_name(camera) {
            return None;
        }
        let ledger_name = format!("{camera}_frame_times");
        let path = self.dir.join(&ledger_name);
        let inode = std::fs::metadata(&path).ok()?.ino();

        let stale = self
            .ledgers
            .get(&ledger_name)
            .is_none_or(|(mapped, _)| *mapped != inode);
        if stale {
            let file = File::open(&path).ok()?;
            // SAFETY: Frigate's capture server writes slot timestamps as 8-byte
            // native-endian f64s while readers check them before and after reads.
            let map = unsafe { Mmap::map(&file) }.ok()?;
            self.ledgers.insert(ledger_name.clone(), (inode, map));
        }

        self.ledgers.get(&ledger_name).map(|(_, m)| &m[..])
    }

    /// Seqlock read side of the stream server's ledger (detect.rs Slots).
    fn ledger_time(bytes: &[u8], slot: usize, order: Ordering) -> Option<f64> {
        let offset = slot.checked_mul(8)?;
        bytes.get(offset..offset.checked_add(8)?)?;
        // SAFETY: in bounds and 8 byte aligned in a page aligned map
        let time = unsafe { &*bytes.as_ptr().add(offset).cast::<AtomicU64>() };
        Some(f64::from_bits(time.load(order)))
    }

    fn ledger_slot_matches(&mut self, camera: &str, slot: usize, expected_time: f64) -> bool {
        self.map_ledger(camera)
            .and_then(|bytes| Self::ledger_time(bytes, slot, Ordering::Acquire))
            .is_some_and(|time| time == expected_time)
    }

    fn ledger_slot_still_matches(&mut self, camera: &str, slot: usize, expected_time: f64) -> bool {
        fence(Ordering::Acquire);
        self.map_ledger(camera)
            .and_then(|bytes| Self::ledger_time(bytes, slot, Ordering::Relaxed))
            .is_some_and(|time| time == expected_time)
    }

    fn find_slot_by_time(&mut self, camera: &str, expected_time: f64) -> Option<usize> {
        let bytes = self.map_ledger(camera)?;
        (0..bytes.len() / 8)
            .find(|i| Self::ledger_time(bytes, *i, Ordering::Acquire) == Some(expected_time))
    }

    pub(crate) fn read_crop(
        &mut self,
        shm_name: Option<&str>,
        camera: Option<&str>,
        frame_time: Option<f64>,
        width: usize,
        height: usize,
        bbox: [i32; 4],
    ) -> Result<Option<(Image, [i32; 4])>, String> {
        let (slot_name, verify_info): (String, Option<(String, usize, f64)>) =
            if let Some(name) = shm_name {
                if !Self::valid_segment_name(name) {
                    return Ok(None);
                }
                let verify = if let Some(ft) = frame_time {
                    if let Some((cam_part, idx_part)) = name.rsplit_once("_frame")
                        && let Ok(slot_idx) = idx_part.parse::<usize>()
                    {
                        let cam = camera.unwrap_or(cam_part);
                        if !self.ledger_slot_matches(cam, slot_idx, ft) {
                            return Ok(None);
                        }
                        Some((cam.to_string(), slot_idx, ft))
                    } else {
                        None
                    }
                } else {
                    None
                };
                (name.to_string(), verify)
            } else if let (Some(cam), Some(ft)) = (camera, frame_time) {
                let Some(slot_idx) = self.find_slot_by_time(cam, ft) else {
                    return Ok(None);
                };
                (
                    format!("{cam}_frame{slot_idx}"),
                    Some((cam.to_string(), slot_idx, ft)),
                )
            } else {
                return Ok(None);
            };

        if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return Err(format!("invalid I420 frame dimensions {width}x{height}"));
        }
        let expected_len = width * height * 3 / 2;
        let Ok(slice) = self.frames.get(&slot_name, expected_len) else {
            return Ok(None);
        };

        let result = i420_crop_to_rgb(slice, width, height, bbox)?;

        // Re-check the ledger timestamp after reading to rule out a mid-read wrap.
        if let Some((cam, slot_idx, ft)) = verify_info
            && !self.ledger_slot_still_matches(&cam, slot_idx, ft)
        {
            return Ok(None);
        }

        Ok(Some(result))
    }
}
