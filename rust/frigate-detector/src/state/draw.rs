//! Image drawing, overlay rendering, snapshot/thumbnail encoding, and atomic disk writes.
//!
//! All drawing operates on BGR `Image` buffers (`ColorOrder::Bgr`) to match
//! Frigate's color configs (colormap, zone colors, timestamp_style colors).
//! Encoding converts BGR -> RGB for the `image` crate's JPEG/PNG/WebP encoders.

use std::ffi::CString;
use std::fs;
use std::io::Cursor;
use std::path::Path;

use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
use image::codecs::webp::WebPEncoder;
use image::{ExtendedColorType, ImageEncoder};

use super::config::{CameraStateConfig, DrawOptions, TimestampStyleConfig};
use super::tracked_object::TrackedObjectState;
use crate::track::BoxI;
use crate::track::camera::Attribute;
use crate::track::image::{ColorOrder, Image, Interpolation, resize, yuv420_to_rgb};
use crate::track::regions::calculate_region;

/// Compact 5x7 bitmap font (ASCII 32..=126) scaled cleanly to match Hershey
/// Simplex metrics (`base_h = 21`, `baseline = 6` at `font_scale = 1.0`).
/// Each glyph is 7 rows of 5 bits (MSB on the left).
const FONT_5X7: [[u8; 7]; 95] = [
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // ' '
    [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04], // '!'
    [0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00], // '"'
    [0x0A, 0x1F, 0x0A, 0x0A, 0x1F, 0x0A, 0x00], // '#'
    [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04], // '$'
    [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03], // '%'
    [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D], // '&'
    [0x04, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00], // '\''
    [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02], // '('
    [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08], // ')'
    [0x00, 0x0A, 0x04, 0x1F, 0x04, 0x0A, 0x00], // '*'
    [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00], // '+'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x08], // ','
    [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00], // '-'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04], // '.'
    [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10], // '/'
    [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E], // '0'
    [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E], // '1'
    [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F], // '2'
    [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E], // '3'
    [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02], // '4'
    [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E], // '5'
    [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E], // '6'
    [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08], // '7'
    [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E], // '8'
    [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C], // '9'
    [0x00, 0x00, 0x04, 0x00, 0x00, 0x04, 0x00], // ':'
    [0x00, 0x00, 0x04, 0x00, 0x00, 0x04, 0x08], // ';'
    [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02], // '<'
    [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00], // '='
    [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08], // '>'
    [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04], // '?'
    [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E], // '@'
    [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11], // 'A'
    [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E], // 'B'
    [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E], // 'C'
    [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C], // 'D'
    [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F], // 'E'
    [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10], // 'F'
    [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F], // 'G'
    [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11], // 'H'
    [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E], // 'I'
    [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C], // 'J'
    [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11], // 'K'
    [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F], // 'L'
    [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11], // 'M'
    [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11], // 'N'
    [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E], // 'O'
    [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10], // 'P'
    [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D], // 'Q'
    [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11], // 'R'
    [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E], // 'S'
    [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04], // 'T'
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E], // 'U'
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04], // 'V'
    [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11], // 'W'
    [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11], // 'X'
    [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04], // 'Y'
    [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F], // 'Z'
    [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E], // '['
    [0x10, 0x08, 0x08, 0x04, 0x02, 0x02, 0x01], // '\\'
    [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E], // ']'
    [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00], // '^'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F], // '_'
    [0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00], // '`'
    [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F], // 'a'
    [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E], // 'b'
    [0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E], // 'c'
    [0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F], // 'd'
    [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E], // 'e'
    [0x06, 0x08, 0x1C, 0x08, 0x08, 0x08, 0x08], // 'f'
    [0x00, 0x00, 0x0F, 0x11, 0x0F, 0x01, 0x0E], // 'g'
    [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x11], // 'h'
    [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E], // 'i'
    [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C], // 'j'
    [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12], // 'k'
    [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E], // 'l'
    [0x00, 0x00, 0x1A, 0x15, 0x15, 0x15, 0x15], // 'm'
    [0x00, 0x00, 0x1E, 0x11, 0x11, 0x11, 0x11], // 'n'
    [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E], // 'o'
    [0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10], // 'p'
    [0x00, 0x00, 0x0F, 0x11, 0x0F, 0x01, 0x01], // 'q'
    [0x00, 0x00, 0x16, 0x18, 0x10, 0x10, 0x10], // 'r'
    [0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E], // 's'
    [0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06], // 't'
    [0x00, 0x00, 0x11, 0x11, 0x11, 0x11, 0x0F], // 'u'
    [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04], // 'v'
    [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A], // 'w'
    [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11], // 'x'
    [0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E], // 'y'
    [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F], // 'z'
    [0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02], // '{'
    [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04], // '|'
    [0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08], // '}'
    [0x00, 0x08, 0x15, 0x02, 0x00, 0x00, 0x00], // '~'
];

#[inline]
fn set_px(img: &mut Image, x: i64, y: i64, bgr: [u8; 3]) {
    if x < 0 || y < 0 || x >= img.width as i64 || y >= img.height as i64 {
        return;
    }
    let idx = (y as usize * img.width + x as usize) * 3;
    img.data[idx..idx + 3].copy_from_slice(&bgr);
}

pub fn draw_filled_rect(img: &mut Image, x1: i64, y1: i64, x2: i64, y2: i64, bgr: [u8; 3]) {
    let xa = x1.min(x2).clamp(0, img.width as i64);
    let xb = (x1.max(x2) + 1).clamp(0, img.width as i64);
    let ya = y1.min(y2).clamp(0, img.height as i64);
    let yb = (y1.max(y2) + 1).clamp(0, img.height as i64);
    for y in ya..yb {
        for x in xa..xb {
            let idx = (y as usize * img.width + x as usize) * 3;
            img.data[idx..idx + 3].copy_from_slice(&bgr);
        }
    }
}

pub fn draw_rect(
    img: &mut Image,
    x1: i64,
    y1: i64,
    x2: i64,
    y2: i64,
    bgr: [u8; 3],
    thickness: i64,
) {
    if thickness <= 0 {
        draw_filled_rect(img, x1, y1, x2, y2, bgr);
        return;
    }
    let xa = x1.min(x2);
    let xb = x1.max(x2);
    let ya = y1.min(y2);
    let yb = y1.max(y2);
    let half = thickness / 2;
    let extra = thickness - half - 1;
    draw_filled_rect(img, xa - half, ya - half, xb + extra, ya + extra, bgr);
    draw_filled_rect(img, xa - half, yb - half, xb + extra, yb + extra, bgr);
    draw_filled_rect(img, xa - half, ya - half, xa + extra, yb + extra, bgr);
    draw_filled_rect(img, xb - half, ya - half, xb + extra, yb + extra, bgr);
}

pub fn draw_line(
    img: &mut Image,
    mut x0: i64,
    mut y0: i64,
    x1: i64,
    y1: i64,
    bgr: [u8; 3],
    thickness: i64,
) {
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    let r = (thickness.max(1) - 1) / 2;

    loop {
        if r == 0 {
            set_px(img, x0, y0, bgr);
        } else {
            draw_filled_rect(img, x0 - r, y0 - r, x0 + r, y0 + r, bgr);
        }
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
}

pub fn draw_circle(img: &mut Image, cx: i64, cy: i64, radius: i64, bgr: [u8; 3]) {
    let r2 = radius * radius;
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            if dx * dx + dy * dy <= r2 {
                set_px(img, cx + dx, cy + dy, bgr);
            }
        }
    }
}

pub fn draw_polygon(img: &mut Image, pts: &[[i64; 2]], bgr: [u8; 3], thickness: i64) {
    if pts.len() < 2 {
        return;
    }
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        draw_line(img, a[0], a[1], b[0], b[1], bgr, thickness);
    }
}

fn measure_text(text: &str, font_scale: f64, thickness: i32) -> (i64, i64, i64) {
    let px_scale = (font_scale * 3.0).max(1.0);
    let char_w = (6.0 * px_scale).round() as i64;
    let text_w = (text.chars().count() as i64) * char_w;
    let text_h = (7.0 * px_scale).round() as i64 + (thickness.max(1) as i64 - 1);
    let baseline = (2.0 * px_scale).round() as i64;
    (text_w.max(1), text_h.max(1), baseline)
}

fn draw_text(
    img: &mut Image,
    text: &str,
    origin_x: i64,
    baseline_y: i64,
    font_scale: f64,
    bgr: [u8; 3],
    thickness: i32,
) {
    let px_scale = (font_scale * 3.0).max(1.0);
    let cell = px_scale.round().max(1.0) as i64;
    let stroke = (thickness.max(1) as i64 - 1).min(cell);
    let advance = (6.0 * px_scale).round().max(1.0) as i64;
    let top_y = baseline_y - (7.0 * px_scale).round() as i64;

    for (ci, ch) in text.chars().enumerate() {
        let code = ch as u32;
        let glyph = if (32..=126).contains(&code) {
            &FONT_5X7[(code - 32) as usize]
        } else {
            &FONT_5X7[(b'?' - 32) as usize]
        };
        let gx = origin_x + (ci as i64) * advance;
        for (row_idx, &bits) in glyph.iter().enumerate() {
            for col in 0..5 {
                if (bits & (1 << (4 - col))) != 0 {
                    let px = gx + (col as i64) * cell;
                    let py = top_y + (row_idx as i64) * cell;
                    draw_filled_rect(img, px, py, px + cell - 1 + stroke, py + cell - 1, bgr);
                }
            }
        }
    }
}

pub fn format_local_timestamp(timestamp: f64, fmt: &str) -> String {
    let secs = timestamp.floor() as libc::time_t;
    let Ok(c_fmt) = CString::new(fmt) else {
        return String::new();
    };
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    let mut buf = [0u8; 128];
    unsafe {
        if libc::localtime_r(&secs, &mut tm).is_null() {
            return String::new();
        }
        let n = libc::strftime(
            buf.as_mut_ptr() as *mut libc::c_char,
            buf.len(),
            c_fmt.as_ptr(),
            &tm,
        );
        String::from_utf8_lossy(&buf[..n]).into_owned()
    }
}

pub fn draw_timestamp(img: &mut Image, timestamp: f64, style: &TimestampStyleConfig) {
    let text = format_local_timestamp(timestamp, &style.format);
    if text.is_empty() {
        return;
    }

    let (base_w, _, _) = measure_text(&text, 1.0, style.thickness);
    let desired_size = (0.33 * (img.width as f64)).max(150.0);
    let font_scale = desired_size / (base_w.max(1) as f64);
    let (text_w, text_h, baseline) = measure_text(&text, font_scale, style.thickness);
    let line_height = text_h + baseline;
    let img_w = img.width as i64;
    let img_h = img.height as i64;

    let (ox, oy) = match style.position.as_str() {
        "tr" => (img_w - text_w, 0),
        "bl" => (0, img_h - (line_height + 8)),
        "br" => (img_w - text_w, img_h - (line_height + 8)),
        _ => (0, 0),
    };

    let inv = [
        255 - style.color[0],
        255 - style.color[1],
        255 - style.color[2],
    ];
    match style.effect.as_deref() {
        Some("solid") => {
            draw_filled_rect(img, ox, oy, ox + text_w, oy + line_height + 8, inv);
        }
        Some("shadow") => {
            draw_text(
                img,
                &text,
                ox + 3,
                oy + line_height,
                font_scale,
                inv,
                style.thickness,
            );
        }
        _ => {}
    }

    draw_text(
        img,
        &text,
        ox,
        oy + line_height - 3,
        font_scale,
        style.color,
        style.thickness,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn draw_box_with_label(
    img: &mut Image,
    x_min: i64,
    y_min: i64,
    x_max: i64,
    y_max: i64,
    label: &str,
    info: &str,
    thickness: i64,
    color: [u8; 3],
) {
    let display_text = format!("{label}: {info}");
    draw_rect(img, x_min, y_min, x_max, y_max, color, thickness);

    let font_scale = 0.5;
    let (text_w, text_h, baseline) = measure_text(&display_text, font_scale, 2);
    let line_height = text_h + baseline;
    let frame_height = img.height as i64;

    let text_offset_x = x_min;
    let mut text_offset_y = (y_min - (line_height + 8)).max(0);
    if text_offset_y < y_min + thickness {
        if y_min - (line_height + 8) < 0 && y_max + line_height <= frame_height {
            text_offset_y = y_max;
        } else if y_min - (line_height + 8) >= 0 {
            text_offset_y = (y_min - (line_height + 8)).max(0);
        }
    }

    draw_filled_rect(
        img,
        text_offset_x,
        text_offset_y,
        text_offset_x + text_w + 2,
        text_offset_y + line_height,
        color,
    );
    draw_text(
        img,
        &display_text,
        text_offset_x,
        text_offset_y + line_height - 3,
        font_scale,
        [0, 0, 0],
        2,
    );
}

fn format_snapshot_label(
    score: Option<f64>,
    area: Option<i64>,
    bbox: Option<BoxI>,
    estimated_speed: f64,
) -> String {
    let score_val = score.unwrap_or(0.0);
    let score_text = if score_val <= 1.0 {
        format!("{}%", (score_val * 100.0) as i64)
    } else {
        format!("{}%", score_val as i64)
    };
    let area_val = area
        .or_else(|| bbox.map(|b| (b[2] - b[0]) * (b[3] - b[1])))
        .unwrap_or(0);
    if estimated_speed != 0.0 {
        format!("{score_text} {area_val} {estimated_speed:.1}")
    } else {
        format!("{score_text} {area_val}")
    }
}

pub fn encode_bgr_image(bgr: &Image, ext: &str, quality: Option<u8>) -> Result<Vec<u8>, String> {
    // Convert BGR -> RGB
    let mut rgb = vec![0u8; bgr.width * bgr.height * 3];
    for (src, dst) in bgr
        .data
        .as_chunks::<3>()
        .0
        .iter()
        .zip(rgb.as_chunks_mut::<3>().0.iter_mut())
    {
        dst[0] = src[2];
        dst[1] = src[1];
        dst[2] = src[0];
    }

    let w = bgr.width as u32;
    let h = bgr.height as u32;
    let mut out = Vec::new();
    match ext.trim_start_matches('.').to_ascii_lowercase().as_str() {
        "jpg" | "jpeg" => {
            let q = quality.unwrap_or(70).clamp(1, 100);
            let mut enc = JpegEncoder::new_with_quality(&mut out, q);
            enc.encode(&rgb, w, h, ExtendedColorType::Rgb8)
                .map_err(|e| format!("jpeg encode failed: {e}"))?;
        }
        "png" => {
            let enc = PngEncoder::new(Cursor::new(&mut out));
            enc.write_image(&rgb, w, h, ExtendedColorType::Rgb8)
                .map_err(|e| format!("png encode failed: {e}"))?;
        }
        "webp" => {
            let enc = WebPEncoder::new_lossless(Cursor::new(&mut out));
            enc.write_image(&rgb, w, h, ExtendedColorType::Rgb8)
                .map_err(|e| format!("webp encode failed: {e}"))?;
        }
        other => return Err(format!("unsupported image extension: {other}")),
    }
    Ok(out)
}

pub fn crop_bgr(src: &Image, region: BoxI) -> Image {
    let x1 = region[0].clamp(0, src.width as i64) as usize;
    let y1 = region[1].clamp(0, src.height as i64) as usize;
    let x2 = region[2].clamp(x1 as i64, src.width as i64) as usize;
    let y2 = region[3].clamp(y1 as i64, src.height as i64) as usize;
    let w = x2.saturating_sub(x1).max(1);
    let h = y2.saturating_sub(y1).max(1);
    let mut out = Image::new(w, h, 3);
    for row in 0..h {
        let src_start = ((y1 + row) * src.width + x1) * 3;
        let dst_start = row * w * 3;
        let len = w * 3;
        if src_start + len <= src.data.len() {
            out.data[dst_start..dst_start + len]
                .copy_from_slice(&src.data[src_start..src_start + len]);
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn render_snapshot_bytes(
    bgr_frame: &Image,
    frame_time: f64,
    ext: &str,
    timestamp: bool,
    bounding_box: bool,
    crop: bool,
    height: Option<u32>,
    quality: Option<u8>,
    label: &str,
    bbox: Option<BoxI>,
    score: Option<f64>,
    area: Option<i64>,
    attributes: &[Attribute],
    color: [u8; 3],
    timestamp_style: Option<&TimestampStyleConfig>,
    estimated_speed: f64,
) -> Option<Vec<u8>> {
    let mut img = bgr_frame.clone();

    if bounding_box && let Some(b) = bbox {
        draw_box_with_label(
            &mut img,
            b[0],
            b[1],
            b[2],
            b[3],
            label,
            &format_snapshot_label(score, area, Some(b), estimated_speed),
            2,
            color,
        );
        for attr in attributes {
            let ab = attr.bbox;
            let a_area = (ab[2] - ab[0]) * (ab[3] - ab[1]);
            draw_box_with_label(
                &mut img,
                ab[0],
                ab[1],
                ab[2],
                ab[3],
                &attr.label,
                &format!("{:.0}% {a_area}", attr.score * 100.0),
                2,
                color,
            );
        }
    }

    if crop && let Some(b) = bbox {
        let region = calculate_region(
            (img.height, img.width),
            b[0] as f64,
            b[1] as f64,
            b[2] as f64,
            b[3] as f64,
            300,
            1.1,
        );
        img = crop_bgr(&img, region);
    }

    if let Some(target_h) = height
        && target_h > 0
        && img.height > 0
    {
        let clamped_h = (target_h as usize).min(bgr_frame.height);
        let target_w = ((clamped_h * img.width) / img.height).max(1);
        img = resize(&img, target_w, clamped_h, Interpolation::Area);
    }

    if timestamp && let Some(style) = timestamp_style {
        draw_timestamp(&mut img, frame_time, style);
    }

    encode_bgr_image(&img, ext, quality).ok()
}

pub fn blank_thumbnail_bytes(ext: &str) -> Option<Vec<u8>> {
    let blank = Image::new(175, 175, 3);
    encode_bgr_image(&blank, ext, None).ok()
}

pub fn atomic_write_file(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create directory {}: {e}", parent.display()))?;
    }
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("image");
    let tmp = path.with_file_name(format!(".{name}.{}.tmp", std::process::id()));
    fs::write(&tmp, bytes).map_err(|e| format!("failed to write {}: {e}", tmp.display()))?;
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(format!(
            "failed to rename {} -> {}: {e}",
            tmp.display(),
            path.display()
        ));
    }
    Ok(())
}

/// Render the current YUV I420 frame to BGR with optional debug overlays,
/// matching `CameraState.get_current_frame(draw_options)`.
#[allow(clippy::too_many_arguments)]
pub fn render_current_frame(
    yuv: &[u8],
    cfg: &CameraStateConfig,
    frame_time: f64,
    tracked_objects: &[&TrackedObjectState],
    motion_boxes: &[BoxI],
    regions: &[BoxI],
    draw_options: &DrawOptions,
    autotracked_obj_id: Option<&str>,
) -> Image {
    let w = cfg.width.max(1) as usize;
    let h = cfg.height.max(1) as usize;
    let mut img = if yuv.len() >= w * h * 3 / 2 {
        yuv420_to_rgb(yuv, w, h, ColorOrder::Bgr)
    } else {
        Image::new(w, h, 3)
    };

    if draw_options.mask
        && let Some(mask) = &cfg.motion_mask
    {
        let dense = mask.decode(w * h);
        for (i, &m) in dense.iter().enumerate() {
            if !m {
                let p = i * 3;
                img.data[p] = 0;
                img.data[p + 1] = 0;
                img.data[p + 2] = 0;
            }
        }
    }

    if draw_options.bounding_boxes {
        for obj in tracked_objects {
            if obj.false_positive {
                continue;
            }
            let b = obj.bbox;
            let mut thickness = 2i64;
            let color = if obj.frame_time != frame_time {
                thickness = 1;
                [255, 0, 0]
            } else if obj.is_stationary(cfg) {
                thickness = 1;
                [200, 200, 200]
            } else {
                cfg.color_for(&obj.label)
            };

            if autotracked_obj_id == Some(obj.id.as_str()) {
                thickness = 5;
                if cfg.autotracking.zooming != "disabled" {
                    let zoom_factor = cfg.autotracking.zoom_factor;
                    let target_w = ((w as f64) * zoom_factor) as i64;
                    let target_h = ((h as f64) * zoom_factor) as i64;
                    let cx = (w as i64) / 2;
                    let cy = (h as i64) / 2;
                    draw_rect(
                        &mut img,
                        cx - target_w / 2,
                        cy - target_h / 2,
                        cx + target_w / 2,
                        cy + target_h / 2,
                        [0, 255, 255],
                        2,
                    );
                }
            }

            let display_label = obj
                .sub_label
                .as_ref()
                .map(|(s, _)| s.as_str())
                .filter(|s| s.chars().all(|c| c.is_ascii_graphic() || c == ' '))
                .or_else(|| {
                    obj.recognized_license_plate
                        .as_ref()
                        .map(|(p, _)| p.as_str())
                })
                .unwrap_or(&obj.label);

            draw_box_with_label(
                &mut img,
                b[0],
                b[1],
                b[2],
                b[3],
                display_label,
                &format_snapshot_label(
                    Some(obj.score),
                    Some(obj.area),
                    Some(b),
                    obj.current_estimated_speed,
                ),
                thickness,
                color,
            );

            for attr in &obj.current_attributes {
                let ab = attr.bbox;
                let a_area = (ab[2] - ab[0]) * (ab[3] - ab[1]);
                draw_box_with_label(
                    &mut img,
                    ab[0],
                    ab[1],
                    ab[2],
                    ab[3],
                    &attr.label,
                    &format!("{:.0}% {a_area}", attr.score * 100.0),
                    2,
                    color,
                );
            }
        }
    }

    if draw_options.regions {
        for r in regions {
            draw_rect(&mut img, r[0], r[1], r[2], r[3], [0, 255, 0], 2);
        }
    }

    if draw_options.zones {
        for (name, zone) in &cfg.zones {
            if !zone.enabled {
                continue;
            }
            let occupied = tracked_objects
                .iter()
                .any(|o| !o.false_positive && o.current_zones.iter().any(|z| z == name));
            let thickness = if occupied { 8 } else { 2 };
            draw_polygon(&mut img, &zone.contour, zone.color, thickness);
        }
    }

    if draw_options.motion_boxes {
        for mb in motion_boxes {
            draw_rect(&mut img, mb[0], mb[1], mb[2], mb[3], [0, 0, 255], 2);
        }
    }

    if draw_options.timestamp {
        draw_timestamp(&mut img, frame_time, &cfg.timestamp_style);
    }

    if draw_options.paths {
        for obj in tracked_objects {
            if obj.false_positive || obj.frame_time != frame_time || obj.path_data.is_empty() {
                continue;
            }
            let color = cfg.color_for(&obj.label);
            let pts: Vec<[i64; 2]> = obj
                .path_data
                .iter()
                .map(|(p, _)| {
                    [
                        (p[0] * (w as f64)).round() as i64,
                        (p[1] * (h as f64)).round() as i64,
                    ]
                })
                .collect();
            for p in &pts {
                draw_circle(&mut img, p[0], p[1], 3, color);
            }
            for pair in pts.windows(2) {
                draw_line(
                    &mut img, pair[0][0], pair[0][1], pair[1][0], pair[1][1], color, 2,
                );
            }
            if let Some(last) = pts.last() {
                draw_line(
                    &mut img,
                    last[0],
                    last[1],
                    obj.centroid[0],
                    obj.bbox[3],
                    color,
                    2,
                );
            }
        }
    }

    img
}
