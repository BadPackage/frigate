//! The model input of a region: cropped from the I420 frame, converted to the
//! model's pixel format and resized, as `create_tensor_input` built it.

use super::BoxI;
use super::image::{ColorOrder, Image, Interpolation, resize, yuv420_to_rgb};

/// The pixel format a model takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelFormat {
    Rgb,
    Bgr,
    Yuv,
}

impl PixelFormat {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "rgb" => Some(Self::Rgb),
            "bgr" => Some(Self::Bgr),
            "yuv" => Some(Self::Yuv),
            _ => None,
        }
    }
}

/// Python's `//` for a positive divisor.
fn floordiv(a: i64, b: i64) -> i64 {
    a.div_euclid(b)
}

/// A Python slice bound of a sequence of `len` items.
fn slice_bound(v: i64, len: usize) -> usize {
    let len = len as i64;

    if v < 0 {
        (v + len).max(0) as usize
    } else {
        v.min(len) as usize
    }
}

/// `start:stop` of `len` items, as Python resolves it.
fn slice(start: i64, stop: i64, len: usize) -> (usize, usize) {
    let a = slice_bound(start, len);
    let b = slice_bound(stop, len);
    (a, b.max(a))
}

/// A row major 8 bit array.
struct Plane<'a> {
    data: &'a [u8],
    rows: usize,
    cols: usize,
}

/// `dst[dr0:dr1, dc0:dc1] = src[sr0:sr1, sc0:sc1]` with NumPy's slicing and
/// broadcasting. Errors where NumPy would raise.
#[allow(clippy::too_many_arguments)]
fn assign(
    dst: &mut [u8],
    dst_rows: usize,
    dst_cols: usize,
    rows: (i64, i64),
    cols: (i64, i64),
    src: &Plane,
    src_rows: (i64, i64),
    src_cols: (i64, i64),
) -> Result<(), String> {
    let (dr0, dr1) = slice(rows.0, rows.1, dst_rows);
    let (dc0, dc1) = slice(cols.0, cols.1, dst_cols);
    let (sr0, sr1) = slice(src_rows.0, src_rows.1, src.rows);
    let (sc0, sc1) = slice(src_cols.0, src_cols.1, src.cols);
    let (dh, dw) = (dr1 - dr0, dc1 - dc0);
    let (sh, sw) = (sr1 - sr0, sc1 - sc0);

    if (sh != dh && sh != 1) || (sw != dw && sw != 1) {
        return Err(format!(
            "could not broadcast input array from shape ({sh},{sw}) into shape ({dh},{dw})"
        ));
    }

    for r in 0..dh {
        let sr = sr0 + if sh == 1 { 0 } else { r };

        for c in 0..dw {
            let sc = sc0 + if sw == 1 { 0 } else { c };
            dst[(dr0 + r) * dst_cols + dc0 + c] = src.data[sr * src.cols + sc];
        }
    }

    Ok(())
}

/// `yuv_crop_and_resize`: the region of an I420 frame as an I420 picture of
/// `size` x `size`, black where the region leaves the frame.
pub fn yuv_crop(
    frame: &[u8],
    width: usize,
    height: usize,
    region: BoxI,
) -> Result<(Vec<u8>, usize), String> {
    let frame_rows = height * 3 / 2;
    let src = Plane {
        data: &frame[..frame_rows * width],
        rows: frame_rows,
        cols: width,
    };
    let (w, h) = (width as i64, (frame_rows / 3 * 2) as i64);

    let c = [
        region[0].max(0),
        region[1].max(0),
        region[2].min(w),
        region[3].min(h),
    ];
    let uv_width = floordiv(w, 2);
    let uv_height = floordiv(h, 4);
    let uv_x = floordiv(c[0], 2);
    let uv_y = floordiv(c[1], 4);
    let uv_crop_width = floordiv(c[2] - c[0], 2);
    let uv_crop_height = floordiv(c[3] - c[1], 4);
    let y = [
        c[0],
        c[1],
        c[0] + uv_crop_width * 2,
        c[1] + uv_crop_height * 4,
    ];
    let u1 = [
        uv_x,
        h + uv_y,
        uv_x + uv_crop_width,
        h + uv_y + uv_crop_height,
    ];
    let u2 = [
        uv_width + uv_x,
        h + uv_y,
        uv_width + uv_x + uv_crop_width,
        h + uv_y + uv_crop_height,
    ];
    let v1 = [
        uv_x,
        h + uv_height + uv_y,
        uv_x + uv_crop_width,
        h + uv_height + uv_y + uv_crop_height,
    ];
    let v2 = [
        uv_width + uv_x,
        h + uv_height + uv_y,
        uv_width + uv_x + uv_crop_width,
        h + uv_height + uv_y + uv_crop_height,
    ];

    let y_off_x = region[0].min(0).abs();
    let y_off_y = region[1].min(0).abs();
    let uv_off_x = floordiv(y_off_x, 2);
    let uv_off_y = floordiv(y_off_y, 4);

    let size = floordiv(region[3] - region[1], 4) * 4;

    if size <= 0 {
        return Err(format!("region {region:?} is empty"));
    }

    let rows = (size + floordiv(size, 2)) as usize;
    let cols = size as usize;
    let mut out = vec![128u8; rows * cols];
    out[..cols * cols].fill(16);

    assign(
        &mut out,
        rows,
        cols,
        (y_off_y, y_off_y + y[3] - y[1]),
        (y_off_x, y_off_x + y[2] - y[0]),
        &src,
        (y[1], y[3]),
        (y[0], y[2]),
    )?;

    let ch = u1[3] - u1[1];
    let cw = u1[2] - u1[0];
    let half = floordiv(size, 2);
    let quarter = floordiv(size, 4);

    for (part, top, left) in [
        (u1, size, 0),
        (u2, size, half),
        (v1, size + quarter, 0),
        (v2, size + quarter, half),
    ] {
        assign(
            &mut out,
            rows,
            cols,
            (top + uv_off_y, top + uv_off_y + ch),
            (left + uv_off_x, left + uv_off_x + cw),
            &src,
            (part[1], part[3]),
            (part[0], part[2]),
        )?;
    }

    Ok((out, cols))
}

/// `yuv_to_3_channel_yuv`: an I420 picture as interleaved Y, U and V.
fn yuv_to_3_channel(i420: &[u8], size: usize) -> Image {
    let mut out = Image::new(size, size, 3);
    let y_count = size * size;
    let uv_count = y_count / 4;

    for r in 0..size {
        for c in 0..size {
            let uv = (r / 2) * (size / 2) + c / 2;
            let px = (r * size + c) * 3;
            out.data[px] = i420[r * size + c];
            out.data[px + 1] = i420[y_count + uv];
            out.data[px + 2] = i420[y_count + uv_count + uv];
        }
    }

    out
}

/// `create_tensor_input`: the NHWC bytes of a region at the model's size.
pub fn tensor_input(
    frame: &[u8],
    width: usize,
    height: usize,
    region: BoxI,
    model_width: usize,
    model_height: usize,
    format: PixelFormat,
) -> Result<Vec<u8>, String> {
    let (i420, size) = yuv_crop(frame, width, height, region)?;
    let cropped = match format {
        PixelFormat::Rgb => yuv420_to_rgb(&i420, size, size, ColorOrder::Rgb),
        PixelFormat::Bgr => yuv420_to_rgb(&i420, size, size, ColorOrder::Bgr),
        PixelFormat::Yuv => yuv_to_3_channel(&i420, size),
    };

    if cropped.width == model_width && cropped.height == model_height {
        return Ok(cropped.data);
    }

    Ok(resize(&cropped, model_width, model_height, Interpolation::Linear).data)
}
