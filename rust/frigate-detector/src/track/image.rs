//! The image operations the tracker used from OpenCV and SciPy, ported so
//! their results match bit for bit (see tests/tracker_parity.rs).

/// An 8 bit image with interleaved channels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub data: Vec<u8>,
}

impl Image {
    pub fn new(width: usize, height: usize, channels: usize) -> Self {
        Self {
            width,
            height,
            channels,
            data: vec![0; width * height * channels],
        }
    }

    pub fn from_data(width: usize, height: usize, channels: usize, data: Vec<u8>) -> Self {
        assert_eq!(data.len(), width * height * channels);
        Self {
            width,
            height,
            channels,
            data,
        }
    }

    pub fn gray(width: usize, height: usize, data: Vec<u8>) -> Self {
        Self::from_data(width, height, 1, data)
    }

    pub fn row(&self, y: usize) -> &[u8] {
        let stride = self.width * self.channels;
        &self.data[y * stride..(y + 1) * stride]
    }

    pub fn at(&self, x: usize, y: usize) -> u8 {
        self.data[y * self.width + x]
    }
}

/// Interpolation of [`resize`], as OpenCV names them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interpolation {
    Nearest,
    Linear,
    Area,
}

const COEF_BITS: i32 = 11;
const COEF_SCALE: f32 = (1 << COEF_BITS) as f32;

/// OpenCV's cvRound for floats: round half to even.
fn round_f32(v: f32) -> i32 {
    v.round_ties_even() as i32
}

fn saturate_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

fn saturate_short(v: f32) -> i32 {
    round_f32(v).clamp(i16::MIN as i32, i16::MAX as i32)
}

/// `cv2.resize` for 8 bit images.
pub fn resize(src: &Image, width: usize, height: usize, mode: Interpolation) -> Image {
    if width == src.width && height == src.height {
        return src.clone();
    }

    let inv_scale_x = width as f64 / src.width as f64;
    let inv_scale_y = height as f64 / src.height as f64;
    let scale_x = 1.0 / inv_scale_x;
    let scale_y = 1.0 / inv_scale_y;
    let iscale_x = scale_x.round() as i64;
    let iscale_y = scale_y.round() as i64;
    let area_fast = (scale_x - iscale_x as f64).abs() < f64::EPSILON
        && (scale_y - iscale_y as f64).abs() < f64::EPSILON;

    match mode {
        Interpolation::Nearest => resize_nearest(src, width, height, inv_scale_x, inv_scale_y),
        // OpenCV takes an exact halving as the (equal) fast area resize
        Interpolation::Linear if area_fast && iscale_x == 2 && iscale_y == 2 => {
            resize_area_fast(src, width, height, 2, 2)
        }
        Interpolation::Area if scale_x >= 1.0 && scale_y >= 1.0 => {
            if area_fast {
                resize_area_fast(src, width, height, iscale_x as usize, iscale_y as usize)
            } else {
                resize_area(src, width, height, scale_x, scale_y)
            }
        }
        _ => resize_linear(
            src,
            width,
            height,
            scale_x,
            scale_y,
            inv_scale_x,
            inv_scale_y,
            mode == Interpolation::Area,
        ),
    }
}

fn resize_nearest(src: &Image, width: usize, height: usize, fx: f64, fy: f64) -> Image {
    let cn = src.channels;
    let mut dst = Image::new(width, height, cn);
    let ifx = 1.0 / fx;
    let ify = 1.0 / fy;
    let xofs: Vec<usize> = (0..width)
        .map(|x| ((x as f64 * ifx).floor() as usize).min(src.width - 1))
        .collect();

    for y in 0..height {
        let sy = ((y as f64 * ify).floor() as usize).min(src.height - 1);
        let srow = src.row(sy);
        let drow = &mut dst.data[y * width * cn..(y + 1) * width * cn];

        for (x, &sx) in xofs.iter().enumerate() {
            drow[x * cn..x * cn + cn].copy_from_slice(&srow[sx * cn..sx * cn + cn]);
        }
    }

    dst
}

fn resize_area_fast(src: &Image, width: usize, height: usize, sx: usize, sy: usize) -> Image {
    let cn = src.channels;
    let mut dst = Image::new(width, height, cn);
    let area = (sx * sy) as f32;
    let scale = 1.0 / area;

    for y in 0..height {
        for x in 0..width {
            for c in 0..cn {
                let mut sum = 0u32;

                for dy in 0..sy {
                    let row = src.row(y * sy + dy);

                    for dx in 0..sx {
                        sum += row[(x * sx + dx) * cn + c] as u32;
                    }
                }

                dst.data[(y * width + x) * cn + c] = if sx == 2 && sy == 2 && cn != 2 {
                    ((sum + 2) >> 2) as u8
                } else {
                    saturate_u8(round_f32(sum as f32 * scale))
                };
            }
        }
    }

    dst
}

struct Decimate {
    di: usize,
    si: usize,
    alpha: f32,
}

fn area_table(ssize: usize, dsize: usize, scale: f64) -> Vec<Decimate> {
    let mut tab = Vec::new();

    for dx in 0..dsize {
        let fsx1 = dx as f64 * scale;
        let fsx2 = fsx1 + scale;
        let cell = scale.min(ssize as f64 - fsx1);
        let mut sx1 = fsx1.ceil() as i64;
        let sx2 = (fsx2.floor() as i64).min(ssize as i64 - 1);
        sx1 = sx1.min(sx2);

        if sx1 as f64 - fsx1 > 1e-3 {
            tab.push(Decimate {
                di: dx,
                si: (sx1 - 1) as usize,
                alpha: ((sx1 as f64 - fsx1) / cell) as f32,
            });
        }

        for sx in sx1..sx2 {
            tab.push(Decimate {
                di: dx,
                si: sx as usize,
                alpha: (1.0 / cell) as f32,
            });
        }

        if fsx2 - sx2 as f64 > 1e-3 {
            tab.push(Decimate {
                di: dx,
                si: sx2 as usize,
                alpha: ((fsx2 - sx2 as f64).min(1.0).min(cell) / cell) as f32,
            });
        }
    }

    tab
}

fn resize_area(src: &Image, width: usize, height: usize, scale_x: f64, scale_y: f64) -> Image {
    let cn = src.channels;
    let mut dst = Image::new(width, height, cn);
    let xtab = area_table(src.width, width, scale_x);
    let ytab = area_table(src.height, height, scale_y);
    let dwidth = width * cn;
    let mut buf = vec![0f32; dwidth];
    let mut sum = vec![0f32; dwidth];
    let mut prev_dy = ytab[0].di;

    for entry in &ytab {
        let beta = entry.alpha;
        let row = src.row(entry.si);
        buf.iter_mut().for_each(|v| *v = 0.0);

        for x in &xtab {
            for c in 0..cn {
                buf[x.di * cn + c] += row[x.si * cn + c] as f32 * x.alpha;
            }
        }

        if entry.di != prev_dy {
            let out = &mut dst.data[prev_dy * dwidth..(prev_dy + 1) * dwidth];

            for i in 0..dwidth {
                out[i] = saturate_u8(round_f32(sum[i]));
                sum[i] = beta * buf[i];
            }

            prev_dy = entry.di;
        } else {
            for i in 0..dwidth {
                sum[i] += beta * buf[i];
            }
        }
    }

    let out = &mut dst.data[prev_dy * dwidth..(prev_dy + 1) * dwidth];

    for i in 0..dwidth {
        out[i] = saturate_u8(round_f32(sum[i]));
    }

    dst
}

/// The source offsets and fixed point weights of one axis.
fn linear_axis(
    dsize: usize,
    ssize: usize,
    scale: f64,
    inv_scale: f64,
    area_mode: bool,
    clamp: bool,
) -> (Vec<i64>, Vec<[i32; 2]>, usize) {
    let mut ofs = Vec::with_capacity(dsize);
    let mut alpha = Vec::with_capacity(dsize);
    let mut max = dsize;

    for d in 0..dsize {
        let (mut s, mut f);

        if area_mode {
            s = (d as f64 * scale).floor() as i64;
            f = ((d + 1) as f64 - (s + 1) as f64 * inv_scale) as f32;
            f = if f <= 0.0 { 0.0 } else { f - f.floor() };
        } else {
            f = ((d as f64 + 0.5) * scale - 0.5) as f32;
            s = f.floor() as i64;
            f -= s as f32;
        }

        if clamp {
            if s < 0 {
                f = 0.0;
                s = 0;
            }

            if s + 1 >= ssize as i64 {
                max = max.min(d);

                if s >= ssize as i64 - 1 {
                    f = 0.0;
                    s = ssize as i64 - 1;
                }
            }
        }

        ofs.push(s);
        alpha.push([
            saturate_short((1.0 - f) * COEF_SCALE),
            saturate_short(f * COEF_SCALE),
        ]);
    }

    (ofs, alpha, max)
}

#[allow(clippy::too_many_arguments)]
fn resize_linear(
    src: &Image,
    width: usize,
    height: usize,
    scale_x: f64,
    scale_y: f64,
    inv_scale_x: f64,
    inv_scale_y: f64,
    area_mode: bool,
) -> Image {
    let cn = src.channels;
    let mut dst = Image::new(width, height, cn);
    let (xofs, xalpha, xmax) = linear_axis(width, src.width, scale_x, inv_scale_x, area_mode, true);
    let (yofs, yalpha, _) = linear_axis(height, src.height, scale_y, inv_scale_y, area_mode, false);
    let clip = |v: i64, n: usize| -> usize { v.clamp(0, n as i64 - 1) as usize };

    let hresize = |row: &[u8]| -> Vec<i32> {
        let mut out = vec![0i32; width * cn];

        for dx in 0..width {
            let sx = xofs[dx] as usize;

            for c in 0..cn {
                out[dx * cn + c] = if dx < xmax {
                    row[sx * cn + c] as i32 * xalpha[dx][0]
                        + row[(sx + 1) * cn + c] as i32 * xalpha[dx][1]
                } else {
                    row[sx * cn + c] as i32 * (1 << COEF_BITS)
                };
            }
        }

        out
    };

    let mut cache: Vec<Option<Vec<i32>>> = vec![None; src.height];

    for dy in 0..height {
        let s0 = clip(yofs[dy], src.height);
        let s1 = clip(yofs[dy] + 1, src.height);

        for s in [s0, s1] {
            if cache[s].is_none() {
                cache[s] = Some(hresize(src.row(s)));
            }
        }

        let r0 = cache[s0].as_ref().expect("filled above");
        let r1 = cache[s1].as_ref().expect("filled above");
        let [b0, b1] = yalpha[dy];
        let out = &mut dst.data[dy * width * cn..(dy + 1) * width * cn];

        for i in 0..width * cn {
            let v = ((b0 * (r0[i] >> 4)) >> 16) + ((b1 * (r1[i] >> 4)) >> 16) + 2;
            out[i] = (v >> 2) as u8;
        }
    }

    dst
}

/// SciPy's `gaussian_filter` on an 8 bit image: a separable kernel of
/// `radius` taps either side (by default 4 sigma), reflected at the edges,
/// with each pass truncated back to 8 bits.
pub fn gaussian_filter(src: &Image, sigma: f64, radius: Option<usize>) -> Image {
    let radius = radius.unwrap_or((4.0 * sigma + 0.5) as usize);
    let sigma2 = sigma * sigma;
    let mut weights: Vec<f64> = (-(radius as i64)..=radius as i64)
        .map(|x| (-0.5 / sigma2 * (x * x) as f64).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    weights.iter_mut().for_each(|w| *w /= total);

    let data = pass_ordered(&src.data, src.width, src.height, &weights, radius, true);
    let data = pass_ordered(&data, src.width, src.height, &weights, radius, false);
    Image::gray(src.width, src.height, data)
}

/// One pass of [`gaussian_filter`]: along columns first, then rows, the way
/// SciPy walks the axes. Symmetric taps are summed from the outside in.
fn pass_ordered(
    data: &[u8],
    width: usize,
    height: usize,
    weights: &[f64],
    radius: usize,
    vertical: bool,
) -> Vec<u8> {
    let (len, count, stride, step) = if vertical {
        (height, width, 1, width)
    } else {
        (width, height, width, 1)
    };
    let mut out = vec![0u8; data.len()];
    let mut line = vec![0f64; len];
    let reflect = |i: i64| -> usize {
        let m = 2 * len as i64;
        let j = i.rem_euclid(m);
        (if j >= len as i64 { m - 1 - j } else { j }) as usize
    };

    for n in 0..count {
        let base = n * stride;

        for (i, v) in line.iter_mut().enumerate() {
            *v = data[base + i * step] as f64;
        }

        for i in 0..len {
            let mut acc = line[i] * weights[radius];

            for j in (1..=radius).rev() {
                let a = line[reflect(i as i64 - j as i64)];
                let b = line[reflect(i as i64 + j as i64)];
                acc += (a + b) * weights[radius - j];
            }

            out[base + i * step] = acc as u8;
        }
    }

    out
}

/// `cv2.dilate` with a 3x3 rectangle, once.
pub fn dilate3(src: &Image) -> Image {
    let (w, h) = (src.width, src.height);
    let mut out = vec![0u8; w * h];

    for y in 0..h {
        for x in 0..w {
            let mut m = 0u8;

            for yy in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for xx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    m = m.max(src.data[yy * w + xx]);
                }
            }

            out[y * w + x] = m;
        }
    }

    Image::gray(w, h, out)
}

/// Pixel order of [`yuv420_to_rgb`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorOrder {
    Rgb,
    Bgr,
}

const CY: i32 = 1220542;
const CUB: i32 = 2116026;
const CUG: i32 = -409993;
const CVG: i32 = -852492;
const CVR: i32 = 1673527;
const SHIFT: i32 = 20;

/// `cv2.cvtColor` from I420 (a `width` x `height * 3 / 2` buffer) to RGB or
/// BGR, with OpenCV's fixed point BT.601 coefficients.
pub fn yuv420_to_rgb(i420: &[u8], width: usize, height: usize, order: ColorOrder) -> Image {
    let mut out = Image::new(width, height, 3);
    let u_plane = &i420[width * height..];
    let v_plane = &i420[width * height + (width / 2) * (height / 2)..];

    for y in 0..height {
        for x in 0..width {
            let uv = (y / 2) * (width / 2) + x / 2;
            let u = u_plane[uv] as i32 - 128;
            let v = v_plane[uv] as i32 - 128;
            let ruv = (1 << (SHIFT - 1)) + CVR * v;
            let guv = (1 << (SHIFT - 1)) + CVG * v + CUG * u;
            let buv = (1 << (SHIFT - 1)) + CUB * u;
            let yy = (i420[y * width + x] as i32 - 16).max(0) * CY;
            let r = saturate_u8((yy + ruv) >> SHIFT);
            let g = saturate_u8((yy + guv) >> SHIFT);
            let b = saturate_u8((yy + buv) >> SHIFT);
            let px = &mut out.data[(y * width + x) * 3..(y * width + x) * 3 + 3];

            match order {
                ColorOrder::Rgb => px.copy_from_slice(&[r, g, b]),
                ColorOrder::Bgr => px.copy_from_slice(&[b, g, r]),
            }
        }
    }

    out
}
