//! Video encoding and scaling for the outputs: libavcodec encoders fed I420
//! pictures (MPEG-1 for JSMpeg, WebP for preview frames, H.264 for preview
//! movies and the Birdseye restream), the WebP decoder that reads preview
//! frames back, and an I420 scaler that can draw into part of a picture.

use std::ffi::CStr;
use std::ptr;

use ff::{AVCodecID, AVPixelFormat};
use ffmpeg_sys_next as ff;

use crate::av::{check, i420_size, pixel_format};

pub struct EncoderSettings<'a> {
    pub name: &'a CStr,
    pub width: u32,
    pub height: u32,
    /// Picture times are counted in 1/`rate` seconds.
    pub rate: i32,
    /// The nominal frame rate for rate control, if pictures don't come at
    /// one per `rate` tick.
    pub fps: Option<i32>,
    /// Distance between key frames.
    pub gop: i32,
    pub bit_rate: i64,
    /// A fixed quantizer, as ffmpeg's `-q`.
    pub qscale: Option<i32>,
    pub qmax: Option<i32>,
    /// Parameter sets in the extradata rather than in each key frame.
    pub global_header: bool,
    pub options: &'a [(&'a CStr, &'a CStr)],
}

pub struct Packet {
    pub pts: i64,
    pub dts: i64,
    pub key: bool,
    pub data: Vec<u8>,
}

pub struct VideoEncoder {
    ctx: *mut ff::AVCodecContext,
    frame: *mut ff::AVFrame,
    packet: *mut ff::AVPacket,
    width: u32,
    height: u32,
}

// SAFETY: used from one thread at a time
unsafe impl Send for VideoEncoder {}

impl VideoEncoder {
    pub fn open(settings: &EncoderSettings) -> Result<Self, String> {
        if i420_size(settings.width, settings.height).is_none() {
            return Err(format!(
                "can't encode {}x{}: both sides must be even",
                settings.width, settings.height
            ));
        }

        // SAFETY: pointers are checked and freed in Drop
        unsafe {
            let codec = ff::avcodec_find_encoder_by_name(settings.name.as_ptr());

            if codec.is_null() {
                return Err(format!(
                    "FFmpeg has no {} encoder",
                    settings.name.to_string_lossy()
                ));
            }

            let ctx = ff::avcodec_alloc_context3(codec);
            let this = Self {
                ctx,
                frame: ff::av_frame_alloc(),
                packet: ff::av_packet_alloc(),
                width: settings.width,
                height: settings.height,
            };

            if ctx.is_null() || this.frame.is_null() || this.packet.is_null() {
                return Err("out of memory".into());
            }

            (*ctx).width = settings.width as i32;
            (*ctx).height = settings.height as i32;
            (*ctx).pix_fmt = AVPixelFormat::AV_PIX_FMT_YUV420P;
            (*ctx).time_base = ff::AVRational {
                num: 1,
                den: settings.rate,
            };
            if let Some(fps) = settings.fps {
                (*ctx).framerate = ff::AVRational { num: fps, den: 1 };
            }

            (*ctx).gop_size = settings.gop;
            (*ctx).max_b_frames = 0;
            (*ctx).thread_count = 1;

            if settings.bit_rate > 0 {
                (*ctx).bit_rate = settings.bit_rate;
            }

            if let Some(q) = settings.qscale {
                (*ctx).flags |= ff::AV_CODEC_FLAG_QSCALE as i32;
                (*ctx).global_quality = q * ff::FF_QP2LAMBDA;
            }

            if let Some(qmax) = settings.qmax {
                (*ctx).qmax = qmax;
            }

            if settings.global_header {
                (*ctx).flags |= ff::AV_CODEC_FLAG_GLOBAL_HEADER as i32;
            }

            for (key, value) in settings.options {
                ff::av_opt_set((*ctx).priv_data, key.as_ptr(), value.as_ptr(), 0);
            }

            check(
                ff::avcodec_open2(ctx, codec, ptr::null_mut()),
                "can't open the encoder",
            )?;

            (*this.frame).format = AVPixelFormat::AV_PIX_FMT_YUV420P as i32;
            (*this.frame).width = settings.width as i32;
            (*this.frame).height = settings.height as i32;
            check(
                ff::av_frame_get_buffer(this.frame, 0),
                "can't allocate a picture",
            )?;
            Ok(this)
        }
    }

    pub fn extradata(&self) -> Vec<u8> {
        // SAFETY: the context is open, and extradata_size bytes are valid
        unsafe {
            if (*self.ctx).extradata.is_null() {
                return Vec::new();
            }
            std::slice::from_raw_parts((*self.ctx).extradata, (*self.ctx).extradata_size as usize)
                .to_vec()
        }
    }

    /// Encodes an I420 picture of the encoder's size at `pts`.
    pub fn encode(&mut self, i420: &[u8], pts: i64) -> Result<Vec<Packet>, String> {
        let (w, h) = (self.width as usize, self.height as usize);

        if i420.len() < w * h * 3 / 2 {
            return Err("the picture is too small".into());
        }

        // SAFETY: the frame was allocated for the encoder's size and format,
        // made writable before the planes are filled within their linesizes
        unsafe {
            check(
                ff::av_frame_make_writable(self.frame),
                "can't write the picture",
            )?;
            let planes = [
                (0, w, h),
                (w * h, w / 2, h / 2),
                (w * h * 5 / 4, w / 2, h / 2),
            ];

            for (i, (start, pw, ph)) in planes.into_iter().enumerate() {
                let stride = (*self.frame).linesize[i] as usize;
                let dst = (*self.frame).data[i];

                for row in 0..ph {
                    ptr::copy_nonoverlapping(
                        i420.as_ptr().add(start + row * pw),
                        dst.add(row * stride),
                        pw,
                    );
                }
            }

            (*self.frame).pts = pts;
            check(
                ff::avcodec_send_frame(self.ctx, self.frame),
                "encoding failed",
            )?;
        }

        self.receive()
    }

    /// Drains the encoder at the end of a movie.
    pub fn flush(&mut self) -> Result<Vec<Packet>, String> {
        // SAFETY: a null frame starts draining
        unsafe {
            check(
                ff::avcodec_send_frame(self.ctx, ptr::null()),
                "flushing failed",
            )?;
        }
        self.receive()
    }

    fn receive(&mut self) -> Result<Vec<Packet>, String> {
        let mut packets = Vec::new();

        loop {
            // SAFETY: the packet is owned and unreferenced after each copy
            unsafe {
                let code = ff::avcodec_receive_packet(self.ctx, self.packet);

                if code == ff::AVERROR(libc::EAGAIN) || code == ff::AVERROR_EOF {
                    break;
                }

                check(code, "encoding failed")?;
                let packet = &*self.packet;
                packets.push(Packet {
                    pts: packet.pts,
                    dts: packet.dts,
                    key: packet.flags & ff::AV_PKT_FLAG_KEY != 0,
                    data: std::slice::from_raw_parts(packet.data, packet.size as usize).to_vec(),
                });
                ff::av_packet_unref(self.packet);
            }
        }

        Ok(packets)
    }
}

impl Drop for VideoEncoder {
    fn drop(&mut self) {
        // SAFETY: each pointer is freed once; the free functions take null
        unsafe {
            ff::av_packet_free(&mut self.packet);
            ff::av_frame_free(&mut self.frame);
            ff::avcodec_free_context(&mut self.ctx);
        }
    }
}

/// Scales I420 pictures, optionally into a rectangle of a larger I420
/// picture (Birdseye's canvas).
pub struct I420Scaler {
    ctx: *mut ff::SwsContext,
    flags: i32,
}

// SAFETY: used from one thread at a time
unsafe impl Send for I420Scaler {}

pub struct Rect {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

impl I420Scaler {
    pub fn bilinear() -> Self {
        Self {
            ctx: ptr::null_mut(),
            flags: ff::SwsFlags::SWS_BILINEAR as i32,
        }
    }

    /// Averaging, as OpenCV's INTER_AREA, for large reductions.
    pub fn area() -> Self {
        Self {
            ctx: ptr::null_mut(),
            flags: ff::SwsFlags::SWS_AREA as i32,
        }
    }

    /// Scales `src` (`sw`x`sh`) into `to` of `dst`, a picture `dw` wide. The
    /// rectangle is moved and shrunk to even values, as I420 needs.
    pub fn scale(
        &mut self,
        src: &[u8],
        sw: usize,
        sh: usize,
        dst: &mut [u8],
        dw: usize,
        to: &Rect,
    ) -> Result<(), String> {
        let dh = dst.len() * 2 / 3 / dw.max(1);
        let (x, y) = (to.x & !1, to.y & !1);
        let width = to.width.min(dw.saturating_sub(x)) & !1;
        let height = to.height.min(dh.saturating_sub(y)) & !1;

        if width == 0 || height == 0 || src.len() < sw * sh * 3 / 2 || dst.len() < dw * dh * 3 / 2 {
            return Ok(());
        }

        // SAFETY: the planes and strides describe `src` and the rectangle of
        // `dst`, both checked above to hold them
        unsafe {
            self.ctx = ff::sws_getCachedContext(
                self.ctx,
                sw as i32,
                sh as i32,
                AVPixelFormat::AV_PIX_FMT_YUV420P,
                width as i32,
                height as i32,
                AVPixelFormat::AV_PIX_FMT_YUV420P,
                self.flags,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null(),
            );

            if self.ctx.is_null() {
                return Err("can't scale the picture".into());
            }

            let s = src.as_ptr();
            let src_planes = [s, s.add(sw * sh), s.add(sw * sh * 5 / 4), ptr::null()];
            let src_strides = [sw as i32, (sw / 2) as i32, (sw / 2) as i32, 0];
            let d = dst.as_mut_ptr();
            let u = d.add(dw * dh);
            let v = u.add(dw * dh / 4);
            let dst_planes = [
                d.add(y * dw + x),
                u.add(y / 2 * dw / 2 + x / 2),
                v.add(y / 2 * dw / 2 + x / 2),
                ptr::null_mut(),
            ];
            let dst_strides = [dw as i32, (dw / 2) as i32, (dw / 2) as i32, 0];
            check(
                ff::sws_scale(
                    self.ctx,
                    src_planes.as_ptr(),
                    src_strides.as_ptr(),
                    0,
                    sh as i32,
                    dst_planes.as_ptr(),
                    dst_strides.as_ptr(),
                ),
                "scaling failed",
            )?;
        }

        Ok(())
    }
}

impl Drop for I420Scaler {
    fn drop(&mut self) {
        // SAFETY: freed once; null is allowed
        unsafe { ff::sws_freeContext(self.ctx) }
    }
}

/// A blank I420 picture: black, or the given luma.
pub fn blank_i420(width: usize, height: usize, luma: u8) -> Vec<u8> {
    let mut out = vec![128u8; width * height * 3 / 2];
    out[..width * height].fill(luma);
    out
}

/// Decodes a WebP image into I420 at its own size, as (width, height,
/// pixels). Odd sides are cut to even.
pub fn decode_webp(data: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    decode_image(
        AVCodecID::AV_CODEC_ID_WEBP,
        data,
        AVPixelFormat::AV_PIX_FMT_YUV420P,
    )
    .map(|(w, h, _, pixels)| (w, h, pixels))
}

/// The luma of a logo PNG: its alpha channel if it has one, else its grey.
pub fn decode_logo(data: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    let (w, h, alpha, rgba) = decode_image(
        AVCodecID::AV_CODEC_ID_PNG,
        data,
        AVPixelFormat::AV_PIX_FMT_RGBA,
    )?;

    if alpha {
        return Ok((w, h, rgba.as_chunks::<4>().0.iter().map(|p| p[3]).collect()));
    }

    decode_image(
        AVCodecID::AV_CODEC_ID_PNG,
        data,
        AVPixelFormat::AV_PIX_FMT_GRAY8,
    )
    .map(|(w, h, _, grey)| (w, h, grey))
}

/// Decodes one image and converts it to `target` (I420, grey or RGBA) at
/// its own size, cut to even sides. Also says whether it had alpha.
fn decode_image(
    codec_id: AVCodecID,
    data: &[u8],
    target: AVPixelFormat,
) -> Result<(usize, usize, bool, Vec<u8>), String> {
    // SAFETY: pointers are checked and freed before returning; the packet
    // holds a copy of `data`
    unsafe {
        let codec = ff::avcodec_find_decoder(codec_id);

        if codec.is_null() {
            return Err("FFmpeg can't decode this image".into());
        }

        let mut ctx = ff::avcodec_alloc_context3(codec);
        let mut frame = ff::av_frame_alloc();
        let mut packet = ff::av_packet_alloc();
        let mut scaler: *mut ff::SwsContext = ptr::null_mut();

        let result = (|| -> Result<(usize, usize, bool, Vec<u8>), String> {
            if ctx.is_null() || frame.is_null() || packet.is_null() {
                return Err("out of memory".into());
            }

            check(
                ff::avcodec_open2(ctx, codec, ptr::null_mut()),
                "can't open the image decoder",
            )?;
            check(
                ff::av_new_packet(packet, data.len() as i32),
                "out of memory",
            )?;
            ptr::copy_nonoverlapping(data.as_ptr(), (*packet).data, data.len());
            check(
                ff::avcodec_send_packet(ctx, packet),
                "can't decode the image",
            )?;
            check(
                ff::avcodec_receive_frame(ctx, frame),
                "can't decode the image",
            )?;

            let (w, h) = (
                ((*frame).width & !1) as usize,
                ((*frame).height & !1) as usize,
            );
            let format =
                pixel_format((*frame).format).ok_or("the image has an unknown pixel format")?;
            let descriptor = ff::av_pix_fmt_desc_get(format);
            let alpha = !descriptor.is_null()
                && (*descriptor).flags & ff::AV_PIX_FMT_FLAG_ALPHA as u64 != 0;

            if w == 0 || h == 0 {
                return Err("the image is empty".into());
            }

            scaler = ff::sws_getContext(
                w as i32,
                h as i32,
                format,
                w as i32,
                h as i32,
                target,
                ff::SwsFlags::SWS_BILINEAR as i32,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null(),
            );

            if scaler.is_null() {
                return Err("can't convert the image".into());
            }

            let (size, strides, offsets) = match target {
                AVPixelFormat::AV_PIX_FMT_RGBA => (w * h * 4, [w * 4, 0, 0], [0, 0, 0]),
                AVPixelFormat::AV_PIX_FMT_GRAY8 => (w * h, [w, 0, 0], [0, 0, 0]),
                _ => (w * h * 3 / 2, [w, w / 2, w / 2], [0, w * h, w * h * 5 / 4]),
            };
            let mut out = vec![0u8; size];
            let base = out.as_mut_ptr();
            let mut planes = [ptr::null_mut(); 4];
            let mut line = [0i32; 4];

            for i in 0..3 {
                if strides[i] > 0 {
                    planes[i] = base.add(offsets[i]);
                    line[i] = strides[i] as i32;
                }
            }

            check(
                ff::sws_scale(
                    scaler,
                    (*frame).data.as_ptr() as *const *const u8,
                    (*frame).linesize.as_ptr(),
                    0,
                    h as i32,
                    planes.as_ptr(),
                    line.as_ptr(),
                ),
                "can't convert the image",
            )?;
            Ok((w, h, alpha, out))
        })();

        ff::sws_freeContext(scaler);
        ff::av_packet_free(&mut packet);
        ff::av_frame_free(&mut frame);
        ff::avcodec_free_context(&mut ctx);
        result
    }
}

/// Splits Annex B data at its start codes into NAL units.
pub fn annex_b_units(data: &[u8]) -> Vec<&[u8]> {
    let mut units = Vec::new();
    let mut i = 0;
    let mut start: Option<usize> = None;

    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            if let Some(s) = start {
                let mut end = i;
                while end > s && data[end - 1] == 0 {
                    end -= 1;
                }
                units.push(&data[s..end]);
            }
            i += 3;
            start = Some(i);
        } else {
            i += 1;
        }
    }

    if let Some(s) = start
        && s < data.len()
    {
        units.push(&data[s..]);
    }

    units
}

/// Annex B to the 4-byte length prefixed units the hub and MP4 carry.
pub fn length_prefixed(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + 16);

    for unit in annex_b_units(data) {
        out.extend_from_slice(&(unit.len() as u32).to_be_bytes());
        out.extend_from_slice(unit);
    }

    out
}

/// An H.264 track from the parameter sets in Annex B extradata.
pub fn h264_track(extradata: &[u8]) -> Result<crate::media::Track, String> {
    use base64::Engine as _;

    let units = annex_b_units(extradata);
    let find = |kind: u8| {
        units
            .iter()
            .find(|u| u.first().is_some_and(|b| b & 0x1f == kind))
            .ok_or("the encoder gave no parameter sets")
    };
    let b64 = base64::engine::general_purpose::STANDARD;
    let fmtp = format!(
        "packetization-mode=1;sprop-parameter-sets={},{}",
        b64.encode(find(7)?),
        b64.encode(find(8)?)
    );
    let depacketizer = retina::codec::Depacketizer::new("video", "h264", 90000, None, Some(&fmtp))
        .map_err(|e| format!("bad parameter sets: {e}"))?;

    match depacketizer.parameters() {
        Some(retina::codec::ParametersRef::Video(video)) => Ok(crate::media::Track {
            codec: crate::media::Codec::H264,
            clock_rate: 90000,
            channels: 0,
            video: Some(video.clone()),
            audio: None,
        }),
        _ => Err("bad parameter sets".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn annex_b_splits_at_three_and_four_byte_start_codes() {
        let data = [
            0, 0, 0, 1, 0x67, 1, 2, 0, 0, 1, 0x68, 3, 0, 0, 0, 1, 0x65, 4,
        ];
        let units = annex_b_units(&data);
        assert_eq!(
            units,
            vec![&[0x67, 1, 2][..], &[0x68, 3][..], &[0x65, 4][..]]
        );
        assert_eq!(&length_prefixed(&data)[..7], &[0, 0, 0, 3, 0x67, 1, 2]);
    }

    #[test]
    fn webp_frames_round_trip_through_the_encoder() {
        let (w, h) = (64, 36);
        let mut picture = blank_i420(w, h, 200);
        picture[..w].fill(20);
        let mut encoder = VideoEncoder::open(&EncoderSettings {
            name: c"libwebp",
            width: w as u32,
            height: h as u32,
            rate: 1,
            fps: None,
            gop: 1,
            bit_rate: 0,
            qscale: None,
            qmax: None,
            global_header: false,
            options: &[(c"quality", c"80")],
        })
        .unwrap();
        let packets = encoder.encode(&picture, 0).unwrap();
        let webp = &packets[0].data;
        assert_eq!(&webp[0..4], b"RIFF");
        assert_eq!(&webp[8..12], b"WEBP");

        let (dw, dh, decoded) = decode_webp(webp).unwrap();
        assert_eq!((dw, dh), (w, h));
        assert!((decoded[w * 10] as i32 - 200).abs() < 10);
    }

    #[test]
    fn scaling_into_a_rectangle_leaves_the_rest() {
        let src = blank_i420(8, 8, 235);
        let mut dst = blank_i420(16, 16, 16);
        I420Scaler::bilinear()
            .scale(
                &src,
                8,
                8,
                &mut dst,
                16,
                &Rect {
                    x: 8,
                    y: 8,
                    width: 8,
                    height: 8,
                },
            )
            .unwrap();
        assert_eq!(dst[0], 16);
        assert_eq!(dst[15 * 16 + 15], 235);
        assert_eq!(dst[8 * 16 + 7], 16);
    }
}
