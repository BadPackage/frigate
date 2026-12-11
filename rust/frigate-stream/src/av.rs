//! A small, safe surface over the FFmpeg libraries the image ships: video and
//! audio decoding (with CUDA or VAAPI for video), scaling, resampling and
//! audio encoding.

use std::ffi::{CStr, CString};
use std::ptr;

use ff::{AVCodecID, AVHWDeviceType, AVPixelFormat, AVSampleFormat};
use ffmpeg_sys_next as ff;

use crate::config::Hwaccel;
use crate::media::Codec;

fn error_text(code: i32) -> String {
    let mut buf = [0 as libc::c_char; 128];
    // SAFETY: the buffer is large enough and NUL terminated by av_strerror
    unsafe {
        ff::av_strerror(code, buf.as_mut_ptr(), buf.len());
        CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned()
    }
}

fn check(code: i32, what: &str) -> Result<i32, String> {
    if code < 0 {
        Err(format!("{what}: {}", error_text(code)))
    } else {
        Ok(code)
    }
}

/// The pixel format of a decoded frame, if these bindings know it. The
/// bindings are Rust enums, so a value outside them (a format added by a
/// newer libavutil than the headers they came from) must not be transmuted.
fn pixel_format(value: i32) -> Option<AVPixelFormat> {
    // SAFETY: AVPixelFormat is a gapless i32 enum from AV_PIX_FMT_NONE (-1)
    // up to AV_PIX_FMT_NB, so every value in that range is a variant
    (AVPixelFormat::AV_PIX_FMT_NONE as i32..AVPixelFormat::AV_PIX_FMT_NB as i32)
        .contains(&value)
        .then(|| unsafe { std::mem::transmute::<i32, AVPixelFormat>(value) })
}

/// The sample format of a decoded frame, if these bindings know it.
fn sample_format(value: i32) -> Option<AVSampleFormat> {
    // SAFETY: AVSampleFormat is a gapless i32 enum from AV_SAMPLE_FMT_NONE
    // (-1) up to AV_SAMPLE_FMT_NB, so every value in that range is a variant
    (AVSampleFormat::AV_SAMPLE_FMT_NONE as i32..AVSampleFormat::AV_SAMPLE_FMT_NB as i32)
        .contains(&value)
        .then(|| unsafe { std::mem::transmute::<i32, AVSampleFormat>(value) })
}

fn codec_id(codec: Codec) -> AVCodecID {
    match codec {
        Codec::H264 => AVCodecID::AV_CODEC_ID_H264,
        Codec::H265 => AVCodecID::AV_CODEC_ID_HEVC,
        Codec::Aac => AVCodecID::AV_CODEC_ID_AAC,
        Codec::Opus => AVCodecID::AV_CODEC_ID_OPUS,
        Codec::Pcma => AVCodecID::AV_CODEC_ID_PCM_ALAW,
        Codec::Pcmu => AVCodecID::AV_CODEC_ID_PCM_MULAW,
    }
}

/// Picks the hardware format libavcodec offered, so frames stay on the GPU
/// until they are downloaded.
unsafe extern "C" fn get_hw_format(
    ctx: *mut ff::AVCodecContext,
    formats: *const AVPixelFormat,
) -> AVPixelFormat {
    // SAFETY: libavcodec passes a list ending in AV_PIX_FMT_NONE, and opaque
    // holds the wanted format, set before the codec was opened
    unsafe {
        let wanted = (*ctx).opaque as usize as i32;
        let mut p = formats;

        while *p != AVPixelFormat::AV_PIX_FMT_NONE {
            if *p as i32 == wanted {
                return *p;
            }
            p = p.add(1);
        }

        // no hardware path for this stream: decode in software
        *formats
    }
}

pub struct Decoder {
    ctx: *mut ff::AVCodecContext,
    packet: *mut ff::AVPacket,
    frame: *mut ff::AVFrame,
    sw_frame: *mut ff::AVFrame,
    hw_format: Option<AVPixelFormat>,
}

// SAFETY: the decoder is only used from one thread at a time
unsafe impl Send for Decoder {}

impl Decoder {
    fn open(
        codec: Codec,
        extradata: &[u8],
        setup: impl FnOnce(*mut ff::AVCodecContext) -> Result<Option<AVPixelFormat>, String>,
    ) -> Result<Self, String> {
        // SAFETY: every pointer is checked after allocation and freed in Drop
        unsafe {
            let decoder = ff::avcodec_find_decoder(codec_id(codec));

            if decoder.is_null() {
                return Err(format!("FFmpeg has no {codec:?} decoder"));
            }

            let ctx = ff::avcodec_alloc_context3(decoder);
            let mut this = Self {
                ctx,
                packet: ff::av_packet_alloc(),
                frame: ff::av_frame_alloc(),
                sw_frame: ff::av_frame_alloc(),
                hw_format: None,
            };

            if ctx.is_null()
                || this.packet.is_null()
                || this.frame.is_null()
                || this.sw_frame.is_null()
            {
                return Err("out of memory".into());
            }

            if !extradata.is_empty() {
                let padded = extradata.len() + ff::AV_INPUT_BUFFER_PADDING_SIZE as usize;
                let buf = ff::av_mallocz(padded) as *mut u8;

                if buf.is_null() {
                    return Err("out of memory".into());
                }

                ptr::copy_nonoverlapping(extradata.as_ptr(), buf, extradata.len());
                (*ctx).extradata = buf;
                (*ctx).extradata_size = extradata.len() as i32;
            }

            this.hw_format = setup(ctx)?;
            check(
                ff::avcodec_open2(ctx, decoder, ptr::null_mut()),
                "can't open the decoder",
            )?;
            Ok(this)
        }
    }

    /// A video decoder for H.264 or H.265 in MP4 framing, whose `extradata`
    /// is the avcC or hvcC record. Falls back to software when the hardware
    /// can't be opened.
    pub fn video(
        codec: Codec,
        extradata: &[u8],
        hwaccel: Hwaccel,
        device: Option<&str>,
    ) -> Result<(Self, Option<String>), String> {
        if hwaccel != Hwaccel::None {
            match Self::open(codec, extradata, |ctx| unsafe {
                attach_hw(ctx, hwaccel, device)
            }) {
                Ok(decoder) => return Ok((decoder, None)),
                Err(e) => {
                    let decoder =
                        Self::open(codec, extradata, |ctx| unsafe { software_threads(ctx) })?;
                    return Ok((
                        decoder,
                        Some(format!(
                            "{hwaccel:?} decoding failed ({e}), decoding in software"
                        )),
                    ));
                }
            }
        }

        Ok((
            Self::open(codec, extradata, |ctx| unsafe { software_threads(ctx) })?,
            None,
        ))
    }

    /// An audio decoder. G.711 needs the rate and channels; AAC takes them
    /// from its AudioSpecificConfig in `extradata`.
    pub fn audio(codec: Codec, extradata: &[u8], rate: u32, channels: u16) -> Result<Self, String> {
        Self::open(codec, extradata, |ctx| unsafe {
            (*ctx).sample_rate = rate as i32;
            ff::av_channel_layout_default(&mut (*ctx).ch_layout, channels.max(1) as i32);
            Ok(None)
        })
    }

    pub fn is_hardware(&self) -> bool {
        self.hw_format.is_some()
    }

    pub fn send(&mut self, data: &[u8], pts: i64) -> Result<(), String> {
        // SAFETY: the packet is ours; av_new_packet sizes it with padding
        unsafe {
            ff::av_packet_unref(self.packet);
            check(
                ff::av_new_packet(self.packet, data.len() as i32),
                "out of memory",
            )?;
            ptr::copy_nonoverlapping(data.as_ptr(), (*self.packet).data, data.len());
            (*self.packet).pts = pts;
            (*self.packet).dts = pts;

            match ff::avcodec_send_packet(self.ctx, self.packet) {
                // full: the caller drains frames first; drop this packet
                code if code == ff::AVERROR(libc::EAGAIN) => Ok(()),
                code => check(code, "decoding failed").map(|_| ()),
            }
        }
    }

    /// The next decoded frame, still on the GPU for hardware decoding.
    pub fn receive(&mut self) -> Result<Option<DecodedFrame<'_>>, String> {
        // SAFETY: frame is ours and unreffed by receive_frame
        unsafe {
            match ff::avcodec_receive_frame(self.ctx, self.frame) {
                code if code == ff::AVERROR(libc::EAGAIN) || code == ff::AVERROR_EOF => Ok(None),
                code => {
                    check(code, "decoding failed")?;
                    Ok(Some(DecodedFrame { decoder: self }))
                }
            }
        }
    }
}

unsafe fn software_threads(ctx: *mut ff::AVCodecContext) -> Result<Option<AVPixelFormat>, String> {
    // SAFETY: called on a fresh context before it is opened. Slice threads
    // add no frame delay, unlike frame threads.
    unsafe {
        (*ctx).thread_count = 0;
        (*ctx).thread_type = ff::FF_THREAD_SLICE;
    }
    Ok(None)
}

unsafe fn attach_hw(
    ctx: *mut ff::AVCodecContext,
    hwaccel: Hwaccel,
    device: Option<&str>,
) -> Result<Option<AVPixelFormat>, String> {
    let (kind, format, default_device) = match hwaccel {
        Hwaccel::Cuda => (
            AVHWDeviceType::AV_HWDEVICE_TYPE_CUDA,
            AVPixelFormat::AV_PIX_FMT_CUDA,
            None,
        ),
        Hwaccel::Vaapi => (
            AVHWDeviceType::AV_HWDEVICE_TYPE_VAAPI,
            AVPixelFormat::AV_PIX_FMT_VAAPI,
            Some("/dev/dri/renderD128"),
        ),
        Hwaccel::None => return Ok(None),
    };
    let device = device
        .or(default_device)
        .map(|d| CString::new(d).unwrap_or_default());
    let mut device_ref: *mut ff::AVBufferRef = ptr::null_mut();

    // SAFETY: the device reference is handed to the context, which unrefs it
    unsafe {
        check(
            ff::av_hwdevice_ctx_create(
                &mut device_ref,
                kind,
                device.as_ref().map_or(ptr::null(), |d| d.as_ptr()),
                ptr::null_mut(),
                0,
            ),
            "can't open the device",
        )?;
        (*ctx).hw_device_ctx = device_ref;
        (*ctx).opaque = format as i32 as usize as *mut libc::c_void;
        (*ctx).get_format = Some(get_hw_format);
    }

    Ok(Some(format))
}

impl Drop for Decoder {
    fn drop(&mut self) {
        // SAFETY: each was allocated in open and is freed once
        unsafe {
            ff::av_frame_free(&mut self.frame);
            ff::av_frame_free(&mut self.sw_frame);
            ff::av_packet_free(&mut self.packet);
            ff::avcodec_free_context(&mut self.ctx);
        }
    }
}

/// A frame the decoder holds until the next `receive`.
pub struct DecodedFrame<'a> {
    decoder: &'a mut Decoder,
}

/// A decoded picture in system memory, valid while it is borrowed.
pub struct Picture<'a> {
    frame: *const ff::AVFrame,
    _decoder: std::marker::PhantomData<&'a Decoder>,
}

impl<'a> DecodedFrame<'a> {
    /// The best guess at the frame's presentation time: decoders without
    /// reordering leave `pts` unset, so it's not the plain field.
    #[allow(clippy::misnamed_getters)]
    pub fn pts(&self) -> i64 {
        // SAFETY: the frame is valid while the decoder is borrowed
        unsafe { (*self.decoder.frame).best_effort_timestamp }
    }

    /// The frame in system memory, downloaded from the GPU if needed.
    pub fn download(self) -> Result<Picture<'a>, String> {
        // SAFETY: the frames belong to the borrowed decoder
        let frame = unsafe {
            let frame = self.decoder.frame;

            if (*frame).hw_frames_ctx.is_null() {
                frame
            } else {
                let sw = self.decoder.sw_frame;
                ff::av_frame_unref(sw);
                check(
                    ff::av_hwframe_transfer_data(sw, frame, 0),
                    "can't download the frame",
                )?;
                sw
            }
        };

        Ok(Picture {
            frame,
            _decoder: std::marker::PhantomData,
        })
    }
}

/// Scales decoded pictures into I420 at a fixed size, the layout Frigate's
/// frame slots hold.
pub struct Scaler {
    ctx: *mut ff::SwsContext,
    width: u32,
    height: u32,
}

// SAFETY: used from one thread at a time
unsafe impl Send for Scaler {}

impl Scaler {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            ctx: ptr::null_mut(),
            width,
            height,
        }
    }

    /// Bytes of one I420 picture.
    pub fn size(&self) -> usize {
        (self.width * self.height * 3 / 2) as usize
    }

    /// Scales `picture` into `out`, which holds `size()` bytes.
    pub fn scale(&mut self, picture: &Picture, out: &mut [u8]) -> Result<(), String> {
        let frame = picture.frame;
        if out.len() < self.size() {
            return Err("the frame slot is too small".into());
        }

        let (w, h) = (self.width as usize, self.height as usize);

        // SAFETY: frame is a valid decoded picture
        let format =
            pixel_format(unsafe { (*frame).format }).ok_or("can't scale this picture format")?;

        // SAFETY: frame is a valid decoded picture; the destination planes
        // are inside `out`, which is checked to be large enough
        unsafe {
            self.ctx = ff::sws_getCachedContext(
                self.ctx,
                (*frame).width,
                (*frame).height,
                format,
                w as i32,
                h as i32,
                AVPixelFormat::AV_PIX_FMT_YUV420P,
                ff::SwsFlags::SWS_BILINEAR as i32,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null(),
            );

            if self.ctx.is_null() {
                return Err("can't scale this picture format".into());
            }

            let base = out.as_mut_ptr();
            let planes = [
                base,
                base.add(w * h),
                base.add(w * h + w * h / 4),
                ptr::null_mut(),
            ];
            let strides = [w as i32, (w / 2) as i32, (w / 2) as i32, 0];
            let height = ff::sws_scale(
                self.ctx,
                (*frame).data.as_ptr() as *const *const u8,
                (*frame).linesize.as_ptr(),
                0,
                (*frame).height,
                planes.as_ptr(),
                strides.as_ptr(),
            );
            check(height, "scaling failed")?;
        }

        Ok(())
    }
}

impl Drop for Scaler {
    fn drop(&mut self) {
        // SAFETY: freed once; null is allowed
        unsafe { ff::sws_freeContext(self.ctx) }
    }
}

/// Converts decoded audio to interleaved samples at another rate and
/// channel count.
pub struct Resampler {
    ctx: *mut ff::SwrContext,
    out_rate: u32,
    out_channels: u16,
    out_format: AVSampleFormat,
    /// The input the context was set up for: rate, channels, format.
    input: Option<(i32, i32, i32)>,
}

// SAFETY: used from one thread at a time
unsafe impl Send for Resampler {}

impl Resampler {
    pub fn s16(rate: u32, channels: u16) -> Self {
        Self::new(rate, channels, AVSampleFormat::AV_SAMPLE_FMT_S16)
    }

    fn new(rate: u32, channels: u16, format: AVSampleFormat) -> Self {
        Self {
            ctx: ptr::null_mut(),
            out_rate: rate,
            out_channels: channels,
            out_format: format,
            input: None,
        }
    }

    /// Appends the converted samples of a decoded `frame` to `out`.
    fn convert_raw<T: Copy + Default>(
        &mut self,
        frame: *const ff::AVFrame,
        out: &mut Vec<T>,
    ) -> Result<(), String> {
        // SAFETY: frame is a valid decoded audio frame; the output buffer is
        // sized from swr_get_out_samples before converting into it
        unsafe {
            let input = (
                (*frame).sample_rate,
                (*frame).ch_layout.nb_channels,
                (*frame).format,
            );

            if self.input != Some(input) {
                let in_format =
                    sample_format((*frame).format).ok_or("can't resample this sample format")?;
                ff::swr_free(&mut self.ctx);
                let mut out_layout: ff::AVChannelLayout = std::mem::zeroed();
                ff::av_channel_layout_default(&mut out_layout, self.out_channels as i32);
                check(
                    ff::swr_alloc_set_opts2(
                        &mut self.ctx,
                        &out_layout,
                        self.out_format,
                        self.out_rate as i32,
                        &(*frame).ch_layout,
                        in_format,
                        (*frame).sample_rate,
                        0,
                        ptr::null_mut(),
                    ),
                    "can't set up the resampler",
                )?;
                check(ff::swr_init(self.ctx), "can't set up the resampler")?;
                self.input = Some(input);
            }

            let capacity = ff::swr_get_out_samples(self.ctx, (*frame).nb_samples).max(0) as usize;
            let channels = self.out_channels as usize;
            let start = out.len();
            out.resize(start + capacity * channels, T::default());
            let dst = out.as_mut_ptr().add(start) as *mut u8;
            let converted = ff::swr_convert(
                self.ctx,
                &dst,
                capacity as i32,
                (*frame).extended_data as *const *const u8,
                (*frame).nb_samples,
            );
            let converted = check(converted, "resampling failed")? as usize;
            out.truncate(start + converted * channels);
        }

        Ok(())
    }
}

impl Drop for Resampler {
    fn drop(&mut self) {
        // SAFETY: freed once; null is allowed
        unsafe { ff::swr_free(&mut self.ctx) }
    }
}

/// Decodes a camera's audio track into interleaved 16-bit samples.
pub struct AudioDecoder {
    decoder: Decoder,
    resampler: Resampler,
}

impl AudioDecoder {
    pub fn new(
        codec: Codec,
        extradata: &[u8],
        rate: u32,
        channels: u16,
        out_rate: u32,
        out_channels: u16,
    ) -> Result<Self, String> {
        Ok(Self {
            decoder: Decoder::audio(codec, extradata, rate, channels)?,
            resampler: Resampler::s16(out_rate, out_channels),
        })
    }

    /// Decodes one frame of the camera's audio, appending its samples.
    pub fn decode(&mut self, data: &[u8], out: &mut Vec<i16>) -> Result<(), String> {
        self.decoder.send(data, ff::AV_NOPTS_VALUE)?;

        loop {
            let frame = match self.decoder.receive()? {
                Some(frame) => frame.download()?,
                None => return Ok(()),
            };
            self.resampler.convert_raw(frame.frame, out)?;
        }
    }
}

/// Encodes 16-bit interleaved audio, buffering it into the encoder's frame
/// size.
pub struct AudioEncoder {
    ctx: *mut ff::AVCodecContext,
    frame: *mut ff::AVFrame,
    packet: *mut ff::AVPacket,
    pending: Vec<i16>,
    channels: u16,
    frame_size: usize,
    next_pts: i64,
    /// The encoder takes planar float (AAC) instead of interleaved s16.
    planar_float: bool,
}

// SAFETY: used from one thread at a time
unsafe impl Send for AudioEncoder {}

impl AudioEncoder {
    /// Opus at 48 kHz for WebRTC.
    pub fn opus(channels: u16) -> Result<Self, String> {
        Self::open(
            c"libopus",
            48000,
            channels,
            false,
            &[(c"application", c"lowdelay")],
        )
    }

    /// AAC LC at the camera's rate, for recordings.
    pub fn aac(rate: u32, channels: u16) -> Result<Self, String> {
        Self::open(c"aac", rate, channels, true, &[])
    }

    /// The codec config the encoder made, such as AAC's AudioSpecificConfig.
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

    pub fn frame_size(&self) -> usize {
        self.frame_size
    }

    /// Total samples per channel already sent to the encoder or waiting in the
    /// pending buffer, on the encoder's internal sample-counted timeline.
    pub fn stream_position(&self) -> i64 {
        let pending_samples = self.pending.len() / self.channels.max(1) as usize;
        self.next_pts + pending_samples as i64
    }

    fn open(
        name: &CStr,
        rate: u32,
        channels: u16,
        planar_float: bool,
        options: &[(&CStr, &CStr)],
    ) -> Result<Self, String> {
        // SAFETY: pointers are checked and freed in Drop
        unsafe {
            let codec = ff::avcodec_find_encoder_by_name(name.as_ptr());

            if codec.is_null() {
                return Err(format!("FFmpeg has no {} encoder", name.to_string_lossy()));
            }

            let ctx = ff::avcodec_alloc_context3(codec);
            let mut this = Self {
                ctx,
                frame: ff::av_frame_alloc(),
                packet: ff::av_packet_alloc(),
                pending: Vec::new(),
                channels,
                frame_size: 0,
                next_pts: 0,
                planar_float,
            };

            if ctx.is_null() || this.frame.is_null() || this.packet.is_null() {
                return Err("out of memory".into());
            }

            (*ctx).sample_rate = rate as i32;
            (*ctx).sample_fmt = if planar_float {
                AVSampleFormat::AV_SAMPLE_FMT_FLTP
            } else {
                AVSampleFormat::AV_SAMPLE_FMT_S16
            };
            (*ctx).time_base = ff::AVRational {
                num: 1,
                den: rate as i32,
            };
            // AAC carries at most 6144 bits per channel in a 1024 sample frame
            (*ctx).bit_rate = if planar_float {
                (6 * rate as i64 * channels as i64).min(64_000 * channels as i64)
            } else {
                48_000
            };
            ff::av_channel_layout_default(&mut (*ctx).ch_layout, channels as i32);

            for (key, value) in options {
                ff::av_opt_set((*ctx).priv_data, key.as_ptr(), value.as_ptr(), 0);
            }

            check(
                ff::avcodec_open2(ctx, codec, ptr::null_mut()),
                "can't open the encoder",
            )?;
            this.frame_size = ((*ctx).frame_size.max(1)) as usize;
            Ok(this)
        }
    }

    /// Feeds interleaved samples; returns the packets completed, with their
    /// pts in samples.
    pub fn encode(&mut self, samples: &[i16]) -> Result<Vec<(i64, Vec<u8>)>, String> {
        self.pending.extend_from_slice(samples);
        let chunk = self.frame_size * self.channels as usize;
        let mut packets = Vec::new();

        while self.pending.len() >= chunk {
            // SAFETY: the frame buffer is allocated for frame_size samples of
            // the encoder's format and channels before it is filled
            unsafe {
                ff::av_frame_unref(self.frame);
                (*self.frame).nb_samples = self.frame_size as i32;
                (*self.frame).format = (*self.ctx).sample_fmt as i32;
                (*self.frame).sample_rate = (*self.ctx).sample_rate;
                check(
                    ff::av_channel_layout_copy(
                        &mut (*self.frame).ch_layout,
                        &(*self.ctx).ch_layout,
                    ),
                    "out of memory",
                )?;
                check(ff::av_frame_get_buffer(self.frame, 0), "out of memory")?;
                if self.planar_float {
                    let channels = self.channels as usize;

                    for c in 0..channels {
                        let plane = (*self.frame).extended_data.add(c).read() as *mut f32;

                        for i in 0..self.frame_size {
                            *plane.add(i) = self.pending[i * channels + c] as f32 / 32768.0;
                        }
                    }
                } else {
                    ptr::copy_nonoverlapping(
                        self.pending.as_ptr(),
                        (*self.frame).data[0] as *mut i16,
                        chunk,
                    );
                }
                (*self.frame).pts = self.next_pts;
                self.next_pts += self.frame_size as i64;
                check(
                    ff::avcodec_send_frame(self.ctx, self.frame),
                    "encoding failed",
                )?;

                loop {
                    match ff::avcodec_receive_packet(self.ctx, self.packet) {
                        code if code == ff::AVERROR(libc::EAGAIN) || code == ff::AVERROR_EOF => {
                            break;
                        }
                        code => {
                            check(code, "encoding failed")?;
                            let data = std::slice::from_raw_parts(
                                (*self.packet).data,
                                (*self.packet).size as usize,
                            );
                            packets.push(((*self.packet).pts, data.to_vec()));
                            ff::av_packet_unref(self.packet);
                        }
                    }
                }
            }

            self.pending.drain(..chunk);
        }

        Ok(packets)
    }
}

impl Drop for AudioEncoder {
    fn drop(&mut self) {
        // SAFETY: each was allocated in open and is freed once
        unsafe {
            ff::av_frame_free(&mut self.frame);
            ff::av_packet_free(&mut self.packet);
            ff::avcodec_free_context(&mut self.ctx);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aac_encodes_with_an_audio_specific_config() {
        let mut encoder = AudioEncoder::aac(8000, 1).unwrap();
        let packets = encoder.encode(&vec![1000i16; 8000]).unwrap();

        assert_eq!(encoder.frame_size(), 1024);
        // AAC LC (object type 2), 8 kHz (index 11), mono, then FFmpeg's
        // explicit "no SBR" extension
        assert_eq!(encoder.extradata()[..2], [0x15, 0x88]);
        assert!(!packets.is_empty());
    }

    #[test]
    fn g711_decodes_and_resamples_to_16_khz() {
        let mut decoder = AudioDecoder::new(Codec::Pcmu, &[], 8000, 1, 16000, 1).unwrap();
        let mut out = Vec::new();

        // 100 ms of silence (0xff is zero in µ-law), twice
        decoder.decode(&[0xff; 800], &mut out).unwrap();
        decoder.decode(&[0xff; 800], &mut out).unwrap();

        // the resampler keeps a few samples back for its filter
        assert!(out.len() > 3000 && out.len() <= 3200, "{}", out.len());
        assert!(out.iter().all(|s| s.abs() < 10));
    }

    #[test]
    fn opus_packets_come_every_20_ms() {
        let Ok(mut encoder) = AudioEncoder::opus(2) else {
            // FFmpeg without libopus
            return;
        };
        let packets = encoder.encode(&vec![0i16; 48000 / 10 * 2]).unwrap();

        assert!(!packets.is_empty());
        assert!(packets.windows(2).all(|w| w[1].0 - w[0].0 == 960));
    }

    #[test]
    fn formats_outside_the_bindings_are_refused() {
        assert_eq!(pixel_format(-1), Some(AVPixelFormat::AV_PIX_FMT_NONE));
        assert_eq!(
            pixel_format(AVPixelFormat::AV_PIX_FMT_NV12 as i32),
            Some(AVPixelFormat::AV_PIX_FMT_NV12)
        );
        assert_eq!(pixel_format(AVPixelFormat::AV_PIX_FMT_NB as i32), None);
        assert_eq!(pixel_format(-2), None);

        assert_eq!(
            sample_format(AVSampleFormat::AV_SAMPLE_FMT_FLTP as i32),
            Some(AVSampleFormat::AV_SAMPLE_FMT_FLTP)
        );
        assert_eq!(sample_format(AVSampleFormat::AV_SAMPLE_FMT_NB as i32), None);
        assert_eq!(sample_format(i32::MAX), None);
    }
}
