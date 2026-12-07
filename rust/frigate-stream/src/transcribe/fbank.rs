//! The streaming zipformer's input: 80 log mel filterbank energies per 10 ms
//! of 16 kHz audio, as kaldi-native-fbank's `OnlineFbank` computes them with
//! the options sherpa-onnx gives it: 25 ms povey windows with a 10 ms shift,
//! no dither, the DC offset removed, 0.97 preemphasis, a 512-point FFT,
//! power spectra and mel bins from 20 Hz to 7600 Hz. Frames aren't snipped
//! at the edges: the first ones reflect the start of the audio.
//!
//! The arithmetic follows the C++ in single precision, step by step, except
//! the FFT, which is done in double precision; the features match to float
//! rounding.

use std::collections::VecDeque;
use std::f64::consts::PI;

pub const FEATURE_DIM: usize = 80;
pub const SAMPLE_RATE: f32 = 16000.0;
const FRAME_SHIFT: i64 = 160;
const FRAME_LENGTH: usize = 400;
const PADDED_LENGTH: usize = 512;
const PREEMPHASIS: f32 = 0.97;
const LOW_FREQ: f32 = 20.0;
/// Below the Nyquist frequency.
const HIGH_FREQ_OFFSET: f32 = -400.0;

/// The filterbank of one audio stream, fed as it arrives.
pub struct Fbank {
    window: Vec<f32>,
    /// Each mel bin's first FFT bin and weights.
    mel_banks: Vec<(usize, Vec<f32>)>,
    fft: Fft,
    /// Audio not yet behind every computed frame, from sample `offset` on.
    remainder: Vec<f32>,
    offset: i64,
    /// Computed frames from frame `first` on.
    frames: VecDeque<[f32; FEATURE_DIM]>,
    first: usize,
}

impl Default for Fbank {
    fn default() -> Self {
        Self::new()
    }
}

impl Fbank {
    pub fn new() -> Self {
        Self {
            window: povey_window(),
            mel_banks: mel_banks(),
            fft: Fft::new(PADDED_LENGTH),
            remainder: Vec::new(),
            offset: 0,
            frames: VecDeque::new(),
            first: 0,
        }
    }

    /// Takes samples scaled to [-1, 1) and computes the frames they finish.
    pub fn accept(&mut self, samples: &[f32]) {
        if samples.is_empty() {
            return;
        }

        self.remainder.extend_from_slice(samples);
        let total = self.offset + self.remainder.len() as i64;
        let old = self.frames_ready();
        let new = frames_in(total);
        let mut frame = [0.0f32; PADDED_LENGTH];

        for index in old..new {
            self.extract(index, &mut frame);
            let features = self.compute(&mut frame);
            self.frames.push_back(features);
        }

        // what the next frame doesn't reach is no longer needed
        let discard = first_sample(new) - self.offset;

        if discard > 0 {
            let discard = (discard as usize).min(self.remainder.len());
            self.remainder.drain(..discard);
            self.offset += discard as i64;
        }
    }

    /// Frames computed since the start.
    pub fn frames_ready(&self) -> usize {
        self.first + self.frames.len()
    }

    /// A frame by its index since the start, unless it was dropped.
    pub fn frame(&self, index: usize) -> Option<&[f32; FEATURE_DIM]> {
        self.frames.get(index.checked_sub(self.first)?)
    }

    /// Drops the frames before `index`, which won't be read again.
    pub fn drop_before(&mut self, index: usize) {
        while self.first < index && !self.frames.is_empty() {
            self.frames.pop_front();
            self.first += 1;
        }
    }

    /// The frame's samples with reflection at the start, processed and
    /// windowed, zero padded to the FFT size.
    fn extract(&self, index: usize, frame: &mut [f32; PADDED_LENGTH]) {
        frame.fill(0.0);
        let start = first_sample(index) - self.offset;
        let wave = &self.remainder;
        let len = wave.len() as i64;

        if start >= 0 && start + FRAME_LENGTH as i64 <= len {
            let start = start as usize;
            frame[..FRAME_LENGTH].copy_from_slice(&wave[start..start + FRAME_LENGTH]);
        } else {
            for (s, sample) in frame[..FRAME_LENGTH].iter_mut().enumerate() {
                let mut at = s as i64 + start;

                while at < 0 || at >= len {
                    at = if at < 0 { -at - 1 } else { 2 * len - 1 - at };
                }

                *sample = wave[at as usize];
            }
        }

        let data = &mut frame[..FRAME_LENGTH];
        let mut sum = 0.0f32;

        for &x in data.iter() {
            sum += x;
        }

        let mean = sum / FRAME_LENGTH as f32;

        for x in data.iter_mut() {
            *x -= mean;
        }

        for i in (1..FRAME_LENGTH).rev() {
            data[i] -= PREEMPHASIS * data[i - 1];
        }

        data[0] -= PREEMPHASIS * data[0];

        for (x, w) in data.iter_mut().zip(&self.window) {
            *x *= w;
        }
    }

    fn compute(&self, frame: &mut [f32; PADDED_LENGTH]) -> [f32; FEATURE_DIM] {
        let power = self.fft.power_spectrum(frame);
        let mut features = [0.0f32; FEATURE_DIM];

        for (feature, (offset, weights)) in features.iter_mut().zip(&self.mel_banks) {
            let mut energy = 0.0f32;

            for (k, w) in weights.iter().enumerate() {
                energy += w * power[k + offset];
            }

            *feature = energy.max(f32::EPSILON).ln();
        }

        features
    }
}

/// The first sample of a frame, negative for the first frames.
fn first_sample(frame: usize) -> i64 {
    FRAME_SHIFT * frame as i64 + FRAME_SHIFT / 2 - FRAME_LENGTH as i64 / 2
}

/// The frames that fit completely in `samples` samples, more coming.
fn frames_in(samples: i64) -> usize {
    let mut frames = (samples + FRAME_SHIFT / 2) / FRAME_SHIFT;

    while frames > 0 && first_sample(frames as usize - 1) + FRAME_LENGTH as i64 > samples {
        frames -= 1;
    }

    frames as usize
}

fn povey_window() -> Vec<f32> {
    let a = 2.0 * PI / (FRAME_LENGTH - 1) as f64;

    (0..FRAME_LENGTH)
        .map(|i| (0.5 - 0.5 * (a * i as f64).cos()).powf(0.85) as f32)
        .collect()
}

fn mel_scale(freq: f32) -> f32 {
    1127.0 * (1.0 + freq / 700.0).ln()
}

/// Kaldi's triangular mel filters over the FFT bins.
fn mel_banks() -> Vec<(usize, Vec<f32>)> {
    let num_fft_bins = PADDED_LENGTH / 2;
    let nyquist = 0.5 * SAMPLE_RATE;
    let high_freq = nyquist + HIGH_FREQ_OFFSET;
    let fft_bin_width = SAMPLE_RATE / PADDED_LENGTH as f32;
    let mel_low = mel_scale(LOW_FREQ);
    let mel_high = mel_scale(high_freq);
    let delta = (mel_high - mel_low) / (FEATURE_DIM + 1) as f32;

    (0..FEATURE_DIM)
        .map(|bin| {
            let left = mel_low + bin as f32 * delta;
            let center = mel_low + (bin + 1) as f32 * delta;
            let right = mel_low + (bin + 2) as f32 * delta;
            let mut first = None;
            let mut weights = Vec::new();

            for i in 0..num_fft_bins {
                let mel = mel_scale(fft_bin_width * i as f32);

                if mel > left && mel < right {
                    let weight = if mel <= center {
                        (mel - left) / (center - left)
                    } else {
                        (right - mel) / (right - center)
                    };
                    let first = *first.get_or_insert(i);
                    // the filters are contiguous, so this only appends
                    weights.resize(i - first, 0.0);
                    weights.push(weight);
                }
            }

            (first.unwrap_or(0), weights)
        })
        .collect()
}

/// A radix 2 FFT of real frames.
struct Fft {
    size: usize,
    /// e^(-2 pi i k / size) for k below size / 2.
    twiddles: Vec<(f64, f64)>,
}

impl Fft {
    fn new(size: usize) -> Self {
        assert!(size.is_power_of_two());
        let twiddles = (0..size / 2)
            .map(|k| {
                let angle = -2.0 * PI * k as f64 / size as f64;
                (angle.cos(), angle.sin())
            })
            .collect();

        Self { size, twiddles }
    }

    /// |X(k)|^2 for k up to size / 2.
    fn power_spectrum(&self, frame: &[f32]) -> Vec<f32> {
        let n = self.size;
        let bits = n.trailing_zeros();
        let mut re = vec![0.0f64; n];
        let mut im = vec![0.0f64; n];

        for (i, &x) in frame.iter().enumerate() {
            re[i.reverse_bits() >> (usize::BITS - bits)] = f64::from(x);
        }

        let mut len = 2;

        while len <= n {
            let step = n / len;

            for start in (0..n).step_by(len) {
                for k in 0..len / 2 {
                    let (wr, wi) = self.twiddles[k * step];
                    let (a, b) = (start + k, start + k + len / 2);
                    let tr = re[b] * wr - im[b] * wi;
                    let ti = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }

            len *= 2;
        }

        (0..=n / 2)
            .map(|k| (re[k] * re[k] + im[k] * im[k]) as f32)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_follow_kaldi_without_snipped_edges() {
        // a frame is ready once its last sample is: 280 for the first
        assert_eq!(frames_in(279), 0);
        assert_eq!(frames_in(280), 1);
        assert_eq!(frames_in(439), 1);
        assert_eq!(frames_in(440), 2);
        assert_eq!(first_sample(0), -120);
    }

    #[test]
    fn the_fft_of_an_impulse_is_flat() {
        let fft = Fft::new(8);
        let power = fft.power_spectrum(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(power, vec![1.0; 5]);

        // a cosine at bin 1 puts (n/2)^2 there
        let cosine: Vec<f32> = (0..8)
            .map(|i| (2.0 * PI * i as f64 / 8.0).cos() as f32)
            .collect();
        let power = fft.power_spectrum(&cosine);
        assert!((power[1] - 16.0).abs() < 1e-5);
        assert!(power[0].abs() < 1e-6 && power[2].abs() < 1e-6);
    }

    #[test]
    fn chunked_audio_gives_the_same_frames() {
        let samples: Vec<f32> = (0..5000).map(|i| ((i * 37) % 200) as f32 / 400.0).collect();
        let mut whole = Fbank::new();
        whole.accept(&samples);
        let mut parts = Fbank::new();

        for chunk in samples.chunks(333) {
            parts.accept(chunk);
        }

        assert_eq!(whole.frames_ready(), parts.frames_ready());

        for i in 0..whole.frames_ready() {
            assert_eq!(whole.frame(i), parts.frame(i));
        }
    }
}
