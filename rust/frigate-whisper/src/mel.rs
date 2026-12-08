//! Whisper's log-mel spectrogram, as faster-whisper's FeatureExtractor makes
//! it: 80 Slaney mel bins of a 400 point periodic Hann STFT with a hop of 160,
//! log10 clamped to 8 below the peak and scaled by (x + 4) / 4.
//!
//! faster-whisper differs from OpenAI's code in how it pads: it appends 160
//! zero samples rather than 30 seconds, so the clamp's peak is the clip's own,
//! and the encoder's 3000 frames are then filled with zero features (see
//! `Features::encoder_input`). The Rust side follows faster-whisper, since
//! that is what Frigate ran.

use std::sync::Arc;

use realfft::num_complex::Complex;
use realfft::{RealFftPlanner, RealToComplex};

pub const SAMPLE_RATE: usize = 16000;
pub const N_FFT: usize = 400;
pub const HOP: usize = 160;
pub const N_MELS: usize = 80;
/// The encoder's input length: 30 seconds of frames.
pub const N_FRAMES: usize = 3000;

const N_BINS: usize = N_FFT / 2 + 1;

/// A mel filter's non-zero weights, from FFT bin `first` on.
struct Filter {
    first: usize,
    weights: Vec<f32>,
}

pub struct Mel {
    filters: Vec<Filter>,
    window: Vec<f32>,
    fft: Arc<dyn RealToComplex<f32>>,
}

/// Log-mel features, mel bin major: `data[mel * frames + frame]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Features {
    pub frames: usize,
    pub data: Vec<f32>,
}

impl Features {
    /// The features without their last frame, which the batched pipeline
    /// drops before encoding.
    pub fn drop_last(&self) -> Features {
        let frames = self.frames.saturating_sub(1);
        let mut data = Vec::with_capacity(N_MELS * frames);

        for mel in 0..N_MELS {
            data.extend_from_slice(&self.data[mel * self.frames..mel * self.frames + frames]);
        }

        Features { frames, data }
    }

    /// Joins features along time.
    pub fn concat(parts: &[Features]) -> Features {
        let frames = parts.iter().map(|part| part.frames).sum();
        let mut data = Vec::with_capacity(N_MELS * frames);

        for mel in 0..N_MELS {
            for part in parts {
                data.extend_from_slice(&part.data[mel * part.frames..(mel + 1) * part.frames]);
            }
        }

        Features { frames, data }
    }

    /// The encoder's (80, 3000) input: the first 3000 frames, padded with
    /// zero features, as faster-whisper's pad_or_trim does.
    pub fn encoder_input(&self) -> Vec<f32> {
        let mut input = vec![0.0; N_MELS * N_FRAMES];
        let frames = self.frames.min(N_FRAMES);

        for mel in 0..N_MELS {
            input[mel * N_FRAMES..mel * N_FRAMES + frames]
                .copy_from_slice(&self.data[mel * self.frames..mel * self.frames + frames]);
        }

        input
    }
}

impl Default for Mel {
    fn default() -> Self {
        Self::new()
    }
}

impl Mel {
    pub fn new() -> Self {
        let filters = mel_filters()
            .into_iter()
            .map(|row| {
                let first = row.iter().position(|&w| w != 0.0).unwrap_or(0);
                let last = row.iter().rposition(|&w| w != 0.0).map_or(0, |i| i + 1);
                Filter {
                    first,
                    weights: row[first..last.max(first)].to_vec(),
                }
            })
            .collect();
        // np.hanning(401)[:-1]: the periodic window, computed in double and
        // stored as float like faster-whisper's
        let window = (0..N_FFT)
            .map(|n| {
                (0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / N_FFT as f64).cos()) as f32
            })
            .collect();
        let fft = RealFftPlanner::<f32>::new().plan_fft_forward(N_FFT);

        Self {
            filters,
            window,
            fft,
        }
    }

    /// FeatureExtractor()(audio): the frames of the audio with 160 zero
    /// samples appended, minus the STFT's last frame.
    pub fn features(&self, audio: &[f32]) -> Features {
        let mut padded = audio.to_vec();
        padded.resize(audio.len() + HOP, 0.0);

        // centered frames, the signal mirrored at both ends (numpy's reflect)
        let half = (N_FFT / 2) as isize;
        let len = padded.len() as isize;
        let reflect = |i: isize| -> f32 {
            if len == 1 {
                return padded[0];
            }
            let period = 2 * (len - 1);
            let mut m = i.rem_euclid(period);
            if m >= len {
                m = period - m;
            }
            padded[m as usize]
        };

        let stft_frames = 1 + padded.len() / HOP;
        let frames = stft_frames - 1;
        let mut log_spec = vec![0.0f32; N_MELS * frames];
        let mut input = self.fft.make_input_vec();
        let mut spectrum = self.fft.make_output_vec();
        let mut scratch = self.fft.make_scratch_vec();
        let mut power = [0.0f32; N_BINS];

        for frame in 0..frames {
            let start = (frame * HOP) as isize - half;

            for (n, sample) in input.iter_mut().enumerate() {
                let i = start + n as isize;
                let value = if (0..len).contains(&i) {
                    padded[i as usize]
                } else {
                    reflect(i)
                };
                *sample = value * self.window[n];
            }

            self.fft
                .process_with_scratch(&mut input, &mut spectrum, &mut scratch)
                .expect("buffers come from the plan");

            for (p, c) in power.iter_mut().zip(&spectrum) {
                let c: &Complex<f32> = c;
                *p = c.re * c.re + c.im * c.im;
            }

            for (mel, filter) in self.filters.iter().enumerate() {
                let energy: f32 = filter
                    .weights
                    .iter()
                    .zip(&power[filter.first..])
                    .map(|(w, p)| w * p)
                    .sum();
                log_spec[mel * frames + frame] = energy.max(1e-10).log10();
            }
        }

        let peak = log_spec.iter().copied().fold(f32::NEG_INFINITY, f32::max);

        for value in &mut log_spec {
            *value = ((*value).max(peak - 8.0) + 4.0) / 4.0;
        }

        Features {
            frames,
            data: log_spec,
        }
    }
}

/// numpy's linspace: start + i * step, with the last value exactly `stop`.
fn linspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    let step = (stop - start) / (num - 1) as f64;
    let mut values: Vec<f64> = (0..num).map(|i| i as f64 * step + start).collect();
    values[num - 1] = stop;
    values
}

/// faster-whisper's get_mel_filters (librosa's Slaney mel filter bank), in
/// double precision and stored as float.
fn mel_filters() -> Vec<Vec<f32>> {
    let sr = SAMPLE_RATE as f64;
    let fftfreqs: Vec<f64> = (0..N_BINS).map(|k| k as f64 * sr / N_FFT as f64).collect();
    let mels = linspace(0.0, 45.245640471924965, N_MELS + 2);

    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4f64.ln() / 27.0;
    let freqs: Vec<f64> = mels
        .iter()
        .map(|&mel| {
            if mel >= min_log_mel {
                min_log_hz * (logstep * (mel - min_log_mel)).exp()
            } else {
                f_sp * mel
            }
        })
        .collect();
    let fdiff: Vec<f64> = freqs.windows(2).map(|w| w[1] - w[0]).collect();

    (0..N_MELS)
        .map(|i| {
            let enorm = 2.0 / (freqs[i + 2] - freqs[i]);
            fftfreqs
                .iter()
                .map(|&f| {
                    let lower = -(freqs[i] - f) / fdiff[i];
                    let upper = (freqs[i + 2] - f) / fdiff[i + 1];
                    (0.0f64.max(lower.min(upper)) * enorm) as f32
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_follow_faster_whisper() {
        let mel = Mel::new();
        // 1 + (len + 160) / 160 STFT frames, minus the last
        for (samples, frames) in [(0, 1), (159, 1), (160, 2), (16000, 101), (15600, 98)] {
            let features = mel.features(&vec![0.0; samples]);
            assert_eq!(features.frames, frames, "{samples} samples");
            assert_eq!(features.drop_last().frames, frames - 1);
        }
    }

    #[test]
    fn silence_is_flat() {
        // log10(1e-10) everywhere, so the clamp leaves it and the scale
        // gives (-10 + 4) / 4
        let features = Mel::new().features(&[0.0; 1600]);
        assert!(features.data.iter().all(|&v| (v - -1.5).abs() < 1e-6));
    }

    #[test]
    fn the_filters_are_slaney() {
        let filters = mel_filters();
        assert_eq!(filters.len(), N_MELS);
        assert!(filters.iter().all(|row| row.len() == N_BINS));
        // 82 points evenly spaced on the Slaney scale up to 8 kHz are 37.2 Hz
        // apart at the bottom, where it is linear: the first filter spans
        // 0 to 74.4 Hz and is scaled for constant energy by 2 / 74.4
        let peak = filters[0].iter().copied().fold(0.0, f32::max);
        assert!(filters[0][1] > 0.0 && filters[0][0] == 0.0);
        assert!(peak > 0.0 && peak <= 2.0 / 74.4, "{peak}");
    }

    #[test]
    fn encoder_input_is_padded_with_zeros() {
        let features = Features {
            frames: 2,
            data: (0..N_MELS * 2).map(|i| i as f32 + 1.0).collect(),
        };
        let input = features.encoder_input();
        assert_eq!(input.len(), N_MELS * N_FRAMES);
        assert_eq!(&input[..3], &[1.0, 2.0, 0.0]);
        assert_eq!(&input[N_FRAMES..N_FRAMES + 3], &[3.0, 4.0, 0.0]);
    }

    #[test]
    fn concat_joins_time() {
        let a = Features {
            frames: 1,
            data: vec![1.0; N_MELS],
        };
        let b = Features {
            frames: 2,
            data: vec![2.0; N_MELS * 2],
        };
        let joined = Features::concat(&[a, b]);
        assert_eq!(joined.frames, 3);
        assert_eq!(&joined.data[..4], &[1.0, 2.0, 2.0, 1.0]);
    }
}
