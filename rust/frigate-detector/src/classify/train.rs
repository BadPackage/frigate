//! Trains a custom classification head on backbone features, the way the
//! Keras model Frigate trained before did: `Dense(128, ReLU) -> Dropout(0.3)
//! -> Dense(classes, softmax)`, Glorot uniform weights, categorical cross
//! entropy, Adam at 0.001, batches of 16 for 50 epochs. The backbone is
//! frozen, so each image's features are computed once and the epochs run on
//! those.

use super::head::{Head, softmax};

pub const HIDDEN: usize = 128;
pub const EPOCHS: usize = 50;
pub const BATCH_SIZE: usize = 16;
const LEARNING_RATE: f32 = 0.001;
const BETA1: f32 = 0.9;
const BETA2: f32 = 0.999;
// Keras' Adam epsilon
const EPSILON: f32 = 1e-7;
const DROPOUT: f32 = 0.3;

/// SplitMix64: a small seeded generator, so training is reproducible.
pub(super) struct Rng(u64);

impl Rng {
    pub(super) fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    pub(super) fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    fn shuffle(&mut self, items: &mut [usize]) {
        for i in (1..items.len()).rev() {
            items.swap(i, self.below(i + 1));
        }
    }
}

fn glorot(rng: &mut Rng, fan_in: usize, fan_out: usize) -> Vec<f32> {
    let limit = (6.0 / (fan_in + fan_out) as f32).sqrt();
    (0..fan_in * fan_out)
        .map(|_| (rng.unit() * 2.0 - 1.0) * limit)
        .collect()
}

struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
}

impl Adam {
    fn new(len: usize) -> Self {
        Self {
            m: vec![0.0; len],
            v: vec![0.0; len],
        }
    }

    fn step(&mut self, params: &mut [f32], grads: &[f32], step: i32) {
        let rate = LEARNING_RATE * (1.0 - BETA2.powi(step)).sqrt() / (1.0 - BETA1.powi(step));
        for (((p, g), m), v) in params
            .iter_mut()
            .zip(grads)
            .zip(&mut self.m)
            .zip(&mut self.v)
        {
            *m = BETA1 * *m + (1.0 - BETA1) * g;
            *v = BETA2 * *v + (1.0 - BETA2) * g * g;
            *p -= rate * *m / (v.sqrt() + EPSILON);
        }
    }
}

/// Train a head on `features` (each the backbone's output for one image) and
/// their class indices.
pub fn train_head(
    features: &[Vec<f32>],
    labels: &[usize],
    classes: usize,
    epochs: usize,
    seed: u64,
) -> Result<Head, String> {
    let inputs = features.first().map(Vec::len).ok_or("no training images")?;
    if features.len() != labels.len()
        || features.iter().any(|f| f.len() != inputs)
        || labels.iter().any(|&l| l >= classes)
    {
        return Err("training features and labels do not match".to_string());
    }

    let mut rng = Rng::new(seed);
    let mut head = Head {
        inputs,
        hidden: HIDDEN,
        classes,
        w1: glorot(&mut rng, inputs, HIDDEN),
        b1: vec![0.0; HIDDEN],
        w2: glorot(&mut rng, HIDDEN, classes),
        b2: vec![0.0; classes],
    };
    let mut adam = [
        Adam::new(head.w1.len()),
        Adam::new(HIDDEN),
        Adam::new(head.w2.len()),
        Adam::new(classes),
    ];
    let mut order: Vec<usize> = (0..features.len()).collect();
    let mut step = 0;
    let keep = 1.0 - DROPOUT;

    let mut hidden = vec![0.0; HIDDEN];
    let mut dropped = vec![0.0; HIDDEN];
    let mut probs = vec![0.0; classes];
    let mut d_hidden = vec![0.0; HIDDEN];

    for _ in 0..epochs {
        rng.shuffle(&mut order);

        for batch in order.chunks(BATCH_SIZE) {
            let mut g_w1 = vec![0.0; head.w1.len()];
            let mut g_b1 = vec![0.0; HIDDEN];
            let mut g_w2 = vec![0.0; head.w2.len()];
            let mut g_b2 = vec![0.0; classes];
            let scale = 1.0 / batch.len() as f32;

            for &i in batch {
                let x = &features[i];
                head.hidden(x, &mut hidden);
                // Inverted dropout, as Keras applies it while training
                for (d, &h) in dropped.iter_mut().zip(&hidden) {
                    *d = if rng.unit() < keep { h / keep } else { 0.0 };
                }
                head.logits(&dropped, &mut probs);
                softmax(&mut probs);

                // Softmax with cross entropy: the logit gradient is p - y
                probs[labels[i]] -= 1.0;
                d_hidden.fill(0.0);
                for (k, &d) in probs.iter().enumerate() {
                    let d = d * scale;
                    g_b2[k] += d;
                    let row = k * HIDDEN;
                    for j in 0..HIDDEN {
                        g_w2[row + j] += d * dropped[j];
                        d_hidden[j] += d * head.w2[row + j];
                    }
                }
                for j in 0..HIDDEN {
                    // Through dropout and the ReLU
                    if dropped[j] <= 0.0 {
                        continue;
                    }
                    let d = d_hidden[j] / keep;
                    g_b1[j] += d;
                    let row = &mut g_w1[j * inputs..(j + 1) * inputs];
                    for (g, &xv) in row.iter_mut().zip(x) {
                        *g += d * xv;
                    }
                }
            }

            step += 1;
            adam[0].step(&mut head.w1, &g_w1, step);
            adam[1].step(&mut head.b1, &g_b1, step);
            adam[2].step(&mut head.w2, &g_w2, step);
            adam[3].step(&mut head.b2, &g_b2, step);
        }
    }

    Ok(head)
}
