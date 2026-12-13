//! The per-model classification head that runs on the shared backbone's
//! features: `features -> Dense(hidden, ReLU) -> Dense(classes) -> Softmax`.

use std::io::Write;
use std::path::Path;

const MAGIC: &[u8; 8] = b"FRGHEAD1";

#[derive(Clone, Debug, PartialEq)]
pub struct Head {
    pub inputs: usize,
    pub hidden: usize,
    pub classes: usize,
    /// `[hidden][inputs]`
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    /// `[classes][hidden]`
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
}

impl Head {
    pub fn check(&self) -> Result<(), String> {
        let sizes = [
            (self.w1.len(), self.hidden * self.inputs),
            (self.b1.len(), self.hidden),
            (self.w2.len(), self.classes * self.hidden),
            (self.b2.len(), self.classes),
        ];
        if self.inputs == 0 || self.hidden == 0 || self.classes == 0 {
            return Err("classification head has an empty layer".to_string());
        }
        if sizes.iter().any(|(got, want)| got != want) {
            return Err("classification head weights do not match its shape".to_string());
        }
        Ok(())
    }

    /// Hidden activations after the ReLU.
    pub(super) fn hidden(&self, features: &[f32], out: &mut [f32]) {
        for (j, value) in out.iter_mut().enumerate() {
            let row = &self.w1[j * self.inputs..(j + 1) * self.inputs];
            let sum: f32 = row.iter().zip(features).map(|(w, x)| w * x).sum();
            *value = (sum + self.b1[j]).max(0.0);
        }
    }

    /// Class logits from the hidden activations.
    pub(super) fn logits(&self, hidden: &[f32], out: &mut [f32]) {
        for (k, value) in out.iter_mut().enumerate() {
            let row = &self.w2[k * self.hidden..(k + 1) * self.hidden];
            let sum: f32 = row.iter().zip(hidden).map(|(w, h)| w * h).sum();
            *value = sum + self.b2[k];
        }
    }

    pub fn predict(&self, features: &[f32]) -> Result<Vec<f32>, String> {
        if features.len() != self.inputs {
            return Err(format!(
                "classification head takes {} features, got {}",
                self.inputs,
                features.len()
            ));
        }
        let mut hidden = vec![0.0; self.hidden];
        self.hidden(features, &mut hidden);
        let mut probs = vec![0.0; self.classes];
        self.logits(&hidden, &mut probs);
        softmax(&mut probs);
        Ok(probs)
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let mut data = Vec::with_capacity(
            20 + 4 * (self.w1.len() + self.b1.len() + self.w2.len() + self.b2.len()),
        );
        data.extend_from_slice(MAGIC);
        for size in [self.inputs, self.hidden, self.classes] {
            data.extend_from_slice(&(size as u32).to_le_bytes());
        }
        for values in [&self.w1, &self.b1, &self.w2, &self.b2] {
            for v in values.iter() {
                data.extend_from_slice(&v.to_le_bytes());
            }
        }

        // Written beside the target and renamed, so a reader never sees half a file
        let tmp = path.with_extension("head.tmp");
        let write = || -> std::io::Result<()> {
            let mut file = std::fs::File::create(&tmp)?;
            file.write_all(&data)?;
            file.sync_all()?;
            std::fs::rename(&tmp, path)
        };
        write().map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("can't write {}: {e}", path.display())
        })
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let data =
            std::fs::read(path).map_err(|e| format!("can't read {}: {e}", path.display()))?;
        let bad = || format!("{} is not a classification head", path.display());

        if data.len() < 20 || &data[..8] != MAGIC {
            return Err(bad());
        }
        let size = |i: usize| u32::from_le_bytes(data[8 + 4 * i..12 + 4 * i].try_into().unwrap());
        let (inputs, hidden, classes) = (size(0) as usize, size(1) as usize, size(2) as usize);
        let counts = [hidden * inputs, hidden, classes * hidden, classes];

        if data.len() != 20 + 4 * counts.iter().sum::<usize>() {
            return Err(bad());
        }

        let mut floats = data[20..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b));
        let mut take = |n: usize| floats.by_ref().take(n).collect::<Vec<f32>>();
        let head = Self {
            inputs,
            hidden,
            classes,
            w1: take(counts[0]),
            b1: take(counts[1]),
            w2: take(counts[2]),
            b2: take(counts[3]),
        };
        head.check().map_err(|_| bad())?;
        Ok(head)
    }
}

pub(super) fn softmax(values: &mut [f32]) {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in values.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in values.iter_mut() {
        *v /= sum;
    }
}
