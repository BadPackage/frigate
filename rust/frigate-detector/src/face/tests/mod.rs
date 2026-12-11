//! Face pipeline tests over synthetic SCRFD outputs and a stub model runner,
//! so no ONNX Runtime library is needed.

use crate::enrichment::NativeOutput;
use crate::face::align::{FACE_TEMPLATE, FACE_TEMPLATE_SIZE};
use crate::face::detect::{SCRFD_INPUT_SIZE, SCRFD_STRIDES};

mod engine;
mod pipeline;

fn scrfd_outputs(faces: &[(usize, usize, f32, f32)]) -> Vec<NativeOutput> {
    let mut outputs = Vec::with_capacity(9);
    let sizes: [usize; 3] = SCRFD_STRIDES.map(|s| (SCRFD_INPUT_SIZE / s).pow(2) * 2);

    for (i, &sz) in sizes.iter().enumerate() {
        outputs.push(NativeOutput {
            name: format!("score_{i}"),
            shape: vec![sz, 1],
            data: vec![0.0f32; sz],
        });
    }
    for (i, &sz) in sizes.iter().enumerate() {
        outputs.push(NativeOutput {
            name: format!("bbox_{i}"),
            shape: vec![sz, 4],
            data: vec![0.0f32; sz * 4],
        });
    }
    for (i, &sz) in sizes.iter().enumerate() {
        outputs.push(NativeOutput {
            name: format!("kps_{i}"),
            shape: vec![sz, 10],
            data: vec![0.0f32; sz * 10],
        });
    }

    let cols = SCRFD_INPUT_SIZE / 8;
    for &(x, y, score, half_box) in faces {
        let idx = ((y / 8) * cols + x / 8) * 2;
        outputs[0].data[idx] = score;
        for side in 0..4 {
            outputs[3].data[idx * 4 + side] = half_box / 8.0;
        }
        let box_size = half_box * 2.0;
        for j in 0..5 {
            let ox = FACE_TEMPLATE[j][0] * (box_size / FACE_TEMPLATE_SIZE) - half_box;
            let oy = FACE_TEMPLATE[j][1] * (box_size / FACE_TEMPLATE_SIZE) - half_box;
            outputs[6].data[idx * 10 + j * 2] = ox / 8.0;
            outputs[6].data[idx * 10 + j * 2 + 1] = oy / 8.0;
        }
    }

    outputs
}
