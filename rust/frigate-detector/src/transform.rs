//! Turns a camera's NHWC uint8 frame into the tensor the model takes.

use crate::config::{InputDType, InputTensor};

/// Model input data, owned so it can be handed to ONNX Runtime.
pub enum Input {
    U8(Vec<u8>),
    F32(Vec<f32>),
}

/// Shape of the input tensor for a `width` x `height` RGB frame.
pub fn input_shape(layout: InputTensor, width: usize, height: usize) -> [usize; 4] {
    match layout {
        InputTensor::Nhwc => [1, height, width, 3],
        InputTensor::Nchw => [1, 3, height, width],
        InputTensor::Hwnc => [height, width, 1, 3],
        InputTensor::Hwcn => [height, width, 3, 1],
    }
}

/// Reorder and convert a `[1, height, width, 3]` frame.
///
/// With a batch of one, hwnc and hwcn have the same memory layout as nhwc, so
/// only nchw moves data.
pub fn transform(
    frame: &[u8],
    layout: InputTensor,
    dtype: InputDType,
    width: usize,
    height: usize,
) -> Input {
    let pixels = width * height;
    let frame = &frame[..pixels * 3];

    let index = |i: usize| -> usize {
        match layout {
            // i walks the output: channel planes of pixels
            InputTensor::Nchw => (i % pixels) * 3 + i / pixels,
            _ => i,
        }
    };

    match dtype {
        InputDType::Int if layout != InputTensor::Nchw => Input::U8(frame.to_vec()),
        InputDType::Int => Input::U8((0..frame.len()).map(|i| frame[index(i)]).collect()),
        InputDType::Float => Input::F32(
            (0..frame.len())
                .map(|i| frame[index(i)] as f32 / 255.0)
                .collect(),
        ),
        InputDType::FloatDenorm => {
            Input::F32((0..frame.len()).map(|i| frame[index(i)] as f32).collect())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // a 2x2 frame whose pixels are (0,1,2), (3,4,5), (6,7,8), (9,10,11)
    const FRAME: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

    #[test]
    fn nchw_splits_channels_into_planes() {
        let Input::U8(out) = transform(&FRAME, InputTensor::Nchw, InputDType::Int, 2, 2) else {
            panic!("expected uint8");
        };
        assert_eq!(out, vec![0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11]);
        assert_eq!(input_shape(InputTensor::Nchw, 2, 2), [1, 3, 2, 2]);
    }

    #[test]
    fn nhwc_is_unchanged() {
        let Input::U8(out) = transform(&FRAME, InputTensor::Nhwc, InputDType::Int, 2, 2) else {
            panic!("expected uint8");
        };
        assert_eq!(out, FRAME.to_vec());
    }

    #[test]
    fn float_scales_and_denorm_does_not() {
        let Input::F32(out) = transform(&FRAME, InputTensor::Nhwc, InputDType::Float, 2, 2) else {
            panic!("expected float");
        };
        assert_eq!(out[3], 3.0 / 255.0);

        let Input::F32(out) = transform(&FRAME, InputTensor::Nchw, InputDType::FloatDenorm, 2, 2)
        else {
            panic!("expected float");
        };
        assert_eq!(out[1], 3.0);
    }

    #[test]
    fn larger_segments_are_cut_to_the_model_input() {
        let mut segment = FRAME.to_vec();
        segment.extend([255; 30]);
        let Input::U8(out) = transform(&segment, InputTensor::Hwcn, InputDType::Int, 2, 2) else {
            panic!("expected uint8");
        };
        assert_eq!(out, FRAME.to_vec());
        assert_eq!(input_shape(InputTensor::Hwcn, 2, 2), [2, 2, 3, 1]);
    }
}
