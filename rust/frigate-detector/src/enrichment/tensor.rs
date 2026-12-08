//! Tensor element types and conversion between raw little-endian wire bytes,
//! native Rust buffers and ONNX Runtime values.

use ort::value::{DynValue, Outlet, Tensor, TensorElementType, ValueType};

use super::protocol::{IoMeta, MAX_PAYLOAD_BYTES, TensorSpec};

/// Supported primitive tensor element types on the enrichment wire protocol.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F64,
    I64,
    I32,
    I16,
    I8,
    U8,
    U16,
    U32,
    U64,
    Bool,
}

impl Dtype {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "f32" => Ok(Self::F32),
            "f64" => Ok(Self::F64),
            "i64" => Ok(Self::I64),
            "i32" => Ok(Self::I32),
            "i16" => Ok(Self::I16),
            "i8" => Ok(Self::I8),
            "u8" => Ok(Self::U8),
            "u16" => Ok(Self::U16),
            "u32" => Ok(Self::U32),
            "u64" => Ok(Self::U64),
            "bool" => Ok(Self::Bool),
            other => Err(format!("unsupported tensor dtype {other:?}")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::I64 => "i64",
            Self::I32 => "i32",
            Self::I16 => "i16",
            Self::I8 => "i8",
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::U32 => "u32",
            Self::U64 => "u64",
            Self::Bool => "bool",
        }
    }

    pub fn byte_size(self) -> usize {
        match self {
            Self::I8 | Self::U8 | Self::Bool => 1,
            Self::I16 | Self::U16 => 2,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F64 | Self::I64 | Self::U64 => 8,
        }
    }

    pub fn from_ort(ty: TensorElementType) -> Result<Self, String> {
        match ty {
            TensorElementType::Float32 => Ok(Self::F32),
            TensorElementType::Float64 => Ok(Self::F64),
            TensorElementType::Int64 => Ok(Self::I64),
            TensorElementType::Int32 => Ok(Self::I32),
            TensorElementType::Int16 => Ok(Self::I16),
            TensorElementType::Int8 => Ok(Self::I8),
            TensorElementType::Uint8 => Ok(Self::U8),
            TensorElementType::Uint16 => Ok(Self::U16),
            TensorElementType::Uint32 => Ok(Self::U32),
            TensorElementType::Uint64 => Ok(Self::U64),
            TensorElementType::Bool => Ok(Self::Bool),
            other => Err(format!("unsupported ONNX tensor element type {other:?}")),
        }
    }
}

/// Owned typed input tensor passed directly from native Rust pipelines to ONNX Runtime.
#[derive(Debug)]
pub enum NativeInput {
    F32 {
        name: String,
        shape: Vec<usize>,
        data: Vec<f32>,
    },
    I64 {
        name: String,
        shape: Vec<usize>,
        data: Vec<i64>,
    },
}

/// Float32 output tensor returned by native Rust pipeline inference.
#[derive(Clone, Debug)]
pub struct NativeOutput {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

fn expected_tensor_bytes(dtype: Dtype, shape: &[usize]) -> Result<usize, String> {
    let mut elements = 1usize;
    for &dim in shape {
        i64::try_from(dim).map_err(|_| format!("tensor dimension {dim} exceeds i64::MAX"))?;
        elements = elements
            .checked_mul(dim)
            .ok_or_else(|| format!("tensor shape {shape:?} overflows element count"))?;
    }

    elements
        .checked_mul(dtype.byte_size())
        .ok_or_else(|| format!("tensor shape {shape:?} overflows byte size"))
}

/// Validate a tensor descriptor against a raw little-endian slice.
pub(super) fn validate_tensor_bytes(spec: &TensorSpec, raw: &[u8]) -> Result<Dtype, String> {
    let dtype = Dtype::parse(&spec.dtype)?;
    let expected = expected_tensor_bytes(dtype, &spec.shape)?;

    if spec.bytes != expected {
        return Err(format!(
            "input {:?} declared {} bytes, expected {} for shape {:?} and dtype {}",
            spec.name,
            spec.bytes,
            expected,
            spec.shape,
            dtype.as_str()
        ));
    }

    if raw.len() != expected {
        return Err(format!(
            "input {:?} payload has {} bytes, expected {expected}",
            spec.name,
            raw.len()
        ));
    }

    Ok(dtype)
}

/// Build an ONNX Runtime tensor from a validated raw little-endian slice.
pub(super) fn bytes_to_ort_tensor(spec: &TensorSpec, raw: &[u8]) -> Result<DynValue, String> {
    let dtype = validate_tensor_bytes(spec, raw)?;
    let shape = spec.shape.clone();

    macro_rules! from_le {
        ($rust_ty:ty, $width:literal) => {{
            let data: Vec<$rust_ty> = raw
                .as_chunks::<$width>()
                .0
                .iter()
                .map(|b| <$rust_ty>::from_le_bytes(*b))
                .collect();
            Tensor::from_array((shape, data)).map(Tensor::into_dyn)
        }};
    }

    let tensor = match dtype {
        Dtype::F32 => from_le!(f32, 4),
        Dtype::F64 => from_le!(f64, 8),
        Dtype::I64 => from_le!(i64, 8),
        Dtype::I32 => from_le!(i32, 4),
        Dtype::I16 => from_le!(i16, 2),
        Dtype::I8 => from_le!(i8, 1),
        Dtype::U8 => Tensor::from_array((shape, raw.to_vec())).map(Tensor::into_dyn),
        Dtype::U16 => from_le!(u16, 2),
        Dtype::U32 => from_le!(u32, 4),
        Dtype::U64 => from_le!(u64, 8),
        Dtype::Bool => {
            let data: Vec<bool> = raw.iter().map(|&b| b != 0).collect();
            Tensor::from_array((shape, data)).map(Tensor::into_dyn)
        }
    };
    tensor.map_err(|e| e.to_string())
}

fn reserve_output_bytes(out: &mut Vec<u8>, additional: usize) -> Result<(), String> {
    let total = out
        .len()
        .checked_add(additional)
        .ok_or_else(|| "output payload size overflowed".to_string())?;
    if total > MAX_PAYLOAD_BYTES {
        return Err(format!(
            "output payload size {total} exceeds maximum of {MAX_PAYLOAD_BYTES} bytes"
        ));
    }
    out.reserve(additional);
    Ok(())
}

fn extract_shape_usize(name: &str, shape: &[i64]) -> Result<Vec<usize>, String> {
    shape
        .iter()
        .map(|&d| {
            usize::try_from(d).map_err(|_| format!("negative output dimension {d} in {name:?}"))
        })
        .collect()
}

/// Append an ONNX Runtime output tensor to `out_payload` as raw little-endian
/// bytes and describe it.
pub(super) fn ort_value_to_bytes(
    name: &str,
    value: &DynValue,
    out_payload: &mut Vec<u8>,
) -> Result<TensorSpec, String> {
    let ValueType::Tensor { ty, .. } = value.dtype() else {
        return Err(format!(
            "unsupported output value type for {name:?}: {:?}",
            value.dtype()
        ));
    };

    let dtype = Dtype::from_ort(*ty)?;
    let fail = |e: ort::Error| e.to_string();

    macro_rules! extract_le {
        ($rust_ty:ty) => {{
            let (shape, data) = value.try_extract_tensor::<$rust_ty>().map_err(fail)?;
            let shape = extract_shape_usize(name, shape)?;
            let bytes = data
                .len()
                .checked_mul(dtype.byte_size())
                .ok_or_else(|| format!("output {name:?} byte length overflowed"))?;
            reserve_output_bytes(out_payload, bytes)?;
            for &v in data {
                out_payload.extend_from_slice(&v.to_le_bytes());
            }
            (shape, bytes)
        }};
    }

    let (shape, bytes) = match dtype {
        Dtype::F32 => extract_le!(f32),
        Dtype::F64 => extract_le!(f64),
        Dtype::I64 => extract_le!(i64),
        Dtype::I32 => extract_le!(i32),
        Dtype::I16 => extract_le!(i16),
        Dtype::I8 => extract_le!(i8),
        Dtype::U8 => {
            let (shape, data) = value.try_extract_tensor::<u8>().map_err(fail)?;
            let shape = extract_shape_usize(name, shape)?;
            reserve_output_bytes(out_payload, data.len())?;
            out_payload.extend_from_slice(data);
            (shape, data.len())
        }
        Dtype::U16 => extract_le!(u16),
        Dtype::U32 => extract_le!(u32),
        Dtype::U64 => extract_le!(u64),
        Dtype::Bool => {
            let (shape, data) = value.try_extract_tensor::<bool>().map_err(fail)?;
            let shape = extract_shape_usize(name, shape)?;
            reserve_output_bytes(out_payload, data.len())?;
            out_payload.extend(data.iter().map(|&v| u8::from(v)));
            (shape, data.len())
        }
    };

    Ok(TensorSpec {
        name: name.to_string(),
        dtype: dtype.as_str().to_string(),
        shape,
        bytes,
    })
}

/// Convert an ONNX Runtime output tensor to a float32 [`NativeOutput`].
pub(super) fn ort_value_to_native_f32(
    name: &str,
    value: &DynValue,
) -> Result<NativeOutput, String> {
    let ValueType::Tensor { ty, .. } = value.dtype() else {
        return Err(format!(
            "unsupported output value type for {name:?}: {:?}",
            value.dtype()
        ));
    };

    fn extract<T: ort::value::PrimitiveTensorElementType + Copy>(
        name: &str,
        value: &DynValue,
        convert: impl Fn(T) -> f32,
    ) -> Result<NativeOutput, String> {
        let (shape, data) = value.try_extract_tensor::<T>().map_err(|e| e.to_string())?;
        let shape = extract_shape_usize(name, shape)?;
        Ok(NativeOutput {
            name: name.to_string(),
            shape,
            data: data.iter().copied().map(convert).collect(),
        })
    }

    match ty {
        TensorElementType::Float32 => extract::<f32>(name, value, |v| v),
        TensorElementType::Float64 => extract::<f64>(name, value, |v| v as f32),
        TensorElementType::Int64 => extract::<i64>(name, value, |v| v as f32),
        TensorElementType::Int32 => extract::<i32>(name, value, |v| v as f32),
        TensorElementType::Uint8 => extract::<u8>(name, value, |v| v as f32),
        TensorElementType::Int8 => extract::<i8>(name, value, |v| v as f32),
        other => Err(format!(
            "unsupported native output tensor element type {other:?} for {name:?}"
        )),
    }
}

/// Describe a session input or output for `load_model` responses.
pub(super) fn outlet_meta(outlet: &Outlet) -> IoMeta {
    match outlet.dtype() {
        ValueType::Tensor { ty, shape, .. } => IoMeta {
            name: outlet.name().to_string(),
            dtype: ty.to_string(),
            shape: shape.iter().map(|&d| (d >= 0).then_some(d)).collect(),
        },
        other => IoMeta {
            name: outlet.name().to_string(),
            dtype: other.to_string(),
            shape: Vec::new(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dtype_validation_covers_all_supported_types_and_errors() {
        let cases = [
            ("f32", 4usize),
            ("f64", 8),
            ("i64", 8),
            ("i32", 4),
            ("i16", 2),
            ("i8", 1),
            ("u8", 1),
            ("u16", 2),
            ("u32", 4),
            ("u64", 8),
            ("bool", 1),
        ];

        for (name, width) in cases {
            let dtype = Dtype::parse(name).unwrap();
            assert_eq!(dtype.as_str(), name);
            assert_eq!(dtype.byte_size(), width);
            let spec = TensorSpec {
                name: "x".to_string(),
                dtype: name.to_string(),
                shape: vec![2, 3],
                bytes: 6 * width,
            };
            assert!(validate_tensor_bytes(&spec, &vec![0u8; 6 * width]).is_ok());
        }

        // Scalar tensor (empty shape -> 1 element).
        let scalar = TensorSpec {
            name: "s".to_string(),
            dtype: "i64".to_string(),
            shape: vec![],
            bytes: 8,
        };
        assert!(validate_tensor_bytes(&scalar, &[0u8; 8]).is_ok());

        // Mismatched byte length is rejected.
        let bad_len = TensorSpec {
            name: "bad".to_string(),
            dtype: "f32".to_string(),
            shape: vec![2, 2],
            bytes: 12,
        };
        assert!(validate_tensor_bytes(&bad_len, &[0u8; 12]).is_err());

        // Unknown dtype is rejected.
        assert!(Dtype::parse("complex128").is_err());
    }
}
