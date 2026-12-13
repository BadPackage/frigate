//! Reads the classification head out of a custom model trained before the
//! TensorFlow removal (`model.tflite`).
//!
//! Those models are the frozen MobileNetV2 backbone plus a two layer head,
//! quantized to int8. The backbone is the same ImageNet network the shared
//! backbone ONNX is built from, so only the head's two fully connected layers
//! are read here, dequantized to float, and run on the shared backbone's
//! features. Only the parts of the TFLite flatbuffer schema those layers need
//! are parsed.

use super::head::Head;

const FULLY_CONNECTED: i32 = 9;
const FLOAT32: i8 = 0;
const INT32: i8 = 2;
const INT8: i8 = 9;

struct Buf<'a>(&'a [u8]);

#[derive(Clone, Copy)]
struct Table(usize);

impl<'a> Buf<'a> {
    fn bytes<const N: usize>(&self, at: usize) -> Result<[u8; N], String> {
        self.0
            .get(at..at + N)
            .and_then(|b| b.try_into().ok())
            .ok_or_else(|| "TFLite model is truncated".to_string())
    }

    fn u16(&self, at: usize) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.bytes(at)?))
    }

    fn u32(&self, at: usize) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.bytes(at)?))
    }

    fn root(&self) -> Result<Table, String> {
        Ok(Table(self.u32(0)? as usize))
    }

    /// Where field `index` of `table` is stored, if it is present.
    fn field(&self, table: Table, index: usize) -> Result<Option<usize>, String> {
        let soffset = i32::from_le_bytes(self.bytes(table.0)?) as i64;
        let vtable = usize::try_from(table.0 as i64 - soffset)
            .map_err(|_| "TFLite model has a bad vtable".to_string())?;
        let vtable_len = self.u16(vtable)? as usize;
        let slot = 4 + 2 * index;
        if slot + 2 > vtable_len {
            return Ok(None);
        }
        let offset = self.u16(vtable + slot)? as usize;
        Ok((offset != 0).then_some(table.0 + offset))
    }

    fn indirect(&self, at: usize) -> Result<usize, String> {
        Ok(at + self.u32(at)? as usize)
    }

    fn table(&self, table: Table, index: usize) -> Result<Option<Table>, String> {
        match self.field(table, index)? {
            Some(at) => Ok(Some(Table(self.indirect(at)?))),
            None => Ok(None),
        }
    }

    /// `(element start, length)` of a vector field.
    fn vector(&self, table: Table, index: usize) -> Result<(usize, usize), String> {
        match self.field(table, index)? {
            Some(at) => {
                let start = self.indirect(at)?;
                Ok((start + 4, self.u32(start)? as usize))
            }
            None => Ok((0, 0)),
        }
    }

    fn tables(&self, table: Table, index: usize) -> Result<Vec<Table>, String> {
        let (start, len) = self.vector(table, index)?;
        (0..len)
            .map(|i| Ok(Table(self.indirect(start + 4 * i)?)))
            .collect()
    }

    fn scalars<const N: usize, T>(
        &self,
        table: Table,
        index: usize,
        convert: fn([u8; N]) -> T,
    ) -> Result<Vec<T>, String> {
        let (start, len) = self.vector(table, index)?;
        (0..len)
            .map(|i| Ok(convert(self.bytes(start + N * i)?)))
            .collect()
    }

    fn scalar<const N: usize, T: Default>(
        &self,
        table: Table,
        index: usize,
        convert: fn([u8; N]) -> T,
    ) -> Result<T, String> {
        match self.field(table, index)? {
            Some(at) => Ok(convert(self.bytes(at)?)),
            None => Ok(T::default()),
        }
    }
}

struct Model<'a> {
    buf: Buf<'a>,
    tensors: Vec<Table>,
    buffers: Vec<Table>,
}

struct Layer {
    outputs: usize,
    inputs: usize,
    weights: Vec<f32>,
    bias: Vec<f32>,
}

impl Model<'_> {
    fn tensor_data(&self, tensor: Table) -> Result<(&[u8], i8, Vec<usize>), String> {
        let buf = &self.buf;
        let dtype = buf.scalar(tensor, 1, i8::from_le_bytes)?;
        let shape = buf
            .scalars(tensor, 0, i32::from_le_bytes)?
            .into_iter()
            .map(|d| usize::try_from(d).map_err(|_| "TFLite tensor has a negative dimension"))
            .collect::<Result<Vec<_>, _>>()?;
        let index = buf.scalar(tensor, 2, u32::from_le_bytes)? as usize;
        let buffer = *self
            .buffers
            .get(index)
            .ok_or("TFLite tensor names a missing buffer")?;
        let (start, len) = buf.vector(buffer, 0)?;
        let data = if len > 0 {
            buf.0.get(start..start + len)
        } else {
            // Large models keep their weights after the flatbuffer
            let offset = buf.scalar(buffer, 1, u64::from_le_bytes)? as usize;
            let size = buf.scalar(buffer, 2, u64::from_le_bytes)? as usize;
            buf.0.get(offset..offset + size)
        }
        .ok_or("TFLite buffer is truncated")?;
        Ok((data, dtype, shape))
    }

    /// Dequantized float values of a weight or bias tensor; `channels` is the
    /// size of its first axis, which per-channel scales run along.
    fn dequantize(&self, tensor: Table, channels: usize) -> Result<Vec<f32>, String> {
        let (data, dtype, _) = self.tensor_data(tensor)?;
        let buf = &self.buf;
        let (scales, zeros) = match buf.table(tensor, 4)? {
            Some(q) => (
                buf.scalars(q, 2, f32::from_le_bytes)?,
                buf.scalars(q, 3, i64::from_le_bytes)?,
            ),
            None => (Vec::new(), Vec::new()),
        };
        let per_channel = (data.len() / dtype_size(dtype)?).div_ceil(channels.max(1));
        let quant = |i: usize| -> Result<(f32, i64), String> {
            if scales.is_empty() {
                return Err("TFLite tensor is quantized without a scale".to_string());
            }
            let c = if scales.len() == 1 {
                0
            } else {
                i / per_channel
            };
            let scale = *scales.get(c).ok_or("TFLite tensor has too few scales")?;
            Ok((scale, zeros.get(c).or(zeros.first()).copied().unwrap_or(0)))
        };

        match dtype {
            FLOAT32 => Ok(data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect()),
            INT8 => data
                .iter()
                .enumerate()
                .map(|(i, &q)| {
                    let (scale, zero) = quant(i)?;
                    Ok(scale * (q as i8 as i64 - zero) as f32)
                })
                .collect(),
            INT32 => data
                .as_chunks::<4>()
                .0
                .iter()
                .enumerate()
                .map(|(i, b)| {
                    let (scale, zero) = quant(i)?;
                    Ok(scale * (i32::from_le_bytes(*b) as i64 - zero) as f32)
                })
                .collect(),
            other => Err(format!("unsupported TFLite weight type {other}")),
        }
    }

    fn layer(&self, inputs: &[i32]) -> Result<Layer, String> {
        let tensor = |i: usize| -> Result<Table, String> {
            let index = inputs.get(i).copied().unwrap_or(-1);
            usize::try_from(index)
                .ok()
                .and_then(|i| self.tensors.get(i).copied())
                .ok_or_else(|| "fully connected layer lacks a weight tensor".to_string())
        };
        let weight = tensor(1)?;
        let (_, _, shape) = self.tensor_data(weight)?;
        let [outputs, input_size] = shape[..] else {
            return Err("fully connected weights are not two dimensional".to_string());
        };
        let weights = self.dequantize(weight, outputs)?;
        let bias = match tensor(2) {
            Ok(bias) => self.dequantize(bias, outputs)?,
            Err(_) => vec![0.0; outputs],
        };
        if weights.len() != outputs * input_size || bias.len() != outputs {
            return Err("fully connected layer has mismatched weights".to_string());
        }
        Ok(Layer {
            outputs,
            inputs: input_size,
            weights,
            bias,
        })
    }
}

fn dtype_size(dtype: i8) -> Result<usize, String> {
    match dtype {
        INT8 => Ok(1),
        FLOAT32 | INT32 => Ok(4),
        other => Err(format!("unsupported TFLite weight type {other}")),
    }
}

/// The classification head of a legacy `model.tflite`: its last two fully
/// connected layers.
pub fn read_head(data: &[u8]) -> Result<Head, String> {
    let buf = Buf(data);
    let root = buf.root()?;
    let codes: Vec<i32> = buf
        .tables(root, 1)?
        .into_iter()
        .map(|code| {
            let deprecated = buf.scalar(code, 0, i8::from_le_bytes)? as i32;
            let builtin = buf.scalar(code, 3, i32::from_le_bytes)?;
            Ok(deprecated.max(builtin))
        })
        .collect::<Result<_, String>>()?;
    let graph = *buf
        .tables(root, 2)?
        .first()
        .ok_or("TFLite model has no subgraph")?;
    let model = Model {
        tensors: buf.tables(graph, 0)?,
        buffers: buf.tables(root, 4)?,
        buf,
    };

    let mut layers = Vec::new();
    for op in model.buf.tables(graph, 3)? {
        let opcode = model.buf.scalar(op, 0, u32::from_le_bytes)? as usize;
        if codes.get(opcode) == Some(&FULLY_CONNECTED) {
            layers.push(model.buf.scalars(op, 1, i32::from_le_bytes)?);
        }
    }

    let [.., first, second] = &layers[..] else {
        return Err("TFLite model has no two layer classification head".to_string());
    };
    let first = model.layer(first)?;
    let second = model.layer(second)?;
    if second.inputs != first.outputs {
        return Err("TFLite classification head layers do not connect".to_string());
    }

    let head = Head {
        inputs: first.inputs,
        hidden: first.outputs,
        classes: second.outputs,
        w1: first.weights,
        b1: first.bias,
        w2: second.weights,
        b2: second.bias,
    };
    head.check()?;
    Ok(head)
}
