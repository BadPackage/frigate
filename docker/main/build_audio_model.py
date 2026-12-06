"""Convert Google's int8 YAMNet TFLite audio classifier to ONNX.

The image runs audio classification on ONNX Runtime, but Google publishes the
quantized YAMNet classifier Frigate always used only as TFLite. This converts
that exact model without TensorFlow: it reads the TFLite flatbuffer with the
`tflite` schema package and writes an ONNX graph with the same weights.

The int8 network is rebuilt from float operators so that it reproduces the
scores of TFLite's default (XNNPACK) kernels exactly, on any execution
provider: every int8 activation is held as a float tensor of `q - zero_point`,
which stays an exact integer through Conv and MatMul, and is requantized the
way XNNPACK does it, by a float32 multiply, round half to even and a clamp.
The model must run with graph optimizations off, since fusing the scale into
the convolution weights would change the rounding.

Input `waveform`: float32 [15600], 16 kHz mono in [-1, 1).
Output `scores`: float32 [1, 521], the AudioSet class scores.

Usage: python3 build_audio_model.py <model.tflite> <model.onnx>
"""

import argparse
import math

import numpy as np
import onnx
import tflite
from onnx import TensorProto, helper, numpy_helper

OPSET = 17
# ONNX Runtime 1.24, the oldest the images carry, reads IR 8 for opset 17
IR_VERSION = 8

ACTIVATIONS = {
    tflite.ActivationFunctionType.NONE: (None, None),
    tflite.ActivationFunctionType.RELU: (0.0, None),
    tflite.ActivationFunctionType.RELU6: (0.0, 6.0),
}


class Quantized:
    """An int8 tensor, held as a float tensor of `q - zero_point`."""

    def __init__(self, name: str, scale: float, zero_point: int) -> None:
        self.name = name
        self.scale = np.float32(scale)
        self.zero_point = int(zero_point)


class Complex:
    """A complex64 tensor, held as its real and imaginary parts."""

    def __init__(self, real: str, imag: str) -> None:
        self.real = real
        self.imag = imag


class Converter:
    def __init__(self, data: bytes) -> None:
        self.model = tflite.Model.GetRootAsModel(data, 0)
        self.graph = self.model.Subgraphs(0)
        self.nodes: list[onnx.NodeProto] = []
        self.initializers: list[onnx.TensorProto] = []
        self.values: dict[int, str | Quantized | Complex] = {}
        self.count = 0
        self.ops = {
            name: code
            for name, code in vars(tflite.BuiltinOperator).items()
            if not name.startswith("_")
        }

    def fresh(self, hint: str) -> str:
        self.count += 1
        return f"{hint}_{self.count}"

    def const(self, value: np.ndarray, hint: str = "const") -> str:
        name = self.fresh(hint)
        self.initializers.append(numpy_helper.from_array(value, name))
        return name

    def stored(self, value: np.ndarray, to: int, hint: str) -> str:
        """A constant kept in its narrow integer type and cast when the model
        runs, so int8 weights take a byte each in the file."""
        return self.node("Cast", [self.const(value, hint)], to=to)

    def node(self, op: str, inputs: list[str], hint: str | None = None, **attrs) -> str:
        output = self.fresh(hint or op.lower())
        self.nodes.append(helper.make_node(op, inputs, [output], **attrs))
        return output

    def tensor(self, index: int) -> tflite.Tensor:
        return self.graph.Tensors(index)

    def buffer(self, index: int) -> np.ndarray:
        """A constant tensor's data in its TFLite type and shape."""
        tensor = self.tensor(index)
        data = self.model.Buffers(tensor.Buffer()).DataAsNumpy()
        dtype = {
            tflite.TensorType.FLOAT32: np.float32,
            tflite.TensorType.INT32: np.int32,
            tflite.TensorType.INT64: np.int64,
            tflite.TensorType.INT8: np.int8,
        }[tensor.Type()]
        shape = tensor.ShapeAsNumpy().tolist() if tensor.ShapeLength() else []
        return np.frombuffer(data.tobytes(), dtype=dtype).reshape(shape)

    def quantization(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        q = self.tensor(index).Quantization()
        return q.ScaleAsNumpy().astype(np.float32), q.ZeroPointAsNumpy()

    def shape(self, index: int) -> list[int]:
        tensor = self.tensor(index)
        return tensor.ShapeAsNumpy().tolist() if tensor.ShapeLength() else []

    def options(self, op: tflite.Operator, kind: type) -> object:
        table = op.BuiltinOptions()
        options = kind()
        options.Init(table.Bytes, table.Pos)
        return options

    def requantize(
        self,
        accumulator: str,
        scale: np.ndarray,
        output: int,
        activation: int,
        channel_axis: int | None,
    ) -> Quantized:
        """Round an exact int32 accumulator to the output's int8 values."""
        out_scale, out_zero = self.quantization(output)
        out_scale = np.float32(out_scale[0])
        out_zero = int(out_zero[0])
        low, high = -128, 127
        act_low, act_high = ACTIVATIONS[activation]

        # XNNPACK's clamp for a fused activation, in the output's int8 values
        if act_low is not None:
            low = max(low, out_zero + int(np.rint(act_low / out_scale)))
        if act_high is not None:
            high = min(high, out_zero + int(np.rint(act_high / out_scale)))

        scale = np.asarray(scale, dtype=np.float32)

        if channel_axis is not None and scale.size > 1:
            shape = [1, 1, 1, 1]
            shape[channel_axis] = scale.size
            scale = scale.reshape(shape)

        scaled = self.node("Mul", [accumulator, self.const(scale, "scale")])
        rounded = self.node("Round", [scaled])
        clamped = self.node(
            "Clip",
            [
                rounded,
                self.const(np.array(low - out_zero, np.float32), "low"),
                self.const(np.array(high - out_zero, np.float32), "high"),
            ],
        )
        return Quantized(clamped, out_scale, out_zero)

    def convert(self) -> onnx.ModelProto:
        graph = self.graph
        (input_index,) = graph.InputsAsNumpy()
        (output_index,) = graph.OutputsAsNumpy()
        input_shape = self.shape(input_index)
        self.values[input_index] = "waveform"

        names = {code: name for name, code in self.ops.items()}

        for i in range(graph.OperatorsLength()):
            op = graph.Operators(i)
            code = self.model.OperatorCodes(op.OpcodeIndex())
            kind = names[max(code.BuiltinCode(), code.DeprecatedBuiltinCode())]
            handler = getattr(self, f"op_{kind.lower()}", None)

            if handler is None:
                raise ValueError(f"unsupported TFLite operator {kind}")

            inputs = op.InputsAsNumpy().tolist()
            outputs = op.OutputsAsNumpy().tolist()
            self.values[outputs[0]] = handler(op, inputs, outputs)

        scores = self.values[output_index]
        assert isinstance(scores, str), "the model must end in a float tensor"
        self.nodes.append(helper.make_node("Identity", [scores], ["scores"]))

        onnx_graph = helper.make_graph(
            self.nodes,
            "yamnet",
            [helper.make_tensor_value_info("waveform", TensorProto.FLOAT, input_shape)],
            [
                helper.make_tensor_value_info(
                    "scores", TensorProto.FLOAT, self.shape(output_index)
                )
            ],
            self.initializers,
        )
        model = helper.make_model(
            onnx_graph,
            opset_imports=[helper.make_opsetid("", OPSET)],
            producer_name="frigate build_audio_model.py",
        )
        model.ir_version = IR_VERSION
        model.doc_string = (
            "YAMNet (Apache-2.0), converted from Google's int8 TFLite classifier. "
            "Run with graph optimizations disabled to match TFLite exactly."
        )
        onnx.checker.check_model(model, full_check=True)
        return model

    # float operators of the spectrogram

    def op_strided_slice(self, op, inputs, outputs):
        options = self.options(op, tflite.StridedSliceOptions)
        assert not (
            options.BeginMask()
            or options.EndMask()
            or options.EllipsisMask()
            or options.NewAxisMask()
            or options.ShrinkAxisMask()
        ), "strided slice masks are not supported"
        begin, end, strides = (self.buffer(i).astype(np.int64) for i in inputs[1:4])
        return self.node(
            "Slice",
            [
                self.values[inputs[0]],
                self.const(begin),
                self.const(end),
                self.const(np.arange(begin.size, dtype=np.int64)),
                self.const(strides),
            ],
        )

    def op_reshape(self, op, inputs, outputs):
        value = self.values[inputs[0]]
        shape = self.shape(outputs[0])

        if isinstance(value, Complex):
            target = self.const(np.array(shape, np.int64), "shape")
            return Complex(
                self.node("Reshape", [value.real, target]),
                self.node("Reshape", [value.imag, target]),
            )

        if isinstance(value, Quantized):
            # 4-D int8 tensors are NCHW here; the reshapes this handles only
            # add or remove axes of size one around a single channel
            if len(shape) == 4:
                assert shape[3] == 1, "only single channel NHWC reshapes"
                shape = [shape[0], 1, shape[1], shape[2]]

            target = self.const(np.array(shape, np.int64), "shape")
            return Quantized(
                self.node("Reshape", [value.name, target]),
                value.scale,
                value.zero_point,
            )

        target = self.const(np.array(shape, np.int64), "shape")
        return self.node("Reshape", [value, target])

    def op_gather(self, op, inputs, outputs):
        options = self.options(op, tflite.GatherOptions)
        indices = self.buffer(inputs[1]).astype(np.int64)
        return self.node(
            "Gather",
            [self.values[inputs[0]], self.const(indices, "indices")],
            axis=options.Axis(),
        )

    def op_mul(self, op, inputs, outputs):
        options = self.options(op, tflite.MulOptions)
        assert options.FusedActivationFunction() == 0
        return self.node(
            "Mul", [self.values[inputs[0]], self.const(self.buffer(inputs[1]))]
        )

    def op_pad(self, op, inputs, outputs):
        paddings = self.buffer(inputs[1]).astype(np.int64)
        pads = np.concatenate([paddings[:, 0], paddings[:, 1]])
        return self.node("Pad", [self.values[inputs[0]], self.const(pads, "pads")])

    def op_rfft2d(self, op, inputs, outputs):
        """The real FFT as a matrix product in double precision, as TFLite's
        fft2d kernel computes it in double."""
        rows, length = self.buffer(inputs[1]).tolist()
        assert rows == 1, "only a 2-D FFT over one row is supported"
        bins = length // 2 + 1
        angle = (
            2.0
            * math.pi
            * (np.arange(length)[:, None] * np.arange(bins)[None, :] % length)
            / length
        )
        x = self.node("Cast", [self.values[inputs[0]]], to=TensorProto.DOUBLE)
        real = self.node("MatMul", [x, self.const(np.cos(angle), "dft_cos")])
        imag = self.node("MatMul", [x, self.const(-np.sin(angle), "dft_sin")])
        return Complex(
            self.node("Cast", [real], to=TensorProto.FLOAT),
            self.node("Cast", [imag], to=TensorProto.FLOAT),
        )

    def op_complex_abs(self, op, inputs, outputs):
        """|z| rounded once from double, as hypotf rounds it."""
        value = self.values[inputs[0]]
        assert isinstance(value, Complex)
        real = self.node("Cast", [value.real], to=TensorProto.DOUBLE)
        imag = self.node("Cast", [value.imag], to=TensorProto.DOUBLE)
        sum_squares = self.node(
            "Add",
            [self.node("Mul", [real, real]), self.node("Mul", [imag, imag])],
        )
        return self.node(
            "Cast", [self.node("Sqrt", [sum_squares])], to=TensorProto.FLOAT
        )

    def op_log(self, op, inputs, outputs):
        return self.node("Log", [self.values[inputs[0]]])

    def op_fully_connected(self, op, inputs, outputs):
        options = self.options(op, tflite.FullyConnectedOptions)
        value = self.values[inputs[0]]
        weights = self.buffer(inputs[1])
        bias = self.buffer(inputs[2]) if len(inputs) > 2 and inputs[2] >= 0 else None

        if not isinstance(value, Quantized):
            assert options.FusedActivationFunction() == 0
            product = self.node(
                "MatMul", [value, self.const(np.ascontiguousarray(weights.T))]
            )

            if bias is None:
                return product

            return self.node("Add", [product, self.const(bias)])

        # int8: an exact integer product in double, then requantized
        in_scale = value.scale
        w_scale, _ = self.quantization(inputs[1])
        out_scale, _ = self.quantization(outputs[0])
        flat = self.node(
            "Reshape",
            [
                value.name,
                self.const(np.array([-1, weights.shape[1]], np.int64), "shape"),
            ],
        )
        x = self.node("Cast", [flat], to=TensorProto.DOUBLE)
        product = self.node(
            "MatMul",
            [
                x,
                self.stored(
                    np.ascontiguousarray(weights.T), TensorProto.DOUBLE, "weights"
                ),
            ],
        )

        if bias is not None:
            product = self.node(
                "Add", [product, self.stored(bias, TensorProto.DOUBLE, "bias")]
            )

        accumulator = self.node("Cast", [product], to=TensorProto.FLOAT)
        scale = np.float32(in_scale * w_scale[0] / np.float32(out_scale[0]))
        return self.requantize(
            accumulator, scale, outputs[0], options.FusedActivationFunction(), None
        )

    # int8 operators of the network

    def op_quantize(self, op, inputs, outputs):
        scale, zero = self.quantization(outputs[0])
        inverse = np.float32(1.0) / np.float32(scale[0])
        scaled = self.node(
            "Mul", [self.values[inputs[0]], self.const(np.array(inverse))]
        )
        rounded = self.node("Round", [scaled])
        zero_point = int(zero[0])
        clamped = self.node(
            "Clip",
            [
                rounded,
                self.const(np.array(-128 - zero_point, np.float32), "low"),
                self.const(np.array(127 - zero_point, np.float32), "high"),
            ],
        )
        return Quantized(clamped, scale[0], zero_point)

    def op_split(self, op, inputs, outputs):
        options = self.options(op, tflite.SplitOptions)
        assert options.NumSplits() == 1, "only a split into one part"
        return self.values[inputs[1]]

    def conv(self, op, inputs, outputs, depthwise: bool):
        kind = tflite.DepthwiseConv2DOptions if depthwise else tflite.Conv2DOptions
        options = self.options(op, kind)
        assert options.DilationHFactor() == 1 and options.DilationWFactor() == 1
        value = self.values[inputs[0]]
        assert isinstance(value, Quantized)
        weights = self.buffer(inputs[1])
        bias = self.buffer(inputs[2])
        assert np.abs(bias).max() < 2**24, "the bias must be exact in float32"
        _, height, width, channels = self.shape(inputs[0])

        if depthwise:
            assert options.DepthMultiplier() == 1
            # [1, kh, kw, C] -> [C, 1, kh, kw]
            kernel = weights.transpose(3, 0, 1, 2)
            group = channels
        else:
            # [O, kh, kw, I] -> [O, I, kh, kw]
            kernel = weights.transpose(0, 3, 1, 2)
            group = 1

        kh, kw = kernel.shape[2:]
        stride_h, stride_w = options.StrideH(), options.StrideW()

        if options.Padding() == tflite.Padding.SAME:
            out_h = -(-height // stride_h)
            out_w = -(-width // stride_w)
            pad_h = max((out_h - 1) * stride_h + kh - height, 0)
            pad_w = max((out_w - 1) * stride_w + kw - width, 0)
            pads = [pad_h // 2, pad_w // 2, pad_h - pad_h // 2, pad_w - pad_w // 2]
        else:
            pads = [0, 0, 0, 0]

        accumulator = self.node(
            "Conv",
            [
                value.name,
                self.stored(np.ascontiguousarray(kernel), TensorProto.FLOAT, "kernel"),
                self.stored(bias, TensorProto.FLOAT, "bias"),
            ],
            group=group,
            kernel_shape=[kh, kw],
            pads=pads,
            strides=[stride_h, stride_w],
        )
        w_scale, _ = self.quantization(inputs[1])
        out_scale, _ = self.quantization(outputs[0])
        scale = (value.scale * w_scale / np.float32(out_scale[0])).astype(np.float32)
        return self.requantize(
            accumulator, scale, outputs[0], options.FusedActivationFunction(), 1
        )

    def op_conv_2d(self, op, inputs, outputs):
        return self.conv(op, inputs, outputs, depthwise=False)

    def op_depthwise_conv_2d(self, op, inputs, outputs):
        return self.conv(op, inputs, outputs, depthwise=True)

    def op_mean(self, op, inputs, outputs):
        value = self.values[inputs[0]]
        assert isinstance(value, Quantized)
        axes = sorted(self.buffer(inputs[1]).tolist())
        assert axes == [1, 2], "only the spatial mean of an NHWC tensor"
        _, height, width, _ = self.shape(inputs[0])
        count = height * width
        total = self.node(
            "ReduceSum",
            [value.name, self.const(np.array([2, 3], np.int64), "axes")],
            keepdims=1,
        )
        out_scale, _ = self.quantization(outputs[0])
        scale = np.float32(value.scale / (np.float32(out_scale[0]) * np.float32(count)))
        return self.requantize(total, scale, outputs[0], 0, None)

    def op_logistic(self, op, inputs, outputs):
        """XNNPACK's sigmoid table over the 256 int8 inputs."""
        value = self.values[inputs[0]]
        assert isinstance(value, Quantized)
        out_scale, out_zero = self.quantization(outputs[0])
        out_zero = int(out_zero[0])
        table = np.zeros(256, np.float32)

        for q in range(-128, 128):
            x = np.float32(value.scale) * np.float32(q - value.zero_point)
            y = np.float32(1) / (np.float32(1) + np.exp(-x, dtype=np.float32))
            out = min(max(int(np.rint(y / out_scale[0])) + out_zero, -128), 127)
            table[q + 128] = out - out_zero

        index = self.node(
            "Cast",
            [
                self.node(
                    "Add",
                    [
                        value.name,
                        self.const(
                            np.array(value.zero_point + 128, np.float32), "offset"
                        ),
                    ],
                )
            ],
            to=TensorProto.INT64,
        )
        return Quantized(
            self.node("Gather", [self.const(table, "sigmoid"), index], axis=0),
            out_scale[0],
            out_zero,
        )

    def op_dequantize(self, op, inputs, outputs):
        value = self.values[inputs[0]]
        assert isinstance(value, Quantized)
        return self.node("Mul", [value.name, self.const(np.array(value.scale))])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("tflite", help="the int8 YAMNet classifier")
    parser.add_argument("onnx", help="where to write the ONNX model")
    args = parser.parse_args()

    with open(args.tflite, "rb") as f:
        model = Converter(f.read()).convert()

    onnx.save(model, args.onnx)


if __name__ == "__main__":
    main()
