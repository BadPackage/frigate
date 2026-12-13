"""Build the ONNX models that bird and custom classification run on.

frigate-detector runs these on ONNX Runtime, so the image needs neither
TensorFlow nor LiteRT:

`bird`: converts Google's uint8 iNaturalist bird classifier (TFLite) to an ONNX
QDQ graph: the uint8 weights stay as they are, and every activation is
quantized and dequantized with the TFLite tensor's own scale, so the scores
follow the quantized model's rather than drifting as a float network would.

`backbone`: builds the frozen MobileNetV2 (alpha 0.35, ImageNet) feature
extractor that custom classification models are trained on, from the Keras
weights file, without Keras. It ends in the global average pool, so it returns
the 1280 features each model's own classification head takes.

Both graphs take `pixels`: float32 [N, 224, 224, 3], RGB values in 0..255.
`bird` returns `probs` [N, 965], `backbone` returns `features` [N, 1280].

Usage:
  python3 build_classification_models.py bird <model.tflite> <model.onnx>
  python3 build_classification_models.py backbone <weights.h5> <model.onnx>
"""

import argparse
import math

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

OPSET = 17
# ONNX Runtime 1.24, the oldest the images carry, reads IR 8 for opset 17
IR_VERSION = 8
INPUT_SIZE = 224
BN_EPSILON = 1e-3


class Graph:
    def __init__(self) -> None:
        self.nodes: list[onnx.NodeProto] = []
        self.initializers: list[onnx.TensorProto] = []
        self.count = 0

    def fresh(self, hint: str) -> str:
        self.count += 1
        return f"{hint}_{self.count}"

    def const(self, value: np.ndarray, hint: str = "const") -> str:
        name = self.fresh(hint)
        self.initializers.append(numpy_helper.from_array(value, name))
        return name

    def node(
        self,
        op: str,
        inputs: list[str],
        hint: str | None = None,
        output: str | None = None,
        **attrs,
    ) -> str:
        output = output or self.fresh(hint or op.lower())
        self.nodes.append(helper.make_node(op, inputs, [output], **attrs))
        return output

    def conv(
        self,
        value: str,
        weight: np.ndarray,
        bias: np.ndarray,
        stride: int,
        pads: list[int],
        group: int = 1,
    ) -> str:
        kernel = list(weight.shape[2:])
        return self.node(
            "Conv",
            [
                value,
                self.const(weight.astype(np.float32), "weight"),
                self.const(bias.astype(np.float32), "bias"),
            ],
            kernel_shape=kernel,
            strides=[stride, stride],
            pads=pads,
            group=group,
        )

    def relu6(self, value: str) -> str:
        return self.node(
            "Clip",
            [
                value,
                self.const(np.array(0.0, np.float32), "min"),
                self.const(np.array(6.0, np.float32), "max"),
            ],
        )

    def model(self, output: str, output_name: str, width: int) -> onnx.ModelProto:
        assert self.nodes[-1].output[0] == output, "output is the last node"
        self.nodes[-1].output[0] = output_name
        graph = helper.make_graph(
            self.nodes,
            "classification",
            [
                helper.make_tensor_value_info(
                    "pixels",
                    TensorProto.FLOAT,
                    ["N", INPUT_SIZE, INPUT_SIZE, 3],
                )
            ],
            [
                helper.make_tensor_value_info(
                    output_name, TensorProto.FLOAT, ["N", width]
                )
            ],
            self.initializers,
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)])
        model.ir_version = IR_VERSION
        onnx.checker.check_model(model)
        return model


def same_pads(size: int, kernel: int, stride: int) -> tuple[int, int]:
    """TensorFlow SAME padding: the odd pixel goes after."""
    out = math.ceil(size / stride)
    total = max((out - 1) * stride + kernel - size, 0)
    return total // 2, total - total // 2


def build_bird(path: str) -> onnx.ModelProto:
    import tflite

    model = tflite.Model.GetRootAsModel(open(path, "rb").read(), 0)
    sub = model.Subgraphs(0)
    names = {
        code: name
        for name, code in vars(tflite.BuiltinOperator).items()
        if not name.startswith("_")
    }
    activations = {
        tflite.ActivationFunctionType.NONE: None,
        tflite.ActivationFunctionType.RELU6: "relu6",
    }

    def shape(index: int) -> list[int]:
        return sub.Tensors(index).ShapeAsNumpy().tolist()

    def quantization(index: int) -> tuple[np.float32, int]:
        q = sub.Tensors(index).Quantization()
        scale = q.ScaleAsNumpy()
        assert scale.size == 1, "per-tensor quantization only"
        return np.float32(scale[0]), int(q.ZeroPointAsNumpy()[0])

    def raw(index: int) -> np.ndarray:
        tensor = sub.Tensors(index)
        dtype = {
            tflite.TensorType.UINT8: np.uint8,
            tflite.TensorType.INT32: np.int32,
        }[tensor.Type()]
        data = model.Buffers(tensor.Buffer()).DataAsNumpy()
        return np.frombuffer(data.tobytes(), dtype=dtype).reshape(shape(index))

    def dequantize(value: np.ndarray, index: int) -> str:
        scale, zero = quantization(index)
        return g.node(
            "DequantizeLinear",
            [
                g.const(np.ascontiguousarray(value), "quantized"),
                g.const(np.array(scale, np.float32), "scale"),
                g.const(np.array(zero, value.dtype), "zero"),
            ],
        )

    def requantize(value: str, index: int) -> str:
        """Round an activation to its uint8 tensor, as TFLite stores it."""
        scale, zero = quantization(index)
        scale_name = g.const(np.array(scale, np.float32), "scale")
        zero_name = g.const(np.array(zero, np.uint8), "zero")
        q = g.node("QuantizeLinear", [value, scale_name, zero_name])
        return g.node("DequantizeLinear", [q, scale_name, zero_name])

    def options(op, kind):
        table = op.BuiltinOptions()
        result = kind()
        result.Init(table.Bytes, table.Pos)
        return result

    g = Graph()
    input_index = sub.Inputs(0)
    # The pixel values are the uint8 input tensor itself
    scale, zero = quantization(input_index)
    pixels = g.node(
        "Cast",
        [g.node("Transpose", ["pixels"], perm=[0, 3, 1, 2])],
        to=TensorProto.UINT8,
    )
    x = g.node(
        "DequantizeLinear",
        [
            pixels,
            g.const(np.array(scale, np.float32), "scale"),
            g.const(np.array(zero, np.uint8), "zero"),
        ],
    )
    values = {input_index: x}
    spatial: dict[int, int] = {input_index: INPUT_SIZE}

    for i in range(sub.OperatorsLength()):
        op = sub.Operators(i)
        code = model.OperatorCodes(op.OpcodeIndex())
        name = names[max(code.BuiltinCode(), code.DeprecatedBuiltinCode())]
        inputs = op.InputsAsNumpy().tolist()
        out = op.OutputsAsNumpy().tolist()[0]
        activation = None

        if name in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            depthwise = name == "DEPTHWISE_CONV_2D"
            kind = tflite.DepthwiseConv2DOptions if depthwise else tflite.Conv2DOptions
            opts = options(op, kind)
            stride = opts.StrideH()
            assert stride == opts.StrideW()
            weight = raw(inputs[1])
            size = spatial[inputs[0]]
            kernel = weight.shape[1]

            if opts.Padding() == tflite.Padding.SAME:
                before, after = same_pads(size, kernel, stride)
            else:
                before, after = 0, 0

            if depthwise:
                # [1, H, W, C] -> [C, 1, H, W]
                weight = weight.transpose(3, 0, 1, 2)
                group = weight.shape[0]
            else:
                # [O, H, W, I] -> [O, I, H, W]
                weight = weight.transpose(0, 3, 1, 2)
                group = 1

            result = g.node(
                "Conv",
                [
                    values[inputs[0]],
                    dequantize(weight, inputs[1]),
                    dequantize(raw(inputs[2]), inputs[2]),
                ],
                kernel_shape=[kernel, kernel],
                strides=[stride, stride],
                pads=[before, before, after, after],
                group=group,
            )
            spatial[out] = (size + before + after - kernel) // stride + 1
            activation = activations[opts.FusedActivationFunction()]
        elif name == "ADD":
            opts = options(op, tflite.AddOptions)
            result = g.node("Add", [values[inputs[0]], values[inputs[1]]])
            spatial[out] = spatial[inputs[0]]
            activation = activations[opts.FusedActivationFunction()]
        elif name == "AVERAGE_POOL_2D":
            opts = options(op, tflite.Pool2DOptions)
            assert opts.Padding() == tflite.Padding.VALID
            result = g.node(
                "AveragePool",
                [values[inputs[0]]],
                kernel_shape=[opts.FilterHeight(), opts.FilterWidth()],
                strides=[opts.StrideH(), opts.StrideW()],
            )
            spatial[out] = 1
        elif name == "FULLY_CONNECTED":
            result = g.node(
                "Gemm",
                [
                    g.node("Flatten", [values[inputs[0]]], axis=1),
                    dequantize(raw(inputs[1]), inputs[1]),
                    dequantize(raw(inputs[2]), inputs[2]),
                ],
                transB=1,
            )
        elif name == "SOFTMAX":
            opts = options(op, tflite.SoftmaxOptions)
            assert opts.Beta() == 1.0
            result = g.node("Softmax", [values[inputs[0]]], axis=-1)
        else:
            raise ValueError(f"unsupported operator {name}")

        if activation == "relu6":
            result = g.relu6(result)

        values[out] = requantize(result, out)

    width = shape(sub.Outputs(0))[-1]
    return g.model(values[sub.Outputs(0)], "probs", width)


# (expansion, stride) of MobileNetV2's inverted residual blocks, as in Keras
BLOCKS = [
    (1, 1),
    (6, 2),
    (6, 1),
    (6, 2),
    (6, 1),
    (6, 1),
    (6, 2),
    (6, 1),
    (6, 1),
    (6, 1),
    (6, 1),
    (6, 1),
    (6, 1),
    (6, 2),
    (6, 1),
    (6, 1),
    (6, 1),
]


def build_backbone(path: str) -> onnx.ModelProto:
    import h5py

    weights = h5py.File(path, "r")
    layers: list[list[np.ndarray]] = []

    # Keras loads these by layer order, not name: the names changed over
    # keras-applications releases, the order did not
    for name in weights.attrs["layer_names"]:
        group = weights[name.decode()]
        tensors = [np.array(group[w.decode()]) for w in group.attrs["weight_names"]]

        if tensors:
            layers.append(tensors)

    layers.reverse()

    def conv_bn(
        value: str, stride: int, depthwise: bool = False, relu6: bool = True
    ) -> tuple[str, int]:
        (kernel,) = layers.pop()
        gamma, beta, mean, variance = layers.pop()
        factor = gamma / np.sqrt(variance + BN_EPSILON)
        size = kernel.shape[0]

        if depthwise:
            # [H, W, C, 1] -> [C, 1, H, W]
            weight = kernel.transpose(2, 3, 0, 1)
            group = weight.shape[0]
        else:
            # [H, W, I, O] -> [O, I, H, W]
            weight = kernel.transpose(3, 2, 0, 1)
            group = 1

        weight = weight * factor[:, None, None, None]
        bias = beta - mean * factor
        before, after = same_pads(sizes[-1], size, stride)
        result = g.conv(
            value, weight, bias, stride, [before, before, after, after], group
        )
        sizes.append((sizes[-1] + before + after - size) // stride + 1)
        return (g.relu6(result) if relu6 else result), weight.shape[0]

    g = Graph()
    sizes = [INPUT_SIZE]
    x = g.node(
        "Mul",
        ["pixels", g.const(np.array(1.0 / 255.0, np.float32), "rescale")],
    )
    x = g.node("Transpose", [x], perm=[0, 3, 1, 2])
    x, channels = conv_bn(x, 2)

    for expansion, stride in BLOCKS:
        block_input, in_channels = x, channels

        if expansion != 1:
            x, _ = conv_bn(x, 1)

        x, _ = conv_bn(x, stride, depthwise=True)
        x, channels = conv_bn(x, 1, relu6=False)

        if stride == 1 and in_channels == channels:
            x = g.node("Add", [block_input, x])

    x, channels = conv_bn(x, 1)
    assert not layers, f"{len(layers)} weighted layers left over"
    x = g.node("GlobalAveragePool", [x])
    x = g.node("Flatten", [x], axis=1)
    return g.model(x, "features", channels)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("kind", choices=["bird", "backbone"])
    parser.add_argument("source", help="the TFLite bird model or Keras weights")
    parser.add_argument("onnx", help="where to write the ONNX model")
    args = parser.parse_args()
    build = build_bird if args.kind == "bird" else build_backbone
    onnx.save(build(args.source), args.onnx)


if __name__ == "__main__":
    main()
