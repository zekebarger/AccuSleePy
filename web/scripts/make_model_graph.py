"""Create the ONNX file that the web app uses to run classification models

Usage, from the root of the repository:

    poetry run python web/scripts/make_model_graph.py

This needs the onnx package, which isn't one of the project's dependencies.

The file describes the layers in SSANN (see accusleepy/models.py), and has to be
created again if those change. It doesn't contain any weights. They're inputs instead,
so the same file works with every model. accusleepy/model_file.py gets them from the
files that the desktop app creates, and combines batch normalization with convolution.
The number of epochs per image and the number of brain states can vary.
"""

from pathlib import Path

import onnx
from onnx import TensorProto, helper

OUTPUT_FILE = Path(__file__).parents[1] / "src" / "worker" / "ssann.onnx"
# number of channels produced by each convolution
CHANNELS = [8, 16, 32]


def describe(name, shape):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)


def main():
    inputs = [describe("images", ["epochs", 1, "height", "width"])]
    nodes = []
    previous, n_previous = "images", 1
    for i, n_channels in enumerate(CHANNELS, start=1):
        weight, bias = f"conv{i}.weight", f"conv{i}.bias"
        inputs += [
            describe(weight, [n_channels, n_previous, 3, 3]),
            describe(bias, [n_channels]),
        ]
        nodes += [
            helper.make_node(
                "Conv",
                [previous, weight, bias],
                [f"conv{i}"],
                kernel_shape=[3, 3],
                pads=[1, 1, 1, 1],
            ),
            helper.make_node("Relu", [f"conv{i}"], [f"relu{i}"]),
            helper.make_node(
                "MaxPool",
                [f"relu{i}"],
                [f"pool{i}"],
                kernel_shape=[2, 2],
                strides=[2, 2],
            ),
        ]
        previous, n_previous = f"pool{i}", n_channels
    inputs += [
        describe("fc1.weight", ["classes", "features"]),
        describe("fc1.bias", ["classes"]),
        describe("temperature", [1]),
    ]
    nodes += [
        helper.make_node("Flatten", [previous], ["flat"]),
        helper.make_node("Gemm", ["flat", "fc1.weight", "fc1.bias"], ["fc1"], transB=1),
        helper.make_node("Div", ["fc1", "temperature"], ["logits"]),
    ]
    model = helper.make_model(
        helper.make_graph(
            nodes, "SSANN", inputs, [describe("logits", ["epochs", "classes"])]
        ),
        opset_imports=[helper.make_opsetid("", 20)],
        ir_version=10,
    )
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT_FILE)


if __name__ == "__main__":
    main()
