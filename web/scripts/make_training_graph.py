"""Create the ONNX file that the web app uses to train classification models

Usage, from the root of the repository:

    poetry run python web/scripts/make_training_graph.py

This needs the onnx package, which isn't one of the project's dependencies.

The file performs one training step for SSANN (see accusleepy/models.py), and has to be
created again if its layers change. ONNX Runtime Web can't calculate gradients, so
they're written out here using ordinary operations. The graph takes a batch of images
and the state of the model, and returns the updated state. The number of epochs per
image and the number of brain states can vary.

This matches train_ssann() in accusleepy/classification.py: cross-entropy loss with a
weight for each class, and SGD with momentum. For each parameter "p", the velocity
input is "p.velocity", and the outputs are "p.new" and "p.velocity.new".
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

OUTPUT_FILE = Path(__file__).parents[1] / "src" / "worker" / "training_step.onnx"
# number of channels produced by each convolution
CHANNELS = [8, 16, 32]
# default values in torch.nn.BatchNorm2d
EPS = 1e-5
BN_MOMENTUM = 0.1


class Graph:
    """Collects nodes, and names their outputs"""

    def __init__(self):
        self.nodes = []
        self.constants = {}
        self.inputs = []
        self.outputs = []

    def op(self, op_type, *inputs, n_outputs=1, output=None, **attributes):
        prefix = f"{op_type}_{len(self.nodes)}"
        names = [output] if output else [f"{prefix}_{i}" for i in range(n_outputs)]
        self.nodes.append(helper.make_node(op_type, inputs, names, **attributes))
        return names[0] if n_outputs == 1 else names

    def constant(self, value, dtype=np.float32):
        array = np.array(value, dtype=dtype)
        name = f"constant_{array.dtype}_{array.tolist()}".replace(" ", "")
        self.constants[name] = numpy_helper.from_array(array, name)
        return name

    def ints(self, *values):
        return self.constant(values, np.int64)

    def input(self, name, shape, dtype=TensorProto.FLOAT):
        self.inputs.append(helper.make_tensor_value_info(name, dtype, shape))
        return name

    def output(self, name, shape):
        self.outputs.append(
            helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
        )

    def total(self, x, *axes, keepdims=0):
        return self.op("ReduceSum", x, self.ints(*axes), keepdims=keepdims)

    def mean(self, x):
        """Average over everything except channels"""
        return self.op("ReduceMean", x, self.ints(0, 2, 3), keepdims=1)


def main():
    g = Graph()
    one = g.constant(1)
    images = g.input("images", ["batch", 1, "height", "width"], TensorProto.UINT8)
    labels = g.input("labels", ["batch"], TensorProto.INT64)
    class_weights = g.input("class_weights", ["classes"])
    learning_rate = g.input("learning_rate", [])
    momentum = g.input("momentum", [])
    shapes = {}

    def parameter(name, shape):
        shapes[name] = shape
        return g.input(name, shape)

    # ---- forward ----
    x = g.op("Cast", images, to=TensorProto.FLOAT)
    layers = []
    n_in = 1
    for i, n_out in enumerate(CHANNELS, start=1):
        weight = parameter(f"conv{i}.weight", [n_out, n_in, 3, 3])
        bias = parameter(f"conv{i}.bias", [n_out])
        gamma = parameter(f"conv{i}_bn.weight", [n_out])
        beta = parameter(f"conv{i}_bn.bias", [n_out])
        conv = g.op("Conv", x, weight, bias, kernel_shape=[3, 3], pads=[1, 1, 1, 1])
        # batch normalization, using this batch's statistics
        mean = g.mean(conv)
        centered = g.op("Sub", conv, mean)
        variance = g.mean(g.op("Mul", centered, centered))
        scale = g.op("Div", one, g.op("Sqrt", g.op("Add", variance, g.constant(EPS))))
        z = g.op("Mul", centered, scale)
        per_channel = g.ints(1, n_out, 1, 1)
        gamma_4d = g.op("Reshape", gamma, per_channel)
        beta_4d = g.op("Reshape", beta, per_channel)
        relu = g.op("Relu", g.op("Add", g.op("Mul", z, gamma_4d), beta_4d))
        pool, indices = g.op(
            "MaxPool", relu, n_outputs=2, kernel_shape=[2, 2], strides=[2, 2]
        )

        # running statistics, which replace the batch's statistics after training.
        # PyTorch uses the unbiased variance here, but not above.
        shape = g.op("Shape", conv)
        n_values = g.op(
            "Cast",
            g.op("ReduceProd", g.op("Gather", shape, g.ints(0, 2, 3)), keepdims=0),
            to=TensorProto.FLOAT,
        )
        unbiased = g.op(
            "Mul", variance, g.op("Div", n_values, g.op("Sub", n_values, one))
        )
        for name, value in (("running_mean", mean), ("running_var", unbiased)):
            name = f"conv{i}_bn.{name}"
            old = g.input(name, [n_out])
            g.op(
                "Add",
                g.op("Mul", old, g.constant(1 - BN_MOMENTUM)),
                g.op(
                    "Mul",
                    g.op("Reshape", value, g.ints(n_out)),
                    g.constant(BN_MOMENTUM),
                ),
                output=f"{name}.new",
            )
            g.output(f"{name}.new", [n_out])
        layers.append((i, x, weight, scale, z, gamma_4d, relu, indices))
        x, n_in = pool, n_out

    fc_weight = parameter("fc1.weight", ["classes", "features"])
    fc_bias = parameter("fc1.bias", ["classes"])
    flat = g.op("Flatten", x)
    logits = g.op("Gemm", flat, fc_weight, fc_bias, transB=1)

    # ---- loss: weighted average of the cross-entropy ----
    log_p = g.op("LogSoftmax", logits, axis=1)
    n_classes = g.op("Shape", class_weights)
    one_hot = g.op("OneHot", labels, n_classes, g.constant([0, 1]), axis=1)
    weights = g.op("Gather", class_weights, labels)
    weights = g.op("Div", weights, g.op("ReduceSum", weights, keepdims=0))
    weights = g.op("Unsqueeze", weights, g.ints(1))
    g.op(
        "Neg",
        g.op(
            "ReduceSum",
            g.op("Mul", weights, g.op("Mul", one_hot, log_p)),
            keepdims=0,
        ),
        output="loss",
    )
    g.output("loss", [])

    # ---- backward ----
    gradients = {}
    grad = g.op("Mul", weights, g.op("Sub", g.op("Exp", log_p), one_hot))
    gradients["fc1.weight"] = g.op("Gemm", grad, flat, transA=1)
    gradients["fc1.bias"] = g.total(grad, 0)
    grad = g.op("Reshape", g.op("MatMul", grad, fc_weight), g.op("Shape", x))

    for i, x, weight, scale, z, gamma_4d, relu, indices in reversed(layers):
        # send each value back to the pixel that was the maximum
        flat_zeros = g.op(
            "ConstantOfShape",
            g.op("Unsqueeze", g.op("Size", relu), g.ints(0)),
        )
        grad = g.op(
            "ScatterElements",
            flat_zeros,
            g.op("Reshape", indices, g.ints(-1)),
            g.op("Reshape", grad, g.ints(-1)),
        )
        grad = g.op("Reshape", grad, g.op("Shape", relu))
        # ReLU
        grad = g.op("Mul", grad, g.op("Sign", relu))
        # batch normalization
        gradients[f"conv{i}_bn.weight"] = g.total(g.op("Mul", grad, z), 0, 2, 3)
        gradients[f"conv{i}_bn.bias"] = g.total(grad, 0, 2, 3)
        grad = g.op("Mul", grad, gamma_4d)
        projection = g.op("Mul", z, g.mean(g.op("Mul", grad, z)))
        grad = g.op("Sub", g.op("Sub", grad, g.mean(grad)), projection)
        grad = g.op("Mul", grad, scale)
        # convolution. The gradient of the weights is itself a convolution, if the
        # batch and channel dimensions are swapped.
        gradients[f"conv{i}.bias"] = g.total(grad, 0, 2, 3)
        gradients[f"conv{i}.weight"] = g.op(
            "Transpose",
            g.op(
                "Conv",
                g.op("Transpose", x, perm=[1, 0, 2, 3]),
                g.op("Transpose", grad, perm=[1, 0, 2, 3]),
                pads=[1, 1, 1, 1],
            ),
            perm=[1, 0, 2, 3],
        )
        if i > 1:
            grad = g.op(
                "ConvTranspose", grad, weight, kernel_shape=[3, 3], pads=[1, 1, 1, 1]
            )

    # ---- SGD with momentum ----
    for name, shape in shapes.items():
        velocity = g.input(f"{name}.velocity", shape)
        velocity = g.op(
            "Add",
            g.op("Mul", velocity, momentum),
            gradients[name],
            output=f"{name}.velocity.new",
        )
        g.op("Sub", name, g.op("Mul", velocity, learning_rate), output=f"{name}.new")
        g.output(f"{name}.new", shape)
        g.output(f"{name}.velocity.new", shape)

    model = helper.make_model(
        helper.make_graph(
            g.nodes,
            "SSANN training step",
            g.inputs,
            g.outputs,
            initializer=list(g.constants.values()),
        ),
        opset_imports=[helper.make_opsetid("", 20)],
        ir_version=10,
    )
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT_FILE)


if __name__ == "__main__":
    main()
