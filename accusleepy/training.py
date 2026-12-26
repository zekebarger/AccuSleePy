"""Train classification models without PyTorch.

The web app can't use PyTorch, so each training step runs in ONNX Runtime instead (see
web/scripts/make_training_graph.py). This module has the calculations that happen before
and after those steps. The desktop app also uses find_temperature(), and the native window uses
compare_to_labels() too. This module should only depend on numpy.
"""

import numpy as np

from accusleepy.constants import IMAGE_HEIGHT

# number of channels produced by each convolution in SSANN (see models.py)
CONV_CHANNELS = [8, 16, 32]
CONV_KERNEL_SIZE = 3
# range of temperatures to consider. If the model is correct for every epoch in the
# calibration set, then lower temperatures are always better.
MIN_TEMPERATURE = 0.1
MAX_TEMPERATURE = 10


def create_initial_parameters(
    n_classes: int, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """Create the parameters of a model that hasn't been trained

    The names, shapes, and distributions are the same as in a new SSANN.

    :param n_classes: number of classes the model will learn
    :param rng: random number generator
    :return: parameters and batch normalization statistics
    """

    def create_layer(name: str, shape: tuple[int, ...]) -> dict[str, np.ndarray]:
        # by default, PyTorch uses this range for both weights and biases
        limit = 1 / np.sqrt(np.prod(shape[1:]))
        return {
            f"{name}.weight": rng.uniform(-limit, limit, shape),
            f"{name}.bias": rng.uniform(-limit, limit, shape[0]),
        }

    parameters = {}
    n_inputs = 1
    for i, n_channels in enumerate(CONV_CHANNELS, start=1):
        parameters |= create_layer(
            f"conv{i}", (n_channels, n_inputs, CONV_KERNEL_SIZE, CONV_KERNEL_SIZE)
        )
        parameters |= {
            f"conv{i}_bn.weight": np.ones(n_channels),
            f"conv{i}_bn.bias": np.zeros(n_channels),
            f"conv{i}_bn.running_mean": np.zeros(n_channels),
            f"conv{i}_bn.running_var": np.ones(n_channels),
        }
        n_inputs = n_channels
    # each convolution is followed by pooling, which halves the image's height. Its
    # width is always 1 by the end.
    n_features = n_inputs * (IMAGE_HEIGHT // 2 ** len(CONV_CHANNELS))
    parameters |= create_layer("fc1", (n_classes, n_features))
    return {name: value.astype(np.float32) for name, value in parameters.items()}


def find_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Find the temperature that makes confidence scores as accurate as possible

    This minimizes the cross-entropy of the calibration set.

    :param logits: model output for each epoch in the calibration set, without
        temperature scaling
    :param labels: labels for the same epochs, in "class" format
    :return: temperature
    """
    if len(labels) == 0:
        raise ValueError("The calibration set is empty")
    logits = logits.astype(np.float64)
    # this doesn't affect the probabilities, and prevents overflow
    logits -= logits.max(axis=1, keepdims=True)
    mean_correct_logit = logits[np.arange(len(labels)), labels].mean()

    def is_too_low(temperature: float) -> bool:
        # The cross-entropy is a convex function of 1 / temperature. This is the sign
        # of its derivative.
        p = np.exp(logits / temperature)
        p /= p.sum(axis=1, keepdims=True)
        return (p * logits).sum(axis=1).mean() > mean_correct_logit

    low, high = MIN_TEMPERATURE, MAX_TEMPERATURE
    # each iteration halves the range, so this is more precise than necessary
    for _ in range(40):
        middle = (low + high) / 2
        if is_too_low(middle):
            low = middle
        else:
            high = middle
    return (low + high) / 2


def compare_to_labels(
    logits: np.ndarray, labels: np.ndarray
) -> tuple[list[int], list[int]]:
    """Count how often a model agrees with the labels in the calibration set

    :param logits: model output for each epoch in the calibration set
    :param labels: labels for the same epochs, in "class" format
    :return: for each class, the number of epochs that the model labeled correctly, and
        the total number of epochs
    """
    n_classes = logits.shape[1]
    is_correct = np.argmax(logits, axis=1) == labels
    return (
        np.bincount(labels[is_correct], minlength=n_classes).tolist(),
        np.bincount(labels, minlength=n_classes).tolist(),
    )
