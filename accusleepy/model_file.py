"""Read classification model files without PyTorch.

The web app can't use PyTorch, so it runs models with ONNX Runtime instead.
Its ONNX file describes the layers in SSANN (see models.py), but the weights
are inputs, so that any model saved by save_model() can be used directly.
This module gets those weights. It should only depend on numpy.
"""

import pickle
import zipfile
from collections import OrderedDict
from dataclasses import dataclass
from typing import IO, Any

import numpy as np

from accusleepy.brain_state_set import BRAIN_STATES_KEY

# types of data that can be in a model file
STORAGE_TYPES = {
    "HalfStorage": np.float16,
    "FloatStorage": np.float32,
    "DoubleStorage": np.float64,
    "LongStorage": np.int64,
}
N_CONV_LAYERS = 3
# the default value in torch.nn.BatchNorm2d
BATCH_NORM_EPS = 1e-5


@dataclass
class ModelFile:
    """Contents of a classification model file"""

    epoch_length: int | float  # epoch length used when training the model
    epochs_per_img: int  # number of epochs in each model input
    model_type: str  # default or real-time
    brain_states: list[dict]  # brain state options used when training the model
    weights: dict[str, np.ndarray]  # inputs for the ONNX version of the model


def _rebuild_tensor(
    storage: np.ndarray, offset: int, size: tuple, stride: tuple, *_
) -> np.ndarray:
    """Replacement for the function that PyTorch uses to unpickle tensors"""
    if not size:
        return storage[offset]
    last = offset + sum((n - 1) * step for n, step in zip(size, stride, strict=True))
    if offset < 0 or min(size) < 1 or min(stride) < 0 or last >= storage.size:
        raise pickle.UnpicklingError("tensor doesn't match its data")
    byte_strides = [step * storage.itemsize for step in stride]
    return np.lib.stride_tricks.as_strided(storage[offset:], size, byte_strides).copy()


class _Unpickler(pickle.Unpickler):
    """Unpickler that can only create the types of objects in model files

    Pickle files can run arbitrary code, unless we limit what they can import.
    """

    def __init__(self, archive: zipfile.ZipFile, folder: str):
        super().__init__(archive.open(f"{folder}data.pkl"))
        self.archive = archive
        self.folder = folder

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return _rebuild_tensor
        if module == "torch" and name in STORAGE_TYPES:
            return STORAGE_TYPES[name]
        raise pickle.UnpicklingError(f"{module}.{name} isn't allowed")

    def persistent_load(self, pid: tuple) -> np.ndarray:
        _, dtype, key, *_ = pid
        return np.frombuffer(self.archive.read(f"{self.folder}data/{key}"), dtype)


def _get_weights(state_dict: dict) -> dict[str, np.ndarray]:
    """Convert a model's parameters to inputs for the ONNX version

    Batch normalization is a linear function once training is complete, so it's
    combined with the convolution that comes before it.
    """
    # models that use temperature scaling are wrapped in another one
    params = {key.removeprefix("model."): value for key, value in state_dict.items()}
    weights = {}
    for i in range(1, N_CONV_LAYERS + 1):
        conv, norm = f"conv{i}", f"conv{i}_bn"
        scale = params[f"{norm}.weight"] / np.sqrt(
            params[f"{norm}.running_var"] + BATCH_NORM_EPS
        )
        weights[f"{conv}.weight"] = (
            params[f"{conv}.weight"] * scale[:, None, None, None]
        )
        weights[f"{conv}.bias"] = (
            params[f"{conv}.bias"] - params[f"{norm}.running_mean"]
        ) * scale + params[f"{norm}.bias"]
    weights["fc1.weight"] = params["fc1.weight"]
    weights["fc1.bias"] = params["fc1.bias"]
    weights["temperature"] = params.get("temperature", np.ones(1))
    return {
        name: np.ascontiguousarray(value, dtype=np.float32)
        for name, value in weights.items()
    }


def read_model_file(file: str | IO[bytes]) -> ModelFile:
    """Read a file created by save_model() in models.py

    :param file: filename or file object
    :return: the model's metadata and weights
    """
    try:
        with zipfile.ZipFile(file) as archive:
            pickle_name = next(
                name for name in archive.namelist() if name.endswith("/data.pkl")
            )
            state_dict = _Unpickler(
                archive, pickle_name.removesuffix("data.pkl")
            ).load()
        return ModelFile(
            epoch_length=state_dict["epoch_length"],
            epochs_per_img=state_dict["epochs_per_img"],
            model_type=state_dict["model_type"],
            brain_states=state_dict[BRAIN_STATES_KEY],
            weights=_get_weights(state_dict),
        )
    # a damaged or unrelated file could cause almost any kind of error
    except Exception as e:
        raise ValueError("This isn't a model file created by AccuSleePy") from e
