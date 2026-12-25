"""Read and write classification model files without PyTorch.

The web app can't use PyTorch, so it runs models with ONNX Runtime instead.
Its ONNX file describes the layers in SSANN (see models.py), but the weights
are inputs, so that any model saved by save_model() can be used directly.
This module gets those weights. It can also save models that were trained in the
web app. It should only depend on numpy.
"""

import pickle
import struct
import zipfile
from collections import OrderedDict
from dataclasses import dataclass
from typing import IO, Any

import numpy as np

from accusleepy.brain_state_set import BRAIN_STATES_KEY, BrainStateSet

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


def get_weights(state_dict: dict) -> dict[str, np.ndarray]:
    """Convert a model's parameters to inputs for the ONNX version

    Batch normalization is a linear function once training is complete, so it's
    combined with the convolution that comes before it.

    :param state_dict: a model's parameters, with the same names as in SSANN or
        ModelWithTemperature
    :return: inputs for the ONNX version of the model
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
            weights=get_weights(state_dict),
        )
    # a damaged or unrelated file could cause almost any kind of error
    except Exception as e:
        raise ValueError("This isn't a model file created by AccuSleePy") from e


class _Pickler:
    """Pickler that only supports the types of objects in model files

    Tensors have to refer to classes and functions in PyTorch. The pickle module can't
    do that unless PyTorch is installed.
    """

    def __init__(self):
        self.output = bytearray(pickle.PROTO + b"\x02")
        self.storages: list[bytes] = []

    def dump(self, value: Any) -> bytes:
        self._save(value)
        return bytes(self.output + pickle.STOP)

    def _save(self, value: Any) -> None:
        match value:
            case bool():  # this is a type of integer, so it has to be first
                self.output += pickle.NEWTRUE if value else pickle.NEWFALSE
            case int():
                self.output += pickle.BININT + struct.pack("<i", value)
            case float():
                self.output += pickle.BINFLOAT + struct.pack(">d", value)
            case str():
                encoded = value.encode()
                self.output += pickle.BINUNICODE + struct.pack("<I", len(encoded))
                self.output += encoded
            case tuple():
                self.output += pickle.MARK
                for item in value:
                    self._save(item)
                self.output += pickle.TUPLE
            case list():
                self.output += pickle.EMPTY_LIST + pickle.MARK
                for item in value:
                    self._save(item)
                self.output += pickle.APPENDS
            case dict():
                self.output += pickle.EMPTY_DICT + pickle.MARK
                for key, item in value.items():
                    self._save(key)
                    self._save(item)
                self.output += pickle.SETITEMS
            case np.ndarray():
                self._save_tensor(value)
            case _:
                raise TypeError(f"{type(value)} isn't supported in model files")

    def _save_global(self, module: str, name: str) -> None:
        self.output += pickle.GLOBAL + f"{module}\n{name}\n".encode()

    def _save_tensor(self, array: np.ndarray) -> None:
        storage_type = next(
            (name for name, dtype in STORAGE_TYPES.items() if dtype == array.dtype),
            None,
        )
        if storage_type is None:
            raise TypeError(f"{array.dtype} arrays aren't supported in model files")
        # the arguments of _rebuild_tensor_v2: storage, offset, size, stride,
        # requires_grad, and backward_hooks
        self._save_global("torch._utils", "_rebuild_tensor_v2")
        self.output += pickle.MARK
        # the storage's ID: type of object, type of data, key, device, and size
        self.output += pickle.MARK
        self._save("storage")
        self._save_global("torch", storage_type)
        for item in (str(len(self.storages)), "cpu", array.size):
            self._save(item)
        self.output += pickle.TUPLE + pickle.BINPERSID
        self._save(0)
        self._save(array.shape)
        self._save(tuple(int(np.prod(array.shape[i + 1 :])) for i in range(array.ndim)))
        self._save(False)
        self._save_global("collections", "OrderedDict")
        self.output += pickle.EMPTY_TUPLE + pickle.REDUCE
        self.output += pickle.TUPLE + pickle.REDUCE
        self.storages.append(array.astype(array.dtype.newbyteorder("<")).tobytes())


def write_model_file(
    file: str | IO[bytes],
    parameters: dict[str, np.ndarray],
    temperature: float | None,
    n_training_steps: int,
    epoch_length: int | float,
    epochs_per_img: int,
    model_type: str,
    brain_state_set: BrainStateSet,
) -> None:
    """Create a file that load_model() in models.py can read

    :param file: filename or file object
    :param parameters: parameters and batch normalization statistics, with the same
        names as in SSANN
    :param temperature: temperature, or None if the model hasn't been calibrated
    :param n_training_steps: number of batches used to train the model
    :param epoch_length: epoch length used when training the model
    :param epochs_per_img: number of epochs in each model input
    :param model_type: default or real-time
    :param brain_state_set: set of brain state options
    """
    is_calibrated = temperature is not None
    state_dict: dict[str, Any] = {
        name: value.astype(np.float32) for name, value in parameters.items()
    }
    for i in range(1, N_CONV_LAYERS + 1):
        state_dict[f"conv{i}_bn.num_batches_tracked"] = np.array(
            n_training_steps, dtype=np.int64
        )
    if is_calibrated:
        # these are the names in ModelWithTemperature
        state_dict = {f"model.{name}": value for name, value in state_dict.items()}
        state_dict["temperature"] = np.array([temperature], dtype=np.float32)
    state_dict |= {
        "epoch_length": epoch_length,
        "epochs_per_img": epochs_per_img,
        "model_type": model_type,
        "is_calibrated": is_calibrated,
        BRAIN_STATES_KEY: brain_state_set.to_output_dict()[BRAIN_STATES_KEY],
    }

    pickler = _Pickler()
    contents = {"data.pkl": pickler.dump(state_dict), "byteorder": b"little"}
    for i, storage in enumerate(pickler.storages):
        contents[f"data/{i}"] = storage
    contents["version"] = b"3\n"
    with zipfile.ZipFile(file, "w") as archive:
        for name, data in contents.items():
            # using ZipInfo leaves out the current time, like PyTorch does
            archive.writestr(zipfile.ZipInfo(f"model/{name}"), data)
