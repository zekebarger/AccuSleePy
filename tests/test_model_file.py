"""Tests for accusleepy/model_file.py"""

import pickle
import zipfile

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from accusleepy.brain_state_set import BRAIN_STATES_KEY
from accusleepy.constants import DEFAULT_MODEL_TYPE, IMAGE_HEIGHT
from accusleepy.model_file import read_model_file, write_model_file
from accusleepy.models import SSANN, load_model, save_model
from accusleepy.temperature_scaling import ModelWithTemperature


def run_layers(weights: dict[str, np.ndarray], x: torch.Tensor) -> torch.Tensor:
    """Do the same thing as the ONNX file in the web app"""
    w = {name: torch.from_numpy(value) for name, value in weights.items()}
    for i in (1, 2, 3):
        x = F.conv2d(x, w[f"conv{i}.weight"], w[f"conv{i}.bias"], padding=1)
        x = F.max_pool2d(F.relu(x), 2)
    return F.linear(x.flatten(1), w["fc1.weight"], w["fc1.bias"]) / w["temperature"]


@pytest.mark.parametrize("epochs_per_img", [9, 15])
@pytest.mark.parametrize("is_calibrated", [True, False])
def test_read_model_file(
    tmp_path, sample_brain_state_set, epochs_per_img, is_calibrated
):
    """The weights give the same output as PyTorch, and metadata is preserved"""
    filename = str(tmp_path / "model.pth")
    generator = torch.Generator().manual_seed(0)
    x = torch.randint(
        0, 256, (32, 1, IMAGE_HEIGHT, epochs_per_img), generator=generator
    )
    x = x.float()
    model = SSANN(n_classes=3)
    model.train()
    model(x)  # update the batch normalization statistics
    if is_calibrated:
        model = ModelWithTemperature(model)
    save_model(
        model=model,
        filename=filename,
        epoch_length=2.5,
        epochs_per_img=epochs_per_img,
        model_type=DEFAULT_MODEL_TYPE,
        brain_state_set=sample_brain_state_set,
        is_calibrated=is_calibrated,
    )

    result = read_model_file(filename)

    assert result.epoch_length == 2.5
    assert result.epochs_per_img == epochs_per_img
    assert result.model_type == DEFAULT_MODEL_TYPE
    assert (
        result.brain_states == sample_brain_state_set.to_output_dict()[BRAIN_STATES_KEY]
    )
    model = load_model(filename)[0].eval()
    with torch.no_grad():
        torch.testing.assert_close(
            run_layers(result.weights, x), model(x), rtol=1e-4, atol=1e-4
        )


@pytest.mark.parametrize("temperature", [None, 1.25])
@pytest.mark.parametrize("epoch_length", [4, 2.5])
def test_write_model_file(tmp_path, sample_brain_state_set, temperature, epoch_length):
    """PyTorch can load the file, and it's the same as one from save_model()"""
    model = SSANN(n_classes=3)
    model.train()
    model(torch.rand(32, 1, IMAGE_HEIGHT, 9) * 255)
    parameters = {
        name: value.numpy()
        for name, value in model.state_dict().items()
        if "num_batches_tracked" not in name
    }
    metadata = {
        "epoch_length": epoch_length,
        "epochs_per_img": 9,
        "model_type": DEFAULT_MODEL_TYPE,
        "brain_state_set": sample_brain_state_set,
    }
    if temperature is not None:
        model = ModelWithTemperature(model)
        model.temperature.data = torch.tensor([temperature])
    filename = str(tmp_path / "model.pth")
    expected_filename = str(tmp_path / "expected.pth")

    write_model_file(filename, parameters, temperature, n_training_steps=1, **metadata)
    save_model(
        model, expected_filename, is_calibrated=temperature is not None, **metadata
    )

    result = torch.load(filename, weights_only=True)
    expected = torch.load(expected_filename, weights_only=True)
    assert result.keys() == expected.keys()
    for key, value in expected.items():
        assert type(result[key]) is type(value)
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(result[key], value, rtol=0, atol=0)
        else:
            assert result[key] == value
    loaded, *loaded_metadata = load_model(filename)
    assert isinstance(loaded, ModelWithTemperature) == (temperature is not None)
    assert tuple(loaded_metadata) == load_model(expected_filename)[1:]
    # the web app can also read it
    weights = read_model_file(filename).weights
    for name, value in read_model_file(expected_filename).weights.items():
        np.testing.assert_array_equal(weights[name], value)


def test_write_unsupported_values(tmp_path, sample_brain_state_set):
    """Values that would be saved incorrectly are rejected"""
    with pytest.raises(TypeError, match="isn't supported"):
        write_model_file(
            str(tmp_path / "model.pth"),
            parameters={},
            temperature=None,
            n_training_steps=1,
            epoch_length=np.float32(2.5),
            epochs_per_img=9,
            model_type=DEFAULT_MODEL_TYPE,
            brain_state_set=sample_brain_state_set,
        )


def test_read_unrelated_file(tmp_path):
    """Other files have a clear error"""
    filename = tmp_path / "labels.csv"
    filename.write_text("brain_state\n1\n")
    with pytest.raises(ValueError, match="isn't a model file"):
        read_model_file(str(filename))


def test_model_files_cannot_run_code(tmp_path):
    """Files that try to call other functions are rejected"""
    target = tmp_path / "created"

    class Malicious:
        def __reduce__(self):
            return open, (str(target), "w")

    filename = tmp_path / "model.pth"
    with zipfile.ZipFile(filename, "w") as archive:
        archive.writestr("model/data.pkl", pickle.dumps(Malicious()))
    with pytest.raises(ValueError, match="isn't a model file"):
        read_model_file(str(filename))
    assert not target.exists()
