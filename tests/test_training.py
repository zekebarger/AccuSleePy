"""Tests for accusleepy/training.py"""

import subprocess
import sys

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from accusleepy.models import SSANN
from accusleepy.training import (
    MIN_TEMPERATURE,
    create_initial_parameters,
    find_temperature,
)


@pytest.mark.parametrize("n_classes", [2, 3, 5])
def test_initial_parameters_match_pytorch(n_classes):
    """Names, shapes, and distributions are the same as in a new SSANN"""
    n_models = 500
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    results = [create_initial_parameters(n_classes, rng) for _ in range(n_models)]
    expected = [SSANN(n_classes).state_dict() for _ in range(n_models)]

    names = {name for name in expected[0] if "num_batches_tracked" not in name}
    assert results[0].keys() == names
    for name in names:
        ours = np.stack([r[name] for r in results])
        theirs = np.stack([e[name].numpy() for e in expected])
        assert ours.shape == theirs.shape
        assert ours.dtype == theirs.dtype
        # both are either constant, or uniform and centered at 0
        limit = float(np.abs(theirs).max())
        assert np.abs(ours).max() == pytest.approx(limit, rel=0.01)
        assert ours.std() == pytest.approx(theirs.std(), rel=0.05)
        # with this many values, the error of the difference is about 0.03 * limit
        assert ours.mean() == pytest.approx(theirs.mean(), abs=0.1 * limit)


def create_logits(temperature, n_epochs=5000):
    """Create logits that should be divided by a certain temperature"""
    rng = np.random.default_rng(0)
    logits = rng.normal(scale=3, size=(n_epochs, 3))
    p = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    labels = np.array([rng.choice(3, p=row) for row in p])
    return (logits * temperature).astype(np.float32), labels


@pytest.mark.parametrize("temperature", [0.6, 1.1, 1.5, 4])
def test_find_temperature(temperature):
    """The result is as good as possible, according to PyTorch"""
    logits, labels = create_logits(temperature)

    result = find_temperature(logits, labels)

    assert result == pytest.approx(temperature, rel=0.1)
    scale = torch.tensor(1 / result, dtype=torch.float64, requires_grad=True)
    F.cross_entropy(
        torch.from_numpy(logits) * scale, torch.from_numpy(labels)
    ).backward()
    assert scale.grad.item() == pytest.approx(0, abs=1e-6)


def test_find_temperature_when_always_correct():
    """There's a limit to how confident the model can become"""
    labels = np.array([0, 1, 2])
    logits = np.eye(3, dtype=np.float32) * 1000
    assert find_temperature(logits, labels) == pytest.approx(MIN_TEMPERATURE)


def test_find_temperature_without_data():
    with pytest.raises(ValueError, match="empty"):
        find_temperature(np.empty((0, 3)), np.empty(0, dtype=int))


def test_pytorch_is_not_needed():
    """The web app uses these modules, but doesn't have PyTorch"""
    code = (
        "import sys; import accusleepy.training, accusleepy.model_file; "
        "assert not {'torch', 'pandas', 'scipy'} & set(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
