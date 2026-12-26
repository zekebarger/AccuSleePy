"""Tests for accusleepy/inference.py"""

import subprocess
import sys

import numpy as np
import pytest

from accusleepy.constants import EMG_COPIES, IMAGE_HEIGHT
from accusleepy.inference import (
    combine_eeg_emg_features,
    create_model_input,
    finalize_labels,
    format_img,
    interpret_model_output,
)


def test_combine_eeg_emg_features():
    """The image has the size that models expect, with EMG power at the bottom"""
    f = np.arange(0, 64, 0.2)
    spec = np.exp(np.tile(f[:, None], (1, 4)))
    emg_power = np.array([1.0, 2.0, 3.0, 4.0])

    img = combine_eeg_emg_features(spec, f, emg_power)

    assert img.shape == (IMAGE_HEIGHT, 4)
    np.testing.assert_array_equal(img[-EMG_COPIES:], np.tile(emg_power, (9, 1)))
    # every frequency is used up to 20 Hz, then every other one
    np.testing.assert_allclose(img[:3, 0], [0, 0.2, 0.4], atol=1e-12)
    np.testing.assert_allclose(img[100:103, 0], [20, 20.4, 20.8])


def test_combine_eeg_emg_features_empty_eeg():
    """Part of the EEG can be empty, but not all of it"""
    f = np.arange(0, 64, 0.2)
    spec = np.full((f.size, 4), np.e)
    spec[:, 0] = 0

    img = combine_eeg_emg_features(spec, f, np.zeros(4))

    np.testing.assert_allclose(img[:-EMG_COPIES], 1)
    with pytest.raises(ValueError, match="The EEG is empty"):
        combine_eeg_emg_features(np.zeros((f.size, 4)), f, np.zeros(4))


def test_create_model_input():
    """There is one image per epoch, with that epoch in the center"""
    epochs_per_img = 5
    img = np.random.default_rng(0).random((IMAGE_HEIGHT, 12))
    formatted = format_img(img, epochs_per_img=epochs_per_img, add_padding=True)

    images = create_model_input(formatted, epochs_per_img)

    assert images.shape == (12, 1, IMAGE_HEIGHT, epochs_per_img)
    assert images.dtype == np.float32
    assert images.flags.c_contiguous
    for i in range(12):
        np.testing.assert_array_equal(
            images[i, 0], formatted[:, i : i + epochs_per_img]
        )


def test_interpret_model_output(sample_brain_state_set):
    """Labels are digits, not classes, and scores are softmax probabilities"""
    logits = np.array(
        [[0.0, -1.0, -2.0], [-1.0, 1.0, 3.0], [200.0, 200.0, 0.0]], dtype=np.float32
    )

    labels, confidence_scores = interpret_model_output(logits, sample_brain_state_set)

    np.testing.assert_array_equal(labels, [0, 2, 0])
    np.testing.assert_allclose(confidence_scores, [0.665241, 0.866813, 0.5], rtol=1e-5)


@pytest.mark.parametrize(
    "only_overwrite_undefined,min_bout_length,expected",
    [
        (False, 2.5, [1, 1, 2, 1, 1, 3]),
        (False, 5, [1, 1, 1, 1, 1, 3]),
        (True, 2.5, [3, 1, 2, 1, 2, 3]),
        # new labels can be changed to match existing ones
        (True, 5, [3, 1, 1, 2, 2, 3]),
    ],
)
def test_finalize_labels(only_overwrite_undefined, min_bout_length, expected):
    """Existing labels can be kept, and short bouts can be removed"""
    existing_labels = np.array([3, -1, -1, -1, 2, -1])
    original = existing_labels.copy()

    labels = finalize_labels(
        labels=np.array([1, 1, 2, 1, 1, 3]),
        existing_labels=existing_labels,
        only_overwrite_undefined=only_overwrite_undefined,
        epoch_length=2.5,
        min_bout_length=min_bout_length,
    )

    np.testing.assert_array_equal(labels, expected)
    np.testing.assert_array_equal(existing_labels, original)


@pytest.mark.parametrize(
    "only_overwrite_undefined,expected",
    [(True, [1, 1, 2, 1, 1, 1, 1, 1]), (False, [1] * 8)],
)
def test_finalize_labels_with_short_bouts(only_overwrite_undefined, expected):
    """Existing labels are kept even if they're in a short bout"""
    labels = finalize_labels(
        labels=np.array([1, 1, 1, 1, 1, 2, 1, 1]),
        existing_labels=np.array([-1, -1, 2, -1, -1, -1, -1, -1]),
        only_overwrite_undefined=only_overwrite_undefined,
        epoch_length=2.5,
        min_bout_length=5,
    )
    np.testing.assert_array_equal(labels, expected)


def test_modules_for_web_app_have_few_dependencies():
    """The web app can import these modules with only numpy and scipy installed"""
    script = """
import sys
for name in ("torch", "torchvision", "pandas", "PIL", "tqdm", "PySide6", "platformdirs"):
    sys.modules[name] = None
import accusleepy.inference, accusleepy.model_file
import accusleepy.preprocessing, accusleepy.validation
"""
    subprocess.run([sys.executable, "-c", script], check=True)
