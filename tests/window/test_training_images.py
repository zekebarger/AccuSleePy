"""Tests for how the window selects training images. test_server.py tests the rest."""

import numpy as np
import pytest

from accusleepy.inference import create_model_input, format_img
from accusleepy.window.training import (
    ProcessedRecording,
    ShuffledBatches,
    TrainingImages,
)

EPOCHS_PER_IMG = 9


def make_recording(rng, height, classes):
    shape = (height, len(classes) + EPOCHS_PER_IMG - 1)
    image = rng.integers(0, 256, shape, dtype=np.uint8)
    return ProcessedRecording(image, np.array(classes, dtype=np.int8))


def test_training_images():
    """Use the same images as when scoring, even if one recording has an extra row"""
    rng = np.random.default_rng(0)
    recordings = [
        make_recording(rng, 185, [0, -1, 1, 2, 0]),
        make_recording(rng, 184, [2, 2, -1]),
    ]
    images = TrainingImages(recordings, EPOCHS_PER_IMG, "cpu")
    np.testing.assert_array_equal(images.classes, [0, 1, 2, 0, 2, 2])
    expected = np.concatenate(
        [
            create_model_input(r.image[:184], EPOCHS_PER_IMG)[r.classes >= 0]
            for r in recordings
        ]
    )
    indices = np.array([5, 0, 3, 1])
    batches = list(images.get_batches(indices, 3))
    assert [len(batch) for batch, _ in batches] == [3, 1]
    np.testing.assert_array_equal(
        np.concatenate([batch.numpy() for batch, _ in batches]), expected[indices]
    )
    np.testing.assert_array_equal(
        np.concatenate([classes.numpy() for _, classes in batches]),
        images.classes[indices],
    )
    # otherwise, training is much slower on some GPUs
    assert all(batch.is_contiguous() for batch, _ in batches)


@pytest.mark.parametrize("epochs_per_img", range(9, 16))
def test_real_time_images(epochs_per_img):
    """Each image should end with the epoch being scored, and have the right width"""
    n_epochs = 40
    # the value of each column is the epoch it's from
    image = np.tile(np.arange(n_epochs) / 255, (184, 1))
    # floating-point error could change these when they're converted to integers
    image += 0.1 / 255
    classes = np.zeros(n_epochs, dtype=np.int8)
    classes[[20, 39]] = [-1, 1]
    recording = ProcessedRecording(format_img(image, epochs_per_img, True), classes)
    images = TrainingImages(
        [recording, recording], epochs_per_img, "cpu", model_type="real-time"
    )
    [(batch, batch_classes)] = images.get_batches(np.arange(images.classes.size), 1000)
    rows = batch.numpy()[:, 0, 0]
    assert rows.shape[1] == epochs_per_img
    scored = rows[:, -1]
    # the first few epochs would need more padding
    first = scored[0]
    assert first <= epochs_per_img // 2
    expected = np.setdiff1d(np.arange(first, n_epochs), [20])
    np.testing.assert_array_equal(scored, np.tile(expected, 2))
    np.testing.assert_array_equal(batch_classes.numpy(), scored == 39)
    # the other columns are the epochs before it, or padding
    offsets = np.arange(1 - epochs_per_img, 1)
    np.testing.assert_array_equal(rows, np.maximum(scored[:, None] + offsets, 0))


def test_shuffled_batches():
    """Every image should be used once each time, in a different order"""
    rng = np.random.default_rng(0)
    classes = np.arange(100)
    images = TrainingImages([make_recording(rng, 184, classes)], EPOCHS_PER_IMG, "cpu")
    batches = ShuffledBatches(images, classes[10:], 16, rng)
    first, second = (
        np.concatenate([classes.numpy() for _, classes in batches]) for _ in range(2)
    )
    assert len(batches) == len(list(batches)) == 6
    np.testing.assert_array_equal(np.sort(first), classes[10:])
    np.testing.assert_array_equal(np.sort(second), classes[10:])
    assert not np.array_equal(first, second)
