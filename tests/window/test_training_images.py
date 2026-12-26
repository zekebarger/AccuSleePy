"""Tests for how the window selects training images. test_server.py tests the rest."""

import numpy as np

from accusleepy.inference import create_model_input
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
