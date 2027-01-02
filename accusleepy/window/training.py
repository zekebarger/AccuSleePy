"""Trains classification models, using PyTorch

This does the same thing as the training tasks in web/src/worker/worker.ts, which the hosted web app
uses. Their inputs and outputs are defined in web/src/worker/protocol.ts, but processed recordings
stay here, and the page refers to them by ID.
"""

import io
import math
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

from accusleepy.brain_state_set import BrainStateSet
from accusleepy.constants import DEFAULT_MODEL_TYPE, REAL_TIME_MODEL_TYPE
from accusleepy.fileio import Hyperparameters
from accusleepy.training import compare_to_labels
from accusleepy.window.opening import (
    PROGRESS_INTERVAL,
    OpenRequest,
    process_for_model,
)
from accusleepy.window.scoring import model_lock

# number of images to use at once when calibrating a model
CALIBRATION_BATCH_SIZE = 1024

ProgressHandler = Callable[[float], object]


@dataclass
class ProcessedRecording:
    """A recording that's ready to be used for training. It's about 1 MB for 4 hours."""

    image: np.ndarray  # output of format_img(), including padding
    classes: np.ndarray  # the class of each epoch, or -1 if it shouldn't be used


@dataclass
class TrainingRequest:
    """Settings for training a model"""

    recording_ids: list[int]
    epoch_length: float
    # must be the same as when the recordings were processed
    epochs_per_img: int
    brain_state_set: BrainStateSet
    hyperparameters: Hyperparameters
    # proportion of epochs to use for calibrating confidence scores, instead of training
    calibration_fraction: float
    model_type: str = DEFAULT_MODEL_TYPE  # or real-time


class TrainingImages:
    """Images of every epoch that can be used for training, from every recording

    These are small, so they stay on the GPU, if there is one.

    The epoch that the model scores is in the center of each image. If it's for real-time
    scoring, it's the last one instead, since later epochs don't exist yet.
    """

    def __init__(
        self,
        recordings: list[ProcessedRecording],
        epochs_per_img: int,
        device: str,
        model_type: str = DEFAULT_MODEL_TYPE,
    ):
        import torch

        self._device = device

        # Some sampling rates produce one more row than others. If there's a mixture, leave it out.
        # The last few rows are all the same.
        height = min(recording.image.shape[0] for recording in recordings)
        self._image = torch.from_numpy(
            np.concatenate([r.image[:height] for r in recordings], axis=1)
        ).to(device)
        # the column where each image starts
        columns = []
        classes = []
        first_column = 0
        for recording in recordings:
            epochs = np.flatnonzero(recording.classes >= 0)
            # because of the padding, this is right for images with the epoch in the center
            starts = epochs
            if model_type == REAL_TIME_MODEL_TYPE:
                padding = (recording.image.shape[1] - recording.classes.size) // 2
                starts = epochs + padding - (epochs_per_img - 1)
                # there isn't enough padding for the first few epochs, so leave them out
                epochs, starts = epochs[starts >= 0], starts[starts >= 0]
            columns.append(first_column + starts)
            classes.append(recording.classes[epochs])
            first_column += recording.image.shape[1]
        self._columns = torch.from_numpy(np.concatenate(columns)).to(device)
        self._offsets = torch.arange(epochs_per_img, device=device)
        # class of each image
        self.classes = np.concatenate(classes).astype(np.int64)
        self._classes = torch.from_numpy(self.classes).to(device)

    def get_batches(self, indices: np.ndarray, batch_size: int) -> Iterator[tuple]:
        """Get images and their classes, given their positions in the list of classes"""
        import torch

        for batch in torch.from_numpy(indices).to(self._device).split(batch_size):
            columns = self._columns[batch][:, None] + self._offsets
            images = self._image[:, columns].permute(1, 0, 2)[:, None]
            # if the pixels aren't in order, training is about 5 times slower on a Mac's GPU
            yield images.contiguous(), self._classes[batch]


class ShuffledBatches:
    """Goes through images in a different order each time"""

    def __init__(
        self,
        images: TrainingImages,
        indices: np.ndarray,
        batch_size: int,
        rng: np.random.Generator,
    ):
        self._images = images
        self._indices = indices
        self._batch_size = batch_size
        self._rng = rng

    def __len__(self) -> int:
        return math.ceil(self._indices.size / self._batch_size)

    def __iter__(self) -> Iterator[tuple]:
        return self._images.get_batches(
            self._rng.permutation(self._indices), self._batch_size
        )


class ModelTraining:
    """Recordings that were processed for training

    Problems that the user can fix are raised as ValueErrors with an explanation.
    """

    def __init__(self):
        self._recordings: list[ProcessedRecording] = []

    def prepare(self) -> None:
        """Import everything that's needed for training, which can take a few seconds"""
        import accusleepy.classification  # noqa: F401

    def process(
        self, request: OpenRequest, epochs_per_img: int, on_progress: ProgressHandler
    ) -> dict:
        """Convert a recording and its labels to images. Nothing else is kept."""
        signals = process_for_model(request, on_progress, needs_labels=True)
        image, classes, had_zero_variance = signals.session.create_training_image(
            signals.labels, epochs_per_img
        )
        if had_zero_variance:
            signals.warnings.append(
                "Part of the EEG or EMG never changes, so one of them might be empty."
            )
        self._recordings.append(ProcessedRecording(image, classes))
        return {"id": len(self._recordings) - 1, "warnings": signals.warnings}

    def train(self, request: TrainingRequest, on_progress: ProgressHandler) -> dict:
        """Train a model, and calibrate it if necessary

        If on_progress raises an error, training stops.

        :return: contents of the model file, and how often it agreed with the labels in the
            calibration set, if there is one
        """
        from accusleepy.classification import get_device, train_with_batches
        from accusleepy.models import save_model

        if request.model_type not in (DEFAULT_MODEL_TYPE, REAL_TIME_MODEL_TYPE):
            raise ValueError(
                f"There isn't a type of model called {request.model_type}."
            )
        if request.model_type == DEFAULT_MODEL_TYPE and request.epochs_per_img % 2 == 0:
            raise ValueError("The number of epochs per image must be odd.")
        images = TrainingImages(
            [self._recordings[i] for i in request.recording_ids],
            request.epochs_per_img,
            get_device(),
            request.model_type,
        )
        rng = np.random.default_rng()
        order = rng.permutation(images.classes.size)
        n_calibration = round(order.size * request.calibration_fraction)
        calibration, training = order[:n_calibration], order[n_calibration:]

        n_classes = request.brain_state_set.n_classes
        counts = np.bincount(images.classes[training], minlength=n_classes)
        if np.any(counts == 0):
            raise ValueError(
                "There aren't enough labels to train a model. Add more recordings."
            )

        batches = ShuffledBatches(
            images, training, request.hyperparameters.batch_size, rng
        )
        n_steps = request.hyperparameters.training_epochs * len(batches)
        step = 0
        last_update = 0.0

        def after_batch(loss) -> None:
            nonlocal step, last_update
            step += 1
            # getting the loss makes us wait for the GPU, so don't do it after every batch
            if step < n_steps and time.perf_counter() - last_update < PROGRESS_INTERVAL:
                return
            if not math.isfinite(loss.item()):
                raise ValueError(
                    "Training failed, since the model became unstable. Use a lower "
                    "learning rate."
                )
            last_update = time.perf_counter()
            on_progress(step / n_steps)

        with model_lock:
            model = train_with_batches(
                batches,
                counts / counts.sum(),
                n_classes,
                request.hyperparameters,
                after_batch,
            )
            agreement = None
            if calibration.size > 0:
                model, agreement = self._calibrate(model, images, calibration)
            model.to("cpu")
        file = io.BytesIO()
        save_model(
            model,
            file,
            epoch_length=request.epoch_length,
            epochs_per_img=request.epochs_per_img,
            model_type=request.model_type,
            brain_state_set=request.brain_state_set,
            is_calibrated=agreement is not None,
        )
        return {
            "file": np.frombuffer(file.getvalue(), dtype=np.uint8),
            "agreement": agreement,
        }

    def _calibrate(self, model, images: TrainingImages, indices: np.ndarray) -> tuple:
        """Calibrate confidence scores, and compare the model's output to the labels"""
        import torch

        from accusleepy.temperature_scaling import ModelWithTemperature

        batches = list(images.get_batches(indices, CALIBRATION_BATCH_SIZE))
        # this also puts the model in evaluation mode
        calibrated = ModelWithTemperature(model)
        calibrated.set_temperature(batches)
        with torch.no_grad():
            logits = np.concatenate(
                [model(batch).cpu().numpy() for batch, _ in batches]
            )
        correct, total = compare_to_labels(logits, images.classes[indices])
        return calibrated, [
            {"correct": n_correct, "total": n_total}
            for n_correct, n_total in zip(correct, total, strict=True)
        ]
