"""Scores recordings, using PyTorch

This does the same thing as some of the tasks in web/src/worker/worker.ts, which the hosted web app
uses. Their inputs and outputs are defined in web/src/worker/protocol.ts. Only the window can score
recordings without opening them first.
"""

import io
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from accusleepy.constants import IMAGE_HEIGHT
from accusleepy.fileio import save_labels
from accusleepy.model_file import read_model_file
from accusleepy.recording_reader import read_calibration
from accusleepy.session import RecordingSession
from accusleepy.window.files import check_writable, write_file
from accusleepy.window.opening import OpenRequest, explain_errors, process_for_model

# only run one model at a time
model_lock = threading.Lock()
# When scoring a file, this is the proportion of the time that's needed to process the recording.
# Running the model is the rest.
PROCESSING_TIME = 0.9

ProgressHandler = Callable[[float], object]


@dataclass
class ScoringOptions:
    """How to combine a model's labels with the ones that a recording already has"""

    only_overwrite_undefined: bool
    min_bout_length: float  # in seconds


class Models:
    """Classification models that were opened

    They're small, and there are rarely more than one or two.
    """

    def __init__(self):
        # each one, and the number of epochs in its input
        self._models: list[tuple] = []

    def open(self, path: Path) -> dict:
        """Read a classification model, and make sure that it runs

        Problems that the user can fix are raised as ValueErrors with an explanation.
        """
        # this has better error messages than PyTorch
        info = read_model_file(str(path))
        # importing PyTorch takes a few seconds, so don't do it until it's necessary
        from accusleepy.classification import run_model
        from accusleepy.models import load_model

        try:
            model = load_model(str(path))[0]
            image = np.zeros((IMAGE_HEIGHT, info.epochs_per_img), dtype=np.uint8)
            with model_lock:
                run_model(model, image, info.epochs_per_img)
        except RuntimeError as error:
            raise ValueError(
                "This model can't be used, because its layers have unexpected sizes."
            ) from error
        self._models.append((model, info.epochs_per_img))
        return {
            "id": len(self._models) - 1,
            "info": {
                "epochLength": info.epoch_length,
                "epochsPerImage": info.epochs_per_img,
                "type": info.model_type,
                "brainStates": info.brain_states,
            },
        }

    def score(
        self,
        model_id: int,
        session: RecordingSession,
        calibration: tuple[np.ndarray, np.ndarray],
        existing_labels: np.ndarray,
        options: ScoringOptions,
        on_progress: ProgressHandler,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Get labels and confidence scores for a recording that's been processed

        :param calibration: mean and standard deviation of each feature
        :param on_progress: called with the proportion that's done
        """
        from accusleepy.classification import run_model

        model, epochs_per_img = self._models[model_id]
        image = session.create_model_image(*calibration, epochs_per_img)
        with model_lock:
            logits = run_model(model, image, epochs_per_img, on_progress)
        labels, confidence = session.create_labels(
            logits,
            existing_labels,
            options.only_overwrite_undefined,
            options.min_bout_length,
        )
        return labels, confidence.astype(np.float64)


class AutomaticScoring:
    """Scores the recording that's open in the page

    Problems that the user can fix are raised as ValueErrors with an explanation.
    """

    def __init__(self, session: RecordingSession, models: Models):
        """:param session: recording that has been processed by open_recording()"""
        self._session = session
        self._models = models

    def open_calibration(self, path: Path) -> dict:
        """Read a calibration file, and make sure that it matches the recording"""
        means, sds = read_calibration(path)
        self._session.check_calibration(means, sds)
        return {"means": means, "sds": sds}

    def create_calibration(self, labels: list[int]) -> dict:
        """Calculate the mean and standard deviation of each feature, using these labels"""
        means, sds = self._session.create_calibration(np.array(labels, dtype=np.int8))
        return {"means": means.astype(np.float64), "sds": sds.astype(np.float64)}

    def score(self, request: dict, on_progress: ProgressHandler) -> dict:
        """Get labels and confidence scores from a model

        :param request: a ScoringRequest (see web/src/worker/protocol.ts)
        :param on_progress: called with the proportion that's done
        """
        calibration = request["calibration"]
        labels, confidence = self._models.score(
            request["modelId"],
            self._session,
            (
                np.array(calibration["means"], dtype=np.float64),
                np.array(calibration["sds"], dtype=np.float64),
            ),
            np.array(request["labels"], dtype=np.int8),
            ScoringOptions(request["onlyOverwriteUndefined"], request["minBoutLength"]),
            on_progress,
        )
        return {"labels": labels, "confidence": confidence}


@dataclass
class FileScoringRequest:
    """Files and settings needed to score a recording without opening it in the page"""

    # its labels should be None if the label file doesn't exist yet
    recording: OpenRequest
    label_file: Path  # where to save the labels
    calibration_file: Path
    model_id: int
    options: ScoringOptions
    save_confidence: bool


def score_file(
    request: FileScoringRequest, models: Models, on_progress: ProgressHandler
) -> dict:
    """Score a recording and save its labels, which replaces its label file if there is one

    Nothing changes if there's an error, or if on_progress raises one.

    :param on_progress: called with the proportion that's done
    :return: labels, and things the user should know about
    """
    # find these problems before doing anything slow
    path = request.label_file
    if not path.parent.is_dir():
        raise ValueError("The folder for the label file doesn't exist.")
    if not os.access(path.parent, os.W_OK):
        raise ValueError(
            "The label file can't be saved, since its folder is read-only."
        )
    check_writable(path)
    calibration = explain_errors(
        "Calibration file", read_calibration, request.calibration_file
    )

    signals = process_for_model(
        request.recording, lambda fraction: on_progress(PROCESSING_TIME * fraction)
    )
    signals.session.check_calibration(*calibration)
    if np.any(calibration[1] == 0):
        signals.warnings.append(
            "Some features of the recording used for calibration never change. Its EEG or EMG "
            "might be empty."
        )
    labels, confidence = models.score(
        request.model_id,
        signals.session,
        calibration,
        signals.labels,
        request.options,
        lambda fraction: on_progress(
            PROCESSING_TIME + (1 - PROCESSING_TIME) * fraction
        ),
    )
    contents = io.StringIO()
    save_labels(labels, contents, confidence if request.save_confidence else None)
    write_file(path, contents.getvalue().encode())
    return {"labels": labels, "warnings": signals.warnings}
