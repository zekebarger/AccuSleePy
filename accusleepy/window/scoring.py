"""Scores the recording that's open, using PyTorch

This does the same thing as some of the tasks in web/src/worker/worker.ts, which the hosted web app
uses. Their inputs and outputs are defined in web/src/worker/protocol.ts.
"""

import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np

from accusleepy.constants import IMAGE_HEIGHT
from accusleepy.model_file import read_model_file
from accusleepy.recording_reader import read_calibration
from accusleepy.session import RecordingSession

# only run one model at a time
_model_lock = threading.Lock()


class AutomaticScoring:
    """Models and calibration for one recording

    Problems that the user can fix are raised as ValueErrors with an explanation.
    """

    def __init__(self, session: RecordingSession):
        """:param session: recording that has been processed by open_recording()"""
        self._session = session
        # models that were opened, and the number of epochs in their inputs. They're small,
        # and there are rarely more than one or two.
        self._models: list[tuple] = []

    def open_model(self, path: Path) -> dict:
        """Read a classification model, and make sure that it runs"""
        # this has better error messages than PyTorch
        info = read_model_file(str(path))
        # importing PyTorch takes a few seconds, so don't do it until it's necessary
        from accusleepy.classification import run_model
        from accusleepy.models import load_model

        try:
            model = load_model(str(path))[0]
            image = np.zeros((IMAGE_HEIGHT, info.epochs_per_img), dtype=np.uint8)
            with _model_lock:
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

    def open_calibration(self, path: Path) -> dict:
        """Read a calibration file, and make sure that it matches the recording"""
        means, sds = read_calibration(path)
        self._session.check_calibration(means, sds)
        return {"means": means, "sds": sds}

    def create_calibration(self, labels: list[int]) -> dict:
        """Calculate the mean and standard deviation of each feature, using these labels"""
        means, sds = self._session.create_calibration(np.array(labels, dtype=np.int8))
        return {"means": means.astype(np.float64), "sds": sds.astype(np.float64)}

    def score(self, request: dict, on_progress: Callable[[float], object]) -> dict:
        """Get labels and confidence scores from a model

        :param request: a ScoringRequest (see web/src/worker/protocol.ts)
        :param on_progress: called with the proportion that's done
        """
        from accusleepy.classification import run_model

        model, epochs_per_img = self._models[request["modelId"]]
        calibration = request["calibration"]
        image = self._session.create_model_image(
            np.array(calibration["means"], dtype=np.float64),
            np.array(calibration["sds"], dtype=np.float64),
            epochs_per_img,
        )
        with _model_lock:
            logits = run_model(model, image, epochs_per_img, on_progress)
        labels, confidence = self._session.create_labels(
            logits,
            np.array(request["labels"], dtype=np.int8),
            request["onlyOverwriteUndefined"],
            request["minBoutLength"],
        )
        return {"labels": labels, "confidence": confidence.astype(np.float64)}
