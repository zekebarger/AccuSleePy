"""Validation utilities for brain state labels and recordings."""

import numpy as np

from accusleepy.brain_state_set import BrainStateSet
from accusleepy.constants import MIN_EPOCHS_PER_STATE, UNDEFINED_LABEL

LABEL_LENGTH_ERROR = "label file length does not match recording length"


def check_label_validity(
    labels: np.ndarray,
    confidence_scores: np.ndarray | None,
    samples_in_recording: int,
    sampling_rate: int | float,
    epoch_length: int | float,
    brain_state_set: BrainStateSet,
) -> str | None:
    """Check whether a set of brain state labels is valid

    This returns an error message if a problem is found with the
    brain state labels.

    :param labels: brain state labels
    :param confidence_scores: confidence scores
    :param samples_in_recording: number of samples in the recording
    :param sampling_rate: sampling rate, in Hz
    :param epoch_length: epoch length, in seconds
    :param brain_state_set: BrainStateMapper object
    :return: error message
    """
    # check that number of labels is correct
    samples_per_epoch = round(sampling_rate * epoch_length)
    epochs_in_recording = round(samples_in_recording / samples_per_epoch)
    if epochs_in_recording != labels.size:
        return LABEL_LENGTH_ERROR

    # check that entries are valid
    if not set(labels.tolist()).issubset(
        set([b.digit for b in brain_state_set.brain_states] + [UNDEFINED_LABEL])
    ):
        return "label file contains invalid entries"

    if confidence_scores is not None and (
        np.min(confidence_scores) < 0 or np.max(confidence_scores) > 1
    ):
        return "label file contains invalid confidence scores"

    return None


def check_label_counts(
    labels: np.ndarray, brain_state_set: BrainStateSet
) -> str | None:
    """Check whether there are enough labels to create a calibration file

    :param labels: brain state labels
    :param brain_state_set: set of brain state options
    :return: error message
    """
    for brain_state in brain_state_set.brain_states:
        if brain_state.is_scored:
            count = np.sum(labels == brain_state.digit)
            if count < MIN_EPOCHS_PER_STATE:
                return (
                    f"At least {MIN_EPOCHS_PER_STATE} labeled epochs "
                    f"per brain state are required for calibration. Only "
                    f"{count} '{brain_state.name}' epoch(s) found."
                )
    return None


def validate_and_correct_labels(
    labels: np.ndarray,
    confidence_scores: np.ndarray | None,
    samples_in_recording: int,
    sampling_rate: int | float,
    epoch_length: int | float,
    brain_state_set: BrainStateSet,
) -> tuple[np.ndarray | None, np.ndarray | None, str | None]:
    """Validate labels and attempt to correct minor length mismatches.

    If the label array is off by exactly one epoch, it will be padded or
    truncated and a warning will be returned. The corrected labels still need
    to be valid.

    :param labels: brain state labels
    :param confidence_scores: optional confidence scores
    :param samples_in_recording: number of samples in the recording
    :param sampling_rate: sampling rate in Hz
    :param epoch_length: epoch length in seconds
    :param brain_state_set: set of brain state options
    :return: (labels, confidence_scores, message) - if labels is None,
        message is an error. Otherwise, any message is a warning
    """
    label_error = check_label_validity(
        labels=labels,
        confidence_scores=confidence_scores,
        samples_in_recording=samples_in_recording,
        sampling_rate=sampling_rate,
        epoch_length=epoch_length,
        brain_state_set=brain_state_set,
    )

    if not label_error:
        return labels, confidence_scores, None
    if label_error != LABEL_LENGTH_ERROR:
        return None, None, label_error

    # If length is off by one, try to correct it
    samples_per_epoch = round(sampling_rate * epoch_length)
    epochs_in_recording = round(samples_in_recording / samples_per_epoch)
    if epochs_in_recording - labels.size == 1:
        # Pad with one undefined label
        labels = np.concatenate((labels, np.array([UNDEFINED_LABEL])))
        if confidence_scores is not None:
            confidence_scores = np.concatenate((confidence_scores, np.array([0])))
        warning = (
            "An undefined epoch was added to the label file to correct its length."
        )
    elif labels.size - epochs_in_recording == 1:
        # Truncate by one label
        labels = labels[:-1]
        if confidence_scores is not None:
            confidence_scores = confidence_scores[:-1]
        warning = (
            "The last epoch was removed from the label file to correct its length."
        )
    else:
        return None, None, label_error

    # the length was checked first, so there could be other problems
    label_error = check_label_validity(
        labels=labels,
        confidence_scores=confidence_scores,
        samples_in_recording=samples_in_recording,
        sampling_rate=sampling_rate,
        epoch_length=epoch_length,
        brain_state_set=brain_state_set,
    )
    if label_error:
        return None, None, label_error
    return labels, confidence_scores, warning


def check_config_consistency(
    current_brain_states: dict,
    model_brain_states: dict,
    current_epoch_length: int | float,
    model_epoch_length: int | float,
) -> list[str]:
    """Compare current brain state config to the model's config

    This only displays warnings - the user should decide whether to proceed

    :param current_brain_states: current brain state config
    :param model_brain_states: brain state config when the model was created
    :param current_epoch_length: current epoch length setting
    :param model_epoch_length: epoch length used when the model was created
    """
    output = list()

    # make lists of names and digits for scored brain states
    current_scored_states = {
        f: [b[f] for b in current_brain_states if b["is_scored"]]
        for f in ["name", "digit"]
    }
    model_scored_states = {
        f: [b[f] for b in model_brain_states if b["is_scored"]]
        for f in ["name", "digit"]
    }

    # generate message comparing the brain state configs
    config_comparisons = list()
    for config, config_name in zip(
        [current_scored_states, model_scored_states],
        ["current", "model's"],
        strict=True,
    ):
        config_comparisons.append(
            f"Scored brain states in {config_name} configuration: "
            f"""{
                ", ".join(
                    [
                        f"{x}: {y}"
                        for x, y in zip(
                            config["digit"],
                            config["name"],
                            strict=True,
                        )
                    ]
                )
            }"""
        )

    # check if the number of scored states is different
    len_diff = len(current_scored_states["name"]) - len(model_scored_states["name"])
    if len_diff != 0:
        output.append(
            "WARNING: current brain state configuration has "
            f"{'fewer' if len_diff < 0 else 'more'} "
            "scored brain states than the model's configuration."
        )
        output = output + config_comparisons
    else:
        # the length is the same, but names might be different
        if current_scored_states["name"] != model_scored_states["name"]:
            output.append(
                "WARNING: current brain state configuration appears "
                "to contain different brain states than "
                "the model's configuration."
            )
            output = output + config_comparisons

    if current_epoch_length != model_epoch_length:
        output.append(
            "Warning: the epoch length used when training this model "
            f"({model_epoch_length} seconds) "
            "does not match the current epoch length setting."
        )

    return output
