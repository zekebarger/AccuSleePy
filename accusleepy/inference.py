"""Prepare the input for classification models, and interpret their output.

This is everything needed for automatic scoring and calibration, except for
processing the signals (see preprocessing.py) and running the model. It's
separate because the web app needs it, and PyTorch isn't available there. So,
this module should only depend on numpy.
"""

import logging
import warnings

import numpy as np

from accusleepy.bouts import enforce_min_bout_length
from accusleepy.brain_state_set import BrainStateSet
from accusleepy.constants import (
    ABS_MAX_Z_SCORE,
    DOWNSAMPLING_START_FREQ,
    EMG_COPIES,
    UNDEFINED_LABEL,
    UPPER_FREQ,
)

logger = logging.getLogger(__name__)


def combine_eeg_emg_features(
    spec: np.ndarray, f: np.ndarray, emg_power: np.ndarray
) -> np.ndarray:
    """Stack EEG spectrogram and EMG power into an image

    A log transformation is applied to the spectrogram, and higher
    frequencies are downsampled.

    :param spec: EEG spectrogram, with one column per epoch
    :param f: spectrogram frequency axis
    :param emg_power: EMG power for each epoch
    :return: combined EEG + EMG image for a recording
    :raises ValueError: if the EEG has no power at any frequency
    """
    f_lower_idx = sum(f < DOWNSAMPLING_START_FREQ)
    f_upper_idx = sum(f < UPPER_FREQ)

    with np.errstate(divide="ignore"):
        modified_spectrogram = np.log(
            spec[
                np.concatenate(
                    [np.arange(0, f_lower_idx), np.arange(f_lower_idx, f_upper_idx, 2)]
                ),
                :,
            ]
        )
    # guard against zero-power bins (e.g., flatlined EEG segments) so that
    # -inf values don't propagate into the image
    if np.any(np.isneginf(modified_spectrogram)):
        finite_values = modified_spectrogram[np.isfinite(modified_spectrogram)]
        if finite_values.size == 0:
            raise ValueError("The EEG is empty. It has no power at any frequency.")
        modified_spectrogram[np.isneginf(modified_spectrogram)] = np.min(finite_values)

    return np.concatenate([modified_spectrogram, np.tile(emg_power, (EMG_COPIES, 1))])


def get_mixture_values(
    img: np.ndarray, labels: np.ndarray, brain_state_set: BrainStateSet
) -> tuple[np.ndarray, np.ndarray]:
    """Compute weighted feature means and SDs for mixture z-scoring

    The outputs of this function can be used to standardize features
    extracted from all recordings from one subject under the same
    recording conditions. Note that labels must be in "class" format
    (i.e., integers between 0 and the number of scored states).

    :param img: combined EEG + EMG image - see create_eeg_emg_image()
    :param labels: brain state labels, in "class" format
    :param brain_state_set: set of brain state options
    :return: mixture means, mixture standard deviations
    """

    means = list()
    variances = list()
    mixture_weights = brain_state_set.mixture_weights

    # get feature means, variances by class
    for i in range(brain_state_set.n_classes):
        means.append(np.mean(img[:, labels == i], axis=1))
        variances.append(np.var(img[:, labels == i], axis=1))
    means = np.array(means)
    variances = np.array(variances)

    # mixture means are just weighted averages across classes
    mixture_means = means.T @ mixture_weights
    # mixture variance is given by the law of total variance
    mixture_sds = np.sqrt(
        variances.T @ mixture_weights
        + (
            (mixture_means - np.tile(mixture_means, (brain_state_set.n_classes, 1)))
            ** 2
        ).T
        @ mixture_weights
    )

    return mixture_means, mixture_sds


def mixture_z_score_img(
    img: np.ndarray,
    brain_state_set: BrainStateSet,
    labels: np.ndarray | None = None,
    mixture_means: np.ndarray | None = None,
    mixture_sds: np.ndarray | None = None,
) -> tuple[np.ndarray, bool]:
    """Perform mixture z-scoring on a combined EEG+EMG image

    If brain state labels are provided, they will be used to calculate
    mixture means and SDs. Otherwise, you must provide those inputs.
    Note that pixel values in the output are in the 0-1 range and will
    clip z-scores beyond ABS_MAX_Z_SCORE.

    :param img: combined EEG + EMG image - see create_eeg_emg_image()
    :param brain_state_set: set of brain state options
    :param labels: labels, in "class" format
    :param mixture_means: mixture means
    :param mixture_sds: mixture standard deviations
    :return: tuple of (z-scored image, whether zero-variance features were detected)
    """
    if labels is None and (mixture_means is None or mixture_sds is None):
        raise ValueError("must provide either labels or mixture means+SDs")
    if labels is not None and ((mixture_means is not None) ^ (mixture_sds is not None)):
        warnings.warn(
            "labels were given, mixture means / SDs will be ignored",
            stacklevel=2,
        )

    if labels is not None:
        mixture_means, mixture_sds = get_mixture_values(
            img=img, labels=labels, brain_state_set=brain_state_set
        )

    # replace zero SDs with epsilon to avoid division by zero
    # This can occur when a feature has no variance (e.g., no EMG signal)
    zero_sd_mask = mixture_sds == 0
    had_zero_variance = np.any(zero_sd_mask)
    if had_zero_variance:
        n_zero = np.sum(zero_sd_mask)
        logger.warning(
            "%s feature(s) have zero variance and will be mapped to neutral values",
            n_zero,
        )
        mixture_sds = mixture_sds.copy()
        mixture_sds[zero_sd_mask] = 1e-10

    img = ((img.T - mixture_means) / mixture_sds).T
    img = (img + ABS_MAX_Z_SCORE) / (2 * ABS_MAX_Z_SCORE)
    img = np.clip(img, 0, 1)

    return img, had_zero_variance


def format_img(img: np.ndarray, epochs_per_img: int, add_padding: bool) -> np.ndarray:
    """Adjust the format of an EEG+EMG image

    This function converts the values in a combined EEG+EMG image to uint8.
    This is a convenient format both for storing individual images as files,
    and for using the images as input to a classifier.
    This function also optionally adds new epochs to the beginning/end of the
    recording's image so that an image can be created for every epoch. For
    real-time scoring, padding should not be used.

    :param img: combined EEG + EMG image
    :param epochs_per_img: number of epochs in each individual image
    :param add_padding: whether to pad each side by (epochs_per_img - 1) / 2
    :return: formatted EEG + EMG image
    """
    # pad beginning and end
    if add_padding:
        pad_width = round((epochs_per_img - 1) / 2)
        img = np.concatenate(
            [
                np.tile(img[:, 0], (pad_width, 1)).T,
                img,
                np.tile(img[:, -1], (pad_width, 1)).T,
            ],
            axis=1,
        )

    # use 8-bit values
    img = np.clip(img * 255, 0, 255)
    img = img.astype(np.uint8)

    return img


def create_model_input(img: np.ndarray, epochs_per_img: int) -> np.ndarray:
    """Create the images that a model needs to score each epoch of a recording

    :param img: formatted EEG + EMG image, with padding - see format_img()
    :param epochs_per_img: number of epochs in each individual image
    :return: array of images, with shape (epochs, 1, height, epochs_per_img)
    """
    windows = np.lib.stride_tricks.sliding_window_view(img, epochs_per_img, axis=1)
    return windows.transpose(1, 0, 2)[:, None].astype("float32", order="C")


def interpret_model_output(
    logits: np.ndarray, brain_state_set: BrainStateSet
) -> tuple[np.ndarray, np.ndarray]:
    """Convert the output of a model to labels and confidence scores

    Each confidence score is the softmax probability of the chosen label, which
    is what temperature scaling calibrates (see temperature_scaling.py).

    :param logits: model output, with shape (epochs, classes)
    :param brain_state_set: set of brain state options
    :return: brain state labels, confidence scores
    """
    labels = brain_state_set.convert_class_to_digit(np.argmax(logits, axis=1))
    # subtracting the highest logit prevents overflow, and its own term becomes 1
    relative_logits = logits - np.max(logits, axis=1, keepdims=True)
    confidence_scores = 1 / np.sum(np.exp(relative_logits), axis=1)
    return labels, confidence_scores


def finalize_labels(
    labels: np.ndarray,
    existing_labels: np.ndarray | None,
    only_overwrite_undefined: bool,
    epoch_length: int | float,
    min_bout_length: int | float,
) -> np.ndarray:
    """Combine a model's labels with existing ones, and remove short bouts

    If only undefined epochs are overwritten, then removing short bouts doesn't
    change any of the other existing labels either.

    :param labels: brain state labels from interpret_model_output()
    :param existing_labels: labels the recording already had, if any
    :param only_overwrite_undefined: only overwrite epochs labeled as undefined
    :param epoch_length: epoch length, in seconds
    :param min_bout_length: minimum bout length, in seconds
    :return: updated brain state labels
    """
    keep = None
    if existing_labels is not None and only_overwrite_undefined:
        keep = existing_labels != UNDEFINED_LABEL
        labels = np.where(keep, existing_labels, labels)
    return enforce_min_bout_length(
        labels=labels,
        epoch_length=epoch_length,
        min_bout_length=min_bout_length,
        keep=keep,
    )
