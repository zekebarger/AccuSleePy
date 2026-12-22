"""EEG/EMG signal processing, mixture z-scoring, and training image generation."""

import logging
import os
import warnings

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import trange

from accusleepy.brain_state_set import BrainStateSet
from accusleepy.constants import (
    ABS_MAX_Z_SCORE,
    ANNOTATIONS_FILENAME,
    CALIBRATION_ANNOTATION_FILENAME,
    DEFAULT_MODEL_TYPE,
    DOWNSAMPLING_START_FREQ,
    EMG_COPIES,
    FILENAME_COL,
    LABEL_COL,
    MIN_EPOCHS_PER_STATE,
    UPPER_FREQ,
)
from accusleepy.fileio import EMGFilter, Recording, load_labels, load_recording
from accusleepy.preprocessing import (
    array_reader,
    emg_power_chunks,
    get_resampled_size,
    get_standardized_length,
    resample_chunks,
    spectrogram_chunks,
)

logger = logging.getLogger(__name__)


def resample(
    eeg: np.ndarray,
    emg: np.ndarray,
    sampling_rate: int | float,
    epoch_length: int | float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Resample recording so that epochs contain equal numbers of samples

    If the number of samples per epoch is not an integer, epoch-level calculations
    are much more difficult. To avoid this, we can resample the EEG and EMG signals
    and adjust the sampling rate accordingly.

    :param eeg: EEG signal
    :param emg: EMG signal
    :param sampling_rate: original sampling rate, in Hz
    :param epoch_length: epoch length, in seconds
    :return: resampled EEG & EMG and updated sampling rate
    """
    n_samples = eeg.size
    n_resampled, new_sampling_rate = get_resampled_size(
        n_samples, sampling_rate, epoch_length
    )
    if new_sampling_rate == sampling_rate:
        return eeg, emg, sampling_rate

    eeg, emg = (
        np.concatenate(
            list(resample_chunks(array_reader(signal), n_samples, n_resampled))
        )
        for signal in (eeg, emg)
    )
    return eeg, emg, new_sampling_rate


def standardize_signal_length(
    eeg: np.ndarray,
    emg: np.ndarray,
    sampling_rate: int | float,
    epoch_length: int | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Truncate or pad EEG/EMG signals to have an integer number of epochs

    :param eeg: EEG signal
    :param emg: EMG signal
    :param sampling_rate: original sampling rate, in Hz
    :param epoch_length: epoch length, in seconds
    :return: EEG and EMG signals
    """
    # since resample() was called, this will be extremely close to an integer
    samples_per_epoch = round(sampling_rate * epoch_length)

    target_length = get_standardized_length(eeg.size, samples_per_epoch)
    if target_length <= eeg.size:
        return eeg[:target_length], emg[:target_length]

    # repeat the last sample to fill the last epoch
    n_missing = target_length - eeg.size
    eeg = np.concatenate((eeg, np.ones(n_missing) * eeg[-1]))
    emg = np.concatenate((emg, np.ones(n_missing) * emg[-1]))
    return eeg, emg


def resample_and_standardize(
    eeg: np.ndarray,
    emg: np.ndarray,
    sampling_rate: int | float,
    epoch_length: int | float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Preprocess EEG and EMG signals

    Adjust the length and sampling rate of the EEG and EMG signals so that
    each epoch contains an integer number of samples and each recording
    contains an integer number of epochs.

    :param eeg: EEG signal
    :param emg: EMG signal
    :param sampling_rate: sampling rate, in Hz
    :param epoch_length: epoch length, in seconds
    :return: processed EEG & EMG signals, and the new sampling rate
    """
    eeg, emg, sampling_rate = resample(
        eeg=eeg, emg=emg, sampling_rate=sampling_rate, epoch_length=epoch_length
    )
    eeg, emg = standardize_signal_length(
        eeg=eeg, emg=emg, sampling_rate=sampling_rate, epoch_length=epoch_length
    )
    return eeg, emg, sampling_rate


def create_spectrogram(
    eeg: np.ndarray,
    sampling_rate: int | float,
    epoch_length: int | float,
    time_bandwidth: int = 2,
    n_tapers: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Create an EEG spectrogram image

    :param eeg: EEG signal
    :param sampling_rate: sampling rate, in Hz
    :param epoch_length: epoch length, in seconds
    :param time_bandwidth: time-half bandwidth product
    :param n_tapers: number of DPSS tapers to use
    :return: spectrogram and its frequency axis
    """
    chunks = list(
        spectrogram_chunks(
            read_eeg=array_reader(eeg),
            n_samples=len(eeg),
            sampling_rate=sampling_rate,
            epoch_length=epoch_length,
            time_bandwidth=time_bandwidth,
            n_tapers=n_tapers,
        )
    )
    spec = np.concatenate([chunk for chunk, _ in chunks], axis=1)
    _, f = chunks[0]
    return spec, f


def get_emg_power(
    emg: np.ndarray,
    sampling_rate: int | float,
    epoch_length: int | float,
    emg_filter: EMGFilter,
) -> np.ndarray:
    """Calculate EMG power for each epoch

    This applies a 20-50 Hz bandpass filter to the EMG,  calculates the RMS
    in each epoch, and takes the log of the result.

    :param emg: EMG signal
    :param sampling_rate: sampling rate, in Hz
    :param epoch_length: epoch length, in seconds
    :param emg_filter: EMG filter parameters
    :return: EMG "power" for each epoch
    """
    return np.concatenate(
        list(
            emg_power_chunks(
                read_emg=array_reader(emg),
                n_samples=len(emg),
                sampling_rate=sampling_rate,
                epoch_length=epoch_length,
                emg_filter=emg_filter,
            )
        )
    )


def create_eeg_emg_image(
    eeg: np.ndarray,
    emg: np.ndarray,
    sampling_rate: int | float,
    epoch_length: int | float,
    emg_filter: EMGFilter,
) -> np.ndarray:
    """Stack EEG spectrogram and EMG power into an image

    This assumes that each epoch contains an integer number of samples and
    each recording contains an integer number of epochs. Note that a log
    transformation is applied to the spectrogram.

    :param eeg: EEG signal
    :param emg: EMG signal
    :param sampling_rate: sampling rate, in Hz
    :param epoch_length: epoch length, in seconds
    :param emg_filter: EMG filter parameters
    :return: combined EEG + EMG image for a recording
    """
    spec, f = create_spectrogram(eeg, sampling_rate, epoch_length)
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
        finite_min = np.min(modified_spectrogram[np.isfinite(modified_spectrogram)])
        modified_spectrogram[np.isneginf(modified_spectrogram)] = finite_min

    emg_log_rms = get_emg_power(emg, sampling_rate, epoch_length, emg_filter)
    output = np.concatenate(
        [modified_spectrogram, np.tile(emg_log_rms, (EMG_COPIES, 1))]
    )
    return output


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


def create_training_images(
    recordings: list[Recording],
    output_path: str,
    epoch_length: int | float,
    epochs_per_img: int,
    brain_state_set: BrainStateSet,
    model_type: str,
    calibration_fraction: float,
    emg_filter: EMGFilter,
) -> tuple[list[int], np.ndarray, bool]:
    """Create training dataset and calculate class balance

    This function creates images that can be used to train the
    SSANN model, as well as files that describe the training data
    (optionally split into training and calibration sets).
    It returns a list of recordings that could not be processed,
    the class balance of the usable training data, and a flag if any
    recordings had features with 0 variance.

    For each epoch, the model expects an image containing the
    EEG spectrogram and EMG power for several surrounding epochs.
    By default, the current epoch is located in the central column
    of pixels in each image. For real-time scoring applications,
    the current epoch is at the right edge of each image.

    :param recordings: list of recordings in the training set
    :param output_path: where to store training images
    :param epoch_length: epoch length, in seconds
    :param epochs_per_img: # number of epochs shown in each image
    :param brain_state_set: set of brain state options
    :param model_type: default or real-time
    :param calibration_fraction: fraction of training data to use for calibration
    :param emg_filter: EMG filter parameters
    :return: tuple of (failed recording names, training class balance, had zero-variance)
    """
    # recordings that had to be skipped
    failed_recordings = list()
    # image filenames for valid epochs
    filenames = list()
    # all valid labels from all valid recordings
    all_labels = list()
    # track if any recording had zero-variance features
    any_zero_variance = False
    # try to load each recording and create training images
    for i in trange(len(recordings)):
        recording = recordings[i]
        try:
            labels, _ = load_labels(recording.label_file)
        except Exception:
            logger.exception("Could not load labels for recording %s", recording.name)
            failed_recordings.append(recording.name)
            continue

        # Check that each scored brain state has sufficient observations
        # Ideally, we could use mixture means/SDs from another recording...
        insufficient_labels = False
        for brain_state in brain_state_set.brain_states:
            if brain_state.is_scored:
                count = np.sum(labels == brain_state.digit)
                if count < MIN_EPOCHS_PER_STATE:
                    logger.warning(
                        "Recording %s can't be used: insufficient labels for class '%s'",
                        recording.name,
                        brain_state.name,
                    )
                    failed_recordings.append(recording.name)
                    insufficient_labels = True
                    break
        if insufficient_labels:
            continue

        try:
            eeg, emg = load_recording(recording.recording_file)
            sampling_rate = recording.sampling_rate
            eeg, emg, sampling_rate = resample_and_standardize(
                eeg=eeg,
                emg=emg,
                sampling_rate=sampling_rate,
                epoch_length=epoch_length,
            )

            labels = brain_state_set.convert_digit_to_class(labels)
            img = create_eeg_emg_image(
                eeg, emg, sampling_rate, epoch_length, emg_filter
            )
            img, had_zero_variance = mixture_z_score_img(
                img=img, brain_state_set=brain_state_set, labels=labels
            )
            if had_zero_variance:
                any_zero_variance = True
            img = format_img(img=img, epochs_per_img=epochs_per_img, add_padding=True)

            # the model type determines which epochs are used in each image
            if model_type == DEFAULT_MODEL_TYPE:
                # here, j is the index of the current epoch in 'labels'
                # and the index of the leftmost epoch in 'img'
                for j in range(img.shape[1] - (epochs_per_img - 1)):
                    if labels[j] is None:
                        continue
                    im = img[:, j : (j + epochs_per_img)]
                    filename = f"recording_{recording.name}_{j}_{labels[j]}.png"
                    filenames.append(filename)
                    all_labels.append(labels[j])
                    Image.fromarray(im).save(os.path.join(output_path, filename))
            else:
                # here, j is the index of the current epoch in 'labels'
                # but we throw away a few epochs at the start since they
                # would require even more padding on the left side.
                one_side_padding = round((epochs_per_img - 1) / 2)
                for j in range(one_side_padding, len(labels)):
                    if labels[j] is None:
                        continue
                    im = img[:, (j - one_side_padding) : j + one_side_padding + 1]
                    filename = f"recording_{recording.name}_{j}_{labels[j]}.png"
                    filenames.append(filename)
                    all_labels.append(labels[j])
                    Image.fromarray(im).save(os.path.join(output_path, filename))

        except Exception:
            logger.exception(
                "Failed to create training images for recording %s", recording.name
            )
            failed_recordings.append(recording.name)

    annotations = pd.DataFrame({FILENAME_COL: filenames, LABEL_COL: all_labels})

    # split into training and calibration sets, if necessary
    if calibration_fraction > 0:
        calibration_set = annotations.sample(frac=calibration_fraction)
        training_set = annotations.drop(calibration_set.index)
        training_set.to_csv(
            os.path.join(output_path, ANNOTATIONS_FILENAME),
            index=False,
        )
        calibration_set.to_csv(
            os.path.join(output_path, CALIBRATION_ANNOTATION_FILENAME),
            index=False,
        )
        training_labels = training_set[LABEL_COL].values
    else:
        # annotation file contains info on all training images
        annotations.to_csv(
            os.path.join(output_path, ANNOTATIONS_FILENAME),
            index=False,
        )
        training_labels = np.array(all_labels)

    # compute class balance from training set
    class_counts = np.bincount(training_labels, minlength=brain_state_set.n_classes)
    training_class_balance = class_counts / class_counts.sum()
    logger.info("Training set class balance: %s", training_class_balance)

    return failed_recordings, training_class_balance, any_zero_variance
