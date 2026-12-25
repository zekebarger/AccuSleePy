"""Functions that the web worker uses to call the accusleepy package

Signals stay in JavaScript, since they might not fit in Python's memory. The
"read" arguments here are JavaScript functions that take a range of samples and
return a Float32Array.
"""

import io
import json
from types import SimpleNamespace

import numpy as np
from pyodide.ffi import to_js

from accusleepy.brain_state_set import BrainState, BrainStateSet
from accusleepy.constants import (
    IMAGE_HEIGHT,
    SPECTROGRAM_UPPER_FREQ,
    UNDEFINED_LABEL,
)
from accusleepy.model_file import read_model_file
from accusleepy.preprocessing import (
    clip_emg_power,
    emg_power_chunks,
    get_resampled_size,
    get_standardized_length,
    resample_chunks,
    spectrogram_chunks,
)
from accusleepy.validation import LABEL_LENGTH_ERROR, validate_and_correct_labels

# highest frequency to display by default, in Hz
SPECTROGRAM_DISPLAY_FREQ = 30
# EDF files can contain channels with very low sampling rates, like temperature
MIN_EEG_SAMPLING_RATE = 20
# percentiles of the spectrogram that map to the ends of the colormap
SPECTROGRAM_COLOR_PERCENTILES = (2, 98)


def make_reader(read):
    """Convert a JavaScript function to one that returns a numpy array"""
    return lambda start, stop: np.asarray(read(start, stop).to_py())


def plan_recording(
    eeg_samples,
    eeg_sampling_rate,
    emg_samples,
    emg_sampling_rate,
    epoch_length,
    config_json,
):
    """Check the settings, and find the size the signals should have

    The signals can have different sampling rates, but they'll have the same
    number of epochs.
    """
    config = json.loads(config_json)
    eeg_resampled, new_eeg_rate = get_resampled_size(
        eeg_samples, eeg_sampling_rate, epoch_length
    )
    emg_resampled, new_emg_rate = get_resampled_size(
        emg_samples, emg_sampling_rate, epoch_length
    )
    max_emg_freq = config["emg_filter"]["bp_upper"]
    if new_emg_rate <= 2 * max_emg_freq:
        raise ValueError(
            f"The EMG sampling rate must be higher than {2 * max_emg_freq:g} Hz, "
            f"because the EMG filter includes frequencies up to {max_emg_freq:g} Hz."
        )
    if new_eeg_rate < MIN_EEG_SAMPLING_RATE:
        raise ValueError(
            f"The EEG sampling rate must be at least {MIN_EEG_SAMPLING_RATE} Hz."
        )
    eeg_samples_per_epoch = round(new_eeg_rate * epoch_length)
    emg_samples_per_epoch = round(new_emg_rate * epoch_length)
    eeg_length = get_standardized_length(eeg_resampled, eeg_samples_per_epoch)
    n_epochs = eeg_length // eeg_samples_per_epoch
    if n_epochs < config["epochs_to_show"]:
        raise ValueError(
            f"The recording is too short. It must contain at least "
            f"{config['epochs_to_show']} epochs. Check the sampling rate and epoch length."
        )
    emg_length = n_epochs * emg_samples_per_epoch
    return to_js(
        [
            n_epochs,
            [eeg_resampled, new_eeg_rate, eeg_length],
            [emg_resampled, new_emg_rate, emg_length],
        ]
    )


def resample(read, n_samples, n_resampled, on_chunk):
    """Resample one signal"""
    for chunk in resample_chunks(make_reader(read), n_samples, n_resampled):
        on_chunk(to_js(chunk.astype(np.float32)))


def find_invalid_label(labels, digits):
    """Describe the first label that isn't a brain state, if there is one"""
    invalid = np.flatnonzero(~np.isin(labels, [*digits, UNDEFINED_LABEL]))
    if invalid.size == 0:
        return None
    epoch = invalid[0]
    if np.isnan(labels[epoch]):
        return (
            f"In the label file, the label for epoch {epoch + 1:,} isn't a number. "
            f"Undefined epochs should be {UNDEFINED_LABEL}."
        )
    return (
        f"The label file contains {labels[epoch]:g}, which isn't one of your brain "
        f"states. The first one is epoch {epoch + 1:,}. You can add brain states in "
        "the settings."
    )


def check_labels(labels, confidence, n_samples, sampling_rate, epoch_length, config):
    """Validate labels and confidence scores, and correct their length if possible"""
    labels = np.asarray(labels.to_py())
    if confidence is not None:
        confidence = np.asarray(confidence.to_py())
    brain_states = json.loads(config)["brain_states"]
    corrected, confidence, message = validate_and_correct_labels(
        labels=labels,
        confidence_scores=confidence,
        samples_in_recording=n_samples,
        sampling_rate=sampling_rate,
        epoch_length=epoch_length,
        brain_state_set=BrainStateSet(
            [BrainState(**state) for state in brain_states],
            UNDEFINED_LABEL,
        ),
    )
    if corrected is None:
        if message == LABEL_LENGTH_ERROR:
            n_epochs = n_samples // round(sampling_rate * epoch_length)
            raise ValueError(
                f"The label file has {labels.size:,} epochs, but the recording has "
                f"{n_epochs:,}. Check the sampling rate and epoch length."
            )
        raise ValueError(
            find_invalid_label(labels, [state["digit"] for state in brain_states])
            or f"There is a problem with the labels: {message}."
        )
    if confidence is not None:
        confidence = to_js(confidence.astype(np.float64))
    return to_js([to_js(corrected.astype(np.int8)), confidence, message])


def make_spectrogram(read, n_samples, sampling_rate, epoch_length, on_progress):
    """Create the spectrogram, with one row per epoch

    This also returns the two ranges of frequencies that can be displayed: the
    default, then all of them. Each one has its highest frequency, number of
    frequencies, and the ends of the colormap.
    """
    n_epochs = n_samples // round(sampling_rate * epoch_length)
    output = None
    first_epoch = 0
    for spec, f in spectrogram_chunks(
        make_reader(read), n_samples, sampling_rate, epoch_length
    ):
        # if the sampling rate is low, the highest frequency is repeated
        f = np.unique(f)
        if output is None:
            output = np.empty((n_epochs, f.size), dtype=np.float32)
        output[first_epoch : first_epoch + spec.shape[1]] = spec[: f.size].T
        first_epoch += spec.shape[1]
        on_progress(first_epoch / n_epochs)

    ranges = []
    for max_freq in (SPECTROGRAM_DISPLAY_FREQ, SPECTROGRAM_UPPER_FREQ):
        # numpy integers would become arrays in JavaScript
        n_freqs = int(np.count_nonzero(f <= max_freq))
        color_range = np.percentile(output[:, :n_freqs], SPECTROGRAM_COLOR_PERCENTILES)
        ranges.append(
            [min(max_freq, sampling_rate / 2), n_freqs, *color_range.tolist()]
        )
    return to_js([to_js(output.ravel()), ranges])


def make_emg_power(read, n_samples, sampling_rate, epoch_length, config, on_progress):
    """Calculate the EMG power in each epoch"""
    n_epochs = n_samples // round(sampling_rate * epoch_length)
    chunks = []
    for chunk in emg_power_chunks(
        make_reader(read),
        n_samples,
        sampling_rate,
        epoch_length,
        SimpleNamespace(**json.loads(config)["emg_filter"]),
    ):
        chunks.append(chunk)
        on_progress(sum(map(len, chunks)) / n_epochs)
    return to_js(clip_emg_power(np.concatenate(chunks)).astype(np.float32))


def read_model(contents):
    """Get the metadata and weights from a classification model file"""
    model = read_model_file(io.BytesIO(contents.to_py()))
    info = {
        "epochLength": model.epoch_length,
        "epochsPerImage": model.epochs_per_img,
        "type": model.model_type,
        "brainStates": model.brain_states,
    }
    weights = [
        [name, list(values.shape), to_js(values.ravel())]
        for name, values in model.weights.items()
    ]
    return to_js([json.dumps(info), IMAGE_HEIGHT, weights])
