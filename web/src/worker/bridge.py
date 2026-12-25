"""Functions that the web worker uses to call the accusleepy package

Signals stay in JavaScript, since they might not fit in Python's memory. The
"read" arguments here are JavaScript functions that take a range of samples and
return a Float32Array.
"""

import io
import json
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from pyodide.ffi import to_js

from accusleepy.brain_state_set import BrainState, BrainStateSet
from accusleepy.constants import (
    DEFAULT_MODEL_TYPE,
    IMAGE_HEIGHT,
    MIXTURE_MEAN_COL,
    MIXTURE_SD_COL,
    SPECTROGRAM_UPPER_FREQ,
    UNDEFINED_LABEL,
    UPPER_FREQ,
)
from accusleepy.inference import (
    combine_eeg_emg_features,
    finalize_labels,
    format_img,
    get_mixture_values,
    interpret_model_output,
    mixture_z_score_img,
)
from accusleepy.model_file import get_weights, read_model_file, write_model_file
from accusleepy.preprocessing import (
    clip_emg_power,
    emg_power_chunks,
    get_resampled_size,
    get_standardized_length,
    resample_chunks,
    spectrogram_chunks,
)
from accusleepy.training import create_initial_parameters, find_temperature
from accusleepy.validation import (
    LABEL_LENGTH_ERROR,
    check_label_counts,
    validate_and_correct_labels,
)

# highest frequency to display by default, in Hz
SPECTROGRAM_DISPLAY_FREQ = 30
# EDF files can contain channels with very low sampling rates, like temperature
MIN_EEG_SAMPLING_RATE = 20
# percentiles of the spectrogram that map to the ends of the colormap
SPECTROGRAM_COLOR_PERCENTILES = (2, 98)


@dataclass
class Recording:
    """What automatic scoring and training need to know about a recording"""

    epoch_length: float
    brain_state_set: BrainStateSet
    eeg_sampling_rate: float  # after resampling
    spectrogram: np.ndarray | None = None  # one row per epoch
    frequencies: np.ndarray | None = None
    emg_power: np.ndarray | None = None  # without clipping


# this is replaced whenever a recording is opened, or processed for training
recording = None


def make_reader(read):
    """Convert a JavaScript function to one that returns a numpy array"""
    return lambda start, stop: np.asarray(read(start, stop).to_py())


def make_brain_state_set(brain_states):
    """Convert brain states from the settings to a BrainStateSet"""
    return BrainStateSet(
        [BrainState(**state) for state in brain_states], UNDEFINED_LABEL
    )


def check_model_sampling_rate(eeg_sampling_rate):
    """Make sure that the EEG contains every frequency that models use"""
    if eeg_sampling_rate < 2 * UPPER_FREQ:
        raise ValueError(
            "Classification models need an EEG sampling rate of at least "
            f"{2 * UPPER_FREQ} Hz."
        )


def plan_recording(
    eeg_samples,
    eeg_sampling_rate,
    emg_samples,
    emg_sampling_rate,
    epoch_length,
    config_json,
    for_training,
):
    """Check the settings, and find the size the signals should have

    The signals can have different sampling rates, but they'll have the same
    number of epochs.
    """
    global recording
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
    if for_training:
        check_model_sampling_rate(new_eeg_rate)
    eeg_samples_per_epoch = round(new_eeg_rate * epoch_length)
    emg_samples_per_epoch = round(new_emg_rate * epoch_length)
    eeg_length = get_standardized_length(eeg_resampled, eeg_samples_per_epoch)
    n_epochs = eeg_length // eeg_samples_per_epoch
    # this is for the plots. Training has its own requirement (see check_label_counts)
    if n_epochs < config["epochs_to_show"] and not for_training:
        raise ValueError(
            f"The recording is too short. It must contain at least "
            f"{config['epochs_to_show']} epochs. Check the sampling rate and epoch length."
        )
    emg_length = n_epochs * emg_samples_per_epoch
    recording = Recording(
        epoch_length,
        make_brain_state_set(config["brain_states"]),
        new_eeg_rate,
    )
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


def check_labels(labels, confidence, n_samples, sampling_rate, epoch_length):
    """Validate labels and confidence scores, and correct their length if possible"""
    labels = np.asarray(labels.to_py())
    if confidence is not None:
        confidence = np.asarray(confidence.to_py())
    brain_state_set = recording.brain_state_set
    corrected, confidence, message = validate_and_correct_labels(
        labels=labels,
        confidence_scores=confidence,
        samples_in_recording=n_samples,
        sampling_rate=sampling_rate,
        epoch_length=epoch_length,
        brain_state_set=brain_state_set,
    )
    if corrected is None:
        if message == LABEL_LENGTH_ERROR:
            n_epochs = n_samples // round(sampling_rate * epoch_length)
            raise ValueError(
                f"The label file has {labels.size:,} epochs, but the recording has "
                f"{n_epochs:,}. Check the sampling rate and epoch length."
            )
        raise ValueError(
            find_invalid_label(labels, [b.digit for b in brain_state_set.brain_states])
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
    recording.spectrogram, recording.frequencies = output, f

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
    recording.emg_power = np.concatenate(chunks)
    return to_js(clip_emg_power(recording.emg_power).astype(np.float32))


def describe_arrays(arrays):
    """Convert a dictionary of arrays to a list of names, shapes, and values"""
    return [
        [name, list(values.shape), to_js(values.ravel())]
        for name, values in arrays.items()
    ]


def read_arrays(arrays):
    """Do the opposite of describe_arrays(), for data from JavaScript"""
    return {
        name: np.asarray(values).reshape(shape)
        for name, shape, values in arrays.to_py()
    }


def read_model(contents):
    """Get the metadata and weights from a classification model file"""
    model = read_model_file(io.BytesIO(contents.to_py()))
    info = {
        "epochLength": model.epoch_length,
        "epochsPerImage": model.epochs_per_img,
        "type": model.model_type,
        "brainStates": model.brain_states,
    }
    return to_js([json.dumps(info), IMAGE_HEIGHT, describe_arrays(model.weights)])


def create_features():
    """Get the features that models use, with one column per epoch

    At some sampling rates, there's one more feature than usual (IMAGE_HEIGHT),
    since the frequencies in the spectrogram are slightly different. Models ignore it.
    """
    check_model_sampling_rate(recording.eeg_sampling_rate)
    return combine_eeg_emg_features(
        recording.spectrogram.T, recording.frequencies, recording.emg_power
    )


def create_calibration(labels):
    """Calculate the mean and standard deviation of each feature, using these labels"""
    labels = np.asarray(labels.to_py())
    message = check_label_counts(labels, recording.brain_state_set)
    if message:
        raise ValueError(message)
    means, sds = get_mixture_values(
        img=create_features(),
        labels=recording.brain_state_set.convert_digit_to_class(labels),
        brain_state_set=recording.brain_state_set,
    )
    return to_js([to_js(means), to_js(sds)])


def check_calibration(means, sds):
    """Make sure that the contents of a calibration file can be used"""
    values = np.array([means.to_py(), sds.to_py()])
    n_features = create_features().shape[0]
    if values.shape[1] != n_features:
        raise ValueError(
            f"This file has {values.shape[1]:,} rows, but this recording needs "
            f"{n_features}. Use a calibration file from a recording with the same "
            "sampling rate."
        )
    if not np.all(np.isfinite(values)) or np.any(values[1] < 0):
        raise ValueError(
            f'Some values in the "{MIXTURE_MEAN_COL}" and "{MIXTURE_SD_COL}" columns '
            "are missing or invalid."
        )


def create_model_image(means, sds, epochs_per_img):
    """Create the input for a model, which includes padding, and get its height"""
    img, _ = mixture_z_score_img(
        create_features(),
        brain_state_set=recording.brain_state_set,
        mixture_means=np.asarray(means.to_py()),
        mixture_sds=np.asarray(sds.to_py()),
    )
    img = format_img(img, epochs_per_img=epochs_per_img, add_padding=True)
    return to_js([to_js(img.ravel()), img.shape[0]])


def create_labels(logits, existing_labels, only_overwrite_undefined, min_bout_length):
    """Convert the output of a model to labels and confidence scores"""
    n_classes = recording.brain_state_set.n_classes
    labels, confidence = interpret_model_output(
        np.asarray(logits.to_py()).reshape(-1, n_classes), recording.brain_state_set
    )
    labels = finalize_labels(
        labels=labels,
        existing_labels=np.asarray(existing_labels.to_py()),
        only_overwrite_undefined=only_overwrite_undefined,
        epoch_length=recording.epoch_length,
        min_bout_length=min_bout_length,
    )
    return to_js([to_js(labels.astype(np.int8)), to_js(confidence.astype(np.float64))])


def check_training_labels(labels):
    """Make sure that a recording has enough labels to be used for training"""
    message = check_label_counts(np.asarray(labels.to_py()), recording.brain_state_set)
    if message:
        raise ValueError(message)


def create_training_image(labels, epochs_per_img):
    """Create the input for training a model, using a recording's own labels

    This returns the image, its height, the class of each epoch (or -1, if it shouldn't
    be used), and whether any features never change.
    """
    global recording
    brain_state_set = recording.brain_state_set
    classes = brain_state_set.convert_digit_to_class(np.asarray(labels.to_py()))
    img, had_zero_variance = mixture_z_score_img(
        create_features(), brain_state_set=brain_state_set, labels=classes
    )
    img = format_img(img, epochs_per_img=epochs_per_img, add_padding=True)
    # free the memory, since nothing else will be done with this recording
    recording = None
    classes = np.array([-1 if i is None else i for i in classes], dtype=np.int8)
    return to_js(
        [to_js(img.ravel()), img.shape[0], to_js(classes), bool(had_zero_variance)]
    )


def create_parameters(n_classes):
    """Create a model that hasn't been trained"""
    return to_js(
        describe_arrays(create_initial_parameters(n_classes, np.random.default_rng()))
    )


def convert_parameters(parameters):
    """Get the weights needed to run a model that was just trained"""
    return to_js(describe_arrays(get_weights(read_arrays(parameters))))


def calibrate_model(logits, classes, n_classes):
    """Calibrate confidence scores, and compare the model's output to the labels

    This returns the temperature, then the number of epochs that were labeled correctly
    and the total number of epochs for each class.
    """
    logits = np.asarray(logits.to_py()).reshape(-1, n_classes)
    classes = np.asarray(classes.to_py())
    is_correct = np.argmax(logits, axis=1) == classes
    return to_js(
        [
            find_temperature(logits, classes),
            np.bincount(classes[is_correct], minlength=n_classes).tolist(),
            np.bincount(classes, minlength=n_classes).tolist(),
        ]
    )


def write_model(
    parameters, temperature, n_steps, epoch_length, epochs_per_img, brain_states_json
):
    """Create the contents of a classification model file"""
    file = io.BytesIO()
    write_model_file(
        file,
        parameters=read_arrays(parameters),
        temperature=temperature,
        n_training_steps=n_steps,
        epoch_length=epoch_length,
        epochs_per_img=epochs_per_img,
        model_type=DEFAULT_MODEL_TYPE,
        brain_state_set=make_brain_state_set(json.loads(brain_states_json)),
    )
    return to_js(file.getvalue())
