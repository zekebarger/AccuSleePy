"""Functions that the web worker uses to call the accusleepy package

These mostly convert data between JavaScript and Python. Signals stay in JavaScript, since they
might not fit in Python's memory. The "read" arguments here are JavaScript functions that
take a range of samples and return a Float32Array.
"""

import io
import json
from types import SimpleNamespace

import numpy as np
from pyodide.ffi import to_js

from accusleepy.brain_state_set import BrainState, BrainStateSet
from accusleepy.constants import DEFAULT_MODEL_TYPE, IMAGE_HEIGHT, UNDEFINED_LABEL
from accusleepy.model_file import get_weights, read_model_file, write_model_file
from accusleepy.preprocessing import resample_chunks
from accusleepy.session import RecordingSession
from accusleepy.training import create_initial_parameters, find_temperature

# this is replaced whenever a recording is opened, or processed for training
session = None


def make_reader(read):
    """Convert a JavaScript function to one that returns a numpy array"""
    return lambda start, stop: np.asarray(read(start, stop).to_py())


def make_brain_state_set(brain_states):
    """Convert brain states from the settings to a BrainStateSet"""
    return BrainStateSet(
        [BrainState(**state) for state in brain_states], UNDEFINED_LABEL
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
    """Check the settings, and find the size the signals should have"""
    global session
    config = json.loads(config_json)
    session = RecordingSession(
        eeg_samples,
        eeg_sampling_rate,
        emg_samples,
        emg_sampling_rate,
        epoch_length,
        make_brain_state_set(config["brain_states"]),
        SimpleNamespace(**config["emg_filter"]),
        # this is for the plots. Training has its own requirement (see check_training_labels)
        min_epochs=0 if for_training else config["epochs_to_show"],
        uses_model=for_training,
    )
    plans = [
        [plan.n_resampled, plan.sampling_rate, plan.length]
        for plan in (session.eeg, session.emg)
    ]
    return to_js([session.n_epochs, *plans])


def resample(read, n_samples, n_resampled, on_chunk):
    """Resample one signal"""
    for chunk in resample_chunks(make_reader(read), n_samples, n_resampled):
        on_chunk(to_js(chunk.astype(np.float32)))


def check_labels(labels, confidence):
    """Validate labels and confidence scores, and correct their length if possible"""
    if confidence is not None:
        confidence = np.asarray(confidence.to_py())
    labels, confidence, message = session.check_labels(
        np.asarray(labels.to_py()), confidence
    )
    if confidence is not None:
        confidence = to_js(confidence.astype(np.float64))
    return to_js([to_js(labels), confidence, message])


def make_spectrogram(read, on_progress):
    """Create the spectrogram, with one row per epoch, and the ranges that can be displayed"""
    output, ranges = session.make_spectrogram(make_reader(read), on_progress)
    # numpy numbers would become arrays in JavaScript
    ranges = [[r.max_frequency, r.n_frequencies, *r.color_range] for r in ranges]
    return to_js([to_js(output.ravel()), ranges])


def make_emg_power(read, on_progress):
    """Calculate the EMG power in each epoch"""
    return to_js(session.make_emg_power(make_reader(read), on_progress))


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


def create_calibration(labels):
    """Calculate the mean and standard deviation of each feature, using these labels"""
    means, sds = session.create_calibration(np.asarray(labels.to_py()))
    return to_js([to_js(means), to_js(sds)])


def check_calibration(means, sds):
    """Make sure that the contents of a calibration file can be used"""
    session.check_calibration(np.asarray(means.to_py()), np.asarray(sds.to_py()))


def create_model_image(means, sds, epochs_per_img):
    """Create the input for a model, which includes padding, and get its height"""
    img = session.create_model_image(
        np.asarray(means.to_py()), np.asarray(sds.to_py()), epochs_per_img
    )
    return to_js([to_js(img.ravel()), img.shape[0]])


def create_labels(logits, existing_labels, only_overwrite_undefined, min_bout_length):
    """Convert the output of a model to labels and confidence scores"""
    n_classes = session.brain_state_set.n_classes
    labels, confidence = session.create_labels(
        np.asarray(logits.to_py()).reshape(-1, n_classes),
        np.asarray(existing_labels.to_py()),
        only_overwrite_undefined,
        min_bout_length,
    )
    return to_js([to_js(labels), to_js(confidence.astype(np.float64))])


def check_training_labels(labels):
    """Make sure that a recording has enough labels to be used for training"""
    session.check_label_counts(np.asarray(labels.to_py()))


def create_training_image(labels, epochs_per_img):
    """Create the input for training a model, using a recording's own labels

    This returns the image, its height, the class of each epoch (or -1, if it shouldn't
    be used), and whether any features never change.
    """
    global session
    img, classes, had_zero_variance = session.create_training_image(
        np.asarray(labels.to_py()), epochs_per_img
    )
    # free the memory, since nothing else will be done with this recording
    session = None
    return to_js([to_js(img.ravel()), img.shape[0], to_js(classes), had_zero_variance])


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
