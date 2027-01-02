"""Tests for the example of real-time scoring, since people base their own code on it"""

import numpy as np
import pytest
import torch

from accusleepy.brain_state_set import BrainState, BrainStateSet
from accusleepy.constants import IMAGE_HEIGHT, REAL_TIME_MODEL_TYPE, UNDEFINED_LABEL
from accusleepy.fileio import load_calibration_file, load_recording
from accusleepy.models import load_model
from accusleepy.real_time_scoring_example import example_real_time_scoring_function
from accusleepy.services import TrainingService, create_calibration

# the digits aren't the same as the classes, which are numbered from 0
DIGITS = [2, 0, 1]


@pytest.fixture
def shuffled_brain_state_set():
    """The same digits as the synthetic labels, in another order"""
    states = [
        BrainState(name=f"State {digit}", digit=digit, is_scored=True, frequency=1 / 3)
        for digit in DIGITS
    ]
    return BrainStateSet(states, UNDEFINED_LABEL)


@pytest.mark.integration
@pytest.mark.parametrize("epochs_per_img", [9, 10])
def test_real_time_example(
    tmp_path,
    synthetic_recording,
    shuffled_brain_state_set,
    sample_emg_filter,
    fast_hyperparameters,
    epoch_length,
    epochs_per_img,
):
    """It should score the latest epoch with a real-time model and a calibration file"""
    model_file = str(tmp_path / "model.pth")
    result = TrainingService().train_model(
        recordings=[synthetic_recording],
        epoch_length=epoch_length,
        epochs_per_img=epochs_per_img,
        model_type=REAL_TIME_MODEL_TYPE,
        calibrate=False,
        calibration_fraction=0,
        brain_state_set=shuffled_brain_state_set,
        emg_filter=sample_emg_filter,
        hyperparameters=fast_hyperparameters,
        model_filename=model_file,
        temp_image_dir=str(tmp_path / "images"),
        delete_images=True,
    )
    assert result.success, result.error
    result = create_calibration(
        recording=synthetic_recording,
        epoch_length=epoch_length,
        brain_state_set=shuffled_brain_state_set,
        emg_filter=sample_emg_filter,
        output_filename=synthetic_recording.calibration_file,
    )
    assert result.success, result.error

    model, _, loaded_epochs_per_img, _, _ = load_model(model_file)
    means, sds = load_calibration_file(synthetic_recording.calibration_file)
    sampling_rate = synthetic_recording.sampling_rate
    n_samples = sampling_rate * epoch_length * loaded_epochs_per_img
    eeg, emg = load_recording(synthetic_recording.recording_file)
    images = []
    model.register_forward_pre_hook(lambda _, inputs: images.append(inputs[0].cpu()))

    def score():
        return example_real_time_scoring_function(
            model=model,
            eeg=eeg[-n_samples:],
            emg=emg[-n_samples:],
            mixture_means=means,
            mixture_sds=sds,
            sampling_rate=sampling_rate,
            epoch_length=epoch_length,
            epochs_per_img=loaded_epochs_per_img,
            brain_state_set=shuffled_brain_state_set,
            emg_filter=sample_emg_filter,
        )

    assert score() in DIGITS
    # one image, which isn't blank
    assert images[0].shape == (1, 1, IMAGE_HEIGHT, epochs_per_img)
    assert np.ptp(images[0].numpy()) > 0

    # make the model always choose the same class, to check that it's converted to a digit
    for brain_state_class, digit in enumerate(DIGITS):
        with torch.no_grad():
            model.fc1.weight.zero_()
            model.fc1.bias.zero_()
            model.fc1.bias[brain_state_class] = 1
        assert score() == digit
