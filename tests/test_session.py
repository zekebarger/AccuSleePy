"""Tests for the code that's shared by the hosted app and the native window

The results are compared with the functions that process a whole recording at once.
"""

import subprocess
import sys

import numpy as np
import pytest

from accusleepy.brain_state_set import BrainState, BrainStateSet
from accusleepy.constants import UNDEFINED_LABEL
from accusleepy.fileio import EMGFilter
from accusleepy.inference import get_mixture_values
from accusleepy.preprocessing import array_reader
from accusleepy.session import RecordingSession
from accusleepy.signal_processing import create_eeg_emg_image

SAMPLING_RATE = 128
EPOCH_LENGTH = 4
N_EPOCHS = 60
N_SAMPLES = SAMPLING_RATE * EPOCH_LENGTH * N_EPOCHS
BRAIN_STATES = BrainStateSet(
    [
        BrainState(name="REM", digit=1, is_scored=True, frequency=0.1),
        BrainState(name="Wake", digit=2, is_scored=True, frequency=0.35),
        BrainState(name="NREM", digit=3, is_scored=True, frequency=0.55),
    ],
    UNDEFINED_LABEL,
)
EMG_FILTER = EMGFilter(order=8, bp_lower=20, bp_upper=50)
LABELS = np.tile([1, 2, 3], N_EPOCHS // 3)


def make_session(eeg_rate=SAMPLING_RATE, emg_rate=SAMPLING_RATE, **options):
    duration = EPOCH_LENGTH * N_EPOCHS
    return RecordingSession(
        round(eeg_rate * duration),
        eeg_rate,
        round(emg_rate * duration),
        emg_rate,
        EPOCH_LENGTH,
        BRAIN_STATES,
        EMG_FILTER,
        **options,
    )


@pytest.fixture
def signals():
    """EEG and EMG with a different amplitude in each brain state"""
    rng = np.random.default_rng(0)
    amplitude = np.repeat(LABELS, SAMPLING_RATE * EPOCH_LENGTH)
    return rng.normal(size=(2, N_SAMPLES)) * amplitude


@pytest.fixture
def session(signals):
    """A session with everything that models need"""
    eeg, emg = signals
    session = make_session()
    session.make_spectrogram(array_reader(eeg))
    session.make_emg_power(array_reader(emg))
    return session


def test_plan():
    """Epochs should have equal lengths, and both signals should have the same number"""
    session = make_session(eeg_rate=100.1, emg_rate=200)
    assert session.n_epochs == N_EPOCHS
    assert session.eeg.sampling_rate == 100
    assert session.eeg.length == 100 * EPOCH_LENGTH * N_EPOCHS
    assert session.emg.length == 200 * EPOCH_LENGTH * N_EPOCHS


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"emg_rate": 100}, "EMG sampling rate must be higher than 100 Hz"),
        ({"eeg_rate": 10}, "EEG sampling rate must be at least 20 Hz"),
        ({"eeg_rate": 50, "uses_model": True}, "Classification models need"),
        ({"min_epochs": N_EPOCHS + 1}, f"at least {N_EPOCHS + 1} epochs"),
    ],
)
def test_unusable_settings(options, message):
    """Problems with the settings should be explained"""
    with pytest.raises(ValueError, match=message):
        make_session(**options)


def test_progress_and_ranges(signals):
    """Both ranges should be part of the spectrogram, and progress should reach 100%"""
    eeg, emg = signals
    session = make_session()
    progress = []
    spectrogram, ranges = session.make_spectrogram(array_reader(eeg), progress.append)
    assert progress[-1] == 1
    assert spectrogram.shape == (N_EPOCHS, session.frequencies.size)
    assert [r.max_frequency for r in ranges] == [30, 64]
    assert ranges[0].n_frequencies < ranges[1].n_frequencies == spectrogram.shape[1]
    progress.clear()
    assert session.make_emg_power(array_reader(emg), progress.append).size == N_EPOCHS
    assert progress[-1] == 1


def test_calibration_matches_inference(session, signals):
    """create_eeg_emg_image() and get_mixture_values() should have the same results"""
    eeg, emg = signals
    image = create_eeg_emg_image(eeg, emg, SAMPLING_RATE, EPOCH_LENGTH, EMG_FILTER)
    classes = BRAIN_STATES.convert_digit_to_class(LABELS)
    expected = get_mixture_values(image, classes, BRAIN_STATES)
    calibration = session.create_calibration(LABELS)
    np.testing.assert_allclose(calibration, expected, rtol=1e-5)
    session.check_calibration(*calibration)


def test_unusable_calibration(session):
    """Problems with calibration should be explained"""
    means, sds = session.create_calibration(LABELS)
    with pytest.raises(ValueError, match="same sampling rate"):
        session.check_calibration(means[1:], sds[1:])
    with pytest.raises(ValueError, match="missing or invalid"):
        session.check_calibration(means, -sds)
    with pytest.raises(ValueError, match="REM"):
        session.create_calibration(np.where(LABELS == 1, 2, LABELS))


def test_images(session):
    """Images should have one column per epoch, plus padding on both sides"""
    calibration = session.create_calibration(LABELS)
    image = session.create_model_image(*calibration, epochs_per_img=9)
    assert image.shape[1] == N_EPOCHS + 8
    labels = np.where(np.arange(N_EPOCHS) < 5, UNDEFINED_LABEL, LABELS)
    training_image, classes, had_zero_variance = session.create_training_image(
        labels, 9
    )
    assert training_image.shape == image.shape
    assert classes[:8].tolist() == [-1] * 5 + [2, 0, 1]
    assert had_zero_variance is False


def test_create_labels(session):
    """Labels should come from the model, unless they shouldn't be overwritten"""
    logits = 10.0 * np.eye(3)[LABELS - 1]
    existing = np.full(N_EPOCHS, UNDEFINED_LABEL)
    existing[0] = 3
    labels, confidence = session.create_labels(logits, existing, False, EPOCH_LENGTH)
    assert labels.tolist() == LABELS.tolist()
    assert np.all(confidence > 0.99)
    labels, _ = session.create_labels(logits, existing, True, EPOCH_LENGTH)
    assert labels.tolist() == [3, *LABELS[1:]]


def test_check_labels():
    """Labels should be corrected if possible, and problems should be explained"""
    session = make_session()
    labels, confidence, message = session.check_labels(LABELS[:-1].astype(float), None)
    assert labels.tolist() == [*LABELS[:-1], UNDEFINED_LABEL]
    assert confidence is None
    assert message
    with pytest.raises(ValueError, match="has 50 epochs, but the recording has 60"):
        session.check_labels(LABELS[:50], None)
    with pytest.raises(ValueError, match=r"contains 7.*The first one is epoch 3"):
        session.check_labels(np.where(np.arange(N_EPOCHS) == 2, 7, LABELS), None)
    with pytest.raises(ValueError, match="epoch 3 isn't a number"):
        session.check_labels(np.where(np.arange(N_EPOCHS) == 2, np.nan, LABELS), None)


def test_dependencies():
    """The web app only has numpy and scipy"""
    code = (
        "import sys, accusleepy.session; "
        "print({'pandas', 'torch', 'PySide6', 'matplotlib'} & set(sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "set()"
