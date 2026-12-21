"""Compare chunked preprocessing to simpler versions that use the whole signal"""

import subprocess
import sys
import warnings

import numpy as np
import pytest

from accusleepy.constants import MIN_WINDOW_LEN, SPECTROGRAM_UPPER_FREQ
from accusleepy.fileio import EMGFilter
from accusleepy.multitaper import spectrogram
from accusleepy.preprocessing import (
    array_reader,
    clip_emg_power,
    emg_power_chunks,
    get_resampled_size,
    get_standardized_length,
    resample_chunks,
    spectrogram_chunks,
)
from accusleepy.signal_processing import create_eeg_emg_image, create_spectrogram


def make_signal(n_samples: int, seed: int = 0) -> np.ndarray:
    """Create noise with an offset, drift, and changes in amplitude"""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, n_samples)
    amplitude = 1 + 5 * (np.sin(40 * x) > 0)
    return rng.normal(size=n_samples) * amplitude + 100 * x + 20


def unchunked_spectrogram(eeg, sampling_rate, epoch_length):
    """Calculate all windows of a spectrogram at once"""
    window_length = max(MIN_WINDOW_LEN, epoch_length)
    pad = round(sampling_rate * (window_length - epoch_length) / 2)
    padded = np.concatenate([eeg[:pad][::-1], eeg, eeg[len(eeg) - pad :][::-1]])
    spec, _, f = spectrogram(
        padded,
        sampling_rate,
        frequency_range=[0, SPECTROGRAM_UPPER_FREQ],
        time_bandwidth=2,
        num_tapers=3,
        window_params=[window_length, epoch_length],
    )
    targets = np.arange(0, SPECTROGRAM_UPPER_FREQ, 1 / MIN_WINDOW_LEN)
    idx = [np.argmin(np.abs(f - t)) for t in targets]
    return spec[idx], f[idx]


def unchunked_emg_power(emg, sampling_rate, epoch_length, emg_filter):
    """Filter the entire EMG signal at once"""
    from scipy.signal import butter, sosfiltfilt

    sos = butter(
        N=emg_filter.order,
        Wn=[emg_filter.bp_lower, emg_filter.bp_upper],
        btype="bandpass",
        output="sos",
        fs=sampling_rate,
    )
    filtered = sosfiltfilt(sos, emg, padlen=int(np.ceil(sampling_rate)))
    epochs = filtered.reshape(-1, round(sampling_rate * epoch_length))
    return np.log(np.sqrt(np.mean(epochs**2, axis=1)))


@pytest.mark.parametrize("epochs_per_chunk", [1, 7, 60, 1000])
@pytest.mark.parametrize(
    "sampling_rate, epoch_length", [(128, 4), (512, 2.5), (128, 5), (128, 10)]
)
def test_spectrogram_chunks_match_unchunked(
    sampling_rate, epoch_length, epochs_per_chunk
):
    """Spectrograms are identical no matter how they are divided up"""
    n_epochs = 60
    eeg = make_signal(round(sampling_rate * epoch_length) * n_epochs)
    expected_spec, expected_f = unchunked_spectrogram(eeg, sampling_rate, epoch_length)

    samples_per_window = sampling_rate * max(MIN_WINDOW_LEN, epoch_length)
    chunks = list(
        spectrogram_chunks(
            array_reader(eeg),
            len(eeg),
            sampling_rate,
            epoch_length,
            max_chunk_samples=epochs_per_chunk * samples_per_window,
        )
    )

    assert len(chunks) == int(np.ceil(n_epochs / epochs_per_chunk))
    np.testing.assert_array_equal(
        np.concatenate([spec for spec, _ in chunks], axis=1), expected_spec
    )
    for _, f in chunks:
        np.testing.assert_array_equal(f, expected_f)


@pytest.mark.parametrize(
    "sampling_rate, epoch_length", [(250, 2.5), (125, 4), (126, 2.5)]
)
def test_spectrogram_has_every_epoch(sampling_rate, epoch_length, sample_emg_filter):
    """No epochs are lost if a window can't be exactly centered on its epoch

    With these settings, there are an odd number of extra samples in each
    window. If the same amount of padding is used on both sides of the signal,
    there might not be enough data for the last window.
    """
    n_epochs = 20
    signal = make_signal(round(sampling_rate * epoch_length) * n_epochs)
    spec, _ = create_spectrogram(signal, sampling_rate, epoch_length)
    assert spec.shape[1] == n_epochs

    # the spectrogram and EMG have to line up
    img = create_eeg_emg_image(
        signal, signal, sampling_rate, epoch_length, sample_emg_filter
    )
    assert img.shape[1] == n_epochs


def test_spectrogram_too_short():
    """There must be enough data to fill the first window"""
    eeg = make_signal(100)
    with pytest.raises(ValueError, match="too short"):
        list(spectrogram_chunks(array_reader(eeg), len(eeg), 100, 1))


@pytest.mark.parametrize("epochs_per_chunk", [1, 7, 60])
@pytest.mark.parametrize(
    "sampling_rate, epoch_length", [(128, 4), (512, 2.5), (1000, 2.5)]
)
@pytest.mark.parametrize(
    "emg_filter",
    [
        EMGFilter(order=8, bp_lower=20, bp_upper=50),
        EMGFilter(order=2, bp_lower=10, bp_upper=60),
        # narrow, low-frequency filters take a long time to settle
        EMGFilter(order=4, bp_lower=1, bp_upper=3),
    ],
)
def test_emg_power_chunks_match_unchunked(
    sampling_rate, epoch_length, epochs_per_chunk, emg_filter
):
    """Filtering in chunks has a negligible effect on EMG power"""
    samples_per_epoch = round(sampling_rate * epoch_length)
    emg = make_signal(samples_per_epoch * 60)
    expected = unchunked_emg_power(emg, sampling_rate, epoch_length, emg_filter)

    result = np.concatenate(
        list(
            emg_power_chunks(
                array_reader(emg),
                len(emg),
                sampling_rate,
                epoch_length,
                emg_filter,
                max_chunk_samples=epochs_per_chunk * samples_per_epoch,
            )
        )
    )

    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-9)


def test_emg_power_chunks_only_read_nearby_samples(sample_emg_filter):
    """Memory use depends on the size of the chunk, not the recording"""
    sampling_rate = 128
    epoch_length = 4
    n_samples = sampling_rate * epoch_length * 1000
    emg = make_signal(n_samples)
    sizes = []

    def read(start, stop):
        assert 0 <= start < stop <= n_samples
        sizes.append(stop - start)
        return emg[start:stop]

    list(
        emg_power_chunks(
            read, n_samples, sampling_rate, epoch_length, sample_emg_filter, 5120
        )
    )
    assert max(sizes) < n_samples / 10


def test_emg_power_chunks_partial_epoch(sample_emg_filter):
    """Signals with an incomplete epoch are rejected"""
    emg = make_signal(1001)
    with pytest.raises(ValueError, match="integer number of epochs"):
        list(emg_power_chunks(array_reader(emg), 1001, 100, 5, sample_emg_filter))


def test_chunks_accept_single_precision(sample_emg_filter):
    """Calculations use double precision even if the signal does not"""
    signal = make_signal(128 * 4 * 20).astype(np.float32)
    args = (len(signal), 128, 4)
    for reader in (array_reader(signal), array_reader(signal.astype(np.float64))):
        ((spec, _),) = spectrogram_chunks(reader, *args)
        (emg_power,) = emg_power_chunks(reader, *args, sample_emg_filter)
        if reader(0, 1).dtype == np.float32:
            single = spec, emg_power
    np.testing.assert_array_equal(single[0], spec)
    np.testing.assert_array_equal(single[1], emg_power)


@pytest.mark.parametrize("chunk_samples", [1, 999, 10_000_000])
@pytest.mark.parametrize("sampling_rate", [128.3, 891, 100.01])
def test_resample_chunks_match_unchunked(sampling_rate, chunk_samples):
    """Resampling is identical to interpolating the whole signal"""
    epoch_length = 2.5
    signal = make_signal(10_007)
    n_resampled, new_rate = get_resampled_size(len(signal), sampling_rate, epoch_length)
    assert new_rate * epoch_length == pytest.approx(round(new_rate * epoch_length))
    expected = np.interp(
        np.linspace(0, len(signal) - 1, n_resampled), np.arange(len(signal)), signal
    )

    chunks = list(
        resample_chunks(array_reader(signal), len(signal), n_resampled, chunk_samples)
    )

    np.testing.assert_array_equal(np.concatenate(chunks), expected)


def test_get_standardized_length():
    """Mostly-complete epochs are kept"""
    assert get_standardized_length(1000, 100) == 1000
    assert get_standardized_length(1049, 100) == 1000
    assert get_standardized_length(1050, 100) == 1100
    assert get_standardized_length(1099, 100) == 1100
    assert get_standardized_length(49, 100) == 0


def test_clip_emg_power():
    """Extreme values are removed"""
    emg_power = np.concatenate([np.random.default_rng(0).normal(size=5000), [-99, 99]])
    clipped = clip_emg_power(emg_power)
    assert clipped.min() > -10
    assert clipped.max() < 10
    np.testing.assert_array_equal(clipped[:10], emg_power[:10])


def test_preprocessing_has_few_dependencies():
    """The web app has to be able to import this module quickly"""
    code = (
        "import sys, accusleepy.preprocessing, accusleepy.validation\n"
        "heavy = {'torch', 'PySide6', 'pandas', 'PIL', 'matplotlib', 'platformdirs'}\n"
        "print(sorted(heavy & set(sys.modules)))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


def test_no_warnings_for_all_zero_emg(sample_emg_filter):
    """Missing EMG data doesn't cause warnings in any chunk"""
    emg = np.zeros(128 * 4 * 20)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        chunks = list(
            emg_power_chunks(
                array_reader(emg), len(emg), 128, 4, sample_emg_filter, 999
            )
        )
    assert np.all(np.concatenate(chunks) == 0)
