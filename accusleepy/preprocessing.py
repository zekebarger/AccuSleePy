"""Preprocess EEG and EMG signals in chunks, to limit memory use.

A 48-hour recording at 1000 Hz has 172.8 million samples per channel, so
making even one intermediate copy of it can be expensive. The functions here
never need a whole signal at once. Instead, they take a "reader": a function
that returns the samples in a given range. For a signal that's already in
memory, that's just a slice (see array_reader()). In the web app, the signals
are stored outside the Python interpreter and copied in one piece at a time.

The web app runs this module in the browser, so it should only depend on numpy
and scipy. The functions in signal_processing.py wrap the ones here, and are
more convenient if the signals are already in memory.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING

import numpy as np

from accusleepy.constants import MIN_WINDOW_LEN, SPECTROGRAM_UPPER_FREQ
from accusleepy.multitaper import spectrogram

if TYPE_CHECKING:
    from accusleepy.fileio import EMGFilter

# note: scipy is lazily imported

# returns samples in the range [start, stop)
SignalReader = Callable[[int, int], np.ndarray]

# Upper limit on the number of samples to process at once. For spectrograms,
# this counts samples in overlapping windows repeatedly. This is a bit over
# an hour of data at 1000 Hz, with 2.5-second epochs.
MAX_CHUNK_SAMPLES = 8_000_000
# When filtering part of a signal, the filter's response to the artificial
# edges has to shrink by this factor before we start using the output
EDGE_EFFECT_TOLERANCE = 1e-15


def array_reader(signal: np.ndarray) -> SignalReader:
    """Create a reader for a signal that is already in memory

    :param signal: EEG or EMG signal
    :return: function that returns a range of samples
    """
    return lambda start, stop: signal[start:stop]


def get_resampled_size(
    n_samples: int, sampling_rate: int | float, epoch_length: int | float
) -> tuple[int, float]:
    """Find the size a signal needs for epochs to have equal numbers of samples

    If the number of samples per epoch is already an integer, no resampling is
    needed, and the original values are returned.

    :param n_samples: number of samples in the signal
    :param sampling_rate: original sampling rate, in Hz
    :param epoch_length: epoch length, in seconds
    :return: number of samples and sampling rate after resampling
    """
    samples_per_epoch = sampling_rate * epoch_length
    # round to the nearest integer rather than testing for exact equality:
    # epoch lengths that aren't exactly representable in binary (e.g., 2.2 s)
    # can make an integer samples-per-epoch look fractional, which would
    # otherwise trigger a needless (and sometimes large) resample
    target_samples_per_epoch = round(samples_per_epoch)
    if np.isclose(samples_per_epoch, target_samples_per_epoch):
        return n_samples, sampling_rate

    return (
        round(n_samples * target_samples_per_epoch / samples_per_epoch),
        target_samples_per_epoch / samples_per_epoch * sampling_rate,
    )


def resample_chunks(
    read: SignalReader,
    n_samples: int,
    n_resampled: int,
    chunk_samples: int = MAX_CHUNK_SAMPLES,
) -> Iterator[np.ndarray]:
    """Resample a signal by linear interpolation

    Samples are read in order. Once a chunk has been yielded, samples before
    the last one used to calculate it will not be read again.

    :param read: function that returns a range of samples
    :param n_samples: number of samples in the signal
    :param n_resampled: number of samples in the output
    :param chunk_samples: number of samples to yield at a time
    :return: iterator over consecutive pieces of the resampled signal
    """
    # location of each output sample, in units of input samples.
    # this is equivalent to np.linspace(0, n_samples - 1, n_resampled)
    step = (n_samples - 1) / max(n_resampled - 1, 1)
    for start in range(0, n_resampled, chunk_samples):
        stop = min(start + chunk_samples, n_resampled)
        x_new = np.arange(start, stop) * step
        if stop == n_resampled and n_resampled > 1:
            x_new[-1] = n_samples - 1
        first = int(x_new[0])
        last = min(int(x_new[-1]) + 2, n_samples)
        yield np.interp(x_new, np.arange(first, last), read(first, last))


def get_standardized_length(n_samples: int, samples_per_epoch: int) -> int:
    """Find the signal length that gives an integer number of epochs

    An incomplete epoch at the end of the recording is kept (and will need to
    be padded) if at least half of its samples are present.

    :param n_samples: number of samples in the signal
    :param samples_per_epoch: number of samples per epoch
    :return: number of samples the signal should have
    """
    n_epochs, excess_samples = divmod(n_samples, samples_per_epoch)
    if excess_samples >= samples_per_epoch / 2:
        n_epochs += 1
    return n_epochs * samples_per_epoch


def spectrogram_chunks(
    read_eeg: SignalReader,
    n_samples: int,
    sampling_rate: int | float,
    epoch_length: int | float,
    time_bandwidth: int = 2,
    n_tapers: int = 3,
    max_chunk_samples: int = MAX_CHUNK_SAMPLES,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Create an EEG spectrogram, some epochs at a time

    Each epoch's spectrum only depends on the samples in one window, so the
    results don't depend on the size of the chunks.

    :param read_eeg: function that returns a range of EEG samples
    :param n_samples: number of samples in the EEG signal
    :param sampling_rate: sampling rate, in Hz
    :param epoch_length: epoch length, in seconds
    :param time_bandwidth: time-half bandwidth product
    :param n_tapers: number of DPSS tapers to use
    :param max_chunk_samples: maximum total size of the windows in a chunk
    :return: iterator over spectrograms of consecutive groups of epochs,
        with their (identical) frequency axes
    """
    window_length_sec = max(MIN_WINDOW_LEN, epoch_length)
    samples_per_window = round(sampling_rate * window_length_sec)
    samples_per_epoch = round(sampling_rate * epoch_length)
    n_epochs = n_samples // samples_per_epoch

    # The first window is centered on the first epoch, so it starts before the
    # beginning of the signal. If it can't be centered exactly, the extra
    # sample goes on the right.
    left_pad = round(sampling_rate * (window_length_sec - epoch_length) / 2)
    right_pad = max(samples_per_window - samples_per_epoch - left_pad, 0)
    if n_epochs < 1 or n_samples < max(left_pad, right_pad):
        raise ValueError("The recording is too short to create a spectrogram")

    def read_padded(start: int, stop: int) -> np.ndarray:
        """Read EEG samples, reflecting the signal at its edges"""
        pieces = [read_eeg(max(start, 0), min(stop, n_samples))]
        if start < 0:
            pieces.insert(0, read_eeg(0, -start)[::-1])
        if stop > n_samples:
            pieces.append(read_eeg(2 * n_samples - stop, n_samples)[::-1])
        # use double precision, regardless of how the signal is stored
        return np.concatenate(pieces, dtype=np.float64)

    # match these frequencies, for consistency across sampling rates
    target_frequencies = np.arange(0, SPECTROGRAM_UPPER_FREQ, 1 / MIN_WINDOW_LEN)

    chunk_epochs = max(max_chunk_samples // samples_per_window, 1)
    for first_epoch in range(0, n_epochs, chunk_epochs):
        last_epoch = min(first_epoch + chunk_epochs, n_epochs) - 1
        first_window_start = first_epoch * samples_per_epoch - left_pad
        last_window_start = last_epoch * samples_per_epoch - left_pad
        spec, _, f = spectrogram(
            read_padded(first_window_start, last_window_start + samples_per_window),
            sampling_rate,
            frequency_range=[0, SPECTROGRAM_UPPER_FREQ],
            time_bandwidth=time_bandwidth,
            num_tapers=n_tapers,
            window_params=[window_length_sec, epoch_length],
            min_nfft=0,
            detrend_opt="off",
            plot_on=False,
            return_fig=False,
            verbose=False,
        )
        freq_idx = [np.argmin(np.abs(f - i)) for i in target_frequencies]
        yield spec[freq_idx, :], f[freq_idx]


def _get_settling_samples(sos: np.ndarray) -> int | None:
    """Estimate how long a filter takes to forget about its initial state

    A filter's transient response decays exponentially, at a rate set by
    whichever of its poles is closest to the unit circle.

    :param sos: filter, as second-order sections
    :return: number of samples, or None if the response doesn't decay
    """
    # each section's denominator is z^2 + a1*z + a2
    pole_radius = max(np.max(np.abs(np.roots(section[3:]))) for section in sos)
    if pole_radius >= 1:
        return None
    if pole_radius == 0:
        return len(sos) * 2
    # The decay is slower at first, since many poles have a similar radius.
    # Doubling the estimate is enough to compensate for that.
    return int(np.ceil(2 * np.log(EDGE_EFFECT_TOLERANCE) / np.log(pole_radius)))


def emg_power_chunks(
    read_emg: SignalReader,
    n_samples: int,
    sampling_rate: int | float,
    epoch_length: int | float,
    emg_filter: EMGFilter,
    max_chunk_samples: int = MAX_CHUNK_SAMPLES,
) -> Iterator[np.ndarray]:
    """Calculate EMG power, some epochs at a time

    This applies a bandpass filter to the EMG, calculates the RMS in each
    epoch, and takes the log of the result.

    In theory, each filtered sample depends on the entire signal. To filter
    one chunk at a time, we include enough data on either side of the chunk
    that the influence of anything farther away is negligible.

    :param read_emg: function that returns a range of EMG samples
    :param n_samples: number of samples in the EMG signal
    :param sampling_rate: sampling rate, in Hz
    :param epoch_length: epoch length, in seconds
    :param emg_filter: EMG filter parameters
    :param max_chunk_samples: maximum number of samples in a chunk, not
        counting the overlap between chunks
    :return: iterator over EMG "power" for consecutive groups of epochs
    """
    from scipy.signal import butter, sosfiltfilt

    # this will be extremely close to an integer - see get_resampled_size()
    samples_per_epoch = round(sampling_rate * epoch_length)
    n_epochs, excess_samples = divmod(n_samples, samples_per_epoch)
    if excess_samples:
        raise ValueError("The EMG must contain an integer number of epochs")

    # use second-order sections rather than transfer-function ("ba") coefficients.
    # high-order Butterworth filters are numerically unstable in "ba" form, which
    # could produce all-NaN output for certain sampling rates (e.g., the rates
    # that result from resampling 891 Hz with 2.5 s epochs)
    sos = butter(
        N=emg_filter.order,
        Wn=[emg_filter.bp_lower, emg_filter.bp_upper],
        btype="bandpass",
        output="sos",
        fs=sampling_rate,
    )
    pad_length = int(np.ceil(sampling_rate))
    settling_samples = _get_settling_samples(sos)
    if settling_samples is None:
        # the signal can't be divided up without affecting the result
        overlap = n_samples
    else:
        # input to sosfiltfilt() must be longer than the padding it adds
        overlap = max(settling_samples, pad_length)

    chunk_epochs = max(max_chunk_samples // samples_per_epoch, 1)
    for first_epoch in range(0, n_epochs, chunk_epochs):
        start = first_epoch * samples_per_epoch
        stop = min(first_epoch + chunk_epochs, n_epochs) * samples_per_epoch
        read_start = max(start - overlap, 0)
        read_stop = min(stop + overlap, n_samples)
        emg = np.asarray(read_emg(read_start, read_stop), dtype=np.float64)
        filtered = sosfiltfilt(sos, x=emg, padlen=pad_length)
        filtered = filtered[start - read_start : stop - read_start]

        rms = np.sqrt(
            np.mean(np.power(filtered.reshape(-1, samples_per_epoch), 2), axis=1)
        )
        # all-zero (e.g., absent) EMG gives rms == 0; log(0) = -inf is mapped to 0
        with np.errstate(divide="ignore"):
            log_rms = np.log(rms)
        log_rms[np.isinf(log_rms)] = 0
        yield log_rms


def clip_emg_power(emg_power: np.ndarray) -> np.ndarray:
    """Remove extreme values from EMG power, to make it easier to display

    :param emg_power: EMG power for each epoch
    :return: EMG power, with a floor and ceiling applied
    """
    return np.clip(
        emg_power,
        np.percentile(emg_power, 0.1),
        np.mean(emg_power) + np.std(emg_power) * 2.5,
    )
