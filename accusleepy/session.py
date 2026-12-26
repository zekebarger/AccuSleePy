"""Everything that the web interface does with one recording

The hosted app runs this in the browser, using Pyodide, so it should only depend on numpy and
scipy (see web/src/worker/bridge.py). Signals might not fit in memory there, so they're
read in parts, using the functions in preprocessing.py.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from accusleepy.brain_state_set import BrainStateSet
from accusleepy.constants import (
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
from accusleepy.preprocessing import (
    SignalReader,
    clip_emg_power,
    emg_power_chunks,
    get_resampled_size,
    get_standardized_length,
    spectrogram_chunks,
)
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

ProgressHandler = Callable[[float], object]


@dataclass
class SignalPlan:
    """The size that a signal should have, so that every epoch has the same length"""

    n_resampled: int  # number of samples after resampling
    sampling_rate: float  # after resampling
    length: int  # number of samples to keep, after resampling


@dataclass
class FrequencyRange:
    """Part of the spectrogram, starting from 0 Hz"""

    max_frequency: float
    n_frequencies: int
    color_range: tuple[float, float]  # power at the ends of the colormap


def plan_signal(
    n_samples: int, sampling_rate: float, epoch_length: float
) -> SignalPlan:
    """Find the size that a signal should have"""
    n_resampled, new_rate = get_resampled_size(n_samples, sampling_rate, epoch_length)
    length = get_standardized_length(n_resampled, round(new_rate * epoch_length))
    return SignalPlan(n_resampled, new_rate, length)


class RecordingSession:
    """Processes one recording for plotting, automatic scoring, or training

    Creating this checks the settings. Then, resample the signals according to the plans if
    necessary, and call make_spectrogram() and make_emg_power() before anything that involves a
    model. Problems that the user can fix are raised as ValueErrors with an explanation.

    :param eeg_samples: number of EEG samples in the file
    :param eeg_sampling_rate: EEG sampling rate, in Hz
    :param emg_samples: number of EMG samples in the file
    :param emg_sampling_rate: EMG sampling rate, in Hz. This can be different from the EEG's.
    :param epoch_length: epoch length, in seconds
    :param brain_state_set: set of brain states
    :param emg_filter: EMG filter parameters
    :param min_epochs: smallest number of epochs that can be used
    :param uses_model: whether the recording is only going to be used with a model
    """

    def __init__(
        self,
        eeg_samples: int,
        eeg_sampling_rate: float,
        emg_samples: int,
        emg_sampling_rate: float,
        epoch_length: float,
        brain_state_set: BrainStateSet,
        emg_filter,
        min_epochs: int = 0,
        uses_model: bool = False,
    ):
        self.epoch_length = epoch_length
        self.brain_state_set = brain_state_set
        self.emg_filter = emg_filter
        self.eeg = plan_signal(eeg_samples, eeg_sampling_rate, epoch_length)
        self.emg = plan_signal(emg_samples, emg_sampling_rate, epoch_length)
        # these have one value (or row) per epoch
        self.spectrogram: np.ndarray | None = None
        self.emg_power: np.ndarray | None = None  # without clipping
        self.frequencies: np.ndarray | None = None

        max_emg_freq = emg_filter.bp_upper
        if self.emg.sampling_rate <= 2 * max_emg_freq:
            raise ValueError(
                f"The EMG sampling rate must be higher than {2 * max_emg_freq:g} Hz, "
                f"because the EMG filter includes frequencies up to {max_emg_freq:g} Hz."
            )
        if self.eeg.sampling_rate < MIN_EEG_SAMPLING_RATE:
            raise ValueError(
                f"The EEG sampling rate must be at least {MIN_EEG_SAMPLING_RATE} Hz."
            )
        if uses_model:
            self._check_model_sampling_rate()
        self.n_epochs = self.eeg.length // self._samples_per_epoch(self.eeg)
        if self.n_epochs < min_epochs:
            raise ValueError(
                f"The recording is too short. It must contain at least "
                f"{min_epochs} epochs. Check the sampling rate and epoch length."
            )
        # the sampling rates can be different, but the number of epochs can't
        self.emg.length = self.n_epochs * self._samples_per_epoch(self.emg)

    def _samples_per_epoch(self, plan: SignalPlan) -> int:
        return round(plan.sampling_rate * self.epoch_length)

    def _check_model_sampling_rate(self) -> None:
        """Make sure that the EEG contains every frequency that models use"""
        if self.eeg.sampling_rate < 2 * UPPER_FREQ:
            raise ValueError(
                "Classification models need an EEG sampling rate of at least "
                f"{2 * UPPER_FREQ} Hz."
            )

    def _describe_invalid_label(self, labels: np.ndarray) -> str | None:
        """Describe the first label that isn't a brain state, if there is one"""
        digits = [state.digit for state in self.brain_state_set.brain_states]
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

    def check_labels(
        self, labels: np.ndarray, confidence: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray | None, str | None]:
        """Validate labels and confidence scores, and correct their length if possible

        :return: labels, confidence scores, and a message if they were changed
        """
        corrected, confidence, message = validate_and_correct_labels(
            labels=labels,
            confidence_scores=confidence,
            samples_in_recording=self.eeg.length,
            sampling_rate=self.eeg.sampling_rate,
            epoch_length=self.epoch_length,
            brain_state_set=self.brain_state_set,
        )
        if corrected is None:
            if message == LABEL_LENGTH_ERROR:
                raise ValueError(
                    f"The label file has {labels.size:,} epochs, but the recording has "
                    f"{self.n_epochs:,}. Check the sampling rate and epoch length."
                )
            raise ValueError(
                self._describe_invalid_label(labels)
                or f"There is a problem with the labels: {message}."
            )
        return corrected.astype(np.int8), confidence, message

    def check_label_counts(self, labels: np.ndarray) -> None:
        """Make sure that there are enough labels for calibration or training"""
        message = check_label_counts(labels, self.brain_state_set)
        if message:
            raise ValueError(message)

    def make_spectrogram(
        self, read: SignalReader, on_progress: ProgressHandler = lambda _: None
    ) -> tuple[np.ndarray, list[FrequencyRange]]:
        """Create the spectrogram, with one row per epoch

        :param read: gets samples from the EEG, after resampling
        :param on_progress: called with the proportion that's done
        :return: spectrogram, and two ranges that can be displayed: the default, then everything
        """
        output = None
        first_epoch = 0
        for spec, f in spectrogram_chunks(
            read, self.eeg.length, self.eeg.sampling_rate, self.epoch_length
        ):
            # if the sampling rate is low, the highest frequency is repeated
            f = np.unique(f)
            if output is None:
                output = np.empty((self.n_epochs, f.size), dtype=np.float32)
            output[first_epoch : first_epoch + spec.shape[1]] = spec[: f.size].T
            first_epoch += spec.shape[1]
            on_progress(first_epoch / self.n_epochs)
        self.spectrogram, self.frequencies = output, f

        ranges = []
        for max_freq in (SPECTROGRAM_DISPLAY_FREQ, SPECTROGRAM_UPPER_FREQ):
            n_freqs = int(np.count_nonzero(f <= max_freq))
            color_range = np.percentile(
                output[:, :n_freqs], SPECTROGRAM_COLOR_PERCENTILES
            )
            max_displayed = min(max_freq, self.eeg.sampling_rate / 2)
            ranges.append(
                FrequencyRange(max_displayed, n_freqs, tuple(color_range.tolist()))
            )
        return output, ranges

    def make_emg_power(
        self, read: SignalReader, on_progress: ProgressHandler = lambda _: None
    ) -> np.ndarray:
        """Calculate the EMG power in each epoch

        :param read: gets samples from the EMG, after resampling
        :param on_progress: called with the proportion that's done
        :return: EMG power, without outliers
        """
        chunks = []
        for chunk in emg_power_chunks(
            read,
            self.emg.length,
            self.emg.sampling_rate,
            self.epoch_length,
            self.emg_filter,
        ):
            chunks.append(chunk)
            on_progress(sum(map(len, chunks)) / self.n_epochs)
        self.emg_power = np.concatenate(chunks)
        return clip_emg_power(self.emg_power).astype(np.float32)

    def _create_features(self) -> np.ndarray:
        """Get the features that models use, with one column per epoch

        At some sampling rates, there's one more feature than usual (IMAGE_HEIGHT),
        since the frequencies in the spectrogram are slightly different. Models ignore it.
        """
        self._check_model_sampling_rate()
        return combine_eeg_emg_features(
            self.spectrogram.T, self.frequencies, self.emg_power
        )

    def create_calibration(self, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Calculate the mean and standard deviation of each feature, using these labels"""
        self.check_label_counts(labels)
        return get_mixture_values(
            img=self._create_features(),
            labels=self.brain_state_set.convert_digit_to_class(labels),
            brain_state_set=self.brain_state_set,
        )

    def check_calibration(self, means: np.ndarray, sds: np.ndarray) -> None:
        """Make sure that the contents of a calibration file can be used"""
        n_features = self._create_features().shape[0]
        if means.size != n_features:
            raise ValueError(
                f"This file has {means.size:,} rows, but this recording needs "
                f"{n_features}. Use a calibration file from a recording with the same "
                "sampling rate."
            )
        if not np.all(np.isfinite([means, sds])) or np.any(sds < 0):
            raise ValueError(
                f'Some values in the "{MIXTURE_MEAN_COL}" and "{MIXTURE_SD_COL}" '
                "columns are missing or invalid."
            )

    def create_model_image(
        self, means: np.ndarray, sds: np.ndarray, epochs_per_img: int
    ) -> np.ndarray:
        """Create the input for a model, which includes padding"""
        img, _ = mixture_z_score_img(
            self._create_features(),
            brain_state_set=self.brain_state_set,
            mixture_means=means,
            mixture_sds=sds,
        )
        return format_img(img, epochs_per_img=epochs_per_img, add_padding=True)

    def create_labels(
        self,
        logits: np.ndarray,
        existing_labels: np.ndarray,
        only_overwrite_undefined: bool,
        min_bout_length: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Convert the output of a model to labels and confidence scores"""
        labels, confidence = interpret_model_output(logits, self.brain_state_set)
        labels = finalize_labels(
            labels=labels,
            existing_labels=existing_labels,
            only_overwrite_undefined=only_overwrite_undefined,
            epoch_length=self.epoch_length,
            min_bout_length=min_bout_length,
        )
        return labels.astype(np.int8), confidence

    def create_training_image(
        self, labels: np.ndarray, epochs_per_img: int
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Create the input for training a model, using a recording's own labels

        :return: image, class of each epoch (or -1, if it shouldn't be used), and whether any
            features never change
        """
        classes = self.brain_state_set.convert_digit_to_class(labels)
        img, had_zero_variance = mixture_z_score_img(
            self._create_features(),
            brain_state_set=self.brain_state_set,
            labels=classes,
        )
        img = format_img(img, epochs_per_img=epochs_per_img, add_padding=True)
        classes = np.array([-1 if i is None else i for i in classes], dtype=np.int8)
        return img, classes, bool(had_zero_variance)
