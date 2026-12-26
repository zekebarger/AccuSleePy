"""Gets recordings ready to be plotted by the page, or used for training

This does the same thing as web/src/worker/preparation.ts and worker.ts, which the hosted web app
uses. The names of the stages and the properties of the results are defined in
web/src/worker/protocol.ts.
"""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from accusleepy.brain_state_set import BrainStateSet
from accusleepy.constants import UNDEFINED_LABEL
from accusleepy.fileio import EMGFilter
from accusleepy.preprocessing import array_reader, resample_chunks
from accusleepy.recording_reader import read_labels, read_recording
from accusleepy.session import RecordingSession, SignalPlan

# How to scale signals so they fit in their plots. These are the same as in web/src/signal.ts.
SCALE_PERCENTILE = 98
SCALE_MARGIN = 2.2
# how often to report progress, in seconds
PROGRESS_INTERVAL = 0.05

# When each stage of processing a recording for a model starts, and how long it takes, as a
# proportion of the total. These are the same as in web/src/worker/worker.ts.
PROCESSING_STAGES = {
    "read": (0, 0.2),
    "resample": (0.2, 0.1),
    "spectrogram": (0.3, 0.6),
    "emg": (0.9, 0.1),
}

logger = logging.getLogger(__name__)

# sends the page a message, and an array that belongs to it
Sender = Callable[[dict, np.ndarray | None], None]


@dataclass
class OpenRequest:
    """Settings and files needed to open a recording"""

    recording: Path
    labels: Path | None
    sampling_rate: float  # ignored for EDF files, which contain their sampling rates
    channels: tuple[int, int] | None  # EEG and EMG channels, only for EDF files
    epoch_length: float
    brain_state_set: BrainStateSet
    emg_filter: EMGFilter
    epochs_to_show: int
    block_size: int = 0  # number of samples to send at once, for plotting


@dataclass
class PreparedSignals:
    """A recording and its labels, where every epoch has the same length"""

    session: RecordingSession
    eeg: np.ndarray
    emg: np.ndarray
    labels: np.ndarray
    confidence: np.ndarray | None
    # things the user should know about, that didn't prevent it from being used
    warnings: list[str]


class Stages:
    """Measures each stage of the process, and reports its progress"""

    def __init__(self, on_progress: Callable[[str, float], object]):
        """:param on_progress: called with a stage's name, and the proportion of it that's done"""
        self._on_progress = on_progress
        self._name = ""
        self._start = 0.0
        self._last_update = 0.0
        self.timings: dict[str, float] = {}  # in milliseconds

    def start(self, name: str) -> None:
        self.finish()
        self._name = name
        self._start = time.perf_counter()
        self._report(0)

    def update(self, fraction: float) -> None:
        if time.perf_counter() - self._last_update > PROGRESS_INTERVAL:
            self._report(fraction)

    def finish(self) -> None:
        if self._name:
            elapsed = (time.perf_counter() - self._start) * 1000
            self.timings[self._name] = elapsed
        self._name = ""

    def _report(self, fraction: float) -> None:
        self._last_update = time.perf_counter()
        self._on_progress(self._name, fraction)


def describe_error(error: Exception) -> str:
    """Convert an exception to a message to show the user"""
    if isinstance(error, MemoryError):
        return "There is not enough memory for this recording"
    if isinstance(error, OSError):
        return error.strerror or str(error)
    if isinstance(error, ValueError):
        return str(error)
    logger.error("Unexpected error", exc_info=error)
    return f"Something went wrong ({type(error).__name__}: {error})"


def explain_errors(description: str, read: Callable, *args):
    """Call a function that uses a file, and mention which file has a problem"""
    try:
        return read(*args)
    except ConnectionError:
        # the page stopped listening, while we were reporting progress
        raise
    except Exception as error:
        raise ValueError(f"{description}: {describe_error(error)}") from error


def _resample(
    signal: np.ndarray, plan: SignalPlan, on_progress: Callable[[float], object]
) -> np.ndarray:
    output = np.empty(plan.n_resampled, dtype=np.float32)
    position = 0
    for chunk in resample_chunks(array_reader(signal), signal.size, output.size):
        output[position : position + chunk.size] = chunk
        position += chunk.size
        on_progress(position / output.size)
    return output


def _set_length(signal: np.ndarray, length: int) -> np.ndarray:
    """Shorten a signal, or lengthen it by repeating the last sample"""
    if length <= signal.size:
        return signal[:length]
    return np.pad(signal, (0, length - signal.size), mode="edge")


def _describe_signal(signal: np.ndarray, n_epochs: int) -> dict:
    """Get everything that the page needs to know about a signal, except its values"""
    # single precision isn't enough for the sum of a long signal
    center = float(np.mean(signal, dtype=np.float64))
    distances = np.abs(signal - np.float32(center))
    percentile = float(np.percentile(distances, SCALE_PERCENTILE, overwrite_input=True))
    return {
        "length": signal.size,
        "samplesPerEpoch": signal.size // n_epochs,
        "display": {
            "center": center,
            # a signal might be flat (e.g., if no EMG was recorded)
            "scale": 1 / (percentile * SCALE_MARGIN) if percentile > 0 else 1,
        },
    }


def prepare_signals(
    request: OpenRequest, stages: Stages, for_model: bool = False
) -> PreparedSignals:
    """Read a recording and its labels, and make sure that every epoch has the same length

    Problems that the user can fix are raised as ValueErrors with an explanation.

    :param for_model: whether the recording is only going to be used with a model
    """
    # read the labels first, since they're small and might have errors
    label_file = None
    if request.labels is not None:
        label_file = explain_errors("Label file", read_labels, request.labels)
    stages.start("read")
    recording = explain_errors(
        "Recording", read_recording, request.recording, request.channels, stages.update
    )
    warnings = recording.warnings
    # otherwise, the user might think that their labels were lost
    if recording.has_annotations and label_file is None:
        warnings.append(
            "This file contains annotations, which can't be imported as labels."
        )

    rates = recording.sampling_rates or (request.sampling_rate, request.sampling_rate)
    session = RecordingSession(
        recording.eeg.size,
        rates[0],
        recording.emg.size,
        rates[1],
        request.epoch_length,
        request.brain_state_set,
        request.emg_filter,
        # the plots need more than one
        min_epochs=1 if for_model else request.epochs_to_show,
        uses_model=for_model,
    )
    confidence = None
    if label_file is None:
        labels = np.full(session.n_epochs, UNDEFINED_LABEL, dtype=np.int8)
    else:
        labels, confidence = label_file
        if for_model:
            # models don't use these, so it doesn't matter if they're invalid
            confidence = None
        labels, confidence, message = session.check_labels(labels, confidence)
        if message:
            warnings.append(message)

    # the sampling rates might change slightly, so that epochs have equal lengths
    if session.eeg.sampling_rate != rates[0] or session.emg.sampling_rate != rates[1]:
        stages.start("resample")
        if session.eeg.sampling_rate != rates[0]:
            recording.eeg = _resample(
                recording.eeg, session.eeg, lambda x: stages.update(x / 2)
            )
        if session.emg.sampling_rate != rates[1]:
            recording.emg = _resample(
                recording.emg, session.emg, lambda x: stages.update(0.5 + x / 2)
            )
    return PreparedSignals(
        session,
        _set_length(recording.eeg, session.eeg.length),
        _set_length(recording.emg, session.emg.length),
        labels,
        confidence,
        warnings,
    )


def process_for_model(
    request: OpenRequest,
    on_progress: Callable[[float], object],
    needs_labels: bool = False,
) -> PreparedSignals:
    """Do everything that's necessary before using a recording with a model

    The signals can be large, so they're gone when this is finished.

    :param on_progress: called with the proportion that's done
    :param needs_labels: whether there have to be enough labels for every brain state
    """

    def on_stage_progress(stage: str, fraction: float) -> None:
        start, size = PROCESSING_STAGES[stage]
        on_progress(start + size * fraction)

    stages = Stages(on_stage_progress)
    signals = prepare_signals(request, stages, for_model=True)
    session = signals.session
    if needs_labels:
        session.check_label_counts(signals.labels)
    # free each signal after using it
    stages.start("spectrogram")
    session.make_spectrogram(array_reader(signals.eeg), stages.update)
    del signals.eeg
    stages.start("emg")
    session.make_emg_power(array_reader(signals.emg), stages.update)
    del signals.emg
    return signals


def open_recording(request: OpenRequest, send: Sender) -> RecordingSession:
    """Read and process a recording, sending each part of it to the page when it's ready

    Arrays are sent first, and then everything else. Problems that the user can fix are raised
    as ValueErrors with an explanation.

    :return: the processed recording, which can be used for automatic scoring
    """
    stages = Stages(
        lambda name, fraction: send(
            {"type": "progress", "stage": name, "fraction": fraction}, None
        )
    )

    def send_array(name: str, values: np.ndarray) -> None:
        send({"type": "array", "name": name}, values)

    def send_signal(name: str, signal: np.ndarray) -> None:
        for start in range(0, signal.size, request.block_size):
            send_array(name, signal[start : start + request.block_size])

    signals = prepare_signals(request, stages)
    session = signals.session

    # the signals can be large, so free each one after sending it
    stages.start("spectrogram")
    spectrogram, frequency_ranges = session.make_spectrogram(
        array_reader(signals.eeg), stages.update
    )
    eeg_info = _describe_signal(signals.eeg, session.n_epochs)
    send_signal("eeg", signals.eeg)
    del signals.eeg
    stages.start("emg")
    emg_power = session.make_emg_power(array_reader(signals.emg), stages.update)
    emg_info = _describe_signal(signals.emg, session.n_epochs)
    send_signal("emg", signals.emg)
    del signals.emg
    send_array("spectrogram", spectrogram)
    send_array("emgPower", emg_power)
    send_array("labels", signals.labels)
    if signals.confidence is not None:
        send_array("confidence", signals.confidence.astype(np.float64))
    stages.finish()

    default_range, all_frequencies = (
        {
            "maxFrequency": r.max_frequency,
            "nFrequencies": r.n_frequencies,
            "colorRange": r.color_range,
        }
        for r in frequency_ranges
    )
    send(
        {
            "type": "opened",
            "recording": {
                "eeg": eeg_info,
                "emg": emg_info,
                "epochLength": request.epoch_length,
                "warnings": signals.warnings,
                "frequencyRanges": {"default": default_range, "all": all_frequencies},
                "timings": stages.timings,
            },
        },
        None,
    )
    return session
