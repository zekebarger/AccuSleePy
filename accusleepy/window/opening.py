"""Gets recordings ready to be plotted by the page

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
    block_size: int  # number of samples to send at once


class _Stages:
    """Measures each stage of the process, and tells the page about it"""

    def __init__(self, send: Sender):
        self._send = send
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
        message = {"type": "progress", "stage": self._name, "fraction": fraction}
        self._send(message, None)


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


def _read(description: str, read: Callable, *args):
    """Call a function that reads a file, and mention which file has a problem"""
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


def open_recording(request: OpenRequest, send: Sender) -> RecordingSession:
    """Read and process a recording, sending each part of it to the page when it's ready

    Arrays are sent first, and then everything else. Problems that the user can fix are raised
    as ValueErrors with an explanation.

    :return: the processed recording, which can be used for automatic scoring
    """
    stages = _Stages(send)

    def send_array(name: str, values: np.ndarray) -> None:
        send({"type": "array", "name": name}, values)

    def send_signal(name: str, signal: np.ndarray) -> None:
        for start in range(0, signal.size, request.block_size):
            send_array(name, signal[start : start + request.block_size])

    # read the labels first, since they're small and might have errors
    label_file = None
    if request.labels is not None:
        label_file = _read("Label file", read_labels, request.labels)
    stages.start("read")
    recording = _read(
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
        min_epochs=request.epochs_to_show,
    )
    confidence = None
    if label_file is None:
        labels = np.full(session.n_epochs, UNDEFINED_LABEL, dtype=np.int8)
    else:
        labels, confidence, message = session.check_labels(*label_file)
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
    recording.eeg = _set_length(recording.eeg, session.eeg.length)
    recording.emg = _set_length(recording.emg, session.emg.length)

    # the signals can be large, so free each one after sending it
    stages.start("spectrogram")
    spectrogram, frequency_ranges = session.make_spectrogram(
        array_reader(recording.eeg), stages.update
    )
    eeg_info = _describe_signal(recording.eeg, session.n_epochs)
    send_signal("eeg", recording.eeg)
    del recording.eeg
    stages.start("emg")
    emg_power = session.make_emg_power(array_reader(recording.emg), stages.update)
    emg_info = _describe_signal(recording.emg, session.n_epochs)
    send_signal("emg", recording.emg)
    del recording.emg
    send_array("spectrogram", spectrogram)
    send_array("emgPower", emg_power)
    send_array("labels", labels)
    if confidence is not None:
        send_array("confidence", confidence.astype(np.float64))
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
                "warnings": warnings,
                "frequencyRanges": {"default": default_range, "all": all_frequencies},
                "timings": stages.timings,
            },
        },
        None,
    )
    return session
