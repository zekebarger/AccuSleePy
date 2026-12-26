"""Read EDF and EDF+ files

The specifications are at https://www.edfplus.info/specs/. The hosted web app has its own version
of this (web/src/readers/edf.ts), which should accept the same files.
"""

import math
import re
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

# size of the header's first section, and of the part that describes each channel
HEADER_BLOCK = 256
# approximate amount of data to process at once, in bytes
CHUNK_SIZE = 2**23
ANNOTATIONS_LABEL = "EDF Annotations"
# How much the start time of a data record can differ from what we'd expect if there
# were no gaps, in seconds. The header only has 8 characters for the duration of a
# record, so rounding errors can add up in long recordings.
MAX_TIME_ERROR = 0.5

DAMAGED = "This EDF file can't be read. It might be damaged or incomplete."


@dataclass
class EdfChannel:
    """One of the signals in a file"""

    label: str
    unit: str  # e.g., "uV". This might be empty.
    sampling_rate: float
    samples_per_record: int
    offset: int  # location within each data record, in samples
    # physical value = gain * stored value + baseline
    gain: float
    baseline: float


@dataclass
class EdfHeader:
    """Everything about a file except for its signals"""

    channels: list[EdfChannel]  # ones that contain signals, instead of annotations
    # Location of each group of annotations within a data record, in samples. The first
    # one begins with the record's start time.
    annotations: list[slice]
    discontinuous: bool  # whether there might be gaps between data records
    header_bytes: int
    n_records: int
    record_duration: float  # in seconds
    record_samples: int  # total size of a data record
    n_missing_records: int  # data records that should be in the file, but aren't


@dataclass
class EdfRecording:
    """EEG and EMG from an EDF file"""

    eeg: np.ndarray
    emg: np.ndarray
    eeg_sampling_rate: float
    emg_sampling_rate: float
    # whether there are any annotations, besides the start times of data records
    has_annotations: bool
    warnings: list[str]


class _FieldReader:
    """Reads consecutive fields from the header"""

    def __init__(self, contents: bytes):
        # some files have units like "µV", even though the header should be ASCII
        self.contents = contents.decode("latin-1")
        self.position = 0

    def text(self, length: int) -> str:
        field = self.contents[self.position : self.position + length]
        self.position += length
        return field.replace("\0", " ").strip()

    def number(self, length: int) -> float:
        """Read a number, or NaN if it's missing or invalid"""
        # some programs use the local decimal separator
        try:
            return float(self.text(length).replace(",", "."))
        except ValueError:
            return math.nan


def is_edf(filename: str) -> bool:
    """Check the contents of a file, since it might have the wrong extension"""
    with open(filename, "rb") as f:
        return f.read(8) == b"0       "


def read_edf_header(filename: str) -> EdfHeader:
    """Find out what's in an EDF file, without reading any signals

    :param filename: filename
    :return: header
    """
    if not is_edf(filename):
        raise ValueError("This isn't an EDF file")
    with open(filename, "rb") as f:
        main = _FieldReader(f.read(HEADER_BLOCK))
        # skip the version, patient, recording, date, time, and size of the header
        main.position = 192
        discontinuous = main.text(44).startswith("EDF+D")
        n_records_expected = main.number(8)
        record_duration = main.number(8)
        n_channels = main.number(4)
        if not n_channels.is_integer() or n_channels < 1:
            raise ValueError(DAMAGED)
        n_channels = int(n_channels)
        contents = f.read(HEADER_BLOCK * n_channels)
        file_size = f.seek(0, 2)
    header_bytes = HEADER_BLOCK * (n_channels + 1)
    if file_size < header_bytes:
        raise ValueError(DAMAGED)

    # the header has one property of every channel, then the next property, etc.
    fields = _FieldReader(contents)
    labels = [fields.text(16) for _ in range(n_channels)]
    fields.position += 80 * n_channels  # type of electrode
    units = [fields.text(8) for _ in range(n_channels)]
    physical_min, physical_max, digital_min, digital_max = (
        [fields.number(8) for _ in range(n_channels)] for _ in range(4)
    )
    fields.position += 80 * n_channels  # filters
    sizes = [fields.number(8) for _ in range(n_channels)]
    if any(not size.is_integer() or size < 0 for size in sizes):
        raise ValueError(DAMAGED)

    channels = []
    annotations = []
    record_samples = 0
    for i, (label, size) in enumerate(zip(labels, map(int, sizes), strict=True)):
        if label == ANNOTATIONS_LABEL:
            annotations.append(slice(record_samples, record_samples + size))
        elif size > 0:
            digital_range = digital_max[i] - digital_min[i]
            gain = (
                (physical_max[i] - physical_min[i]) / digital_range
                if digital_range != 0
                else math.nan
            )
            channels.append(
                EdfChannel(
                    label=label or f"Channel {i + 1}",
                    unit=units[i],
                    sampling_rate=size / record_duration if record_duration else 0,
                    samples_per_record=size,
                    offset=record_samples,
                    gain=gain,
                    baseline=physical_min[i] - gain * digital_min[i],
                )
            )
        record_samples += size
    # this is allowed for files that only contain annotations
    if not channels:
        raise ValueError("This EDF file doesn't contain any signals")
    if not 0 < record_duration < math.inf:
        raise ValueError(DAMAGED)

    # the expected number is -1 if the recording didn't end normally
    n_records = (file_size - header_bytes) // (record_samples * 2)
    n_missing_records = 0
    if n_records_expected >= 0:
        n_missing_records = max(int(n_records_expected) - n_records, 0)
        n_records = min(int(n_records_expected), n_records)
    return EdfHeader(
        channels=channels,
        annotations=annotations,
        discontinuous=discontinuous,
        header_bytes=header_bytes,
        n_records=n_records,
        record_duration=record_duration,
        record_samples=record_samples,
        n_missing_records=n_missing_records,
    )


def _parse_start_time(annotations: np.ndarray) -> float:
    """Get the time when a data record starts, in seconds, from its first annotation"""
    text = annotations[:32].tobytes().decode("latin-1")
    # the time always has a sign, and is followed by a control character
    match = re.match(r"[-+][0-9][-+.0-9]*", text)
    try:
        return float(match[0])
    except (TypeError, ValueError):
        raise ValueError(DAMAGED) from None


def _contain_text(annotations: np.ndarray) -> bool:
    """Check for annotations that contain text

    Byte 20 comes before and after the text of each annotation, and the last one is
    followed by 0. The annotation for a record's start time doesn't have any text.

    :param annotations: bytes from one group of annotations, with one row per data record
    """
    following = annotations[:, 1:]
    is_text = (annotations[:, :-1] == 20) & (following != 20) & (following != 0)
    return bool(np.any(is_text))


def read_edf_recording(
    filename: str,
    eeg_channel: int,
    emg_channel: int,
    on_progress: Callable[[float], object] = lambda _: None,
) -> EdfRecording:
    """Read two signals from an EDF file

    :param filename: filename
    :param eeg_channel: position of the EEG in the header's list of channels
    :param emg_channel: position of the EMG in the header's list of channels
    :param on_progress: called with the proportion that's done
    :return: signals, and other information about them
    """
    header = read_edf_header(filename)
    channels = [header.channels[eeg_channel], header.channels[emg_channel]]
    for channel in channels:
        if not math.isfinite(channel.baseline) or channel.gain == 0:
            raise ValueError(
                f'The "{channel.label}" channel has an invalid range of values'
            )
    if header.discontinuous and not header.annotations:
        raise ValueError(
            "This recording might have gaps, but it doesn't say where they are"
        )
    if header.n_records == 0:
        raise ValueError("The recording is empty")

    # the operating system only reads the parts that we use
    records = np.memmap(
        filename,
        dtype="<i2",
        mode="r",
        offset=header.header_bytes,
        shape=(header.n_records, header.record_samples),
    )
    signals = [
        np.empty(header.n_records * channel.samples_per_record, dtype=np.float32)
        for channel in channels
    ]
    has_annotations = False
    first_time = 0.0
    chunk_records = max(CHUNK_SIZE // (header.record_samples * 2), 1)
    for first in range(0, header.n_records, chunk_records):
        chunk = records[first : first + chunk_records]
        groups = [
            np.ascontiguousarray(chunk[:, group]).view(np.uint8)
            for group in header.annotations
        ]
        if header.discontinuous:
            for i, annotations in enumerate(groups[0], start=first):
                time = _parse_start_time(annotations)
                if i == 0:
                    first_time = time
                elapsed = i * header.record_duration
                if abs(time - first_time - elapsed) > MAX_TIME_ERROR:
                    raise ValueError(
                        "This recording has gaps in it, which aren't supported. "
                        f"The first one is {elapsed / 3600:.2f} hours after the start."
                    )
        has_annotations = has_annotations or any(map(_contain_text, groups))

        for channel, signal in zip(channels, signals, strict=True):
            size = channel.samples_per_record
            stored = chunk[:, channel.offset : channel.offset + size]
            signal[first * size : (first + len(chunk)) * size] = (
                channel.gain * stored.astype(np.float64) + channel.baseline
            ).ravel()
        on_progress((first + len(chunk)) / header.n_records)

    warnings = []
    if header.n_missing_records > 0:
        missing = header.n_missing_records * header.record_duration / 3600
        warnings.append(
            f"The recording is incomplete. The last {missing:.2f} hours are missing from "
            "the file."
        )
    return EdfRecording(
        eeg=signals[0],
        emg=signals[1],
        eeg_sampling_rate=channels[0].sampling_rate,
        emg_sampling_rate=channels[1].sampling_rate,
        has_annotations=has_annotations,
        warnings=warnings,
    )
