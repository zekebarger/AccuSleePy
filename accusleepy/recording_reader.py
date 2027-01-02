"""Read recordings, label files, and calibration files for the native window

The hosted web app has its own version of this (web/src/readers), since files stay outside of
Python there. Both should accept the same files, and describe problems in the same way.
"""

import os
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import accusleepy.constants as c
from accusleepy.edf import EdfHeader, is_edf, read_edf_header, read_edf_recording

RECORDING_EXTENSIONS = (".csv", ".parquet", ".edf")
SIGNAL_COLUMNS = (c.EEG_COL, c.EMG_COL)
# number of rows to process at once
CHUNK_ROWS = 2**20
DAMAGED_PARQUET = "This Parquet file can't be read. It might be damaged or incomplete."

ProgressHandler = Callable[[float], object]


@dataclass
class RecordingData:
    """The contents of a recording, in single precision"""

    eeg: np.ndarray
    emg: np.ndarray
    # EEG and EMG sampling rates in Hz, or None if the file doesn't say
    sampling_rates: tuple[float, float] | None = None
    # whether the file contains annotations, which might include labels. We can't import them.
    has_annotations: bool = False
    # problems that didn't prevent the file from being read
    warnings: list[str] = field(default_factory=list)


@dataclass
class RecordingSummary:
    """What we can find out about a recording without reading its signals"""

    edf: EdfHeader | None = None  # None if it isn't an EDF file
    # samples in each signal. None if it's an EDF file, or if we'd have to read all of it.
    n_samples: int | None = None
    problem: str | None = None  # why it can't be used, if we already know


def _find_column(names: list[str], name: str) -> int:
    """Find a column, or explain what's wrong with the file"""
    if name in names:
        return names.index(name)
    if any(";" in n or "\t" in n for n in names):
        raise ValueError("The columns in this file must be separated by commas")
    found = ", ".join(f'"{n}"' for n in names[:10])
    message = f'There is no "{name}" column in this file. It contains: {found}'
    if any(n.lower() == name for n in names):
        message += ". Column names must be lowercase."
    raise ValueError(message)


def _to_numbers(values: pd.Series) -> np.ndarray:
    """Convert part of a column to numbers. Anything that isn't a number becomes NaN."""
    if pd.api.types.is_bool_dtype(values):
        return np.full(len(values), np.nan)
    return pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)


def _read_csv_header(path: Path) -> list[str]:
    """Get the names of the columns in a CSV file"""
    try:
        names = pd.read_csv(path, nrows=0, encoding_errors="replace").columns
    except pd.errors.EmptyDataError:
        raise ValueError("The file is empty") from None
    return [name.strip() for name in names]


def _csv_chunks(
    path: Path, columns: list[int], on_progress: ProgressHandler
) -> Iterator[list[np.ndarray]]:
    """Read columns from a CSV file, some rows at a time

    :param path: location of the file
    :param columns: positions of the columns to read
    :param on_progress: called with the proportion that's done
    :return: iterator over consecutive groups of values from each column
    """
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        try:
            # without index_col, rows with extra values would shift all of the columns
            for chunk in pd.read_csv(
                f,
                usecols=columns,
                index_col=False,
                chunksize=CHUNK_ROWS,
                encoding_errors="replace",
            ):
                # these are always in the same order as in the file
                order = np.argsort(np.argsort(columns))
                yield [_to_numbers(chunk.iloc[:, i]) for i in order]
                on_progress(f.tell() / size)
        except pd.errors.ParserError as error:
            raise ValueError(f"This CSV file can't be read: {error}") from error


def _read_csv_recording(path: Path, on_progress: ProgressHandler) -> RecordingData:
    names = _read_csv_header(path)
    columns = [_find_column(names, name) for name in SIGNAL_COLUMNS]
    chunks = [
        [values.astype(np.float32) for values in chunk]
        for chunk in _csv_chunks(path, columns, on_progress)
    ]
    eeg, emg = (
        np.concatenate([chunk[i] for chunk in chunks] or [np.empty(0, np.float32)])
        for i in range(2)
    )
    return RecordingData(eeg, emg)


def _is_number(column_type: pa.DataType) -> bool:
    return (
        pa.types.is_integer(column_type)
        or pa.types.is_floating(column_type)
        or pa.types.is_decimal(column_type)
    )


def _is_parquet(path: Path) -> bool:
    """Check the contents of a file, since it might have the wrong extension"""
    with open(path, "rb") as f:
        return f.read(4) == b"PAR1"


def _read_parquet_recording(path: Path, on_progress: ProgressHandler) -> RecordingData:
    with open(path, "rb") as f:
        try:
            file = pq.ParquetFile(f)
            names = file.schema_arrow.names
            for name in SIGNAL_COLUMNS:
                _find_column(names, name)
            n_rows = file.metadata.num_rows
            # anything that isn't a number stays as NaN
            signals = {
                name: np.full(n_rows, np.nan, np.float32) for name in SIGNAL_COLUMNS
            }
            start = 0
            for batch in file.iter_batches(CHUNK_ROWS, columns=list(SIGNAL_COLUMNS)):
                stop = start + batch.num_rows
                for name, signal in signals.items():
                    values = batch.column(name)
                    if _is_number(values.type):
                        signal[start:stop] = values.cast(pa.float32(), safe=False)
                start = stop
                on_progress(stop / n_rows)
        # pyarrow also uses OSError for damaged files
        except (pa.ArrowException, OSError) as error:
            raise ValueError(DAMAGED_PARQUET) from error
    return RecordingData(*signals.values())


def _read_edf(
    path: Path, channels: tuple[int, int] | None, on_progress: ProgressHandler
) -> RecordingData:
    if channels is None:
        raise ValueError("Choose the EEG and EMG channels")
    recording = read_edf_recording(str(path), *channels, on_progress)
    return RecordingData(
        recording.eeg,
        recording.emg,
        (recording.eeg_sampling_rate, recording.emg_sampling_rate),
        recording.has_annotations,
        recording.warnings,
    )


def _check_for_missing_values(signal: np.ndarray, name: str) -> None:
    n_missing = 0
    first = 0
    for start in range(0, signal.size, CHUNK_ROWS):
        missing = np.flatnonzero(~np.isfinite(signal[start : start + CHUNK_ROWS]))
        if missing.size > 0 and n_missing == 0:
            first = start + missing[0]
        n_missing += missing.size
    if n_missing > 0:
        raise ValueError(
            f"The {name} has {n_missing:,} missing or invalid "
            f"value{'' if n_missing == 1 else 's'}. The first is sample {first + 1:,}."
        )


def read_recording(
    path: Path,
    channels: tuple[int, int] | None = None,
    on_progress: ProgressHandler = lambda _: None,
) -> RecordingData:
    """Read the EEG and EMG from a CSV, Parquet, or EDF file

    Problems that the user can fix are raised as ValueErrors with an explanation.

    :param path: location of the file
    :param channels: positions of the EEG and EMG channels. Only used for EDF files.
    :param on_progress: called with the proportion that's done
    :return: signals, and other information about them
    """
    extension = path.suffix.lower()
    if extension not in RECORDING_EXTENSIONS:
        raise ValueError("The recording must be a .csv, .parquet, or .edf file")
    # check the contents instead of the name, in case the file has the wrong extension
    if extension == ".edf" or is_edf(str(path)):
        recording = _read_edf(path, channels, on_progress)
    else:
        read = _read_parquet_recording if _is_parquet(path) else _read_csv_recording
        recording = read(path, on_progress)
    if recording.eeg.size == 0:
        raise ValueError("The recording is empty")
    _check_for_missing_values(recording.eeg, "EEG")
    _check_for_missing_values(recording.emg, "EMG")
    return recording


def _read_columns(path: Path, columns: list[int]) -> list[np.ndarray]:
    """Read all of the values in some of the columns of a CSV file"""
    chunks = list(_csv_chunks(path, columns, lambda _: None))
    return [
        np.concatenate([chunk[i] for chunk in chunks] or [np.empty(0)])
        for i in range(len(columns))
    ]


def read_calibration(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a calibration file, without validating the values

    :param path: location of the file
    :return: mean and standard deviation of each feature
    """
    names = _read_csv_header(path)
    columns = [_find_column(names, c.MIXTURE_MEAN_COL)]
    columns.append(_find_column(names, c.MIXTURE_SD_COL))
    means, sds = _read_columns(path, columns)
    return means, sds


def read_labels(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Read brain state labels and confidence scores from a CSV file, without validating them

    :param path: location of the file
    :return: labels, and confidence scores if there are any
    """
    names = _read_csv_header(path)
    columns = [_find_column(names, c.BRAIN_STATE_COL)]
    if c.CONFIDENCE_SCORE_COL in names:
        columns.append(names.index(c.CONFIDENCE_SCORE_COL))
    labels, *confidence = _read_columns(path, columns)
    return labels, confidence[0] if confidence else None


def has_only_labels(path: Path) -> bool:
    """Check whether replacing a label file would only change labels and confidence scores

    Otherwise, saving labels to it would delete its other columns.
    """
    names = set(_read_csv_header(path))
    return c.BRAIN_STATE_COL in names and names <= {
        c.BRAIN_STATE_COL,
        c.CONFIDENCE_SCORE_COL,
    }


def _has_column(names: list[str], columns: tuple[str, ...]) -> bool:
    """Look for columns, even if they'll cause an error later because of how they're formatted"""
    found = {
        part
        for name in names
        for part in re.split(r"[;\t]", name.lower().replace('"', ""))
    }
    return not found.isdisjoint(columns)


def _check_columns(names: list[str]) -> str | None:
    """Describe a problem with the columns in a recording, if there is one"""
    try:
        for name in SIGNAL_COLUMNS:
            _find_column(names, name)
    except ValueError as error:
        return str(error)
    return None


def identify_file(
    path: Path,
) -> RecordingSummary | Literal["labels", "calibration"] | None:
    """Find out what a file is from its contents, since names aren't reliable

    The hosted web app's version of this is in web/src/checking.ts.

    :param path: location of the file
    :return: information about a recording, "labels", "calibration", or None if it's something
        else
    """
    # only files with these extensions can be recordings, and the others are CSV files
    if path.suffix.lower() not in RECORDING_EXTENSIONS:
        return None
    if is_edf(str(path)):
        try:
            return RecordingSummary(edf=read_edf_header(str(path)))
        except ValueError as error:
            return RecordingSummary(problem=str(error))
    if _is_parquet(path):
        try:
            with pq.ParquetFile(path) as file:
                names = file.schema_arrow.names
                n_samples = file.metadata.num_rows
        except (pa.ArrowException, OSError):
            return RecordingSummary(problem=DAMAGED_PARQUET)
        if not _has_column(names, SIGNAL_COLUMNS):
            return None
        return RecordingSummary(n_samples=n_samples, problem=_check_columns(names))
    try:
        names = _read_csv_header(path)
    except ValueError:
        # it's empty, or it isn't really a CSV file
        return None
    if _has_column(names, SIGNAL_COLUMNS):
        return RecordingSummary(problem=_check_columns(names))
    if _has_column(names, (c.BRAIN_STATE_COL,)):
        return "labels"
    return "calibration" if _has_column(names, (c.MIXTURE_MEAN_COL,)) else None
