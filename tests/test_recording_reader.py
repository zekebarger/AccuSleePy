"""Tests for reading recordings and labels. The hosted app's versions are in web/tests/unit."""

from decimal import Decimal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import accusleepy.recording_reader
from accusleepy.recording_reader import (
    RecordingSummary,
    identify_file,
    read_calibration,
    read_labels,
    read_recording,
)

EEG = [1.5, -2, 3e-2, 4]
EMG = [5, 6, 7, 8.25]


@pytest.fixture
def write(tmp_path):
    """Create a file, and get its location"""

    def write(contents, name="recording.csv"):
        path = tmp_path / name
        if isinstance(contents, str):
            contents = contents.encode()
        path.write_bytes(contents)
        return path

    return write


@pytest.fixture
def write_parquet(tmp_path):
    def write(columns, name="recording.parquet"):
        path = tmp_path / name
        pq.write_table(pa.table(columns), path)
        return path

    return write


def check_signals(recording, eeg=EEG, emg=EMG):
    assert recording.eeg.dtype == recording.emg.dtype == np.float32
    np.testing.assert_array_equal(recording.eeg, np.float32(eeg))
    np.testing.assert_array_equal(recording.emg, np.float32(emg))


@pytest.mark.parametrize(
    "contents",
    [
        "eeg,emg\n1.5,5\n-2,6\n0.03,7\n4,8.25\n",
        # in another order, with other columns
        "time,emg,name,eeg\n0,5,a,1.5\n1,6,b,-2\n2,7,,3e-2\n3,8.25,d,4",
        "\ufeffeeg,emg\r\n1.5,5\r\n-2,6\r\n\r\n0.03,7\r\n4,8.25\r\n",
        '"eeg", emg\n"1.5",5\n-2,6\n0.03,7\n4,8.25\n',
        # extra values at the ends of rows
        "eeg,emg\n1.5,5,\n-2,6,\n0.03,7,\n4,8.25,\n",
    ],
)
@pytest.mark.parametrize("chunk_rows", [3, 1000])
def test_csv(write, monkeypatch, contents, chunk_rows):
    monkeypatch.setattr(accusleepy.recording_reader, "CHUNK_ROWS", chunk_rows)
    check_signals(read_recording(write(contents)))


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int16, np.int64])
def test_parquet(write_parquet, monkeypatch, dtype):
    monkeypatch.setattr(accusleepy.recording_reader, "CHUNK_ROWS", 3)
    eeg, emg = np.array(EEG, dtype), np.array(EMG, dtype)
    path = write_parquet({"emg": emg, "name": list("abcd"), "eeg": eeg})
    check_signals(read_recording(path), eeg, emg)


def test_parquet_decimals(write_parquet):
    columns = {
        name: [Decimal(str(value)) for value in values]
        for name, values in (("eeg", EEG), ("emg", EMG))
    }
    check_signals(read_recording(write_parquet(columns)))


def test_wrong_extension(write_parquet):
    """The contents of a file matter more than its name"""
    path = write_parquet({"eeg": EEG, "emg": EMG}, name="recording.csv")
    check_signals(read_recording(path))


def test_progress(write):
    updates = []
    read_recording(write("eeg,emg\n1,2\n"), on_progress=updates.append)
    assert updates == [1]


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        ("", "The file is empty"),
        ("eeg,emg\n", "The recording is empty"),
        ("eeg;emg\n1;2\n", "must be separated by commas"),
        ("EEG,emg\n1,2\n", 'no "eeg" column.*"EEG", "emg". Column names must be low'),
        (
            "time,eeg\n1,2\n",
            'no "emg" column in this file. It contains: "time", "eeg"$',
        ),
        ("eeg,emg\n1,2\n3,\n", "EMG has 1 missing or invalid value. .* is sample 2."),
        (
            "eeg,emg\n1,2\nabc,2\ninf,3\n",
            "EEG has 2 missing or invalid values. .* is sample 2.",
        ),
        ("eeg,emg\n1,True\n", "EMG has 1 missing or invalid value"),
        (b"PAR1 this is damaged PAR1", "might be damaged or incomplete"),
    ],
)
def test_errors(write, contents, message):
    with pytest.raises(ValueError, match=message):
        read_recording(write(contents))


def test_parquet_errors(write_parquet):
    with pytest.raises(ValueError, match="EEG has 4 missing or invalid values"):
        read_recording(write_parquet({"eeg": list("1234"), "emg": EMG}))
    with pytest.raises(ValueError, match=r"EMG has 1 missing .* is sample 3\."):
        read_recording(write_parquet({"eeg": EEG, "emg": [1, 2, None, 4]}))
    with pytest.raises(ValueError, match='no "emg" column'):
        read_recording(write_parquet({"eeg": EEG}))


def test_other_files(write):
    with pytest.raises(ValueError, match=r"must be a \.csv, \.parquet, or \.edf file"):
        read_recording(write("eeg,emg\n1,2\n", name="recording.txt"))
    with pytest.raises(ValueError, match="isn't an EDF file"):
        read_recording(write("eeg,emg\n1,2\n", name="recording.edf"), (0, 1))


def test_labels(write):
    labels, confidence = read_labels(write("brain_state\n1\n-1\n"))
    np.testing.assert_array_equal(labels, [1, -1])
    assert confidence is None

    contents = "confidence_score,brain_state\n0.5,1\n,abc\n"
    labels, confidence = read_labels(write(contents))
    np.testing.assert_array_equal(labels, [1, np.nan])
    np.testing.assert_array_equal(confidence, [0.5, np.nan])

    with pytest.raises(ValueError, match='no "brain_state" column'):
        read_labels(write("labels\n1\n"))


def test_calibration(write):
    """The columns can be in any order"""
    path = write("mixture_sd,other,mixture_mean\n0.5,a,1\n,b,-2e3\n")
    means, sds = read_calibration(path)
    np.testing.assert_array_equal(means, [1, -2000])
    np.testing.assert_array_equal(sds, [0.5, np.nan])


def test_same_as_load_recording(write):
    """Signals should match the ones from load_recording()"""
    from accusleepy.fileio import load_recording

    rng = np.random.default_rng(0)
    signals = pd.DataFrame(rng.normal(size=(5000, 2)) * 100, columns=["eeg", "emg"])
    path = write(signals.to_csv(index=False))
    recording = read_recording(path)
    check_signals(recording, *load_recording(str(path)))


# these are the same cases as in web/tests/unit/matching.test.ts
def test_identify_recordings(write, write_parquet):
    assert identify_file(write("time,eeg,emg\n0,1,2\n")) == RecordingSummary()
    path = write_parquet({"eeg": EEG, "emg": EMG})
    assert identify_file(path) == RecordingSummary(n_samples=4)
    # the extension can be wrong
    assert identify_file(path.rename(path.with_name("a.CSV"))).n_samples == 4


@pytest.mark.parametrize(
    "contents", ["brain_state\n1\n", "brain_state,confidence_score\r\n1,1"]
)
def test_identify_labels(write, contents):
    assert identify_file(write(contents)) == "labels"


def test_identify_calibration(write):
    assert identify_file(write("mixture_mean,mixture_sd\n1,2\n")) == "calibration"


@pytest.mark.parametrize(
    ("name", "contents"),
    [
        ("empty.csv", ""),
        ("notes.txt", "brain_state\n1\n"),
        # macOS creates these on some external drives
        ("._recording.edf", "\0\x05\x16\x07\0\x02\0\0Mac OS X"),
        ("._recording.csv", b"\0\x05\x16\x07\0\x02\0\0Mac OS X\xff\xfe\n\0\n"),
    ],
)
def test_identify_other_files(write, name, contents):
    assert identify_file(write(contents, name)) is None


@pytest.mark.parametrize(
    ("name", "contents", "message"),
    [
        ("a.csv", "EEG,EMG\n1,2\n", "must be lowercase"),
        ("a.csv", '"eeg";"emg"\n1;2\n', "separated by commas"),
        ("a.csv", "eeg,other\n1,2\n", 'no "emg" column'),
        ("a.parquet", "PAR1 but not really", "damaged or incomplete"),
        ("a.edf", "0       but not really", "damaged or incomplete"),
    ],
)
def test_identify_unusable_recordings(write, name, contents, message):
    assert message in identify_file(write(contents, name)).problem


def test_identify_large_csv(write, monkeypatch):
    """Only the beginning of the file should be read"""

    def fail(*_):
        raise AssertionError

    monkeypatch.setattr(accusleepy.recording_reader, "_csv_chunks", fail)
    assert identify_file(write("eeg,emg\n" + "1,2\n" * 10)) == RecordingSummary()
