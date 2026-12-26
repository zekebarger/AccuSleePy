"""Tests for reading EDF files. These are similar to web/tests/unit/edf.test.ts."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

import accusleepy.edf
from accusleepy.edf import is_edf, read_edf_header, read_edf_recording
from accusleepy.recording_reader import identify_file

N_RECORDS = 50


@dataclass
class Channel:
    """One channel in a file. By default, physical values are 1/10 of the stored values."""

    label: str
    values: np.ndarray  # stored values, with one row per data record
    unit: str = "uV"
    physical_min: float | str = -3276.8
    physical_max: float | str = 3276.7


TEMPERATURE = Channel("Temp", np.full((N_RECORDS, 1), 370), unit="degC")
EEG = Channel("EEG Fpz-Cz", np.arange(N_RECORDS * 200).reshape(-1, 200) - 5000, "µV")
EMG = Channel("EMG", -np.arange(N_RECORDS * 100).reshape(-1, 100))
CHANNELS = [TEMPERATURE, EEG, EMG]


@pytest.fixture
def make_edf(tmp_path):
    """Create an EDF file, and get its filename"""

    def make(
        channels=CHANNELS,
        n_records=N_RECORDS,
        kind="",
        record_duration=1,
        n_records_expected=None,
        get_start_time=None,
        annotations=None,
        n_bytes=None,
    ):
        if kind.startswith("EDF+"):
            # put this first, to check that the positions of other channels are correct
            rows = np.zeros((n_records, 64), dtype=np.uint8)
            for i, row in enumerate(rows):
                time = get_start_time(i) if get_start_time else i * record_duration
                contents = f"+{time}\x14\x14\0"
                if annotations and i in annotations:
                    contents += (
                        f"+{time}\x15{record_duration}\x14{annotations[i]}\x14\0"
                    )
                row[: len(contents)] = list(contents.encode())
            channels = [Channel("EDF Annotations", rows.view("<i2")), *channels]

        def fields(get, width):
            return "".join(str(get(channel)).ljust(width) for channel in channels)

        if n_records_expected is None:
            n_records_expected = n_records
        header = (
            "0".ljust(8)
            + "X X X X".ljust(80)
            + "Startdate X X X X".ljust(80)
            + "01.01.2600.00.00"
            + str(256 * (len(channels) + 1)).ljust(8)
            + kind.ljust(44)
            + str(n_records_expected).ljust(8)
            + str(record_duration).ljust(8)
            + str(len(channels)).ljust(4)
            + fields(lambda c: c.label, 16)
            + fields(lambda _: "", 80)
            + fields(lambda c: c.unit, 8)
            + fields(lambda c: c.physical_min, 8)
            + fields(lambda c: c.physical_max, 8)
            + fields(lambda _: -32768, 8)
            + fields(lambda _: 32767, 8)
            + fields(lambda _: "", 80)
            + fields(lambda c: c.values.shape[1], 8)
            + fields(lambda _: "", 32)
        ).encode("latin-1")
        data = np.zeros((n_records, 0), dtype="<i2")
        if channels:
            data = np.hstack([c.values[:n_records].astype("<i2") for c in channels])
        path = tmp_path / "recording.edf"
        path.write_bytes((header + data.tobytes())[:n_bytes])
        return str(path)

    return make


def test_header(make_edf):
    """Channels should be described, without the one for annotations"""
    header = read_edf_header(make_edf(kind="EDF+C", record_duration=0.5))
    assert [(c.label, c.sampling_rate, c.unit) for c in header.channels] == [
        ("Temp", 2, "degC"),
        ("EEG Fpz-Cz", 400, "µV"),
        ("EMG", 200, "uV"),
    ]
    assert header.n_records == N_RECORDS


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"n_bytes": 0}, "isn't an EDF file"),
        ({"n_bytes": 300}, "damaged or incomplete"),
        ({"record_duration": 0}, "damaged or incomplete"),
        ({"record_duration": "abc"}, "damaged or incomplete"),
        ({"channels": [], "kind": "EDF+C"}, "doesn't contain any signals"),
    ],
)
def test_invalid_header(make_edf, options, message):
    """Problems with files should be explained"""
    with pytest.raises(ValueError, match=message):
        read_edf_header(make_edf(**options))


def test_is_edf(tmp_path):
    """Files should be recognized by their contents"""
    path = tmp_path / "recording.edf"
    path.write_text("eeg,emg\n1,2\n")
    assert not is_edf(str(path))


@pytest.mark.parametrize("kind", ["", "EDF+C", "EDF+D"])
@pytest.mark.parametrize("chunk_size", [1, 3000, 2**23])
def test_read_recording(make_edf, monkeypatch, kind, chunk_size):
    """Channels can have different sampling rates, and are read in several pieces"""
    monkeypatch.setattr(accusleepy.edf, "CHUNK_SIZE", chunk_size)
    recording = read_edf_recording(make_edf(kind=kind), 1, 2)
    assert (recording.eeg_sampling_rate, recording.emg_sampling_rate) == (200, 100)
    np.testing.assert_allclose(recording.eeg, EEG.values.ravel() / 10, atol=1e-3)
    np.testing.assert_allclose(recording.emg, EMG.values.ravel() / 10, atol=1e-3)
    assert recording.eeg.dtype == np.float32
    assert not recording.has_annotations
    assert recording.warnings == []


def test_decimal_commas(make_edf):
    """Some programs use the local decimal separator"""
    channel = Channel("EEG", EEG.values, "uV", "-3276,8", "3276,7")
    recording = read_edf_recording(make_edf([channel]), 0, 0)
    np.testing.assert_allclose(recording.eeg, EEG.values.ravel() / 10, atol=1e-3)


def test_unknown_number_of_records(make_edf):
    """The number is -1 if the recording didn't end normally"""
    recording = read_edf_recording(make_edf(n_records_expected=-1), 1, 2)
    assert recording.eeg.size == EEG.values.size
    assert recording.warnings == []


def test_missing_records(make_edf):
    """Missing records should cause a warning, and incomplete ones should be ignored"""
    path = make_edf(record_duration=360, n_bytes=-10)
    recording = read_edf_recording(path, 1, 2)
    assert recording.eeg.size == EEG.values.size - 200
    assert len(recording.warnings) == 1
    assert "last 0.10 hours are missing" in recording.warnings[0]


def test_gaps(make_edf):
    """Small errors in start times are fine, but gaps aren't"""
    options = {"kind": "EDF+D", "record_duration": 360}
    path = make_edf(**options, get_start_time=lambda i: 100 + i * 360 + (i % 2) / 10)
    assert read_edf_recording(path, 1, 2).eeg.size == EEG.values.size
    path = make_edf(**options, get_start_time=lambda i: i * 360 + (i >= 20) * 60)
    with pytest.raises(ValueError, match=r"first one is 2\.00 hours after the start"):
        read_edf_recording(path, 1, 2)


@pytest.mark.parametrize("kind", ["EDF+C", "EDF+D"])
def test_annotations(make_edf, kind):
    """Annotations can't be imported, but we need to know if there are any"""
    path = make_edf(kind=kind, annotations={30: "Sleep stage W"})
    recording = read_edf_recording(path, 1, 2)
    assert recording.has_annotations
    np.testing.assert_allclose(recording.eeg, EEG.values.ravel() / 10, atol=1e-3)


def test_unusable_signals(make_edf):
    """Problems with signals should be explained"""
    flat = Channel("EEG", EEG.values, "uV", 0, 0)
    with pytest.raises(ValueError, match="invalid range of values"):
        read_edf_recording(make_edf([flat]), 0, 0)
    with pytest.raises(ValueError, match="empty"):
        read_edf_recording(make_edf(n_records=0), 1, 2)


def test_identify(make_edf):
    """The window finds out how long a recording is without reading its signals"""
    path = Path(make_edf())
    summary = identify_file(path)
    assert [channel.label for channel in summary.edf.channels] == [
        "Temp",
        "EEG Fpz-Cz",
        "EMG",
    ]
    assert summary.edf.n_records == N_RECORDS
    assert summary.n_samples is summary.problem is None
    # the extension can be wrong
    assert identify_file(path.rename(path.with_suffix(".csv"))) == summary
    message = "damaged or incomplete"
    assert message in identify_file(Path(make_edf(n_bytes=300))).problem
