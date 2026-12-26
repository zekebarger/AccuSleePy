"""Tests for the window's server, without showing a window

These act like the page (see web/src/local). check.py tests both of them together.
"""

import http.client
import json
import struct
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import accusleepy.window.server
from accusleepy.brain_state_set import BrainState, BrainStateSet
from accusleepy.classification import score_recording
from accusleepy.constants import UNDEFINED_LABEL
from accusleepy.fileio import EMGFilter
from accusleepy.model_file import write_model_file
from accusleepy.models import load_model
from accusleepy.preprocessing import array_reader
from accusleepy.session import RecordingSession
from accusleepy.training import create_initial_parameters
from accusleepy.window.files import Storage, write_file
from accusleepy.window.server import Server

SAMPLING_RATE = 128
EPOCH_LENGTH = 4
N_EPOCHS = 30
CONFIG = {
    "brain_states": [
        {"name": "REM", "digit": 1, "is_scored": True, "frequency": 0.4},
        {"name": "Wake", "digit": 2, "is_scored": True, "frequency": 0.6},
    ],
    "emg_filter": {"order": 8, "bp_lower": 20, "bp_upper": 50},
    "epochs_to_show": 5,
}
DTYPES = {
    "labels": np.int8,
    "confidence": np.float64,
    "means": np.float64,
    "sds": np.float64,
}
BRAIN_STATE_SET = BrainStateSet(
    [BrainState(**state) for state in CONFIG["brain_states"]], UNDEFINED_LABEL
)
# enough of each one for calibration
LABELS = [1, 2] * (N_EPOCHS // 2)


class FakeDialogs:
    """Answers the file dialogs"""

    def __init__(self):
        self.files: list[Path] = []
        self.save_location: Path | None = None
        self.calls = []

    def choose_files(self, *args):
        self.calls.append(args)
        return self.files

    def choose_save_location(self, *args):
        self.calls.append(args)
        return self.save_location


class Client:
    """Sends requests like the page does"""

    def __init__(self, server):
        self.server = server

    def request(self, method, path, body=None, **headers):
        headers = {
            "Host": self.server.host,
            "Cookie": f"accusleepy_token={self.server.token}",
            "Origin": self.server.origin,
            **headers,
        }
        connection = http.client.HTTPConnection(
            "127.0.0.1", self.server.server_port, timeout=30
        )
        connection.request(
            method, path, body, {k: v for k, v in headers.items() if v is not None}
        )
        response = connection.getresponse()
        return response, response.read()

    def call(self, name, value=None):
        """Ask for something, and get the status and result"""
        response, contents = self.request("POST", f"/api/{name}", json.dumps(value))
        return response.status, json.loads(contents)

    def choose(self, path):
        self.server.dialogs.files = [path]
        _, files = self.call(
            "choose-files", {"extensions": [".csv"], "multiple": False}
        )
        return files[0]["id"]

    def open(self, recording, labels=None, **options):
        """Open a recording, and get the messages about it and its arrays"""
        request = {
            "recording": self.choose(recording),
            "labels": self.choose(labels) if labels else None,
            "samplingRate": SAMPLING_RATE,
            "channels": None,
            "epochLength": EPOCH_LENGTH,
            "config": CONFIG,
            "blockSize": 1000,
            **options,
        }
        return self.get_messages("open", request)

    def get_messages(self, name, request):
        """Ask for something that can take a while, and get the messages and arrays"""
        _, contents = self.request("POST", f"/api/{name}", json.dumps(request))
        messages = []
        arrays = {}
        while contents:
            (size,) = struct.unpack("<I", contents[:4])
            message = json.loads(contents[4 : 4 + size])
            end = 4 + size + message["bytes"]
            if message["type"] == "array":
                dtype = DTYPES.get(message["name"], np.float32)
                values = np.frombuffer(contents[4 + size : end], dtype)
                arrays.setdefault(message["name"], []).append(values)
            messages.append(message)
            contents = contents[end:]
        return messages, arrays

    def run_task(self, name, value):
        """Do a task, and get its output or its error message"""
        messages, arrays = self.get_messages(f"task/{name}", value)
        if messages[-1]["type"] == "error":
            return messages[-1]["message"]
        assert messages[-1]["type"] == "done"
        return messages[-1]["output"] | {k: v[0] for k, v in arrays.items()}


@pytest.fixture
def server(tmp_path):
    import threading

    page = tmp_path / "page"
    (page / "sample").mkdir(parents=True)
    (page / "index.html").write_text(
        "<html><head><title>é</title></head></html>", "utf-8"
    )
    (page / "script.js").write_text("1")
    (page / "sample" / "sample.parquet").write_text("abc")
    (page / "sample" / "sample_labels.csv").write_text("abc")
    (tmp_path / "secret.txt").write_text("secret")
    server = Server(page, FakeDialogs(), Storage(tmp_path / "storage.json"))
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def client(server):
    return Client(server)


@pytest.fixture
def signals():
    n_samples = SAMPLING_RATE * EPOCH_LENGTH * N_EPOCHS
    return np.random.default_rng(0).normal(size=(2, n_samples)).astype(np.float32)


@pytest.fixture
def recording(tmp_path, signals):
    path = tmp_path / "recording.parquet"
    pd.DataFrame({"eeg": signals[0], "emg": signals[1]}).to_parquet(path)
    return path


def write_model(path, **parameters):
    """Create a model that hasn't been trained"""
    initial = create_initial_parameters(2, np.random.default_rng(0))
    write_model_file(
        str(path),
        initial | parameters,
        temperature=1.5,
        n_training_steps=1,
        epoch_length=EPOCH_LENGTH,
        epochs_per_img=9,
        model_type="default",
        brain_state_set=BRAIN_STATE_SET,
    )
    return path


@pytest.fixture
def model(tmp_path):
    return write_model(tmp_path / "model.pth")


def test_page(client):
    response, contents = client.request("GET", "/")
    assert response.status == 200
    assert "<head><script>window.accusleepyItems = {}</script>" in contents.decode()
    response, _ = client.request("GET", "/script.js")
    assert response.getheader("Content-Type") == "text/javascript"


def test_token(client, server):
    """The first request has the token in its address, and gets a cookie"""
    response, _ = client.request(
        "GET", server.url.removeprefix(server.origin), Cookie=None
    )
    assert response.status == 303
    assert server.token in response.getheader("Set-Cookie")


@pytest.mark.parametrize(
    "headers",
    [
        {"Cookie": None},
        {"Cookie": "accusleepy_token=abc"},
        {"Host": "example.com"},
    ],
)
def test_refuse_requests(client, headers):
    for method, path in (("GET", "/"), ("GET", "/script.js"), ("POST", "/api/sample")):
        response, _ = client.request(method, path, "null", **headers)
        assert response.status == 403


@pytest.mark.parametrize("origin", [None, "https://example.com"])
def test_refuse_other_sites(client, server, origin):
    body = json.dumps({"key": "a", "value": "b"})
    response, _ = client.request("POST", "/api/store", body, Origin=origin)
    assert response.status == 403
    assert server.storage.read() == {}


@pytest.mark.parametrize(
    "path", ["/../secret.txt", "/%2e%2e/secret.txt", "/abc", "/sample"]
)
def test_missing_files(client, path):
    response, _ = client.request("GET", path)
    assert response.status == 404


def test_storage(client, server):
    client.call("store", {"key": "a", "value": "</script>é"})
    client.call("store", {"key": "b", "value": "1"})
    client.call("store", {"key": "b", "value": None})
    assert Storage(server.storage.path).read() == {"a": "</script>é"}
    # this shouldn't end the script early
    _, contents = client.request("GET", "/")
    assert contents.decode().count("</script>") == 1


@pytest.mark.parametrize("contents", ["", "{", "[]"])
def test_damaged_storage(tmp_path, contents):
    path = tmp_path / "storage.json"
    path.write_text(contents)
    storage = Storage(path)
    assert storage.read() == {}
    storage.set("a", "b")
    assert storage.read() == {"a": "b"}


def test_choose_files(client, server, recording):
    options = {"extensions": [".csv", ".edf"], "multiple": True}
    assert client.call("choose-files", options) == (200, [])
    server.dialogs.files = [recording]
    _, [file] = client.call("choose-files", options)
    assert file["name"] == recording.name
    assert file["size"] == recording.stat().st_size
    assert str(recording.parent) not in json.dumps(file)
    # the next dialog should start in the same folder
    client.call("choose-files", options)
    assert server.dialogs.calls[-1] == (str(recording.parent), [".csv", ".edf"], True)


def test_save(client, server, tmp_path):
    options = {"suggestedName": "../labels.csv"}
    assert client.call("choose-save-location", options) == (200, None)
    assert server.dialogs.calls[-1] == ("", "labels.csv")
    server.dialogs.save_location = tmp_path / "labels.csv"
    _, location = client.call("choose-save-location", options)
    assert location["name"] == "labels.csv"
    for contents in (b"abc", b"\x00\xff\r\n"):
        response, _ = client.request("POST", f"/api/save/{location['id']}", contents)
        assert response.status == 200
        assert (tmp_path / "labels.csv").read_bytes() == contents


def test_save_errors(client, server, tmp_path):
    folder = tmp_path / "folder"
    folder.mkdir()
    server.dialogs.save_location = folder / "labels.csv"
    _, location = client.call("choose-save-location", {"suggestedName": "labels.csv"})
    folder.rmdir()
    response, contents = client.request("POST", f"/api/save/{location['id']}", b"abc")
    assert response.status == 500
    assert json.loads(contents)["message"] == "No such file or directory"
    # only files that were chosen for saving can be changed
    file_id = client.choose(tmp_path / "secret.txt")
    response, _ = client.request("POST", f"/api/save/{file_id}", b"abc")
    assert response.status == 500
    assert (tmp_path / "secret.txt").read_text() == "secret"


def test_write_file(tmp_path):
    """Don't replace links or read-only files, or leave temporary files behind"""
    path = tmp_path / "file.txt"
    path.write_bytes(b"old")
    link = tmp_path / "link.txt"
    try:
        link.symlink_to(path)
    except OSError:
        pytest.skip("This computer doesn't allow links")
    write_file(link, b"new")
    assert link.is_symlink()
    assert path.read_bytes() == b"new"
    path.chmod(0o444)
    with pytest.raises(PermissionError, match=r"file\.txt can't be changed"):
        write_file(path, b"newer")
    assert path.read_bytes() == b"new"
    assert len(list(tmp_path.iterdir())) == 2


def test_open_link(client, monkeypatch):
    links = []
    monkeypatch.setattr(accusleepy.window.server.webbrowser, "open", links.append)
    for url in ("https://example.com", "file:///etc/passwd"):
        assert client.call("open-link", {"url": url})[0] == 200
    assert links == ["https://example.com"]


def test_channels(client, recording):
    assert client.call("channels", {"id": client.choose(recording)}) == (200, None)


def test_sample(client):
    _, sample = client.call("sample")
    assert sample["recording"]["name"] == "sample.parquet"
    assert sample["labels"]["lastModified"] == 0


def test_open(client, recording, signals):
    """The page should get the same results as RecordingSession"""
    messages, arrays = client.open(recording)
    eeg, emg = signals
    assert [block.size for block in arrays["eeg"]] == [1000] * 15 + [360]
    np.testing.assert_array_equal(np.concatenate(arrays["eeg"]), eeg)
    np.testing.assert_array_equal(np.concatenate(arrays["emg"]), emg)

    rates = (eeg.size, SAMPLING_RATE, emg.size, SAMPLING_RATE)
    filter_parameters = EMGFilter(**CONFIG["emg_filter"])
    session = RecordingSession(*rates, EPOCH_LENGTH, None, filter_parameters)
    spectrogram, ranges = session.make_spectrogram(array_reader(eeg))
    np.testing.assert_array_equal(arrays["spectrogram"][0], spectrogram.ravel())
    emg_power = session.make_emg_power(array_reader(emg))
    np.testing.assert_array_equal(arrays["emgPower"][0], emg_power)
    np.testing.assert_array_equal(arrays["labels"][0], [-1] * N_EPOCHS)
    assert "confidence" not in arrays

    result = messages[-1]["recording"]
    assert result["warnings"] == []
    assert result["eeg"]["length"] == eeg.size
    assert result["eeg"]["samplesPerEpoch"] == SAMPLING_RATE * EPOCH_LENGTH
    display = result["emg"]["display"]
    assert display["center"] == pytest.approx(emg.mean(), abs=1e-6)
    scaled = np.abs(emg - display["center"]) * display["scale"] * 2.2
    assert np.percentile(scaled, 98) == pytest.approx(1)
    assert (
        result["frequencyRanges"]["default"]["nFrequencies"] == ranges[0].n_frequencies
    )
    stages = [m["stage"] for m in messages if m["type"] == "progress"]
    assert list(dict.fromkeys(stages)) == ["read", "spectrogram", "emg"]
    assert set(result["timings"]) == {"read", "spectrogram", "emg"}


def test_open_with_labels(client, recording, tmp_path):
    """Labels can be one epoch too short"""
    labels = tmp_path / "labels.csv"
    columns = {"brain_state": [1] * (N_EPOCHS - 1), "confidence_score": 0.5}
    pd.DataFrame(columns).to_csv(labels, index=False)
    messages, arrays = client.open(recording, labels)
    np.testing.assert_array_equal(arrays["labels"][0], [1] * (N_EPOCHS - 1) + [-1])
    assert arrays["confidence"][0].size == N_EPOCHS
    assert len(messages[-1]["recording"]["warnings"]) == 1


def test_resample(client, recording, signals):
    """Epochs with fractional numbers of samples"""
    messages, arrays = client.open(recording, samplingRate=128.1)
    result = messages[-1]["recording"]
    n_epochs = arrays["labels"][0].size
    assert result["eeg"]["length"] == n_epochs * result["eeg"]["samplesPerEpoch"]
    eeg = np.concatenate(arrays["eeg"])
    assert eeg.size == result["eeg"]["length"]
    assert eeg[0] == signals[0][0]
    assert "resample" in result["timings"]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"samplingRate": 80}, "The EMG sampling rate must be higher than 100 Hz"),
        ({"epochLength": 60}, "The recording is too short"),
    ],
)
def test_open_errors(client, recording, options, message):
    messages, _ = client.open(recording, **options)
    assert messages[-1]["type"] == "error"
    assert messages[-1]["message"].startswith(message)


def test_open_file_errors(client, recording, tmp_path):
    """Mention which file has a problem"""
    messages, _ = client.open(recording, tmp_path / "secret.txt")
    assert messages[-1]["message"].startswith('Label file: There is no "brain_state"')
    empty = tmp_path / "empty.csv"
    empty.write_text("")
    messages, _ = client.open(empty)
    assert messages[-1]["message"] == "Recording: The file is empty"


def test_score(client, recording, signals, model, monkeypatch):
    """The labels should be the same as in the Qt app, even if they need several batches"""
    monkeypatch.setattr("accusleepy.classification.SCORING_BATCH_SIZE", 7)
    client.open(recording)
    opened = client.run_task("open-model", {"id": client.choose(model)})
    assert opened["info"] == {
        "epochLength": EPOCH_LENGTH,
        "epochsPerImage": 9,
        "type": "default",
        "brainStates": CONFIG["brain_states"],
    }
    calibration = client.run_task("create-calibration", LABELS)
    request = {
        "modelId": opened["id"],
        "calibration": {k: v.tolist() for k, v in calibration.items()},
        "labels": [-1] * N_EPOCHS,
        "onlyOverwriteUndefined": False,
        "minBoutLength": EPOCH_LENGTH,
    }
    output = client.run_task("score", request)

    expected_labels, expected_confidence = score_recording(
        load_model(str(model))[0],
        *signals,
        calibration["means"],
        calibration["sds"],
        SAMPLING_RATE,
        EPOCH_LENGTH,
        9,
        BRAIN_STATE_SET,
        EMGFilter(**CONFIG["emg_filter"]),
    )
    np.testing.assert_array_equal(output["labels"], expected_labels)
    np.testing.assert_allclose(output["confidence"], expected_confidence, atol=1e-3)

    request |= {"labels": [2] * 10 + [-1] * 20, "onlyOverwriteUndefined": True}
    labels = client.run_task("score", request)["labels"]
    np.testing.assert_array_equal(labels, [2] * 10 + list(expected_labels[10:]))


def test_calibration_file(client, recording, tmp_path):
    client.open(recording)
    calibration = client.run_task("create-calibration", LABELS)
    path = tmp_path / "calibration.csv"
    columns = {"mixture_mean": calibration["means"], "mixture_sd": calibration["sds"]}
    pd.DataFrame(columns).to_csv(path, index=False)
    opened = client.run_task("open-calibration", {"id": client.choose(path)})
    np.testing.assert_allclose(opened["means"], calibration["means"])
    np.testing.assert_allclose(opened["sds"], calibration["sds"])

    pd.DataFrame(columns).head(10).to_csv(path, index=False)
    message = client.run_task("open-calibration", {"id": client.choose(path)})
    assert message.startswith("This file has 10 rows")
    message = client.run_task("open-calibration", {"id": client.choose(recording)})
    assert message.startswith('There is no "mixture_mean" column')


def test_scoring_errors(client, recording, tmp_path):
    message = client.run_task("create-calibration", LABELS)
    assert message == "Open a recording first"
    client.open(recording)
    message = client.run_task("create-calibration", [1] * N_EPOCHS)
    assert "Only 0 'Wake' epoch(s) found" in message

    message = client.run_task("open-model", {"id": client.choose(recording)})
    assert message == "This isn't a model file created by AccuSleePy"
    weights = np.zeros((2, 10), dtype=np.float32)
    path = write_model(tmp_path / "damaged.pth", **{"fc1.weight": weights})
    message = client.run_task("open-model", {"id": client.choose(path)})
    assert message.endswith("its layers have unexpected sizes.")


def test_open_replaces_recording(client, recording, tmp_path):
    """If a recording can't be opened, tasks shouldn't use the one before it"""
    client.open(recording)
    client.open(recording, epochLength=60)
    message = client.run_task("create-calibration", LABELS)
    assert message == "Open a recording first"


def test_included_model(client, server):
    (server.page / "models").mkdir()
    for name in ("ssann_2.5s.pth", "ssann_10s.pth"):
        (server.page / "models" / name).write_text("abc")
    for length, name in ((2.5, "ssann_2.5s.pth"), (10, "ssann_10s.pth")):
        _, file = client.call("included-model", {"epochLength": length})
        assert file["name"] == name
    assert client.call("included-model", {"epochLength": "../a"})[0] == 500
