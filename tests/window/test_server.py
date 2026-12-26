"""Tests for the window's server, without showing a window

These act like the page (see web/src/local). check.py tests both of them together.
"""

import errno
import http.client
import json
import struct
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import accusleepy.window.server
from accusleepy.brain_state_set import BrainState, BrainStateSet
from accusleepy.classification import score_recording
from accusleepy.constants import UNDEFINED_LABEL
from accusleepy.fileio import (
    EMGFilter,
    Recording,
    load_config,
    load_recording_list,
    save_recording_list,
)
from accusleepy.model_file import write_model_file
from accusleepy.models import load_model
from accusleepy.preprocessing import array_reader
from accusleepy.services import (
    LoadedModel,
    create_calibration,
    score_recording_list,
)
from accusleepy.session import RecordingSession
from accusleepy.training import create_initial_parameters
from accusleepy.window.files import ConfigFile, Storage, write_file
from accusleepy.window.installation import Installation
from accusleepy.window.scoring import model_lock
from accusleepy.window.server import Handler, Server
from accusleepy.window.updates import Updates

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
    "file": np.uint8,
}
BRAIN_STATE_SET = BrainStateSet(
    [BrainState(**state) for state in CONFIG["brain_states"]], UNDEFINED_LABEL
)
# enough of each one for calibration
LABELS = [1, 2] * (N_EPOCHS // 2)


class FakeDialogs:
    """Answers the file dialogs, and acts like the window"""

    def __init__(self):
        self.files: list[Path] = []
        self.save_location: Path | None = None
        self.calls = []
        # whether the user wants to close it, if there are unsaved changes
        self.can_close = True

    def close(self):
        return self.can_close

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
            "choose-files", {"extensions": [".csv"], "multiple": False, "near": None}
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
    storage = Storage(tmp_path / "storage.json")
    config = ConfigFile(tmp_path / "config" / "config.json")
    # there aren't any releases, and this never contacts PyPI
    installation = Installation(tmp_path / "update")
    server = Server(page, FakeDialogs(), storage, config, Updates(list), installation)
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


def test_page(client, monkeypatch):
    monkeypatch.setattr(accusleepy.window.server, "get_version", lambda: "1.2.3")
    response, contents = client.request("GET", "/")
    assert response.status == 200
    values = (
        '"accusleepyItems": {}, "accusleepyConfig": null, "accusleepyVersion": "1.2.3"'
    )
    start = f"<head><script>Object.assign(window, {{{values}}})</script>"
    assert start in contents.decode()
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


def test_config(client, server, monkeypatch):
    """load_config() should be able to use settings from the page"""
    path = server.config.path
    monkeypatch.setattr("accusleepy.fileio.get_user_config_path", lambda: str(path))
    settings = CONFIG | {"default_epoch_length": 4, "other": "é"}
    settings["brain_states"] = [
        CONFIG["brain_states"][0],
        CONFIG["brain_states"][1] | {"name": "Réveil"},
    ]
    text = json.dumps(settings, ensure_ascii=False)
    assert client.call("store-config", {"text": text}) == (200, None)
    config = load_config()
    assert [state.name for state in config.brain_state_set.brain_states] == [
        "REM",
        "Réveil",
    ]
    assert config.default_epoch_length == 4
    # it opens the file with the system's encoding
    assert path.read_bytes().isascii()
    assert json.loads(server.config.read()) == settings

    path.write_text("</script>")
    _, contents = client.request("GET", "/")
    assert '"accusleepyConfig": "\\u003c/script>"' in contents.decode()
    # don't replace it with something that isn't valid
    assert client.call("store-config", {"text": "{"})[0] == 500
    assert path.read_text() == "</script>"


@pytest.mark.parametrize("contents", ["", "{", "[]"])
def test_damaged_storage(tmp_path, contents):
    path = tmp_path / "storage.json"
    path.write_text(contents)
    storage = Storage(path)
    assert storage.read() == {}
    storage.set("a", "b")
    assert storage.read() == {"a": "b"}


def test_choose_files(client, server, recording):
    options = {"extensions": [".csv", ".edf"], "multiple": True, "near": None}
    assert client.call("choose-files", options) == (200, [])
    server.dialogs.files = [recording]
    _, [file] = client.call("choose-files", options)
    assert file["name"] == recording.name
    assert file["size"] == recording.stat().st_size
    assert file["location"] == str(recording)
    # the next dialog should start in the same folder
    client.call("choose-files", options)
    assert server.dialogs.calls[-1] == (str(recording.parent), [".csv", ".edf"], True)
    # or in the folder of a file that was chosen earlier
    server.folder = "somewhere else"
    client.call("choose-files", options | {"near": file["id"]})
    assert server.dialogs.calls[-1][0] == str(recording.parent)


def test_save(client, server, tmp_path):
    options = {"suggestedName": "../labels.csv"}
    assert client.call("choose-save-location", options) == (200, None)
    assert server.dialogs.calls[-1] == ("", "labels.csv")
    server.dialogs.save_location = tmp_path / "labels.csv"
    _, location = client.call("choose-save-location", options)
    assert location["file"]["name"] == "labels.csv"
    assert not location["file"]["exists"]
    for contents in (b"abc", b"\x00\xff\r\n"):
        response, _ = client.request("POST", f"/api/save/{location['id']}", contents)
        assert response.status == 200
        assert (tmp_path / "labels.csv").read_bytes() == contents
    # the page can use the file now
    [status] = client.call("check-label-files", {"ids": [location["file"]["id"]]})[1]
    assert status["exists"]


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


def test_label_location(client, tmp_path):
    """Labels can be saved to the file that they came from"""
    path = tmp_path / "labels.csv"
    path.write_text("brain_state,confidence_score\n1,0.5\n")
    status, location = client.call("label-location", {"id": client.choose(path)})
    assert (status, location["file"]["name"]) == (200, "labels.csv")
    client.request("POST", f"/api/save/{location['id']}", b"new")
    assert path.read_bytes() == b"new"


def test_new_label_location(client, server, recording, tmp_path):
    """The user can choose where to save labels before there are any"""
    path = tmp_path / "new.csv"
    server.dialogs.save_location = path
    options = {"recording": client.choose(recording), "suggestedName": "new.csv"}
    _, file = client.call("choose-new-file", options)
    _, location = client.call("label-location", {"id": file["id"]})
    assert location["file"] == file
    assert not path.exists()
    client.request("POST", f"/api/save/{location['id']}", b"new")
    assert path.read_bytes() == b"new"


@pytest.mark.parametrize("header", ["brain_state,notes", "eeg,emg,brain_state", "eeg"])
def test_keep_other_columns(client, tmp_path, header):
    path = tmp_path / "labels.csv"
    path.write_text(header + "\n")
    file = {"id": client.choose(path)}
    assert client.call("label-location", file) == (200, None)


def test_keep_sample_labels(client, server):
    """These are part of the package"""
    (server.page / "sample" / "sample_labels.csv").write_text("brain_state\n1\n")
    _, sample = client.call("sample")
    assert client.call("label-location", sample["labels"]) == (200, None)


def test_dropped_files(client, server, recording, tmp_path):
    folder = tmp_path / "mouse"
    folder.mkdir()
    (folder / "labels.csv").write_text("brain_state\n1\n")
    (folder / "notes.txt").write_text("abc")
    dropped = server.describe_dropped_files([recording])
    assert (dropped["hasFolder"], dropped["nMissing"]) == (False, 0)
    [file] = dropped["files"]
    assert client.call("channels", {"id": file["id"]}) == (200, None)
    assert server.folder == str(tmp_path)

    dropped = server.describe_dropped_files([folder, None, tmp_path / "missing.csv"])
    assert dropped == {"files": [], "hasFolder": True, "nMissing": 2}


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


def test_updates(client, server, monkeypatch):
    monkeypatch.setattr("accusleepy.window.updates.get_version", lambda: "1.0.0")
    files = [{"filename": "accusleepy-1.1.0.tar.gz"}]
    server.updates = Updates(lambda: files)
    # it isn't checked until something asks for that
    assert client.call("update") == (200, None)
    status, update = client.call("check-for-updates")
    assert (status, update["version"]) == (200, "1.1.0")
    assert client.call("update") == (200, update)

    def fail():
        raise OSError("offline")

    server.updates = Updates(fail)
    status, error = client.call("check-for-updates")
    assert status == 500
    assert "internet connection. (offline)" in error["message"]


def test_install_update(client, server, monkeypatch):
    downloads = []

    def download(version, on_progress):
        on_progress(0.5)
        downloads.append(version)

    monkeypatch.setattr(server.installation, "download", download)
    update = {"version": "1.1.0", "canInstall": False}
    for value in (None, update):
        monkeypatch.setattr(server.updates, "get", lambda value=value: value)
        assert "There isn't an update" in client.run_task("download-update", None)
    update["canInstall"] = True
    status, error = client.call("install-update")
    assert (status, error["message"][:10]) == (500, "The update")
    assert client.run_task("download-update", None) == {}
    assert downloads == ["1.1.0"]

    monkeypatch.setattr(server.installation, "is_ready", lambda: True)
    server.dialogs.can_close = False
    assert client.call("install-update") == (200, False)
    # closing the window later shouldn't install it
    assert not server.should_install
    server.dialogs.can_close = True
    assert client.call("install-update") == (200, True)
    assert server.should_install


def test_update_result(client, server):
    assert client.call("update-result") == (200, None)
    server.installation.folder.mkdir()
    plan = '{"status": "succeeded", "version": "1.1.0"}'
    (server.installation.folder / "update.json").write_text(plan)
    _, result = client.call("update-result")
    assert result["text"] == "AccuSleePy was updated to version 1.1.0."
    assert client.call("update-result") == (200, None)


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
    """The labels should be the same as score_recording()'s, even if they need several batches"""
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
    assert message.startswith("The calibration file has 10 rows")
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


def test_interrupted_response(client, server, recording, monkeypatch, caplog):
    """If an array is only partly sent, nothing should be sent after it, like an error message"""
    n_sent = 500

    class Connection:
        """Fails while sending the first array"""

        def __init__(self, file):
            self.file = file

        def write(self, contents):
            if not isinstance(contents, memoryview):
                return self.file.write(contents)
            self.file.write(contents[:n_sent])
            raise OSError(errno.ENOBUFS, "No buffer space available")

        def __getattr__(self, name):
            return getattr(self.file, name)

    setup = Handler.setup

    def set_up(handler):
        setup(handler)
        handler.wfile = Connection(handler.wfile)

    monkeypatch.setattr(Handler, "setup", set_up)
    messages, arrays = client.open(recording)
    assert messages[-1]["type"] == "array"
    assert messages[-1]["bytes"] > n_sent
    assert arrays["eeg"][-1].nbytes == n_sent
    # the reason isn't lost
    assert "No buffer space available" in caplog.text
    assert not server.open_lock.locked()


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


@pytest.fixture
def training_folder(tmp_path):
    """Recordings where the brain states are easy to tell apart, and other files"""
    rng = np.random.default_rng(0)
    folder = tmp_path / "data"
    labels = np.resize([1, 1, 1, 2, 2], N_EPOCHS * 4)
    for name in ("Day1", "Day2"):
        (folder / name).mkdir(parents=True)
        eeg, emg = rng.normal(size=(2, labels.size, SAMPLING_RATE * EPOCH_LENGTH))
        emg *= np.where(labels == 1, 0.1, 10)[:, None]
        columns = {"eeg": eeg.ravel(), "emg": emg.ravel()}
        pd.DataFrame(columns).to_parquet(folder / name / "recording.parquet")
        pd.DataFrame({"brain_state": labels}).to_csv(
            folder / name / "labels.csv", index=False
        )
    (folder / "notes.txt").write_text("abc")
    (folder / "Day1" / "calibration.csv").write_text("mixture_mean,mixture_sd\n1,2\n")
    return folder


def process(client, recording, labels, **options):
    """Get a recording ready for training"""
    request = {
        "recording": {"id": client.choose(recording)},
        "labels": {"id": client.choose(labels)},
        "samplingRate": SAMPLING_RATE,
        "channels": None,
        "epochLength": EPOCH_LENGTH,
        "epochsPerImage": 9,
        "config": CONFIG,
        **options,
    }
    return client.run_task("process-recording", request)


def make_training_request(recordings, training_epochs=20, **options):
    return {
        "recordings": recordings,
        "epochLength": EPOCH_LENGTH,
        "epochsPerImage": 9,
        "brainStates": CONFIG["brain_states"],
        "hyperparameters": {
            "batch_size": 16,
            "learning_rate": 1e-3,
            "momentum": 0.9,
            "training_epochs": training_epochs,
        },
        "calibrationFraction": 0.25,
        "modelType": "default",
        **options,
    }


def test_identify_files(client, training_folder):
    folder = training_folder / "Day1"
    names = ("recording.parquet", "labels.csv", "calibration.csv")
    ids = [client.choose(folder / name) for name in names]
    # files can be deleted after they're chosen
    extra = folder / "extra.csv"
    extra.write_text("eeg,emg\n1,2\n")
    ids.append(client.choose(extra))
    extra.unlink()
    n_samples = N_EPOCHS * 4 * SAMPLING_RATE * EPOCH_LENGTH
    recording = {"edf": None, "nSamples": n_samples, "problem": None}
    expected = [recording, "labels", "calibration", None]
    assert client.call("identify-files", {"ids": ids}) == (200, expected)


def test_read_labels(client, tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text("brain_state\n1\nabc\n2.5\n")
    confident = tmp_path / "confident.csv"
    confident.write_text("brain_state,confidence_score\n1,0.5\n")
    # the page checks whether these are valid
    request = {"id": client.choose(path)}
    messages, _ = client.get_messages("task/read-labels", request)
    assert messages[0]["format"] == "float64"
    assert messages[1]["output"] == {"hasConfidence": False}
    messages, _ = client.get_messages(
        "task/read-labels", {"id": client.choose(confident)}
    )
    assert messages[1]["output"] == {"hasConfidence": True}
    _, contents = client.request("POST", "/api/task/read-labels", json.dumps(request))
    assert np.array([1, np.nan, 2.5]).tobytes() in contents


@pytest.mark.parametrize("calibration_fraction", [0, 0.25])
def test_train(client, training_folder, tmp_path, calibration_fraction):
    assert client.run_task("prepare-training", None) == {}
    recordings = []
    for name in ("Day1", "Day2"):
        folder = training_folder / name
        output = process(client, folder / "recording.parquet", folder / "labels.csv")
        assert output["warnings"] == []
        recordings.append(output)
    request = make_training_request(
        recordings, calibrationFraction=calibration_fraction
    )
    output = client.run_task("train", request)

    # load_model() can open the file
    path = tmp_path / "trained.pth"
    path.write_bytes(output["file"].tobytes())
    model, *metadata = load_model(str(path))
    assert metadata == [EPOCH_LENGTH, 9, "default", CONFIG["brain_states"]]
    assert hasattr(model, "temperature") == (calibration_fraction > 0)
    if calibration_fraction == 0:
        assert output["agreement"] is None
    else:
        n_images = 2 * N_EPOCHS * 4
        assert sum(a["total"] for a in output["agreement"]) == n_images // 4
        correct = sum(a["correct"] for a in output["agreement"])
        assert correct > 0.9 * n_images // 4

    # so can the window, and the labels are easy to predict
    folder = training_folder / "Day2"
    client.open(folder / "recording.parquet")
    labels = pd.read_csv(folder / "labels.csv")["brain_state"].to_numpy()
    calibration = client.run_task("create-calibration", labels.tolist())
    scoring_request = {
        "modelId": client.run_task("open-model", {"id": client.choose(path)})["id"],
        "calibration": {k: v.tolist() for k, v in calibration.items()},
        "labels": [-1] * labels.size,
        "onlyOverwriteUndefined": False,
        "minBoutLength": EPOCH_LENGTH,
    }
    scored = client.run_task("score", scoring_request)
    assert np.mean(scored["labels"] == labels) > 0.9


def test_processing_problems(client, training_folder, tmp_path):
    folder = training_folder / "Day1"
    recording = folder / "recording.parquet"
    labels = tmp_path / "labels.csv"
    # labels can be one epoch too short, and invalid confidence scores don't matter
    n_epochs = N_EPOCHS * 4
    columns = {"brain_state": [1, 2, 2] * (n_epochs // 3), "confidence_score": 5}
    pd.DataFrame(columns).head(-1).to_csv(labels, index=False)
    output = process(client, recording, labels)
    assert len(output["warnings"]) == 1

    pd.DataFrame({"brain_state": [1] * n_epochs}).to_csv(labels, index=False)
    assert "Only 0 'Wake' epoch(s) found" in process(client, recording, labels)
    message = process(client, recording, folder / "labels.csv", epochLength=8)
    assert message.startswith("The label file has 120 epochs, but the recording has 60")
    message = process(client, recording, recording)
    assert message.startswith("Label file: ")


@pytest.mark.parametrize("epochs_per_img", [9, 10, 12])
def test_train_real_time(client, training_folder, tmp_path, epochs_per_img):
    folder = training_folder / "Day1"
    options = {"epochsPerImage": epochs_per_img}
    paths = (folder / "recording.parquet", folder / "labels.csv")
    recording = process(client, *paths, **options)
    request = make_training_request([recording], modelType="real-time", **options)
    output = client.run_task("train", request)
    path = tmp_path / "trained.pth"
    path.write_bytes(output["file"].tobytes())
    _, *metadata = load_model(str(path))
    assert metadata[:3] == [EPOCH_LENGTH, epochs_per_img, "real-time"]
    # the labels only depend on the current epoch
    correct, total = (
        sum(a[name] for a in output["agreement"]) for name in ("correct", "total")
    )
    assert correct > 0.9 * total


def test_even_epochs_per_image(client, training_folder):
    """The epoch can't be in the center"""
    folder = training_folder / "Day1"
    options = {"epochsPerImage": 10}
    paths = (folder / "recording.parquet", folder / "labels.csv")
    request = make_training_request([process(client, *paths, **options)], **options)
    assert "must be odd" in client.run_task("train", request)


def test_training_problems(client, training_folder):
    folder = training_folder / "Day1"
    recording = process(client, folder / "recording.parquet", folder / "labels.csv")
    request = make_training_request([recording])
    request["hyperparameters"]["learning_rate"] = 1e30
    message = client.run_task("train", request)
    assert message.startswith("Training failed, since the model became unstable")
    # reloading the page removes everything
    client.request("GET", "/")
    assert "IndexError" in client.run_task("train", make_training_request([recording]))


def test_cancel_training(client, server, training_folder):
    """Training stops if the page closes the connection"""
    folder = training_folder / "Day1"
    recording = process(client, folder / "recording.parquet", folder / "labels.csv")
    # this would take hours
    request = make_training_request([recording], training_epochs=10**6)
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=30)
    headers = {
        "Host": server.host,
        "Cookie": f"accusleepy_token={server.token}",
        "Origin": server.origin,
    }
    connection.request("POST", "/api/task/train", json.dumps(request), headers)
    response = connection.getresponse()
    assert response.read(4)
    assert model_lock.locked()
    response.close()
    connection.close()
    start = time.monotonic()
    while model_lock.locked() and time.monotonic() - start < 10:
        time.sleep(0.01)
    assert not model_lock.locked()


@pytest.fixture
def calibration(client, recording, tmp_path):
    """Create a calibration file from the recording"""
    client.open(recording)
    output = client.run_task("create-calibration", LABELS)
    path = tmp_path / "calibration.csv"
    columns = {"mixture_mean": output["means"], "mixture_sd": output["sds"]}
    pd.DataFrame(columns).to_csv(path, index=False)
    return path


@pytest.fixture
def score_file(client, recording, calibration, model):
    """Score the recording and save its labels, without opening it"""
    model_id = client.run_task("open-model", {"id": client.choose(model)})["id"]

    def run(labels, **options):
        request = {
            "recording": {"id": client.choose(recording)},
            "labels": {"id": client.server.files.add(labels)},
            "calibration": {"id": client.choose(calibration)},
            "modelId": model_id,
            "samplingRate": SAMPLING_RATE,
            "channels": None,
            "epochLength": EPOCH_LENGTH,
            "config": CONFIG,
            "onlyOverwriteUndefined": False,
            "minBoutLength": EPOCH_LENGTH,
            "saveConfidence": True,
            "canReplace": False,
            **options,
        }
        return client.run_task("score-file", request)

    return run


@pytest.mark.parametrize("only_undefined", [False, True])
@pytest.mark.parametrize("save_confidence", [False, True])
def test_score_file(
    score_file,
    recording,
    calibration,
    model,
    tmp_path,
    only_undefined,
    save_confidence,
):
    """The label file should be the same as score_recording_list()'s, including any older labels"""
    paths = [tmp_path / "window.csv", tmp_path / "expected.csv"]
    for path in paths:
        columns = {"brain_state": [2] * 10 + [-1] * (N_EPOCHS - 10)}
        pd.DataFrame(columns).to_csv(path, index=False)
    output = score_file(
        paths[0],
        onlyOverwriteUndefined=only_undefined,
        saveConfidence=save_confidence,
        minBoutLength=2 * EPOCH_LENGTH,
        canReplace=True,
    )
    result = score_recording_list(
        [Recording(1, str(recording), str(paths[1]), str(calibration), SAMPLING_RATE)],
        LoadedModel(load_model(str(model))[0], EPOCH_LENGTH, 9),
        EPOCH_LENGTH,
        only_undefined,
        save_confidence,
        2 * EPOCH_LENGTH,
        BRAIN_STATE_SET,
        EMGFilter(**CONFIG["emg_filter"]),
    )
    assert result.success and not result.warnings
    window, expected = (pd.read_csv(path) for path in paths)
    assert output["warnings"] == []
    np.testing.assert_array_equal(output["labels"], window["brain_state"])
    pd.testing.assert_frame_equal(window, expected, atol=1e-3)
    assert ("confidence_score" in window) == save_confidence


def test_score_file_problems(score_file, calibration, recording, tmp_path):
    """Explain the problem, and never change the label file"""
    labels = tmp_path / "labels.csv"
    assert len(score_file(labels)["labels"]) == N_EPOCHS
    contents = labels.read_bytes()
    assert score_file(labels).startswith("The label file already exists")
    message = score_file(labels, epochLength=8, canReplace=True)
    assert message.startswith("The label file has 30 epochs, but the recording has 15")
    message = score_file(labels, samplingRate=80, canReplace=True)
    assert message.startswith("The EMG sampling rate must be higher than 100 Hz")
    pd.read_csv(calibration).head(10).to_csv(calibration, index=False)
    message = score_file(labels, canReplace=True)
    assert message.startswith("The calibration file has 10 rows")
    message = score_file(tmp_path / "missing" / "labels.csv")
    assert message == "The folder for the label file doesn't exist."
    assert labels.read_bytes() == contents
    # this would be a serious mistake
    signals = recording.read_bytes()
    assert score_file(recording, canReplace=True).startswith("Label file: ")
    assert recording.read_bytes() == signals


def test_score_empty_signals(score_file, recording, signals, tmp_path):
    empty = np.zeros(signals.shape[1], np.float32)
    labels = tmp_path / "labels.csv"
    pd.DataFrame({"eeg": empty, "emg": signals[1]}).to_parquet(recording)
    assert score_file(labels).startswith("The EEG is empty")
    assert not labels.exists()


def test_cancel_scoring_file(client, server, score_file, monkeypatch, tmp_path):
    """The label file only changes if everything else is finished"""
    labels = tmp_path / "labels.csv"
    labels.write_text("brain_state\n" + "-1\n" * N_EPOCHS)
    contents = labels.read_bytes()
    fractions = []

    def on_progress(fraction):
        fractions.append(fraction)
        if fraction > 0.9:
            # the page closed the connection while the model was running
            raise ConnectionError

    function = accusleepy.window.server.score_file
    monkeypatch.setattr(
        accusleepy.window.server,
        "score_file",
        lambda request, models, _: function(request, models, on_progress),
    )
    # nothing is sent after that, not even an error message
    monkeypatch.setattr(
        client,
        "run_task",
        lambda name, value: client.get_messages(f"task/{name}", value),
    )
    assert score_file(labels, canReplace=True) == ([], {})
    assert fractions == sorted(fractions)
    assert fractions[-1] > 0.9
    assert labels.read_bytes() == contents
    assert not server.open_lock.locked()


def test_score_file_read_only(score_file, tmp_path):
    labels = tmp_path / "labels.csv"
    pd.DataFrame({"brain_state": [-1] * N_EPOCHS}).to_csv(labels, index=False)
    labels.chmod(0o444)
    message = score_file(labels, canReplace=True)
    assert message == "labels.csv can't be changed, because it's read-only"


@pytest.fixture
def make_calibration_file(client, training_folder, tmp_path):
    """Create a calibration file from a label file. This returns the error, if there is one."""

    def make(labels, path=tmp_path / "new.csv", **options):
        client.server.dialogs.save_location = path
        recording = client.choose(training_folder / "Day1" / "recording.parquet")
        _, file = client.call(
            "choose-new-file", {"recording": recording, "suggestedName": "a.csv"}
        )
        request = {
            "recording": {"id": recording},
            "labels": {"id": client.choose(labels)},
            "calibration": file,
            "samplingRate": SAMPLING_RATE,
            "channels": None,
            "epochLength": EPOCH_LENGTH,
            "config": CONFIG,
            **options,
        }
        return client.run_task("create-calibration-file", request)

    return make


def test_create_calibration_file(
    client, training_folder, make_calibration_file, tmp_path
):
    """It should be the same as create_calibration()'s"""
    folder = training_folder / "Day1"
    assert make_calibration_file(folder / "labels.csv") == {"warnings": []}
    path = tmp_path / "expected.csv"
    result = create_calibration(
        Recording(
            1,
            str(folder / "recording.parquet"),
            str(folder / "labels.csv"),
            sampling_rate=SAMPLING_RATE,
        ),
        EPOCH_LENGTH,
        BRAIN_STATE_SET,
        EMGFilter(**CONFIG["emg_filter"]),
        str(path),
    )
    assert result.success
    actual, expected = pd.read_csv(tmp_path / "new.csv"), pd.read_csv(path)
    # the signals have different types while they're processed
    pd.testing.assert_frame_equal(actual, expected, rtol=1e-4)
    ids = [client.choose(tmp_path / "new.csv")]
    assert client.call("identify-files", {"ids": ids}) == (200, ["calibration"])


def test_create_calibration_file_problems(
    training_folder, make_calibration_file, tmp_path
):
    labels = tmp_path / "labels.csv"
    n_epochs = N_EPOCHS * 4
    path = tmp_path / "new.csv"
    path.write_text("abc")
    pd.DataFrame({"brain_state": [1] * n_epochs}).to_csv(labels, index=False)
    assert "Only 0 'Wake' epoch(s) found" in make_calibration_file(labels)
    message = make_calibration_file(
        training_folder / "Day1" / "labels.csv", epochLength=8
    )
    assert message.startswith("The label file has 120 epochs, but the recording has 60")
    # the old file is still there
    assert path.read_text() == "abc"
    message = make_calibration_file(labels, tmp_path / "missing" / "new.csv")
    assert message == "The folder for the calibration file doesn't exist."


def test_label_files(client, server, recording, tmp_path):
    """The user can choose a label file before it exists"""
    options = {
        "recording": client.choose(recording),
        "suggestedName": "recording_labels.csv",
    }
    assert client.call("choose-new-file", options) == (200, None)
    assert server.dialogs.calls[-1] == (str(tmp_path), "recording_labels.csv")
    path = tmp_path / "new.csv"
    server.dialogs.save_location = path
    _, file = client.call("choose-new-file", options)
    assert (file["name"], file["exists"]) == ("new.csv", False)
    _, [status] = client.call("check-label-files", {"ids": [file["id"]]})
    assert status == {"exists": False, "hasOtherColumns": False}

    path.write_text("brain_state,notes\n1,abc\n")
    # it's still the same file
    _, found = client.call("choose-new-file", options)
    assert (found["id"], found["exists"]) == (file["id"], True)
    assert client.choose(path) == file["id"]
    _, [status] = client.call("check-label-files", {"ids": [file["id"]]})
    assert status == {"exists": True, "hasOtherColumns": True}


def test_recording_lists(client, server, training_folder, tmp_path):
    """Open a list from save_recording_list(), and save it in the same format"""
    folders = [training_folder / name for name in ("Day1", "Day2")]
    recordings = [
        Recording(
            1,
            str(folder / "recording.parquet"),
            str(folder / "new.csv"),
            str(training_folder / "Day1" / "calibration.csv"),
            SAMPLING_RATE,
        )
        for folder in folders
    ]
    recordings.append(Recording(3, str(folders[0] / "missing.csv")))
    recordings.append(Recording(4))
    path = tmp_path / "list.json"
    save_recording_list(str(path), recordings)
    status, opened = client.call("open-recording-list", {"id": client.choose(path)})
    assert status == 200
    assert opened["nEmpty"] == 1
    first, second, third = opened["recordings"]
    assert first["recording"]["location"] == recordings[0].recording_file
    assert [row["recording"]["exists"] for row in opened["recordings"]] == [
        True,
        True,
        False,
    ]
    assert (second["labels"]["name"], second["labels"]["exists"]) == ("new.csv", False)
    assert first["calibration"] == second["calibration"]
    assert first["calibration"]["exists"]
    assert first["samplingRate"] == SAMPLING_RATE
    assert (third["labels"], third["calibration"]) == (None, None)

    def get_id(file):
        return file and file["id"]

    files = ("recording", "labels", "calibration")
    request = {
        "suggestedName": "recordings.json",
        "recordings": [
            {name: get_id(row[name]) for name in files}
            | {"samplingRate": row["samplingRate"] or None, "channels": row["channels"]}
            for row in opened["recordings"]
        ],
    }
    assert client.call("save-recording-list", request) == (200, None)
    server.dialogs.save_location = tmp_path / "saved.json"
    assert client.call("save-recording-list", request) == (200, "saved.json")
    saved = load_recording_list(str(tmp_path / "saved.json"))
    for old, new in zip(recordings, saved, strict=False):
        old.name = new.name
        assert old == new
    assert len(saved) == 3


def test_channels_in_lists(client, server, recording, tmp_path):
    channels = {"eeg_channel": "EEG Fpz-Cz", "emg_channel": "EMG"}
    recordings = [
        Recording(1, str(recording), **channels),
        # the user might not have chosen both of them yet
        Recording(2, str(recording), emg_channel="EMG"),
        Recording(3, str(recording)),
    ]
    path = tmp_path / "list.json"
    save_recording_list(str(path), recordings)
    _, opened = client.call("open-recording-list", {"id": client.choose(path)})
    expected = [
        {"eeg": "EEG Fpz-Cz", "emg": "EMG"},
        {"eeg": "", "emg": "EMG"},
        None,
    ]
    assert [row["channels"] for row in opened["recordings"]] == expected

    request = {
        "suggestedName": "recordings.json",
        "recordings": [
            {
                "recording": row["recording"]["id"],
                "labels": None,
                "calibration": None,
                "samplingRate": None,
                "channels": row["channels"],
            }
            for row in opened["recordings"]
        ],
    }
    server.dialogs.save_location = tmp_path / "saved.json"
    assert client.call("save-recording-list", request) == (200, "saved.json")
    assert load_recording_list(str(tmp_path / "saved.json")) == recordings


@pytest.mark.parametrize(
    "contents",
    ["", "{", "[]", "{}", '{"recording_list": [{"a": 1}]}', '{"recording_list": [1]}'],
)
def test_damaged_recording_list(client, tmp_path, contents):
    path = tmp_path / "list.json"
    path.write_text(contents)
    status, response = client.call("open-recording-list", {"id": client.choose(path)})
    assert status == 500
    message = "list.json isn't a list of recordings from AccuSleePy."
    assert response["message"] == message


def test_empty_recording_list(client, tmp_path):
    path = tmp_path / "list.json"
    save_recording_list(str(path), [Recording()])
    _, opened = client.call("open-recording-list", {"id": client.choose(path)})
    assert opened == {"recordings": [], "nEmpty": 1}
