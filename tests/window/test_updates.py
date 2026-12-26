"""Tests for finding new versions. These never contact PyPI."""

import json
import sys
import threading

import pytest

import accusleepy.window.updates as updates
from accusleepy.window.files import ConfigFile
from accusleepy.window.updates import Updates, find_latest, is_enabled


def make_file(version, requires=">=3.11", **others):
    return {
        "filename": f"accusleepy-{version}-py3-none-any.whl",
        "requires-python": requires,
        "yanked": False,
        **others,
    }


@pytest.fixture
def installed(monkeypatch):
    """Act like version 1.9.0 was installed from PyPI with pip"""
    monkeypatch.setattr(updates, "get_version", lambda: "1.9.0")
    monkeypatch.setattr(updates, "is_repository", lambda: False)
    monkeypatch.setattr(updates, "_get_installer", lambda: "pip")
    monkeypatch.setattr(updates, "_get_gpu_version", lambda: None)
    monkeypatch.setattr(updates.importlib.util, "find_spec", lambda _: object())
    monkeypatch.setattr(updates, "_is_externally_managed", lambda: False)
    monkeypatch.setattr(updates, "_is_writable", lambda _: True)


@pytest.mark.parametrize(
    "files, expected",
    [
        ([], None),
        # these aren't in alphabetical order
        ([make_file("1.10.0"), make_file("1.9.0")], "1.10.0"),
        ([make_file("1.0.0"), make_file("1.1.0rc1"), make_file("1.1.0.dev1")], "1.0.0"),
        ([make_file("1.0.0"), make_file("1.1.0", ">=3.14")], "1.0.0"),
        ([make_file("1.0.0"), make_file("1.1.0", ">=3.11,!=3.13.2")], "1.0.0"),
        ([make_file("1.0.0"), make_file("1.1.0", None)], "1.1.0"),
        ([make_file("1.0.0"), make_file("1.1.0", yanked=True)], "1.0.0"),
        ([make_file("1.0.0"), make_file("1.1.0", yanked="Broken")], "1.0.0"),
        ([make_file("1.0.0"), make_file("1.1.0", yanked="")], "1.0.0"),
        ([make_file("1.0.0"), {"filename": "accusleepy-1.1.0.tar.gz"}], "1.1.0"),
        ([make_file("1.0.0"), {"filename": "something.exe"}], "1.0.0"),
        ([make_file("1.0.0"), make_file("1.1.0", "unknown")], "1.0.0"),
    ],
)
def test_find_latest(files, expected):
    latest = find_latest(files, "3.13.2")
    assert (latest and str(latest)) == expected


@pytest.mark.parametrize(
    "version, is_newer", [("1.8.0", False), ("1.9.0", False), ("1.10.0", True)]
)
def test_check(installed, version, is_newer):
    checker = Updates(lambda: [make_file(version)])
    # nothing has been checked yet
    assert checker.get() is None
    update = checker.check()
    assert (update is not None) == is_newer
    assert checker.get() == update
    if is_newer:
        assert update["version"] == version
        assert update["releaseNotes"].endswith("/releases/tag/v1.10.0")
        assert update["command"] == 'python -m pip install "accusleepy==1.10.0"'
        assert update["canInstall"]


def test_check_in_background(installed):
    can_finish = threading.Event()

    def fetch():
        can_finish.wait(10)
        return [make_file("2.0.0")]

    checker = Updates(fetch)
    checker.start()
    # getting the result waits for it
    threading.Timer(0.1, can_finish.set).start()
    assert checker.get()["version"] == "2.0.0"


@pytest.mark.parametrize("error", [OSError("offline"), ValueError(), KeyError("files")])
def test_problems(installed, error):
    def fetch():
        raise error

    checker = Updates(fetch)
    # this doesn't matter if the user didn't ask for it
    checker.start()
    assert checker.get() is None
    with pytest.raises(ValueError, match="Check your internet connection"):
        checker.check()


def test_unknown_version(installed, monkeypatch):
    monkeypatch.setattr(updates, "get_version", lambda: "")
    with pytest.raises(ValueError, match="its version is unknown"):
        Updates(lambda: [make_file("2.0.0")]).check()


def test_keep_gpu_support(installed, monkeypatch):
    monkeypatch.setattr(updates, "_get_gpu_version", lambda: "2.13.0+cu126")
    update = Updates(lambda: [make_file("2.0.0")]).check()
    assert update["command"].endswith('"accusleepy==2.0.0" "torch==2.13.0+cu126"')
    assert "supports GPUs" in update["instructions"]
    # pip fails if this isn't possible, and that happens before anything changes
    assert update["canInstall"]


@pytest.mark.parametrize(
    "version, expected",
    [("2.13.0", None), ("2.13.0+cpu", None), ("2.13.0+cu126", "2.13.0+cu126")],
)
def test_gpu_version(monkeypatch, version, expected):
    monkeypatch.setattr(updates.importlib.metadata, "version", lambda _: version)
    assert updates._get_gpu_version() == expected


@pytest.mark.parametrize(
    "installer, has_pip, command",
    [
        ("pip", True, "python -m pip install"),
        ("", True, "python -m pip install"),
        ("uv", True, "uv pip install"),
        ("uv", False, "uv pip install"),
        ("poetry", True, None),
        ("pipx", True, None),
        ("", False, None),
    ],
)
def test_installers(installed, monkeypatch, installer, has_pip, command):
    monkeypatch.setattr(updates, "_get_installer", lambda: installer)
    spec = object() if has_pip else None
    monkeypatch.setattr(updates.importlib.util, "find_spec", lambda _: spec)
    update = updates.explain_update("2.0.0")
    assert update["command"] == (command and f'{command} "accusleepy==2.0.0"')
    # the app can only use pip
    assert update["canInstall"] == (command == "python -m pip install")
    if not update["canInstall"]:
        assert "can't update itself, because" in update["instructions"]


def test_managed_environment(installed, monkeypatch):
    monkeypatch.setattr(updates, "_is_externally_managed", lambda: True)
    update = updates.explain_update("2.0.0")
    assert not update["canInstall"]
    assert "your operating system manages" in update["instructions"]
    assert "--break-system-packages" in update["command"]


def test_read_only_folder(installed, monkeypatch):
    monkeypatch.setattr(updates, "_is_writable", lambda _: False)
    update = updates.explain_update("2.0.0")
    assert not update["canInstall"]
    assert "isn't allowed to change the folder" in update["instructions"]


def test_is_writable(tmp_path):
    assert updates._is_writable(tmp_path)
    assert list(tmp_path.iterdir()) == []
    assert not updates._is_writable(tmp_path / "missing")


def test_repository(installed, monkeypatch):
    monkeypatch.setattr(updates, "is_repository", lambda: True)
    explanation = updates.explain_update("2.0.0")
    assert explanation["command"] is None
    assert not explanation["canInstall"]
    assert "git" in explanation["instructions"]


@pytest.mark.parametrize(
    "contents, expected",
    [
        (None, True),
        ("{}", True),
        (json.dumps({"check_for_updates": True}), True),
        (json.dumps({"check_for_updates": False}), False),
        # we can't tell what the user wants
        ("{", False),
        ("[]", False),
    ],
)
def test_setting(tmp_path, contents, expected):
    path = tmp_path / "config.json"
    if contents is not None:
        path.write_text(contents)
    assert is_enabled(ConfigFile(path)) == expected


def test_request(monkeypatch):
    """The request shouldn't say anything about the user"""
    requests = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def read(self, *_):
            return b'{"files": []}'

    def open_url(request, **_):
        requests.append(request)
        return Response()

    monkeypatch.setattr(updates.urllib.request, "urlopen", open_url)
    assert updates.fetch_files() == []
    (request,) = requests
    assert request.full_url == "https://pypi.org/simple/accusleepy/"
    assert request.data is None
    assert dict(request.header_items()) == {
        "Accept": "application/vnd.pypi.simple.v1+json",
        "User-agent": "accusleepy",
    }
    assert sys.version.split()[0] not in str(request.header_items())
