"""Tests for downloading and installing updates

These use pip and small packages with the same name as this one. They never contact PyPI, or change
the environment that they run in.
"""

import importlib.util
import json
import shlex
import subprocess
import sys
import time
import venv
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest
from packages import make_wheel

import accusleepy.window.installation as installation
import accusleepy.window.installer as installer
import accusleepy.window.updates as updates
from accusleepy.window.installation import Installation

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("pip") is None, reason="These need pip"
)
NEW = "99.0.0"


@pytest.fixture
def releases(tmp_path, monkeypatch):
    """Create a folder of packages that pip uses instead of PyPI"""
    folder = tmp_path / "releases"
    folder.mkdir()
    monkeypatch.setenv("PIP_NO_INDEX", "1")
    monkeypatch.setenv("PIP_FIND_LINKS", str(folder))
    monkeypatch.setenv("PIP_CONFIG_FILE", str(tmp_path / "missing"))
    monkeypatch.setattr(updates, "is_repository", lambda: False)
    monkeypatch.setattr(updates, "_get_installer", lambda: "pip")
    monkeypatch.setattr(updates, "_is_externally_managed", lambda: False)
    return folder


@pytest.fixture
def folder(tmp_path):
    return tmp_path / "with space é" / "update"


def test_download(releases, folder):
    make_wheel(releases, NEW)
    folder.mkdir(parents=True)
    (folder / "old").touch()
    progress = []
    update = Installation(folder)
    assert not update.is_ready()
    update.download(NEW, progress.append)
    assert update.is_ready()
    assert not (folder / "old").exists()
    names = [path.name for path in (folder / "wheels").iterdir()]
    assert names == [f"accusleepy-{NEW}-py3-none-any.whl"]
    assert all(0 <= fraction <= 1 for fraction in progress)
    # nothing was installed, so there's nothing to say about it
    assert update.take_result() is None


def test_missing_version(releases, folder):
    update = Installation(folder)
    with pytest.raises(ValueError, match=r"nothing was changed.*accusleepy==99\.0\.0"):
        update.download(NEW, lambda _: None)
    assert not update.is_ready()


def test_requirements(releases, folder):
    """The update should fail if it needs something that isn't available"""
    make_wheel(releases, NEW, requirements=("torch>=999",))
    with pytest.raises(ValueError, match=r"nothing was changed.*torch>=999"):
        Installation(folder).download(NEW, lambda _: None)
    # packages that are already installed aren't downloaded again
    make_wheel(releases, NEW, requirements=("torch>=1",))
    update = Installation(folder)
    update.download(NEW, lambda _: None)
    assert len(list((folder / "wheels").iterdir())) == 1


@pytest.mark.parametrize(
    "version, expected", [("22.3", False), ("24.0", False), ("24.1", True)]
)
def test_can_report_progress(monkeypatch, version, expected):
    def run_pip(_, on_output):
        on_output("WARNING: something else\n")
        on_output(f"pip {version} from /somewhere/pip (python 3.11)\n")

    monkeypatch.setattr(installation, "_run_pip", run_pip)
    assert installation._can_report_progress() == expected


def test_unusual_error():
    """Not every error from pip has the same format"""
    with pytest.raises(ValueError, match=r"pip says: .*missing-option"):
        installation._run_pip(["wheel", "--missing-option"], lambda _: None)


def test_already_installed(folder, monkeypatch):
    def run_pip(arguments, _):
        report = Path(arguments[arguments.index("--report") + 1])
        report.write_text('{"install": []}')

    monkeypatch.setattr(installation, "_run_pip", run_pip)
    with pytest.raises(ValueError, match="already installed"):
        Installation(folder).download(NEW, lambda _: None)


def test_progress(folder, monkeypatch):
    lines = [
        "Collecting a==1",
        "  Downloading a-1.whl (10 kB)",
        "Progress 0 of 100",
        "Progress 50 of 100",
        "Collecting b==1",
        "  Downloading b-1.whl",
        "Progress 100 of 0",
        "Saved b-1.whl",
    ]
    monkeypatch.setattr(
        installation, "_run_pip", lambda _, on_output: [*map(on_output, lines)]
    )
    monkeypatch.setattr(installation, "_can_report_progress", lambda: True)
    progress = []
    Installation(folder)._download_packages(["a==1", "b==1"], progress.append)
    assert progress == [0, 0, 0, 0.25, 0.25, 0.5, 0.5, 0.5]


def test_cancel(releases, folder):
    make_wheel(releases, NEW)

    def stop(_):
        # this is what happens if the page stops listening
        raise ConnectionError

    update = Installation(folder)
    with pytest.raises(ConnectionError):
        update.download(NEW, stop)
    assert not update.is_ready()
    # it can be started again
    update.download(NEW, lambda _: None)
    assert update.is_ready()


@pytest.mark.parametrize(
    "status, text, has_command",
    [
        ("succeeded", "was updated to version 99.0.0", False),
        ("failed", "couldn't be installed", True),
        ("installing", "hasn't finished", True),
    ],
)
def test_result(folder, status, text, has_command):
    folder.mkdir(parents=True)
    plan = {"status": status, "version": NEW, "command": "pip install"}
    installer.write_plan(folder, plan)
    update = Installation(folder)
    result = update.take_result()
    assert text in result["text"]
    assert result["command"] == ("pip install" if has_command else None)
    assert (result["log"] is not None) == has_command
    # it's only shown once
    assert update.take_result() is None
    # the log might be needed if there was a problem
    assert folder.exists() == has_command


def wait_for(path):
    start = time.time()
    while not (path.exists() and path.read_text()):
        assert time.time() - start < 60, f"{path.name} wasn't created"
        time.sleep(0.05)
    return path.read_text()


@pytest.fixture
def environment(tmp_path, releases, monkeypatch):
    """Create an environment with version 1.0.0, and act like the app is running there

    :return: the location of its Python, and a file that has the address of any page that's opened
    """
    environment = tmp_path / "environment"
    venv.create(environment, with_pip=True)
    windows = sys.platform == "win32"
    python = environment / ("Scripts/python.exe" if windows else "bin/python")
    wheel = make_wheel(tmp_path / "old", "1.0.0")
    subprocess.run([python, "-m", "pip", "install", wheel], check=True)
    monkeypatch.setattr(installation, "get_version", lambda: "1.0.0")
    monkeypatch.setattr(installation.sys, "executable", str(python))
    # when it's opened again
    script = f"""
import sys
from importlib.metadata import version
from pathlib import Path
Path({str(tmp_path / "opened")!r}).write_text(version("accusleepy") + str(sys.argv[1:]))
"""
    original = [str(python), "-c", script, "--storage", "a b"]
    monkeypatch.setattr(installation.sys, "orig_argv", original)
    browser = tmp_path / "browser.py"
    browser.write_text(
        f"import sys; open({str(tmp_path / 'address')!r}, 'w').write(sys.argv[1])"
    )
    command = shlex.join([python.as_posix(), browser.as_posix()])
    monkeypatch.setenv("BROWSER", f"{command} %s")
    return python


def run_installer(update, monkeypatch):
    """Start the installer, in the same way as when the app is about to close"""
    copies = []
    duplicate = installation.os.dup
    monkeypatch.setattr(
        installation.os, "dup", lambda n: copies.append(duplicate(n)) or copies[-1]
    )
    update.start()
    (copy,) = copies
    time.sleep(1.5)
    plan = json.loads((update.folder / installer.PLAN).read_text())
    assert plan["status"] == "installing"
    assert not (update.folder / installer.LOG).exists(), "it didn't wait"
    # the operating system does this when the app closes
    installation.os.close(copy)


def test_install(environment, releases, folder, tmp_path, monkeypatch):
    make_wheel(releases, NEW)
    update = Installation(folder)
    update.download(NEW, lambda _: None)
    run_installer(update, monkeypatch)
    assert wait_for(tmp_path / "opened") == f"{NEW}['--storage', 'a b']"
    assert "was updated" in update.take_result()["text"]


def test_failed_install(environment, releases, folder, tmp_path, monkeypatch):
    """If pip fails, but the old version still works, it should open"""
    make_wheel(releases, NEW)
    update = Installation(folder)
    update.download(NEW, lambda _: None)
    for wheel in folder.glob("wheels/*.whl"):
        wheel.write_text("damaged")
    run_installer(update, monkeypatch)
    assert wait_for(tmp_path / "opened").startswith("1.0.0")
    result = update.take_result()
    assert "couldn't be installed" in result["text"]
    assert f'"accusleepy=={NEW}"' in result["command"]
    assert "ERROR" in Path(result["log"]).read_text(encoding="utf-8")


def test_show_on_linux(tmp_path, monkeypatch):
    """Some browsers can't open files in hidden folders, so they shouldn't need to"""
    page = tmp_path / "problem.html"
    page.write_text("é", encoding="utf-8")
    addresses = []
    monkeypatch.setattr(installer.sys, "platform", "linux")
    monkeypatch.setattr(installer.webbrowser, "open", addresses.append)
    monkeypatch.setattr(installer, "SERVER_LIFETIME", 0)
    installer.show(page)
    (address,) = addresses
    # it can be loaded again, even if the file is gone
    page.unlink()
    for _ in range(2):
        assert urlopen(address).read().decode() == "é"
    with pytest.raises(HTTPError, match="404"):
        urlopen(address.replace("problem.html", "log.txt"))


def test_broken_install(environment, releases, folder, tmp_path, monkeypatch):
    """If it can't open, explain what to do in the browser"""
    make_wheel(releases, NEW, app="raise ImportError('missing')")
    update = Installation(folder)
    update.download(NEW, lambda _: None)
    run_installer(update, monkeypatch)
    address = wait_for(tmp_path / "address")
    if sys.platform == "linux":
        assert address.startswith("http://127.0.0.1:")
    else:
        assert address == (folder.resolve() / "problem.html").as_uri()
    contents = urlopen(address).read().decode()
    assert "python -m pip install &quot;accusleepy==1.0.0&quot;" in contents
    assert str(folder.resolve() / installer.LOG) in contents
    assert not (tmp_path / "opened").exists()
    # after it's repaired, there's nothing to say
    assert update.take_result() is None
