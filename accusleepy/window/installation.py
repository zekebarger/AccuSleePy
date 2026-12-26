"""Downloads an update, and starts installing it when the window closes

Everything is downloaded while the window is still open. So, if there's no internet connection, or the
new version conflicts with another package, we find out before anything changes. installer.py does the
rest, in another process.
"""

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path

from packaging.version import Version
from platformdirs import user_cache_dir

import accusleepy.window.installer as installer
from accusleepy.fileio import get_version
from accusleepy.window.updates import get_command, get_requirements

DEFAULT_FOLDER = Path(user_cache_dir("accusleepy")) / "update"
# pip prints these while downloading, if we ask for "raw" progress
PROGRESS = re.compile(r"Progress (\d+) of (\d+)")
# the first version of pip that can do that
RAW_PROGRESS_VERSION = Version("24.1")

logger = logging.getLogger(__name__)


def _run_pip(arguments: list[str], on_output: Callable[[str], None]) -> None:
    """Run pip, and explain the problem if it fails

    :param on_output: called with each line that it prints. If this raises an exception, pip stops.
    """
    command = [sys.executable, "-P", "-m", "pip", *arguments]
    command += ["--no-input", "--disable-pip-version-check"]
    process = subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
        env=os.environ | {"PYTHONIOENCODING": "utf-8"},
        creationflags=_get_creation_flags(),
    )
    errors = []
    last_line = ""
    with process:
        try:
            for line in process.stdout:
                logger.info("pip: %s", line.rstrip())
                if line.startswith("ERROR: "):
                    errors.append(line.removeprefix("ERROR: ").strip())
                last_line = line.strip() or last_line
                on_output(line)
        except BaseException:
            process.kill()
            raise
    if process.returncode != 0:
        # The first one is the most specific. If pip has a bug, its traceback is after "Exception:".
        reason = errors[0] if errors and errors[0] != "Exception:" else last_line
        raise ValueError(
            f"The update couldn't be downloaded, so nothing was changed. pip says: {reason}"
        )


def _get_creation_flags() -> int:
    # otherwise, Windows can open a terminal, and closing it would stop the program
    return subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


def _can_report_progress() -> bool:
    """Check whether pip has "raw" progress. Python 3.11 comes with a version that doesn't."""
    lines = []
    _run_pip(["--version"], lines.append)
    match = re.search(r"^pip (\S+) from", "".join(lines), re.MULTILINE)
    return match is not None and Version(match[1]) >= RAW_PROGRESS_VERSION


class Installation:
    """Installs an update, but only after the user asks for it"""

    def __init__(self, folder: Path = DEFAULT_FOLDER):
        """
        :param folder: for the files that are downloaded, and the log. Its contents are deleted
            whenever another update is downloaded.
        """
        self.folder = folder
        self._lock = threading.Lock()
        self._version: str | None = None

    def download(self, version: str, on_progress: Callable[[float], None]) -> None:
        """Download everything that's needed for an update, without installing it

        :param on_progress: called with the proportion that's done. If this raises an exception,
            the download stops.
        """
        # after canceling this, it can take a moment to stop
        with self._lock:
            self._version = None
            shutil.rmtree(self.folder, ignore_errors=True)
            self.folder.mkdir(parents=True)
            packages = self._find_packages(version, lambda _: on_progress(0.0))
            self._download_packages(packages, on_progress)
            self._version = version

    def _find_packages(
        self, version: str, on_output: Callable[[str], None]
    ) -> list[str]:
        """Find out which packages pip would install or replace

        This fails if a version of PyTorch that supports GPUs would be replaced (see
        get_requirements()).
        """
        report = self.folder / "report.json"
        arguments = ["install", "--dry-run", "--report", str(report)]
        _run_pip([*arguments, *get_requirements(version)], on_output)
        packages = json.loads(report.read_text(encoding="utf-8"))["install"]
        if not packages:
            raise ValueError(
                f"Version {version} is already installed. To use it, close AccuSleePy and open "
                "it again."
            )
        found = [package["metadata"] for package in packages]
        return [f"{metadata['name']}=={metadata['version']}" for metadata in found]

    def _download_packages(
        self, packages: list[str], on_progress: Callable[[float], None]
    ) -> None:
        n_started = 0
        part = 0.0  # how much of the latest one is done

        def on_output(line: str) -> None:
            nonlocal n_started, part
            if line.strip().startswith("Downloading "):
                n_started += 1
                part = 0.0
            elif match := PROGRESS.match(line.strip()):
                done, total = map(int, match.groups())
                # the total is 0 if it's unknown
                part = done / total if total else 0.0
            finished = max(n_started - 1, 0)
            on_progress(min((finished + part) / len(packages), 1.0))

        # unlike "pip download", this also builds packages that don't have a wheel
        arguments = ["wheel", "--no-deps", "--wheel-dir", str(self.folder / "wheels")]
        arguments += ["--progress-bar", "raw" if _can_report_progress() else "off"]
        _run_pip([*arguments, *packages], on_output)

    def is_ready(self) -> bool:
        """Check whether an update was downloaded"""
        return self._version is not None

    def start(self) -> None:
        """Install the update that was downloaded, as soon as this process ends"""
        # the Microsoft Store's version of Python uses another folder than the one it says
        folder = self.folder.resolve()
        old_version = get_version()
        plan = {
            "status": "installing",
            "version": self._version,
            "old_version": old_version,
            "command": get_command(self._version),
            "undo_command": get_command(old_version),
            "wheels": [str(path) for path in sorted(folder.glob("wheels/*.whl"))],
            # start it in the same way as this time
            "restart": [sys.executable, *sys.orig_argv[1:]],
        }
        installer.write_plan(folder, plan)
        process = subprocess.Popen(
            [sys.executable, "-P", installer.__file__, str(folder)],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=_get_creation_flags(),
            # keep going if the terminal closes
            start_new_session=True,
        )
        # The installer waits until its input ends. Python could close process.stdin before the
        # process ends, but only the operating system closes this copy.
        os.dup(process.stdin.fileno())
        process.stdin.close()

    def take_result(self) -> dict | None:
        """Find out whether the last update worked. This is only available once.

        :return: an UpdateResult (see web/src/updates.ts), or None if there wasn't an update
        """
        folder = self.folder.resolve()
        path = folder / installer.PLAN
        try:
            plan = json.loads(path.read_text(encoding="utf-8"))
            path.unlink()
        except (OSError, ValueError):
            return None
        version = plan["version"]
        if plan["status"] == "succeeded":
            shutil.rmtree(folder, ignore_errors=True)
            text = f"AccuSleePy was updated to version {version}."
            return {"text": text, "command": None, "log": None}
        if plan["status"] == "failed":
            text = f"Version {version} couldn't be installed."
        else:
            text = (
                f"The update to version {version} hasn't finished. If you opened AccuSleePy while "
                "it was being installed, close it, and it will open again when it's ready."
            )
        return {
            "text": f"{text} To install it yourself, close AccuSleePy, and then run this command in "
            "the same place where you start AccuSleePy.",
            "command": plan["command"],
            "log": str(folder / installer.LOG),
        }
