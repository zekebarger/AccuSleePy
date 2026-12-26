"""Checks whether there's a newer version of AccuSleePy, and explains how to install it

Nothing here installs anything. installation.py does that, if the user asks for it.
"""

import importlib.metadata
import importlib.util
import json
import logging
import ssl
import sys
import sysconfig
import tempfile
import threading
import urllib.request
from collections.abc import Callable
from pathlib import Path

import truststore
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.utils import (
    InvalidSdistFilename,
    InvalidWheelFilename,
    parse_sdist_filename,
    parse_wheel_filename,
)
from packaging.version import InvalidVersion, Version

from accusleepy.fileio import get_version
from accusleepy.window.files import ConfigFile

# https://docs.pypi.org/api/index-api/
INDEX_URL = "https://pypi.org/simple/accusleepy/"
INDEX_HEADERS = {
    "Accept": "application/vnd.pypi.simple.v1+json",
    # the default has the version of Python
    "User-Agent": "accusleepy",
}
TIMEOUT = 10  # seconds
RELEASE_NOTES = "https://github.com/zekebarger/AccuSleePy/releases/tag/v{}"
CONFIG_KEY = "check_for_updates"

logger = logging.getLogger(__name__)


def is_repository() -> bool:
    """Check whether this is a copy of the repository, instead of an installed package"""
    web = Path(__file__).resolve().parents[2] / "web"
    return (web / "vite.config.ts").is_file()


def is_enabled(config: ConfigFile) -> bool:
    """Check whether the user wants to check for updates automatically

    If the settings are damaged, we can't tell, so the answer is no.
    """
    try:
        text = config.read()
        settings = {} if text is None else json.loads(text)
    except (OSError, ValueError):
        return False
    return isinstance(settings, dict) and bool(settings.get(CONFIG_KEY, True))


def fetch_files() -> list[dict]:
    """Ask PyPI for the files in every release"""
    request = urllib.request.Request(INDEX_URL, headers=INDEX_HEADERS)
    # Python doesn't always come with certificates on macOS, so use the system's
    context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    with urllib.request.urlopen(request, timeout=TIMEOUT, context=context) as response:
        return json.load(response)["files"]


def _parse_version(filename: str) -> Version:
    if filename.endswith(".whl"):
        return parse_wheel_filename(filename)[1]
    return parse_sdist_filename(filename)[1]


def find_latest(files: list[dict], python: str) -> Version | None:
    """Find the latest version that can be installed

    This ignores release candidates, and versions that were withdrawn.

    :param files: output of fetch_files()
    :param python: version of Python that it has to support
    """
    versions = []
    for file in files:
        try:
            version = _parse_version(file["filename"])
            supported = SpecifierSet(file.get("requires-python") or "")
        except (
            InvalidSdistFilename,
            InvalidSpecifier,
            InvalidVersion,
            InvalidWheelFilename,
        ):
            continue
        if (
            not version.is_prerelease
            # this can also be the reason, which might be empty
            and file.get("yanked", False) is False
            and supported.contains(python, prereleases=True)
        ):
            versions.append(version)
    return max(versions, default=None)


def _get_installer() -> str:
    """Get the name of the program that installed this package, or nothing if it's unknown"""
    if (Path(sys.prefix) / "pipx_metadata.json").is_file():
        # it uses pip, but needs to know about updates
        return "pipx"
    try:
        distribution = importlib.metadata.distribution("accusleepy")
    except importlib.metadata.PackageNotFoundError:
        return ""
    return (distribution.read_text("INSTALLER") or "").strip()


def _get_gpu_version() -> str | None:
    """Get the version of PyTorch, if it's a special one that supports GPUs

    PyPI doesn't have these, so pip could replace it with one that only uses the CPU.
    """
    try:
        version = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        return None
    variant = version.partition("+")[2]
    return version if variant and variant != "cpu" else None


def _is_externally_managed() -> bool:
    """Check whether pip refuses to change this environment, because the system uses it

    https://packaging.python.org/en/latest/specifications/externally-managed-environments/
    """
    if sys.prefix != sys.base_prefix:
        return False
    return (Path(sysconfig.get_path("stdlib")) / "EXTERNALLY-MANAGED").is_file()


def _is_writable(folder: Path) -> bool:
    # os.access() isn't reliable for folders on Windows
    try:
        with tempfile.TemporaryFile(dir=folder):
            return True
    except OSError:
        return False


def get_requirements(version: str) -> list[str]:
    """Get what pip should install for a version

    This includes the current version of PyTorch if it supports GPUs. Then, if the new version of
    AccuSleePy needs another one, pip stops with an error instead of replacing it.
    """
    requirements = [f"accusleepy=={version}"]
    gpu_version = _get_gpu_version()
    if gpu_version is not None:
        requirements.append(f"torch=={gpu_version}")
    return requirements


def get_command(version: str) -> str | None:
    """Get the command for installing a version, or None if we don't know which one is right"""
    if is_repository():
        return None
    installer = _get_installer()
    if installer == "uv":
        command = "uv pip install"
    elif (
        installer not in ("poetry", "pipx")
        and importlib.util.find_spec("pip") is not None
    ):
        command = "python -m pip install"
        if _is_externally_managed():
            # they needed this to install it the first time
            command += " --break-system-packages"
    else:
        return None
    return " ".join([command, *(f'"{r}"' for r in get_requirements(version))])


def _find_obstacle() -> str | None:
    """Find out why it wouldn't be safe to update from the app, when there's a command for it"""
    if _get_installer() == "uv":
        return "it was installed with uv"
    if _is_externally_managed():
        return "your operating system manages this copy of Python"
    if not _is_writable(Path(__file__).resolve().parents[2]):
        return "it isn't allowed to change the folder that it's installed in"
    return None


def explain_update(version: str) -> dict:
    """Explain how to install a version

    :return: instructions, the command to run, if there is one, and whether the app can do it
    """
    if is_repository():
        return {
            "instructions": "This is a copy of the repository, so AccuSleePy can't update itself. "
            "Use git to update it. Then, install the dependencies and build the page again.",
            "command": None,
            "canInstall": False,
        }
    command = get_command(version)
    if command is None:
        return {
            "instructions": "AccuSleePy can't update itself, because it wasn't installed with pip. "
            "To update, use the same program that you installed it with.",
            "command": None,
            "canInstall": False,
        }
    obstacle = _find_obstacle()
    if obstacle is None:
        instructions = "You can also update it yourself. To do that, "
    else:
        instructions = (
            f"AccuSleePy can't update itself, because {obstacle}. To update, "
        )
    instructions += (
        "copy this command, close AccuSleePy, and then run the command in the same place where "
        "you start AccuSleePy."
    )
    if _get_gpu_version() is not None:
        instructions += (
            " This keeps your version of PyTorch, which supports GPUs. If pip says that the versions "
            "conflict, install a newer one from pytorch.org first, and then run the command "
            "without the part about torch."
        )
    return {
        "instructions": instructions,
        "command": command,
        "canInstall": obstacle is None,
    }


class Updates:
    """Checks for a new version, and remembers the result while the page is reloaded"""

    def __init__(self, fetch: Callable[[], list[dict]] = fetch_files):
        """This doesn't check anything yet

        :param fetch: gets the files in every release. Tests replace this, so that they
            never contact PyPI.
        """
        self._fetch = fetch
        self._update: dict | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Check in the background. If that fails, the user might just be offline."""
        self._thread = threading.Thread(target=self._check_quietly, daemon=True)
        self._thread.start()

    def _check_quietly(self) -> None:
        try:
            self.check()
        except Exception as error:
            logger.info("Couldn't check for updates: %s", error)

    def get(self) -> dict | None:
        """Get the last result, after waiting for the automatic check if it's still running

        :return: an Update (see web/src/updates.ts), or None if there isn't one
        """
        if self._thread is not None:
            self._thread.join()
        return self._update

    def check(self) -> dict | None:
        """Check for a new version now. This has the same output as get()."""
        installed = get_version()
        if not installed:
            raise ValueError(
                "AccuSleePy isn't installed, so its version is unknown. This can happen in a "
                "copy of the repository."
            )
        try:
            files = self._fetch()
        except (OSError, ValueError, KeyError) as error:
            raise ValueError(
                "Couldn't get the latest version from PyPI. Check your internet connection. "
                f"({getattr(error, 'reason', None) or error})"
            ) from error
        python = ".".join(map(str, sys.version_info[:3]))
        latest = find_latest(files, python)
        if latest is None or latest <= Version(installed):
            self._update = None
        else:
            self._update = {
                "version": str(latest),
                "releaseNotes": RELEASE_NOTES.format(latest),
                **explain_update(str(latest)),
            }
        return self._update
