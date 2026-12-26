"""Files that the window can use"""

import json
import logging
import os
import secrets
import shutil
import tempfile
import threading
from pathlib import Path

logger = logging.getLogger(__name__)


def check_writable(path: Path) -> None:
    """Make sure that a file isn't read-only, if it exists"""
    if path.exists() and not os.access(path, os.W_OK):
        raise PermissionError(f"{path.name} can't be changed, because it's read-only")


def write_file(path: Path, contents: bytes) -> None:
    """Replace a file, without damaging the old one if something goes wrong"""
    # otherwise, this would replace a link instead of the file it refers to
    path = path.resolve()
    check_writable(path)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(descriptor, "wb") as f:
            f.write(contents)
        if path.exists():
            shutil.copymode(path, temporary)
        else:
            os.chmod(temporary, 0o644)
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise


class ChosenFiles:
    """Files that the user chose in a dialog, or that are related to one of those

    The page refers to them by ID, so it can't use any others.
    """

    def __init__(self):
        self._paths: dict[str, Path] = {}
        self._ids: dict[Path, str] = {}

    def add(self, path: Path) -> str:
        """Let the page use a file, and get its ID

        This is always the same for the same file, so the page can tell if it's used twice.
        """
        file_id = self._ids.setdefault(path.resolve(), secrets.token_urlsafe(16))
        self._paths[file_id] = path
        return file_id

    def __getitem__(self, file_id: str) -> Path:
        return self._paths[file_id]


class ConfigFile:
    """The settings, which are shared with the Qt interface. The page validates them."""

    def __init__(self, path: Path):
        self.path = path

    def read(self) -> str | None:
        """Get the contents of the file, or None if there isn't one yet"""
        try:
            return self.path.read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            return None

    def write(self, text: str) -> None:
        """Replace the settings

        :param text: settings from the page, as JSON
        """
        # The Qt interface uses the system's encoding, so this has to be ASCII
        contents = json.dumps(json.loads(text), indent=4) + "\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_file(self.path, contents.encode("ascii"))


class Storage:
    """Replaces the browser's local storage, which has unsaved labels, for example

    That belongs to an address, and the port in ours is different every time.
    """

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()

    def read(self) -> dict[str, str]:
        """Get everything that's stored"""
        try:
            items = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except ValueError:
            logger.warning("%s is damaged, so it will be replaced", self.path)
            return {}
        return items if isinstance(items, dict) else {}

    def set(self, key: str, value: str | None) -> None:
        """Store something, or delete it if the value is None"""
        with self._lock:
            # another window might have changed this
            items = self.read()
            if value is None:
                items.pop(key, None)
            else:
                items[key] = value
            self.path.parent.mkdir(parents=True, exist_ok=True)
            write_file(self.path, json.dumps(items).encode())
