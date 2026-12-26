"""Creates wheels with different versions, for testing updates

This only uses the standard library, since check_update.py replaces the installed packages.
"""

import base64
import hashlib
import re
import zipfile
from pathlib import Path


def write_wheel(folder: Path, version: str, files: dict[str, bytes]) -> Path:
    """Create a wheel of AccuSleePy

    :param files: everything in it, except for RECORD
    """
    info = f"accusleepy-{version}.dist-info"
    lines = []
    for name, data in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
        lines.append(f"{name},sha256={digest.decode()},{len(data)}")
    lines.append(f"{info}/RECORD,,")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"accusleepy-{version}-py3-none-any.whl"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
        archive.writestr(f"{info}/RECORD", "\n".join(lines) + "\n")
    return path


def make_wheel(
    folder: Path, version: str, app: str = "", requirements: tuple[str, ...] = ()
) -> Path:
    """Create a wheel with almost nothing in it

    :param app: contents of accusleepy/window/app.py
    """
    info = f"accusleepy-{version}.dist-info"
    metadata = ["Metadata-Version: 2.1", "Name: accusleepy", f"Version: {version}"]
    metadata += [f"Requires-Dist: {requirement}" for requirement in requirements]
    files = {
        "accusleepy/__init__.py": "",
        "accusleepy/window/__init__.py": "",
        "accusleepy/window/app.py": app,
        f"{info}/METADATA": "\n".join(metadata) + "\n",
        f"{info}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    return write_wheel(folder, version, {k: v.encode() for k, v in files.items()})


def copy_wheel(
    wheel: Path, folder: Path, version: str, changes: dict[str, bytes] | None = None
) -> Path:
    """Create a wheel that only has a different version

    :param changes: other files to replace
    """
    with zipfile.ZipFile(wheel) as archive:
        old = {name: archive.read(name) for name in archive.namelist()}
    files = {}
    for name, data in old.items():
        if name.endswith((".dist-info/RECORD", "/")):
            continue
        if name.endswith(".dist-info/METADATA"):
            line = f"Version: {version}".encode()
            data = re.sub(rb"^Version: [^\r\n]+", line, data, count=1, flags=re.M)
        name = re.sub(r"^[^/]+\.dist-info/", f"accusleepy-{version}.dist-info/", name)
        files[name] = data
    return write_wheel(folder, version, files | (changes or {}))
