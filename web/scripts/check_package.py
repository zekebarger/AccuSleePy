"""Check that the built package has everything the window needs from the page

    python web/scripts/check_package.py dist

A wheel without the page can be built and installed, but it's useless, and versions on PyPI can't
be replaced. This only uses the standard library.
"""

import re
import sys
import tarfile
import zipfile
from pathlib import Path

PAGE = "accusleepy/window/page/"
EPOCH_LENGTHS = ("2.5", "4", "5", "10")
REQUIRED = {
    "index.html",
    "sample/sample.parquet",
    "sample/sample_labels.csv",
    *(f"models/ssann_{length}s.pth" for length in EPOCH_LENGTHS),
}
# only the hosted app uses these
UNNECESSARY = re.compile(r"^pyodide/|\.wasm$|^assets/worker-")


def read_package(path: Path) -> dict[str, bytes]:
    """Get the page's files from a wheel or source distribution"""
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as archive:
            files = {name: archive.read(name) for name in archive.namelist()}
    else:
        with tarfile.open(path) as archive:
            # everything is in a folder with the name of the package
            files = {
                member.name.split("/", 1)[1]: archive.extractfile(member).read()
                for member in archive
                if member.isfile()
            }
    return {
        name.removeprefix(PAGE): data
        for name, data in files.items()
        if name.startswith(PAGE)
    }


def find_problems(files: dict[str, bytes]) -> list[str]:
    # these have different names each time they change
    html = files.get("index.html", b"").decode()
    assets = set(re.findall(r'(?:src|href)="\./(assets/[^"]+)"', html))
    problems = [
        f"{name} is missing" for name in sorted((REQUIRED | assets) - set(files))
    ]
    for extension in (".js", ".css"):
        if not any(name.endswith(extension) for name in assets):
            problems.append(f"index.html doesn't use a {extension} file")
    problems += [f"{name} isn't needed" for name in files if UNNECESSARY.search(name)]
    return problems


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    packages = [*folder.glob("*.whl"), *folder.glob("*.tar.gz")]
    if {path.suffix for path in packages} != {".whl", ".gz"}:
        sys.exit(f"{folder} should have a wheel and a source distribution")
    failed = False
    for package in packages:
        problems = find_problems(read_package(package))
        failed = failed or bool(problems)
        print(f"{package.name}:", "; ".join(problems) or "the page is complete")
    sys.exit(1 if failed else 0)
