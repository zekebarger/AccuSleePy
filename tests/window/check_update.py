"""Check that an installed copy of AccuSleePy can update itself, using a real window

    python tests/window/check_update.py WHEEL [--gui qt] [--by-hand]

Use a Python environment where that wheel is installed, but not one that matters. This installs other
versions there, and puts the original one back at the end. The new versions come from a package index on
this computer, and it never contacts PyPI. pytest doesn't run this, since it needs a display.

The app runs this file too, and each time it's updated, it opens again:

1. The original version can't download 98.0.0, so it stays open. Then, it installs 99.0.0.
2. 99.0.0 says that the update worked. Then, it installs 99.0.1.
3. 99.0.1 can't be imported, so the installer explains the problem in the browser.

With --by-hand, you click the buttons instead, and nothing is checked. The first update works, and the
second one doesn't. This only needs packages.py from the same folder, not the rest of the repository.
"""

import argparse
import functools
import http.server
import importlib.metadata
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

GOOD, BROKEN, MISSING = "99.0.0", "99.0.1", "98.0.0"
TIMEOUT = 240  # seconds, for everything
INSTRUCTIONS = f"""
AccuSleePy is opening. These versions aren't real, so their release notes don't exist.

1. Click "Update and restart". The window should close, and version {GOOD} should open after a
   few seconds. It should say that AccuSleePy was updated.
2. Do the same thing again. Version {BROKEN} is broken, so your browser should open a page that explains
   the problem. Don't run the command on that page, since this will put the original version back.

When you're done, make sure that AccuSleePy is closed, and then press Enter here.
"""

parser = argparse.ArgumentParser()
parser.add_argument("wheel", type=Path)
parser.add_argument("--gui")
parser.add_argument("--by-hand", action="store_true")
# the app has this
parser.add_argument("--folder", type=Path)
options = parser.parse_args()


def run_app(folder: Path) -> None:
    """Open the window, and click its buttons"""
    from accusleepy.window.app import App
    from accusleepy.window.installation import Installation
    from accusleepy.window.updates import Updates

    version = importlib.metadata.version("accusleepy")
    available = [BROKEN if version == GOOD else GOOD if options.by_hand else MISSING]

    def check(name, passed, detail=""):
        with open(folder / "results.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps([f"{version}: {name}", bool(passed), str(detail)]))
            f.write("\n")

    def fetch():
        return [{"filename": f"accusleepy-{available[0]}-py3-none-any.whl"}]

    app = App(
        folder / "storage.json",
        folder / "config.json",
        updates=Updates(fetch),
        installation=Installation(folder / "update"),
    )
    if options.by_hand:
        app.run(gui=options.gui)
        return
    window = app.window

    def wait(expression):
        start = time.time()
        while not window.evaluate_js(expression):
            if time.time() - start > 60:
                raise TimeoutError(expression)
            time.sleep(0.05)

    def get_text(selector):
        return window.evaluate_js(f"document.querySelector('{selector}').textContent")

    def install():
        window.evaluate_js("document.getElementById('install-update').click(), 0")

    def use_window():
        wait("!document.getElementById('update').hidden")
        result = "document.getElementById('update-result').hidden"
        if version == GOOD:
            wait(f"!{result}")
            text = get_text("#update-result p")
            check("the update worked", f"to version {GOOD}" in text, text)
            args = sys.argv[1:]
            check("its options are the same", str(folder) in args, args)
        else:
            check("there isn't an old message", window.evaluate_js(result))
            install()
            wait("!document.getElementById('workspace-error').hidden")
            text = get_text("#workspace-error")
            passed = MISSING in text and "nothing was changed" in text
            check("it stays open if the download fails", passed, text)
            available[0] = GOOD
            window.evaluate_js("document.getElementById('check-now').click(), 0")
            wait(f"document.getElementById('update-version').textContent === '{GOOD}'")
        button = "document.getElementById('install-update').disabled"
        check("the button is enabled", not window.evaluate_js(button))
        # there shouldn't be any questions, since there's nothing to save
        window.create_confirmation_dialog = lambda *text: check("asked", False, text)
        install()

    def use_window_safely():
        try:
            use_window()
        except Exception as error:
            check(f"finished ({type(error).__name__}: {error})", False)
            app.is_closing = True
            window.destroy()

    app.run(use_window_safely, gui=options.gui)


class Index(http.server.SimpleHTTPRequestHandler):
    """A list of files is all that pip needs"""

    def log_message(self, *_):
        pass


def install_original(wheel: Path) -> None:
    command = [sys.executable, "-P", "-m", "pip", "install", "--quiet"]
    command += ["--no-index", "--no-deps", "--force-reinstall", str(wheel)]
    subprocess.run(command, check=True)


def main(folder: Path) -> bool:
    """:return: whether everything worked. If the user is clicking the buttons, we can't tell."""
    # these can't be imported by the app, since it runs in another folder
    from packages import copy_wheel

    packages = folder / "index" / "simple" / "accusleepy"
    copy_wheel(options.wheel, packages, GOOD)
    app = "accusleepy/window/app.py"
    copy_wheel(options.wheel, packages, BROKEN, {app: b"raise ImportError('broken')\n"})
    handler = functools.partial(Index, directory=str(folder / "index"))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    address = folder / "address.txt"
    browser = folder / "browser.py"
    browser.write_text(
        "import sys\nfrom pathlib import Path\n"
        "Path(__file__).with_name('address.txt').write_text(sys.argv[1])\n"
    )
    command = shlex.join([Path(sys.executable).as_posix(), browser.as_posix()])
    environment = os.environ | {
        "PIP_INDEX_URL": f"http://127.0.0.1:{server.server_port}/simple/",
        "PIP_EXTRA_INDEX_URL": "",
        "PIP_CONFIG_FILE": str(folder / "missing"),
        "PIP_RETRIES": "0",
    }
    arguments = [str(options.wheel), "--folder", str(folder)]
    if options.gui:
        arguments += ["--gui", options.gui]
    if options.by_hand:
        arguments.append("--by-hand")
    else:
        environment["BROWSER"] = f"{command} %s"
    start = time.time()
    first = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), *arguments],
        env=environment,
        cwd=folder,
    )
    if options.by_hand:
        input(INSTRUCTIONS)
        return True
    results = folder / "results.jsonl"
    while not address.exists() and time.time() - start < TIMEOUT:
        # after the first one, the windows aren't our children, so wait for what they write
        if results.exists() and "false" in results.read_text(encoding="utf-8"):
            break
        time.sleep(0.2)
    failed = False
    lines = results.read_text(encoding="utf-8").splitlines() if results.exists() else []
    for name, passed, detail in map(json.loads, lines):
        print("PASS" if passed else "FAIL", name, detail)
        failed = failed or not passed
    opened = address.read_text() if address.exists() else ""
    # this is either a file or a server, depending on the platform
    page = urllib.request.urlopen(opened).read().decode() if opened else ""
    if len(lines) != 6 or first.wait(30) != 0 or f"version {BROKEN}" not in page:
        failed = True
    print("FAIL" if failed else "PASS", "the problem was explained", opened)
    log = folder / "update" / "log.txt"
    if failed and log.exists():
        print(log.read_text(encoding="utf-8"))
    print(f"finished in {time.time() - start:.0f} s")
    return not failed


if options.folder:
    run_app(options.folder)
else:
    options.wheel = options.wheel.resolve()
    temporary = Path(tempfile.mkdtemp()).resolve()
    try:
        succeeded = main(temporary)
    finally:
        install_original(options.wheel)
        shutil.rmtree(temporary, ignore_errors=True)
    sys.exit(0 if succeeded else 1)
