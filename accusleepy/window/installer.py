"""Installs an update after AccuSleePy closes, and opens it again

    python -P installer.py FOLDER

installation.py starts this in another process, since Windows doesn't allow files to be replaced while
they're being used. Any package could be replaced, or damaged if something goes wrong, so this only
uses the standard library. It has no window, so it writes everything to a log.
"""

import html
import http.server
import json
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

PLAN = "update.json"
LOG = "log.txt"
SERVER_LIFETIME = 60 * 60  # seconds
PROBLEM_PAGE = """<!DOCTYPE html>
<html lang="en">
<meta charset="utf-8">
<title>AccuSleePy couldn't be updated</title>
<style>
  :root {{ color-scheme: light dark; font: 16px/1.5 system-ui, sans-serif }}
  body {{ max-width: 680px; margin: 48px auto; padding: 0 16px }}
  code {{ overflow-wrap: anywhere; user-select: all }}
</style>
<h1>AccuSleePy couldn't be updated</h1>
<p>Something went wrong while version {version} was being installed, and AccuSleePy can't open
anymore. Your recordings, labels, and settings haven't changed.</p>
<p>To go back to version {old_version}, run this command in the same place where you start
AccuSleePy:</p>
<p><code>{undo_command}</code></p>
<p>The details are in this file:</p>
<p><code>{log}</code></p>
</html>
"""


def write_plan(folder: Path, plan: dict) -> None:
    (folder / PLAN).write_text(json.dumps(plan), encoding="utf-8")


def run(command: list[str], log) -> bool:
    """Run a command, and check whether it worked"""
    print(">", *command, file=log, flush=True)
    process = subprocess.run(
        command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT
    )
    return process.returncode == 0


def serve(page: Path) -> http.server.HTTPServer:
    """Let browsers on this computer load a page from memory, until this process ends"""
    contents = page.read_bytes()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != f"/{page.name}":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(contents)))
            self.end_headers()
            self.wfile.write(contents)

        def log_message(self, *_):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def show(page: Path) -> None:
    """Open a page in the browser"""
    if sys.platform != "linux":
        webbrowser.open(page.as_uri())
        return
    # Ubuntu's version of Firefox can't open files in hidden folders, like ~/.cache
    server = serve(page)
    webbrowser.open(f"http://127.0.0.1:{server.server_port}/{page.name}")
    # someone might load it again
    time.sleep(SERVER_LIFETIME)


def install(folder: Path) -> None:
    """Install the update, and then open AccuSleePy or explain what went wrong

    :param folder: has the plan from Installation.start()
    """
    plan = json.loads((folder / PLAN).read_text(encoding="utf-8"))
    # -P ignores any Python files in the folder that AccuSleePy was started from
    python = [sys.executable, "-P"]
    # everything was already downloaded, and we know that nothing else is needed
    options = ["--no-index", "--no-deps", "--no-input", "--disable-pip-version-check"]
    with open(folder / LOG, "w", encoding="utf-8") as log:
        installed = run(
            [*python, "-m", "pip", "install", *options, *plan["wheels"]], log
        )
        can_open = run([*python, "-c", "import accusleepy.window.app"], log)
    if can_open:
        # the new window gets this from Installation.take_result()
        write_plan(folder, plan | {"status": "succeeded" if installed else "failed"})
        subprocess.Popen(
            plan["restart"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return
    # if AccuSleePy is repaired, it shouldn't mention this
    (folder / PLAN).unlink()
    page = folder / "problem.html"
    values = {
        "version": plan["version"],
        "old_version": plan["old_version"],
        "undo_command": plan["undo_command"],
        "log": str(folder / LOG),
    }
    escaped = {name: html.escape(value) for name, value in values.items()}
    page.write_text(PROBLEM_PAGE.format(**escaped), encoding="utf-8")
    show(page)


if __name__ == "__main__":
    # this ends when AccuSleePy does, even if it crashes
    sys.stdin.read()
    # Windows might need a moment before its files can be replaced
    time.sleep(1)
    install(Path(sys.argv[1]))
