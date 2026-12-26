"""Prototype: the web app in a native window, with real file dialogs

Usage, from the root of the repository, after running "npm run build" in web/:

    pip install pywebview  # on Linux: "pywebview[pyside6]"
    python web/prototypes/window/app.py

Nothing in the app itself was changed. native.js replaces the parts of the browser that deal with
files, links, and storage, and calls the functions in Api.
"""

import argparse
import json
import logging
import mimetypes
import os
import secrets
import shutil
import sys
import tempfile
import threading
import webbrowser
from http import HTTPStatus
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import webview
from platformdirs import user_data_dir

HERE = Path(__file__).resolve().parent
DIST = HERE.parents[1] / "dist"
DEFAULT_STORAGE = Path(user_data_dir("accusleepy")) / "window_prototype.json"
COOKIE = "accusleepy_token"
# Windows can have the wrong types for these in its registry
CONTENT_TYPES = {
    ".js": "text/javascript",
    ".mjs": "text/javascript",
    ".wasm": "application/wasm",
    ".json": "application/json",
}

logger = logging.getLogger(__name__)


def write_file(path: Path, contents: str) -> None:
    """Replace a file, without damaging the old one if something goes wrong"""
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as f:
            f.write(contents)
        if path.exists():
            shutil.copymode(path, temporary)
        else:
            os.chmod(temporary, 0o644)
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise


class Storage:
    """Replaces the browser's local storage

    That belongs to an address, and the port in ours is different every time.
    """

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        try:
            self.items = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            self.items = {}

    def set(self, key: str, value: str | None) -> None:
        with self.lock:
            if value is None:
                self.items.pop(key, None)
            else:
                self.items[key] = value
            self.path.parent.mkdir(parents=True, exist_ok=True)
            write_file(self.path, json.dumps(self.items))


class Api:
    """Functions that the page can call

    The page never sees or chooses paths. It can only use files that the user selected in a dialog,
    which it refers to by ID. pywebview exposes every attribute without an underscore.
    """

    def __init__(self):
        self._window = None
        self._files: dict[str, Path] = {}
        self._save_files: dict[str, Path] = {}
        self._folder = ""

    def choose_files(self, accept: str, multiple: bool) -> list[dict]:
        patterns = ";".join(f"*{extension}" for extension in accept.split(","))
        paths = self._window.create_file_dialog(
            webview.FileDialog.OPEN,
            directory=self._folder,
            allow_multiple=multiple,
            file_types=(f"Supported files ({patterns})",),
        )
        files = []
        for path in map(Path, paths or []):
            file_id = secrets.token_urlsafe(16)
            self._files[file_id] = path
            self._folder = str(path.parent)
            modified = path.stat().st_mtime_ns // 1_000_000
            files.append({"id": file_id, "name": path.name, "modified": modified})
        return files

    def choose_save_location(self, suggested_name: str) -> dict | None:
        """This starts in the folder of the last file that was opened"""
        paths = self._window.create_file_dialog(
            webview.FileDialog.SAVE,
            directory=self._folder,
            save_filename=Path(suggested_name).name,
        )
        if not paths:
            return None
        # some platforms return a string
        path = Path(paths if isinstance(paths, str) else paths[0])
        file_id = secrets.token_urlsafe(16)
        self._save_files[file_id] = path
        return {"id": file_id, "name": path.name}

    def save(self, file_id: str, contents: str) -> None:
        write_file(self._save_files[file_id], contents)

    def open_link(self, url: str) -> None:
        if urlsplit(url).scheme == "https":
            webbrowser.open(url)


class Server(ThreadingHTTPServer):
    """Serves the page and the files that the user chose, but only to our own window"""

    daemon_threads = True

    def __init__(self, api: Api, storage: Storage):
        super().__init__(("127.0.0.1", 0), Handler)
        self.api = api
        self.storage = storage
        self.token = secrets.token_urlsafe(32)
        self.host = f"127.0.0.1:{self.server_port}"
        self.url = f"http://{self.host}/?token={self.token}"

    def handle_error(self, request, client_address) -> None:
        # the page can disconnect early, like when the window closes
        if not isinstance(sys.exception(), ConnectionError):
            super().handle_error(request, client_address)


class Handler(BaseHTTPRequestHandler):
    server: Server
    protocol_version = "HTTP/1.1"

    def log_message(self, *args) -> None:
        logger.debug(*args)

    def is_allowed(self) -> bool:
        """Other programs and websites can send requests here, so ignore them

        Checking the host prevents websites from using a domain that points to this computer.
        """
        try:
            cookie = SimpleCookie(self.headers.get("Cookie", "")).get(COOKIE)
        except CookieError:
            return False
        return (
            self.headers.get("Host") == self.server.host
            and cookie is not None
            and secrets.compare_digest(
                cookie.value.encode(), self.server.token.encode()
            )
        )

    def respond(self, contents: bytes, content_type: str) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(contents)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(contents)

    def send_file(self, path: Path) -> None:
        with path.open("rb") as f:
            self.send_response(HTTPStatus.OK)
            guess = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            self.send_header("Content-Type", CONTENT_TYPES.get(path.suffix, guess))
            self.send_header("Content-Length", str(os.fstat(f.fileno()).st_size))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            shutil.copyfileobj(f, self.wfile, 1 << 20)

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        token = parse_qs(url.query).get("token", [""])[0]
        if (
            url.path == "/"
            and self.headers.get("Host") == self.server.host
            and secrets.compare_digest(token.encode(), self.server.token.encode())
        ):
            # keep the token in a cookie instead of the address
            self.send_response(HTTPStatus.SEE_OTHER)
            self.send_header(
                "Set-Cookie", f"{COOKIE}={token}; HttpOnly; SameSite=Strict; Path=/"
            )
            self.send_header("Location", "/")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if not self.is_allowed():
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        name = unquote(url.path).lstrip("/")
        if name == "":
            self.respond(self.make_page(), "text/html; charset=utf-8")
            return
        if name.startswith("files/"):
            path = self.server.api._files.get(name.removeprefix("files/"))
        elif name == "native.js":
            path = HERE / name
        else:
            path = (DIST / name).resolve()
            if not path.is_relative_to(DIST):
                path = None
        if path is None or not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        self.send_file(path)

    def do_POST(self) -> None:
        contents = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if (
            not self.is_allowed()
            or self.headers.get("Origin") != f"http://{self.server.host}"
        ):
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        if self.path != "/storage":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        item = json.loads(contents)
        self.server.storage.set(item["key"], item["value"])
        self.respond(b"", "text/plain")

    def make_page(self) -> bytes:
        """Run native.js before the rest of the page"""
        page = (DIST / "index.html").read_text(encoding="utf-8")
        items = json.dumps(self.server.storage.items).replace("<", "\\u003c")
        script = f'<script>window.storedItems = {items}</script><script src="./native.js"></script>'
        return page.replace("<head>", f"<head>{script}", 1).encode()


class App:
    def __init__(self, storage: Path):
        self.api = Api()
        self.server = Server(self.api, Storage(storage))
        self.window = webview.create_window(
            "AccuSleePy", self.server.url, js_api=self.api, width=1280, height=860
        )
        self.api._window = self.window
        self.window.events.closing += self.on_closing
        self.is_closing = False

    def on_closing(self) -> bool:
        """Ask before closing the window, if there's something to lose

        The page can't answer while this function is running, so stay open until it does.
        """
        if not self.is_closing:
            threading.Thread(target=self.close, daemon=True).start()
        return self.is_closing

    def close(self) -> None:
        # the page already uses this event to warn about unsaved labels and models
        has_changes = self.window.evaluate_js(
            "!dispatchEvent(new Event('beforeunload', { cancelable: true }))"
        )
        if has_changes and not self.window.create_confirmation_dialog(
            "Close without saving?", "Some of your changes haven't been saved."
        ):
            return
        # store any changes to the labels, so they can be restored next time
        self.window.evaluate_js("dispatchEvent(new Event('pagehide')), true")
        self.is_closing = True
        self.window.destroy()

    def run(self, function=None, **kwargs) -> None:
        """Show the window, and wait until it closes

        :param function: called in another thread after the window opens
        """
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        webview.start(function, **kwargs)
        self.server.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Show the web app in a native window")
    parser.add_argument("--storage", type=Path, default=DEFAULT_STORAGE)
    parser.add_argument("--gui", help='web engine to use, like "qt"')
    parser.add_argument("--debug", action="store_true", help="show the developer tools")
    options = parser.parse_args()
    App(options.storage).run(gui=options.gui, debug=options.debug)
