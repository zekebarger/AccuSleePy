"""Serves the page to our own window, and does what it asks for

This is a server because the page needs a real address to load its files. The page's half of this is
in web/src/local.
"""

import json
import logging
import mimetypes
import secrets
import struct
import sys
import threading
import time
import webbrowser
from collections.abc import Callable
from http import HTTPStatus
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Protocol
from urllib.parse import parse_qs, unquote, urlsplit

import numpy as np

from accusleepy.brain_state_set import BrainState, BrainStateSet
from accusleepy.constants import UNDEFINED_LABEL
from accusleepy.edf import is_edf, read_edf_header
from accusleepy.fileio import EMGFilter
from accusleepy.window.files import ChosenFiles, Storage, write_file
from accusleepy.window.opening import (
    PROGRESS_INTERVAL,
    OpenRequest,
    describe_error,
    open_recording,
)
from accusleepy.window.scoring import AutomaticScoring

COOKIE = "accusleepy_token"
# Windows can have the wrong types for these in its registry
CONTENT_TYPES = {
    ".js": "text/javascript",
    ".mjs": "text/javascript",
    ".wasm": "application/wasm",
    ".json": "application/json",
}
# files in the page's "sample" folder. web/src/worker/backend.ts has these too.
SAMPLE_RECORDING = "sample.parquet"
SAMPLE_LABELS = "sample_labels.csv"
# files in the page's "models" folder, by epoch length. web/src/model.ts has these too.
INCLUDED_MODELS = {length: f"ssann_{length}s.pth" for length in (2.5, 4, 5, 10)}

logger = logging.getLogger(__name__)


class Dialogs(Protocol):
    """The system's file dialogs"""

    def choose_files(
        self, folder: str, extensions: list[str], multiple: bool
    ) -> list[Path]:
        """Ask which files to open. The result is empty if the user cancels."""

    def choose_save_location(self, folder: str, suggested_name: str) -> Path | None:
        """Ask where to save a file. The result is None if the user cancels."""


class Server(ThreadingHTTPServer):
    """Only accepts requests from our own window"""

    daemon_threads = True

    def __init__(self, page: Path, dialogs: Dialogs, storage: Storage):
        """Choose an unused port

        :param page: folder with the web app's page, after building it
        :param dialogs: shows file dialogs
        :param storage: where to keep settings and unsaved labels
        """
        super().__init__(("127.0.0.1", 0), Handler)
        self.page = page.resolve()
        self.dialogs = dialogs
        self.storage = storage
        self.files = ChosenFiles()
        self.save_files = ChosenFiles()
        self.folder = ""  # where the user last opened a file
        # opening a recording can need a lot of memory, so only open one at a time
        self.open_lock = threading.Lock()
        # for the recording that's open, if there is one
        self.scoring: AutomaticScoring | None = None
        self.token = secrets.token_urlsafe(32)
        self.host = f"127.0.0.1:{self.server_port}"
        self.origin = f"http://{self.host}"
        # the window should open this
        self.url = f"{self.origin}/?token={self.token}"

    def handle_error(self, request, client_address) -> None:
        # the page can disconnect early, like when the window closes
        if not isinstance(sys.exception(), ConnectionError):
            super().handle_error(request, client_address)

    def describe_file(self, path: Path, modified: int | None = None) -> dict:
        """Let the page use a file

        :param path: location of the file
        :param modified: when it was changed, in milliseconds, if that should be replaced
        :return: a LocalFile (see web/src/local/server.ts)
        """
        info = path.stat()
        return {
            "id": self.files.add(path),
            "name": path.name,
            "size": info.st_size,
            "lastModified": info.st_mtime_ns // 1_000_000
            if modified is None
            else modified,
        }

    # Everything the page can ask for. These get JSON from the page and return a response.

    def choose_files(self, request: dict) -> list[dict]:
        paths = self.dialogs.choose_files(
            self.folder, request["extensions"], request["multiple"]
        )
        if paths:
            self.folder = str(paths[0].parent)
        return [self.describe_file(path) for path in paths]

    def choose_save_location(self, request: dict) -> dict | None:
        # start in the folder of the last file that was opened
        path = self.dialogs.choose_save_location(
            self.folder, Path(request["suggestedName"]).name
        )
        if path is None:
            return None
        return {"id": self.save_files.add(path), "name": path.name}

    def get_sample(self, _: dict) -> dict:
        # use the same date every time, so that unsaved labels can be restored
        folder = self.page / "sample"
        return {
            "recording": self.describe_file(folder / SAMPLE_RECORDING, modified=0),
            "labels": self.describe_file(folder / SAMPLE_LABELS, modified=0),
        }

    def get_included_model(self, request: dict) -> dict:
        name = INCLUDED_MODELS[request["epochLength"]]
        return self.describe_file(self.page / "models" / name, modified=0)

    def read_channels(self, request: dict) -> list[dict] | None:
        """List the channels in an EDF file, or return None if it's another kind of file"""
        filename = str(self.files[request["id"]])
        if not is_edf(filename):
            return None
        return [
            {
                "label": channel.label,
                "unit": channel.unit,
                "samplingRate": channel.sampling_rate,
            }
            for channel in read_edf_header(filename).channels
        ]

    def store(self, request: dict) -> None:
        self.storage.set(request["key"], request["value"])

    def open_link(self, request: dict) -> None:
        if urlsplit(request["url"]).scheme == "https":
            webbrowser.open(request["url"])

    def open_recording(self, request: dict, send: Callable) -> None:
        with self.open_lock:
            # free the memory used by the last one
            self.scoring = None
            session = open_recording(self.parse_open_request(request), send)
            self.scoring = AutomaticScoring(session)

    def get_scoring(self) -> AutomaticScoring:
        if self.scoring is None:
            raise ValueError("Open a recording first")
        return self.scoring

    # Tasks, which can take a while. These get the input from the page, and a function that
    # reports the proportion that's done. They return the output, which can contain arrays.

    def open_model(self, file: dict, _: Callable) -> dict:
        return self.get_scoring().open_model(self.files[file["id"]])

    def open_calibration(self, file: dict, _: Callable) -> dict:
        return self.get_scoring().open_calibration(self.files[file["id"]])

    def create_calibration(self, labels: list[int], _: Callable) -> dict:
        return self.get_scoring().create_calibration(labels)

    def score(self, request: dict, on_progress: Callable) -> dict:
        return self.get_scoring().score(request, on_progress)

    def parse_open_request(self, request: dict) -> OpenRequest:
        config = request["config"]
        channels = request["channels"]
        return OpenRequest(
            recording=self.files[request["recording"]],
            labels=self.files[request["labels"]] if request["labels"] else None,
            sampling_rate=request["samplingRate"],
            channels=(channels["eeg"], channels["emg"]) if channels else None,
            epoch_length=request["epochLength"],
            brain_state_set=BrainStateSet(
                [BrainState(**state) for state in config["brain_states"]],
                UNDEFINED_LABEL,
            ),
            emg_filter=EMGFilter(**config["emg_filter"]),
            epochs_to_show=config["epochs_to_show"],
            block_size=request["blockSize"],
        )


ACTIONS = {
    "/api/choose-files": Server.choose_files,
    "/api/choose-save-location": Server.choose_save_location,
    "/api/sample": Server.get_sample,
    "/api/included-model": Server.get_included_model,
    "/api/channels": Server.read_channels,
    "/api/store": Server.store,
    "/api/open-link": Server.open_link,
}
# these have the same names as in web/src/worker/protocol.ts
TASKS = {
    "/api/task/open-model": Server.open_model,
    "/api/task/open-calibration": Server.open_calibration,
    "/api/task/create-calibration": Server.create_calibration,
    "/api/task/score": Server.score,
}
OPEN_PATH = "/api/open"
SAVE_PATH = "/api/save/"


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
            and self.is_token(cookie.value)
        )

    def is_token(self, text: str) -> bool:
        return secrets.compare_digest(text.encode(), self.server.token.encode())

    def respond(
        self,
        contents: bytes,
        content_type: str,
        status: HTTPStatus = HTTPStatus.OK,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(contents)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(contents)

    def respond_json(self, value, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.respond(json.dumps(value).encode(), "application/json", status)

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        token = parse_qs(url.query).get("token", [""])[0]
        if (
            url.path == "/"
            and self.headers.get("Host") == self.server.host
            and self.is_token(token)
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
        path = (self.server.page / name).resolve()
        if not path.is_relative_to(self.server.page) or not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        guess = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.respond(path.read_bytes(), CONTENT_TYPES.get(path.suffix, guess))

    def make_page(self) -> bytes:
        """Add what's in storage to the page

        This is also how the page can tell that it's in our window.
        """
        page = (self.server.page / "index.html").read_text(encoding="utf-8")
        items = json.dumps(self.server.storage.read()).replace("<", "\\u003c")
        script = f"<script>window.accusleepyItems = {items}</script>"
        return page.replace("<head>", f"<head>{script}", 1).encode()

    def do_POST(self) -> None:
        if (
            not self.is_allowed()
            or self.headers.get("Origin") != self.server.origin
            or "Content-Length" not in self.headers
        ):
            # we haven't read the rest of the request
            self.close_connection = True
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        contents = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path == OPEN_PATH:
            request = json.loads(contents)
            self.stream(lambda: self.server.open_recording(request, self.send_message))
            return
        if self.path in TASKS:
            task = TASKS[self.path]
            request = json.loads(contents)
            self.stream(lambda: self.run_task(task, request))
            return
        try:
            if self.path.startswith(SAVE_PATH):
                file_id = self.path.removeprefix(SAVE_PATH)
                response = write_file(self.server.save_files[file_id], contents)
            elif self.path in ACTIONS:
                response = ACTIONS[self.path](self.server, json.loads(contents))
            else:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
        except Exception as error:
            message = {"message": describe_error(error)}
            self.respond_json(message, HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        self.respond_json(response)

    def send_message(self, message: dict, array: np.ndarray | None = None) -> None:
        """Send part of the response to a request that can take a while

        Each message has the size of its header (4 bytes), the header (as JSON), and then the
        values in the array. The header says how many bytes those need.
        """
        values = b"" if array is None else memoryview(np.ascontiguousarray(array))
        n_bytes = 0 if array is None else array.nbytes
        header = json.dumps({**message, "bytes": n_bytes}).encode()
        self.wfile.write(struct.pack("<I", len(header)) + header)
        if n_bytes > 0:
            self.wfile.write(values.cast("B"))

    def run_task(self, task: Callable, request) -> None:
        """Do a task, and send the page messages about our progress and then the output"""
        last_update = 0.0

        def on_progress(fraction: float) -> None:
            nonlocal last_update
            if time.perf_counter() - last_update > PROGRESS_INTERVAL:
                last_update = time.perf_counter()
                self.send_message({"type": "progress", "fraction": fraction})

        output = task(self.server, request, on_progress)
        others = {}
        for name, value in output.items():
            if isinstance(value, np.ndarray):
                message = {"type": "array", "name": name, "format": value.dtype.name}
                self.send_message(message, value)
            else:
                others[name] = value
        self.send_message({"type": "done", "output": others})

    def stream(self, function: Callable[[], None]) -> None:
        """Respond with the messages that a function sends, and then its error if it fails"""
        # we don't know the size of the response, so it ends when the connection closes
        self.close_connection = True
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            function()
        except ConnectionError:
            # the page was reloaded, or the window closed
            raise
        except Exception as error:
            self.send_message({"type": "error", "message": describe_error(error)})
