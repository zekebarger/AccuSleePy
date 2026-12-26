"""Serves the page to our own window, and does what it asks for

This is a server because the page needs a real address to load its files. The page's half of this is
in web/src/local.
"""

import json
import logging
import mimetypes
import os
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
from accusleepy.edf import EdfHeader, is_edf, read_edf_header
from accusleepy.fileio import (
    EMGFilter,
    Hyperparameters,
    Recording,
    load_recording_list,
    save_recording_list,
)
from accusleepy.recording_reader import (
    RECORDING_EXTENSIONS,
    RecordingSummary,
    has_only_labels,
    identify_file,
    read_labels,
)
from accusleepy.window.files import ChosenFiles, ConfigFile, Storage, write_file
from accusleepy.window.opening import (
    PROGRESS_INTERVAL,
    OpenRequest,
    describe_error,
    open_recording,
)
from accusleepy.window.scoring import (
    AutomaticScoring,
    FileScoringRequest,
    Models,
    ScoringOptions,
    score_file,
)
from accusleepy.window.training import ModelTraining, TrainingRequest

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


def _describe_channels(header: EdfHeader) -> list[dict]:
    """Convert channels to ChannelInfo objects (see web/src/backend.ts)"""
    return [
        {
            "label": channel.label,
            "unit": channel.unit,
            "samplingRate": channel.sampling_rate,
        }
        for channel in header.channels
    ]


def _parse_brain_states(brain_states: list[dict]) -> BrainStateSet:
    return BrainStateSet(
        [BrainState(**state) for state in brain_states], UNDEFINED_LABEL
    )


def _describe_folders(paths: list[Path]) -> list[str]:
    """Describe which folder each file is in, starting with the one that contains all of them"""
    folders = [path.parent for path in paths]
    try:
        root = Path(os.path.commonpath(folders))
    except ValueError:
        # they're on different drives, or there aren't any
        return [folder.as_posix() for folder in folders]
    name = root.name or root.as_posix()
    return ["/".join((name, *folder.relative_to(root).parts)) for folder in folders]


class Dialogs(Protocol):
    """The system's file dialogs"""

    def choose_files(
        self, folder: str, extensions: list[str], multiple: bool
    ) -> list[Path]:
        """Ask which files to open. The result is empty if the user cancels."""

    def choose_folder(self, folder: str) -> Path | None:
        """Ask which folder to open. The result is None if the user cancels."""

    def choose_save_location(self, folder: str, suggested_name: str) -> Path | None:
        """Ask where to save a file. The result is None if the user cancels."""


class Server(ThreadingHTTPServer):
    """Only accepts requests from our own window"""

    daemon_threads = True

    def __init__(
        self, page: Path, dialogs: Dialogs, storage: Storage, config: ConfigFile
    ):
        """Choose an unused port

        :param page: folder with the web app's page, after building it
        :param dialogs: shows file dialogs
        :param storage: where to keep unsaved labels, and what the page remembers
        :param config: where to keep the settings
        """
        super().__init__(("127.0.0.1", 0), Handler)
        self.page = page.resolve()
        self.dialogs = dialogs
        self.storage = storage
        self.config = config
        self.files = ChosenFiles()
        self.save_files = ChosenFiles()
        self.folder = ""  # where the user last opened a file
        # opening a recording can need a lot of memory, so only open one at a time
        self.open_lock = threading.Lock()
        # for the recording that's open, if there is one
        self.scoring: AutomaticScoring | None = None
        # the page refers to these by ID, so they're removed when it's reloaded
        self.models = Models()
        self.training = ModelTraining()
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
            "location": str(path),
            "size": info.st_size,
            "lastModified": info.st_mtime_ns // 1_000_000
            if modified is None
            else modified,
        }

    def describe_location(self, path: Path) -> dict:
        """Let the page use a file that might not exist yet

        :return: a LocalFile, which says whether it exists
        """
        if path.is_file():
            return self.describe_file(path) | {"exists": True}
        file = {
            "id": self.files.add(path),
            "name": path.name,
            "location": str(path),
        }
        return file | {"size": 0, "lastModified": 0, "exists": False}

    def describe_dropped_files(self, paths: list[Path | None]) -> dict:
        """Let the page use files and folders that were dropped on the window

        :param paths: locations of the files and folders, or None if we couldn't find out
        :return: a DroppedFiles object (see web/src/local/drop.ts)
        """
        found = [path for path in paths if path is not None and path.exists()]
        files = []
        for path in found:
            if path.is_dir():
                files += self.describe_folder(path)
            else:
                files.append(self.describe_file(path))
        if found:
            self.folder = str(found[0].parent)
        return {
            "files": files,
            "hasFolder": any(path.is_dir() for path in found),
            "nMissing": len(paths) - len(found),
        }

    # Everything the page can ask for. These get JSON from the page and return a response.

    def choose_files(self, request: dict) -> list[dict]:
        paths = self.dialogs.choose_files(
            self.folder, request["extensions"], request["multiple"]
        )
        if paths:
            self.folder = str(paths[0].parent)
        return [self.describe_file(path) for path in paths]

    def choose_folder(self, _: dict) -> list[dict] | None:
        """Find files in a folder that might be recordings or labels, and say where each one is

        Those locations are relative, and start with the name of the folder.
        """
        root = self.dialogs.choose_folder(self.folder)
        if root is None:
            return None
        self.folder = str(root)
        return self.describe_folder(root)

    def describe_folder(self, root: Path) -> list[dict]:
        """Let the page use the files in a folder that might be recordings or labels"""
        files = []
        for location, _, names in os.walk(root):
            folder = Path(location)
            parts = (root.name or str(root), *folder.relative_to(root).parts)
            for name in names:
                path = folder / name
                if path.suffix.lower() in RECORDING_EXTENSIONS and path.is_file():
                    file = self.describe_file(path)
                    files.append(file | {"folder": "/".join(parts)})
        return files

    def choose_save_location(self, request: dict) -> dict | None:
        # start in the folder of the last file that was opened
        path = self.dialogs.choose_save_location(
            self.folder, Path(request["suggestedName"]).name
        )
        if path is None:
            return None
        return {"id": self.save_files.add(path), "name": path.name}

    def get_label_location(self, request: dict) -> dict | None:
        """Let the page save labels to the file they came from

        :return: the same as choose_save_location(), or None if the file shouldn't be replaced
        """
        path = self.files[request["id"]]
        # the sample is part of the page
        is_in_page = path.resolve().is_relative_to(self.page)
        if is_in_page or not has_only_labels(path):
            return None
        return {"id": self.save_files.add(path), "name": path.name}

    def get_default_label_files(self, request: dict) -> list[dict]:
        """Find out where to save the labels for each recording, unless the user chooses a file"""
        recordings = [self.files[file_id] for file_id in request["ids"]]
        return [
            self.describe_location(path.with_name(f"{path.stem}_labels.csv"))
            for path in recordings
        ]

    def choose_label_file(self, request: dict) -> dict | None:
        """Ask where to save the labels for a recording. This doesn't create the file."""
        path = self.dialogs.choose_save_location(
            str(self.files[request["recording"]].parent),
            Path(request["suggestedName"]).name,
        )
        return None if path is None else self.describe_location(path)

    def check_label_files(self, request: dict) -> list[dict]:
        """Find out what would be lost if labels were saved to these files"""
        output = []
        for file_id in request["ids"]:
            path = self.files[file_id]
            exists = path.is_file()
            try:
                has_others = exists and not has_only_labels(path)
            except (OSError, ValueError):
                # it can't be read, so scoring won't replace it
                has_others = False
            output.append({"exists": exists, "hasOtherColumns": has_others})
        return output

    def open_recording_list(self, request: dict) -> dict:
        """Read a list of recordings from the Qt interface or save_recording_list()

        Some of the files might not exist. In particular, label files don't have to.
        """
        path = self.files[request["id"]]
        try:
            rows = [
                (
                    # these are normally absolute, so this doesn't change them
                    [
                        Path(os.path.normpath(path.parent / name)) if name else None
                        for name in (r.recording_file, r.label_file, r.calibration_file)
                    ],
                    float(r.sampling_rate),
                )
                for r in load_recording_list(str(path))
            ]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"{path.name} isn't a list of recordings from AccuSleePy."
            ) from error
        # the Qt interface always has at least one recording, even if it's empty
        used = [row for row in rows if row[0][0] is not None]
        paths = list(dict.fromkeys(p for row, _ in used for p in row if p is not None))
        files = {
            p: self.describe_location(p) | {"folder": folder}
            for p, folder in zip(paths, _describe_folders(paths), strict=True)
        }
        return {
            "recordings": [
                {
                    "recording": files[recording],
                    "labels": files.get(labels),
                    "calibration": files.get(calibration),
                    "samplingRate": sampling_rate,
                }
                for (recording, labels, calibration), sampling_rate in used
            ],
            "nEmpty": len(rows) - len(used),
        }

    def save_recording_list(self, request: dict) -> str | None:
        """Ask where to save a list of recordings, in the same format as the Qt interface

        :return: name of the file, or None if the user canceled
        """
        path = self.dialogs.choose_save_location(
            self.folder, Path(request["suggestedName"]).name
        )
        if path is None:
            return None

        def get_location(file_id: str | None) -> str:
            return "" if file_id is None else str(self.files[file_id])

        recordings = [
            Recording(
                recording_file=get_location(r["recording"]),
                label_file=get_location(r["labels"]),
                calibration_file=get_location(r["calibration"]),
                # this is empty if the user hasn't entered it, or if it's an EDF file
                sampling_rate=r["samplingRate"] or 0.0,
            )
            for r in request["recordings"]
        ]
        save_recording_list(str(path), recordings)
        return path.name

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
        return _describe_channels(read_edf_header(filename))

    def identify_files(self, request: dict) -> list[dict | str | None]:
        """Find out what each file is (see identifyFile() in web/src/matching.ts)"""
        return [self.identify_file(self.files[file_id]) for file_id in request["ids"]]

    def identify_file(self, path: Path) -> dict | str | None:
        try:
            contents = identify_file(path)
        except Exception:
            logger.warning("Couldn't read %s", path, exc_info=True)
            return None
        if not isinstance(contents, RecordingSummary):
            return contents
        header = contents.edf
        return {
            "edf": header
            and {
                "channels": _describe_channels(header),
                "nRecords": header.n_records,
                "recordDuration": header.record_duration,
            },
            "nSamples": contents.n_samples,
            "problem": contents.problem,
        }

    def store(self, request: dict) -> None:
        self.storage.set(request["key"], request["value"])

    def store_config(self, request: dict) -> None:
        self.config.write(request["text"])

    def open_link(self, request: dict) -> None:
        if urlsplit(request["url"]).scheme == "https":
            webbrowser.open(request["url"])

    def open_recording(self, request: dict, send: Callable) -> None:
        with self.open_lock:
            # free the memory used by the last one
            self.scoring = None
            session = open_recording(self.parse_open_request(request), send)
            self.scoring = AutomaticScoring(session, self.models)

    def get_scoring(self) -> AutomaticScoring:
        if self.scoring is None:
            raise ValueError("Open a recording first")
        return self.scoring

    # Tasks, which can take a while. These get the input from the page, and a function that
    # reports the proportion that's done. They return the output, which can contain arrays.

    def open_model(self, file: dict, _: Callable) -> dict:
        return self.models.open(self.files[file["id"]])

    def open_calibration(self, file: dict, _: Callable) -> dict:
        return self.get_scoring().open_calibration(self.files[file["id"]])

    def create_calibration(self, labels: list[int], _: Callable) -> dict:
        return self.get_scoring().create_calibration(labels)

    def score(self, request: dict, on_progress: Callable) -> dict:
        return self.get_scoring().score(request, on_progress)

    def score_file(self, request: dict, on_progress: Callable) -> dict:
        """Score a recording and save its labels, without opening it in the page"""
        label_file = self.files[request["labels"]["id"]]
        exists = label_file.is_file()
        if exists and not request["canReplace"]:
            raise ValueError("The label file already exists. Try again to replace it.")
        files = {
            "recording": request["recording"]["id"],
            "labels": request["labels"]["id"] if exists else None,
        }
        parsed = FileScoringRequest(
            recording=self.parse_open_request(request | files),
            label_file=label_file,
            calibration_file=self.files[request["calibration"]["id"]],
            model_id=request["modelId"],
            options=ScoringOptions(
                request["onlyOverwriteUndefined"], request["minBoutLength"]
            ),
            save_confidence=request["saveConfidence"],
        )
        with self.open_lock:
            return score_file(parsed, self.models, on_progress)

    def read_labels(self, file: dict, _: Callable) -> dict:
        return {"labels": read_labels(self.files[file["id"]])[0]}

    def prepare_training(self, *_) -> dict:
        self.training.prepare()
        return {}

    def process_recording(self, request: dict, on_progress: Callable) -> dict:
        files = {name: request[name]["id"] for name in ("recording", "labels")}
        with self.open_lock:
            return self.training.process(
                self.parse_open_request(request | files),
                request["epochsPerImage"],
                on_progress,
            )

    def train(self, request: dict, on_progress: Callable) -> dict:
        parsed = TrainingRequest(
            recording_ids=[recording["id"] for recording in request["recordings"]],
            epoch_length=request["epochLength"],
            epochs_per_img=request["epochsPerImage"],
            brain_state_set=_parse_brain_states(request["brainStates"]),
            hyperparameters=Hyperparameters(**request["hyperparameters"]),
            calibration_fraction=request["calibrationFraction"],
        )
        return self.training.train(parsed, on_progress)

    def parse_open_request(self, request: dict) -> OpenRequest:
        config = request["config"]
        channels = request["channels"]
        return OpenRequest(
            recording=self.files[request["recording"]],
            labels=self.files[request["labels"]] if request["labels"] else None,
            sampling_rate=request["samplingRate"],
            channels=(channels["eeg"], channels["emg"]) if channels else None,
            epoch_length=request["epochLength"],
            brain_state_set=_parse_brain_states(config["brain_states"]),
            emg_filter=EMGFilter(**config["emg_filter"]),
            epochs_to_show=config["epochs_to_show"],
            # only for plotting
            block_size=request.get("blockSize", 0),
        )


ACTIONS = {
    "/api/choose-files": Server.choose_files,
    "/api/choose-folder": Server.choose_folder,
    "/api/choose-save-location": Server.choose_save_location,
    "/api/label-location": Server.get_label_location,
    "/api/default-label-files": Server.get_default_label_files,
    "/api/choose-label-file": Server.choose_label_file,
    "/api/check-label-files": Server.check_label_files,
    "/api/open-recording-list": Server.open_recording_list,
    "/api/save-recording-list": Server.save_recording_list,
    "/api/sample": Server.get_sample,
    "/api/included-model": Server.get_included_model,
    "/api/channels": Server.read_channels,
    "/api/identify-files": Server.identify_files,
    "/api/store": Server.store,
    "/api/store-config": Server.store_config,
    "/api/open-link": Server.open_link,
}
# These have the same names as in web/src/worker/protocol.ts, except for two. The hosted app doesn't
# need the worker for read-labels, and can't do score-file (see web/src/batch.ts).
TASKS = {
    "/api/task/open-model": Server.open_model,
    "/api/task/open-calibration": Server.open_calibration,
    "/api/task/create-calibration": Server.create_calibration,
    "/api/task/score": Server.score,
    "/api/task/score-file": Server.score_file,
    "/api/task/read-labels": Server.read_labels,
    "/api/task/prepare-training": Server.prepare_training,
    "/api/task/process-recording": Server.process_recording,
    "/api/task/train": Server.train,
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
            # the page loses its list of recordings when it's reloaded
            self.server.training = ModelTraining()
            self.server.models = Models()
            self.respond(self.make_page(), "text/html; charset=utf-8")
            return
        path = (self.server.page / name).resolve()
        if not path.is_relative_to(self.server.page) or not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        guess = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.respond(path.read_bytes(), CONTENT_TYPES.get(path.suffix, guess))

    def make_page(self) -> bytes:
        """Add the settings and what's in storage to the page

        This is also how the page can tell that it's in our window.
        """
        page = (self.server.page / "index.html").read_text(encoding="utf-8")
        values = {
            "accusleepyItems": self.server.storage.read(),
            "accusleepyConfig": self.server.config.read(),
        }
        # nothing in these should be able to end the script
        contents = json.dumps(values).replace("<", "\\u003c")
        script = f"<script>Object.assign(window, {contents})</script>"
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
