"""The native window"""

import json
import os
import sys
import threading
from pathlib import Path

# prefer the version of Qt that we depend on, if this is Linux and there are others
os.environ.setdefault("QT_API", "pyside6")

import webview
from platformdirs import user_data_dir

from accusleepy.fileio import get_user_config_path
from accusleepy.window.files import ConfigFile, Storage
from accusleepy.window.installation import Installation
from accusleepy.window.server import Server
from accusleepy.window.updates import Updates, is_enabled, is_repository


def find_page() -> Path:
    """Get the folder with the web app's page, which might not exist yet

    In a copy of the repository, this is always the latest build. The package has its own copy.
    """
    if is_repository():
        return Path(__file__).resolve().parents[2] / "web" / "dist"
    return Path(__file__).resolve().parent / "page"


PAGE = find_page()
DEFAULT_STORAGE = Path(user_data_dir("accusleepy")) / "window.json"
# versions before 1.0.0 used this too
DEFAULT_CONFIG = Path(get_user_config_path())


class App:
    """The window and its server. This also shows the system's file dialogs for the server."""

    def __init__(
        self,
        storage: Path = DEFAULT_STORAGE,
        config: Path = DEFAULT_CONFIG,
        page: Path = PAGE,
        updates: Updates | None = None,
        installation: Installation | None = None,
    ):
        """Create the window, without showing it yet

        :param storage: file for unsaved labels, and what the page remembers
        :param config: file for the settings
        :param page: folder with the web app's page, after building it
        :param updates: checks for updates. By default, this contacts PyPI.
        :param installation: installs updates, if the user asks for that
        """
        if not (page / "index.html").is_file():
            raise FileNotFoundError(
                f"{page} is missing. If this is a copy of the repository, run "
                '"npm install" and "npm run build" in web/. Otherwise, install AccuSleePy '
                "from PyPI, since installing it from GitHub doesn't include this."
            )
        self.server = Server(
            page,
            self,
            Storage(storage),
            ConfigFile(config),
            updates or Updates(),
            installation or Installation(),
        )
        self.window = webview.create_window(
            "AccuSleePy", self.server.url, width=1280, height=860
        )
        self.window.events.closing += self._on_closing
        self.window.events.loaded += self._on_loaded
        self.is_closing = False

    def choose_files(
        self, folder: str, extensions: list[str], multiple: bool
    ) -> list[Path]:
        patterns = ";".join(f"*{extension}" for extension in extensions)
        paths = self.window.create_file_dialog(
            webview.FileDialog.OPEN,
            directory=folder,
            allow_multiple=multiple,
            file_types=(f"Supported files ({patterns})",),
        )
        return [Path(path) for path in paths or []]

    def choose_save_location(self, folder: str, suggested_name: str) -> Path | None:
        paths = self.window.create_file_dialog(
            webview.FileDialog.SAVE, directory=folder, save_filename=suggested_name
        )
        if not paths:
            return None
        # some platforms return a string
        return Path(paths if isinstance(paths, str) else paths[0])

    def _on_loaded(self) -> None:
        # the page is reloaded after closing a recording, and loses this each time
        self.window.dom.document.events.drop += self._on_drop

    def _on_drop(self, event: dict) -> None:
        """Tell the page about files that were dropped on it, since it can't find out where they are

        :param event: a drop event from the page. pywebview adds the location of each file.
        """
        files = event["dataTransfer"].get("files", [])
        if not files:
            # it was something else, like text
            return
        locations = [file.get("pywebviewFullPath") for file in files]
        paths = [Path(location) if location else None for location in locations]
        dropped = json.dumps(self.server.describe_dropped_files(paths))
        self.window.evaluate_js(
            f"dispatchEvent(new CustomEvent('files-dropped', {{ detail: {dropped} }})), 0"
        )

    def _on_closing(self) -> bool:
        """Ask before closing the window, if there's something to lose

        The page can't answer while this function is running, so stay open until it does.
        """
        if not self.is_closing:
            threading.Thread(target=self.close, daemon=True).start()
        return self.is_closing

    def close(self) -> bool:
        """Close the window, unless there are unsaved changes and the user wants to keep them

        :return: whether it was closed
        """
        # the page already uses this event to warn about unsaved labels and models
        has_changes = self.window.evaluate_js(
            "!dispatchEvent(new Event('beforeunload', { cancelable: true }))"
        )
        if has_changes and not self.window.create_confirmation_dialog(
            "Close without saving?", "Some of your changes haven't been saved."
        ):
            return False
        # store any changes to the labels, so they can be restored next time
        self.window.evaluate_js("dispatchEvent(new Event('pagehide')), true")
        self.is_closing = True
        self.window.destroy()
        return True

    def run(self, function=None, gui: str | None = None, debug: bool = False) -> None:
        """Show the window, and wait until it closes

        :param function: called in another thread after the window opens
        :param gui: web engine to use, like "qt". By default, it depends on the platform.
        :param debug: show the developer tools
        """
        if gui is None and sys.platform == "linux":
            # the alternative is GTK, which isn't installed with this package
            gui = "qt"
        # the page asks for the result, so this has to start first
        if is_enabled(self.server.config):
            self.server.updates.start()
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        webview.start(function, gui=gui, debug=debug)
        self.server.shutdown()
        self.server.server_close()
        if self.server.should_install:
            self.server.installation.start()
