"""Opens the app (python -m accusleepy)"""

import argparse
from pathlib import Path

from accusleepy.window.app import DEFAULT_CONFIG, DEFAULT_STORAGE, App

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="python -m accusleepy", description="Score sleep recordings"
    )
    parser.add_argument(
        "--storage",
        type=Path,
        default=DEFAULT_STORAGE,
        help="file for unsaved labels, and what the app remembers",
    )
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG, help="file for the settings"
    )
    parser.add_argument("--gui", help='web engine to use, like "qt"')
    parser.add_argument("--debug", action="store_true", help="show the developer tools")
    options = parser.parse_args()
    App(options.storage, options.config).run(gui=options.gui, debug=options.debug)
