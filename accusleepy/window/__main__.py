"""Show the window (python -m accusleepy.window)

This isn't finished, so "python -m accusleepy" still opens the Qt interface.
"""

import argparse
from pathlib import Path

from accusleepy.window.app import DEFAULT_CONFIG, DEFAULT_STORAGE, App

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Show the web app in a native window")
    parser.add_argument("--storage", type=Path, default=DEFAULT_STORAGE)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--gui", help='web engine to use, like "qt"')
    parser.add_argument("--debug", action="store_true", help="show the developer tools")
    options = parser.parse_args()
    App(options.storage, options.config).run(gui=options.gui, debug=options.debug)
