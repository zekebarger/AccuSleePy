"""Tests for the command that opens the app. check.py opens the window itself."""

import subprocess
import sys


def test_command():
    """The app should be available as "python -m accusleepy", without opening a window for --help"""
    command = [sys.executable, "-m", "accusleepy", "--help"]
    process = subprocess.run(command, capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    for option in ("--storage", "--config", "--gui", "--debug"):
        assert option in process.stdout
