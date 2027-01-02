"""Check that the window works in this operating system's web engine

    python tests/window/check.py RECORDING [--gui qt]

Run "npm run build" in web/ first. To check an installed package instead of the repository, add
--installed, and use the Python environment that it's installed in. pytest doesn't run this, since it needs a display.

The recording should have a sampling rate of 512 Hz and 2.5-second epochs. It's copied to a
temporary folder first. This opens the window twice, and answers its dialogs automatically.
"""

import argparse
import http.client
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
from webview.dom import _dnd_state

import accusleepy.fileio
from accusleepy.brain_state_set import BrainState, BrainStateSet
from accusleepy.constants import UNDEFINED_LABEL
from accusleepy.fileio import (
    EMGFilter,
    Recording,
    load_config,
    load_recording_list,
    save_recording_list,
)
from accusleepy.models import load_model
from accusleepy.preprocessing import array_reader
from accusleepy.session import RecordingSession
from accusleepy.window.app import PAGE, App
from accusleepy.window.installation import Installation
from accusleepy.window.scoring import model_lock
from accusleepy.window.updates import Updates

parser = argparse.ArgumentParser()
parser.add_argument("recording", type=Path)
parser.add_argument("--gui")
parser.add_argument("--installed", action="store_true")
parser.add_argument("--restarted-in", type=Path)
options = parser.parse_args()
failures = []
# when we looked for updates
fetches = []


def check(name, passed, detail=""):
    """:param passed: if this is a function, wait for a while until it returns True"""
    if callable(passed):
        start = time.time()
        while not (result := passed()) and time.time() - start < 10:
            time.sleep(0.05)
        passed = result
    print("PASS" if passed else "FAIL", name, detail, flush=True)
    if not passed:
        failures.append(name)


def wait(window, expression, timeout=60):
    start = time.time()
    while time.time() - start < timeout:
        if window.evaluate_js(expression):
            return time.time() - start
        time.sleep(0.05)
    raise TimeoutError(expression)


def press(window, key, code, command=True):
    """Press a key with the command key on a Mac, through the menus. Elsewhere, only tell the page."""
    if sys.platform == "darwin" and options.gui is None:
        import AppKit
        from PyObjCTools import AppHelper

        def post():
            app = AppKit.NSApplication.sharedApplication()
            app.activateIgnoringOtherApps_(True)
            app.windows()[0].makeKeyAndOrderFront_(None)
            for kind in (AppKit.NSEventTypeKeyDown, AppKit.NSEventTypeKeyUp):
                make = AppKit.NSEvent.keyEventWithType_location_modifierFlags_timestamp_windowNumber_context_characters_charactersIgnoringModifiers_isARepeat_keyCode_
                flags = AppKit.NSEventModifierFlagCommand if command else 0
                number = app.windows()[0].windowNumber()
                event = make(
                    kind, (0, 0), flags, 0, number, None, key, key, False, code
                )
                app.postEvent_atStart_(event, False)

        AppHelper.callAfter(post)
    else:
        ctrl = "true" if command else "false"
        window.evaluate_js(
            f"dispatchEvent(new KeyboardEvent('keydown', {{ key: '{key}', ctrlKey: {ctrl} }})), 0"
        )
    time.sleep(0.4)


def drag_with_devtools(window, paths):
    """Drag files to the page in WebView2, which Windows uses

    WebView2 can only find files that really exist, so the page can't create them itself.
    """
    from System import Action, Func, Object, String
    from System.Threading.Tasks import Task
    from webview.platforms.winforms import BrowserView

    browser = BrowserView.instances[window.uid].browser
    files = [str(path) for path in paths]
    data = {"items": [], "files": files, "dragOperationsMask": 1}

    def send(kind):
        errors = []
        finished = threading.Event()

        def finish(task):
            if task.IsFaulted:
                errors.append(str(task.Exception))
            finished.set()

        def start():
            event = {"type": kind, "x": 400, "y": 300, "data": data}
            return browser.webview.CoreWebView2.CallDevToolsProtocolMethodAsync(
                "Input.dispatchDragEvent", json.dumps(event)
            ).ContinueWith(
                Action[Task[String]](finish), browser.syncContextTaskScheduler
            )

        browser.webview.Invoke(Func[Object](start))
        if not finished.wait(10) or errors:
            check(f"{kind} was sent", False, str(errors))

    for kind in ("dragEnter", "dragOver", "drop"):
        send(kind)


def drag_with_script(window, paths):
    """Create events in the page, and act like the operating system, which gives pywebview the paths"""
    _dnd_state["paths"] += [(path.name, str(path)) for path in paths]
    names = json.dumps([path.name for path in paths])
    window.evaluate_js(f"""(() => {{
      const dataTransfer = new DataTransfer()
      for (const name of {names}) dataTransfer.items.add(new File(['a'], name))
      const options = {{ dataTransfer, bubbles: true, cancelable: true }}
      for (const type of ['dragover', 'drop']) {{
        document.body.dispatchEvent(new DragEvent(type, options))
      }}
    }})()""")


def drop(window, *paths):
    """Drop files on the page"""
    # the page's own listeners run before these
    window.evaluate_js("""window.prevented = {}
      for (const type of ['dragover', 'drop']) {
        const listener = (event) => { prevented[type] = event.defaultPrevented }
        addEventListener(type, listener, { once: true })
      }""")
    (drag_with_devtools if sys.platform == "win32" else drag_with_script)(window, paths)
    check(
        "dropped files don't replace the page",
        lambda: window.evaluate_js("!!(prevented.dragover && prevented.drop)"),
    )


def click(window, name):
    window.evaluate_js(f"document.getElementById('{name}').click(), 0")


def fill(window, name, value):
    window.evaluate_js(f"""{{
      const field = document.getElementById('{name}')
      field.value = '{value}'
      field.dispatchEvent(new Event('input', {{ bubbles: true }}))
    }}""")


def get_text(window, name):
    return window.evaluate_js(f"document.getElementById('{name}').textContent")


def wait_for_text(window, name, text):
    element = f"document.getElementById('{name}')"
    return wait(window, f"{element}.textContent === {json.dumps(str(text))}")


def get_message(window):
    """Get the newest message in the log, without the time"""
    return window.evaluate_js(
        "document.querySelector('#message-log > div:last-child > span')?.textContent ?? ''"
    )


def is_hidden(name):
    """Get an expression for checking whether something is hidden"""
    return f"document.getElementById('{name}').hidden"


# the number of errors in the log
N_ERRORS = "document.querySelectorAll('#message-log .error').length"


def has_new_error(window):
    """Get an expression for checking whether there are more errors than there are now"""
    return f"{N_ERRORS} > {window.evaluate_js(N_ERRORS)}"


# the name of each recording in the list
NAMES = (
    "[...document.querySelectorAll('#recording-list li')].map((li) => li.textContent)"
)


def check_settings(window, folder):
    """The settings should come from config.json"""
    window.evaluate_js("document.querySelector('[data-settings]').click(), 0")
    field = "document.getElementById('default-epochs-shown')"
    shown = window.evaluate_js(f"{field}.value")
    check("the settings came from config.json", shown == "7", shown)
    switch = "document.querySelector('#settings-general .theme')"
    is_visible = window.evaluate_js(f"{switch}.offsetParent !== null")
    check("the theme is in the general settings", is_visible)
    window.evaluate_js("document.getElementById('settings-training-item').click(), 0")
    groups = [
        window.evaluate_js(f"document.getElementById('{name}').offsetParent !== null")
        for name in ("default-epochs-shown", "training-epochs")
    ]
    check("only one group of settings is visible", groups == [False, True], str(groups))
    fill(window, "training-epochs", 3)
    click(window, "check-for-updates")
    window.evaluate_js(f"""{field}.value = 9
      document.querySelector('#settings [type=submit]').click(), 0""")
    config = folder / "config.json"
    check(
        "changing the settings updates config.json",
        lambda: json.loads(config.read_text())["epochs_to_show"] == 9,
    )
    hyperparameters = json.loads(config.read_text())["hyperparameters"]
    check("hyperparameters can be changed", hyperparameters["training_epochs"] == 3)
    checks = json.loads(config.read_text())["check_for_updates"]
    check("checking for updates can be turned off", checks is False)
    is_open = "document.getElementById('settings').open"
    check("the settings were closed", not window.evaluate_js(is_open))


def fetch_files():
    """Act like PyPI, which this never contacts"""
    fetches.append(time.time())
    return [{"filename": "accusleepy-99.0.0-py3-none-any.whl"}]


def check_updates(window):
    """There's always a new version, because of fetch_files()"""
    banner = is_hidden("update")
    wait(window, f"!{banner}")
    version = get_text(window, "update-version")
    check("a new version was found", version == "99.0.0", version)
    command = get_text(window, "update-command")
    expected = 'python -m pip install "accusleepy==99.0.0"'
    button = "document.getElementById('install-update')"
    is_disabled = window.evaluate_js(f"{button}.disabled")
    check("only installed packages can be updated", is_disabled != options.installed)
    if options.installed:
        check("the command is correct", command.startswith(expected), command)
    else:
        check("repositories don't have a command", command == "", command)
    window.evaluate_js("document.querySelector('#update .dismiss').click(), 0")
    check("the message can be dismissed", window.evaluate_js(banner))

    click(window, "check-now")
    status = "document.getElementById('update-status').textContent"
    wait(window, f"{status}.includes('99.0.0')")
    check("checking again shows it", not window.evaluate_js(banner))
    window.evaluate_js("document.querySelector('#update .dismiss').click(), 0")
    check("it was checked twice", len(fetches) == 2, str(len(fetches)))


def check_server(server):
    def status(path, cookie=server.token, host=server.host, method="GET", origin=None):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
        headers = {"Host": host}
        if cookie:
            headers["Cookie"] = f"accusleepy_token={cookie}"
        if origin:
            headers["Origin"] = origin
        connection.request(
            method, path, body=b"{}" if method == "POST" else None, headers=headers
        )
        return connection.getresponse().status

    check("server: allowed with the token", status("/") == 200)
    check("server: refused without the token", status("/", cookie=None) == 403)
    check(
        "server: refused with the wrong token",
        status("/?token=abc", cookie="abc") == 403,
    )
    check(
        "server: refused for another host name", status("/", host="example.com") == 403
    )
    check("server: other files are hidden", status("/../package.json") == 404)
    check(
        "server: other files are hidden (encoded)",
        status("/%2e%2e/package.json") == 404,
    )
    other_site = status("/api/store", method="POST", origin="https://example.com")
    check("server: refused from another site", other_site == 403)


def make_calibration_file(folder):
    """Create a calibration file that matches the recording, without realistic labels"""
    eeg, emg = pd.read_parquet(folder / "recording.parquet")[["eeg", "emg"]].T.values
    rates = (eeg.size, 512, emg.size, 512)
    brain_states = BrainStateSet(
        [
            BrainState("REM", 1, True, 0.1),
            BrainState("Wake", 2, True, 0.35),
            BrainState("NREM", 3, True, 0.55),
        ],
        UNDEFINED_LABEL,
    )
    session = RecordingSession(*rates, 2.5, brain_states, EMGFilter(8, 20, 50))
    session.make_spectrogram(array_reader(eeg[: session.eeg.length]))
    session.make_emg_power(array_reader(emg[: session.emg.length]))
    labels = np.resize([1, 2, 3], session.n_epochs)
    means, sds = session.create_calibration(labels)
    columns = {"mixture_mean": means, "mixture_sd": sds}
    pd.DataFrame(columns).to_csv(folder / "calibration.csv", index=False)


def make_config(folder):
    """Create settings that aren't the defaults"""
    accusleepy.fileio.get_user_config_path = lambda: str(folder / "config.json")
    load_config()
    config = json.loads((folder / "config.json").read_text())
    config["epochs_to_show"] = 7
    (folder / "config.json").write_text(json.dumps(config))


def first_run(app, folder):
    window = app.window
    recording = folder / "recording.parquet"
    saved = folder / "recording_labels.csv"
    dialogs = []
    opened = [recording]

    def answer(kind, directory="", save_filename="", **_):
        dialogs.append((directory, save_filename))
        if save_filename:
            return (str(Path(directory) / save_filename),)
        return (str(opened[0]),)

    window.create_file_dialog = answer
    wait(window, "!!document.getElementById('workspace')")
    print("web engine:", window.evaluate_js("navigator.userAgent"))
    check("the page has a secure context", window.evaluate_js("isSecureContext"))
    check_server(app.server)

    hidden = [
        window.evaluate_js(f"document.getElementById('{name}').offsetParent === null")
        for name in ("start", "close-workspace")
    ]
    check("messages for the hosted app are hidden", all(hidden), str(hidden))

    check_updates(window)
    check_settings(window, folder)
    window.evaluate_js(
        "document.querySelector('#workspace [data-guide]:not(.hosted-only)').click(), 0"
    )
    guide = "document.getElementById('guide')"
    check("the guide can be opened", window.evaluate_js(f"{guide}.open"))
    window.evaluate_js(f"{guide}.close(), 0")

    # open a recording
    names = window.evaluate_js(NAMES)
    check("the list starts with one recording", names == ["Recording 1"], str(names))
    for button in ("open-recording", "create-labels", "create-calibration"):
        click(window, button)
        error = get_message(window)
        expected = "Error: Recording 1: Choose a recording file"
        check(f"{button} needs a recording", error.startswith(expected), error)
    check("there weren't any dialogs", dialogs == [], str(dialogs))
    click(window, "choose-recording")
    size = recording.stat().st_size / 1e6
    seconds = wait_for_text(window, "details-recording", recording)
    check("recording was chosen", True, f"{size:.0f} MB, {seconds:.2f} s")
    click(window, "open-recording")
    error = get_message(window)
    expected = "Error: Recording 1: Enter the sampling rate"
    check("the sampling rate is needed", error == expected, error)
    fill(window, "workspace-sampling-rate", 512)
    fill(window, "workspace-epoch-length", 2.5)
    click(window, "open-recording")
    seconds = wait(window, f"!{is_hidden('scoring')}")
    check("recording was opened", True, f"{seconds:.1f} s")

    # label, undo, and save it
    status = "document.getElementById('save-status').textContent"
    press(window, "2", 19, command=False)
    check(
        "a key labels an epoch",
        lambda: window.evaluate_js(status) == "Unsaved changes",
    )
    press(window, "z", 6)
    can_undo = (
        "document.getElementById('undo').getAttribute('aria-disabled') !== 'true'"
    )
    check("ctrl/cmd + Z undoes it", lambda: not window.evaluate_js(can_undo))
    press(window, "2", 19, command=False)
    press(window, "s", 1)
    wait(window, f"{status}.startsWith('Saved')", 20)
    check("ctrl/cmd + S saves", saved.exists(), window.evaluate_js(status))
    check(
        "the dialog started next to the recording",
        dialogs[-1] == (str(folder), saved.name),
    )
    lines = saved.read_text().splitlines()
    check(
        "the label file is correct",
        lines[:3] == ["brain_state", "2", "-1"],
        str(len(lines)),
    )
    press(window, "3", 20, command=False)
    press(window, "s", 1)
    check(
        "saving again updates the file",
        lambda: saved.read_text().splitlines()[1] == "3",
    )
    check("saving again doesn't ask", len(dialogs) == 2)

    # score it automatically, using the included model and a few labels
    window.evaluate_js("""document.getElementById('open-automatic').click(), 0""")
    model_status = "document.getElementById('model-status')"
    error = "document.getElementById('automatic-error')"
    seconds = wait(window, f"{model_status}.hidden || !{error}.hidden")
    problem = window.evaluate_js(f"{error}.hidden ? '' : {error}.textContent")
    check("the included model was opened", problem == "", f"{seconds:.1f} s {problem}")
    window.evaluate_js("document.querySelector('#automatic [type=submit]').click(), 0")
    wait(window, f"!{error}.hidden")
    problem = window.evaluate_js(f"{error}.textContent")
    check("calibration needs labels", "are required" in problem, problem)
    opened[0] = folder / "calibration.csv"
    window.evaluate_js("document.getElementById('calibration-file').click(), 0")
    wait(window, "document.getElementById('calibration-file').files.length === 1")
    window.evaluate_js("document.querySelector('#automatic [type=submit]').click(), 0")
    seconds = wait(
        window, f"!document.getElementById('automatic').open || !{error}.hidden"
    )
    problem = window.evaluate_js(f"{error}.hidden ? '' : {error}.textContent")
    check("the recording was scored", problem == "", f"{seconds:.1f} s {problem}")
    opened[0] = recording
    press(window, "s", 1)
    check(
        "every epoch has a label",
        lambda: "-1" not in saved.read_text().split(),
        saved.read_text().splitlines()[1],
    )

    # try to close it with unsaved changes
    questions = []

    def refuse(title, _):
        questions.append(title)
        return False

    window.create_confirmation_dialog = refuse
    press(window, "1", 18, command=False)
    window.evaluate_js("document.querySelector('.theme').click(), 0")
    time.sleep(1.5)
    check("closing is delayed", app._on_closing() is False)
    check("closing asks about unsaved changes", lambda: len(questions) == 1)
    check("the window stays open if the user cancels", not app.is_closing)
    if sys.platform == "darwin" and options.gui is None:
        press(window, "w", 13)
        time.sleep(1)
        check("cmd + W asks before closing", len(questions) == 2 and not app.is_closing)
    window.create_confirmation_dialog = lambda *_: True
    app.close()


def make_training_folder(folder):
    """Create a folder with a recording and labels, which aren't realistic"""
    data = folder / "training" / "Day1"
    data.mkdir(parents=True)
    shutil.copy(folder / "recording.parquet", data)
    n_samples = len(pd.read_parquet(data / "recording.parquet"))
    labels = np.resize([1, 2, 3], round(n_samples / (512 * 2.5)))
    pd.DataFrame({"brain_state": labels}).to_csv(data / "labels.csv", index=False)


def check_training(window, folder):
    """Train a model with one recording"""
    model = folder / "model.pth"
    data = folder / "training" / "Day1"
    recording, labels = data / "recording.parquet", data / "labels.csv"
    answers = {".parquet": recording, ".csv": labels}

    def answer(kind, directory="", save_filename="", file_types=(), **_):
        if save_filename:
            return (str(model),)
        # only recordings can be Parquet files
        kind = ".parquet" if ".parquet" in file_types[0] else ".csv"
        return (str(answers[kind]),)

    window.create_file_dialog = answer
    click(window, "training-tab")
    fill(window, "workspace-sampling-rate", 512)
    click(window, "choose-recording")
    wait_for_text(window, "details-status", "To train a model, choose a label file.")
    start = "document.getElementById('start-training')"
    check("labels are needed", window.evaluate_js(f"{start}.disabled"))
    click(window, "choose-labels")
    wait(window, f"!{start}.disabled")
    status = get_text(window, "details-status")
    check("the recording is ready", status == "Ready for training.", status)

    # add it again, by dropping it on the window
    click(window, "remove-recording")
    wait_for_text(window, "details-recording", "None")
    names = window.evaluate_js(NAMES)
    check("the last recording was cleared", names == ["Recording 1"], str(names))
    drop(window, recording, labels)
    wait(window, f"!{start}.disabled")
    location = get_text(window, "details-recording")
    check("a recording can be dropped", location == str(recording), location)
    names = window.evaluate_js(NAMES)
    check("it was used for the empty one", names == ["Recording 1"], str(names))
    location = get_text(window, "details-labels")
    check("its labels can be dropped with it", location == str(labels), location)
    failed = has_new_error(window)
    drop(window, data)
    wait(window, failed)
    problem = get_message(window)
    check("folders can't be dropped", "Folders" in problem, problem)

    # cancel it, which closes the connection to Python
    window.evaluate_js(f"{start}.click(), 0")
    progress = "document.querySelector('#workspace-progress progress')"
    is_training = "document.getElementById('workspace-progress').textContent.includes('Training…')"
    wait(window, f"{is_training} && {progress}.value > 0")
    check("training started", model_lock.locked())
    click(window, "cancel-action")
    check("training can be canceled", lambda: not model_lock.locked())
    check(
        "the page is ready to start again",
        lambda: window.evaluate_js(is_hidden("workspace-progress")),
    )

    failed = has_new_error(window)
    finished = f"!{is_hidden('training-result')} || {failed}"
    window.evaluate_js(f"{start}.click(), 0")
    seconds = wait(window, finished, 200)
    failed = window.evaluate_js(failed)
    problem = get_message(window) if failed else ""
    check("a model was trained", not failed, f"{seconds:.1f} s {problem}")
    click(window, "save-model")
    check(
        "the model was saved",
        lambda: get_message(window) == f"Saved the model to {folder / 'model.pth'}",
    )
    check("the model can be opened", load_model(str(model))[1] == 2.5)

    # these can have an even number of epochs
    model = folder / "real-time.pth"
    is_even_disabled = (
        "document.querySelectorAll('#epochs-per-image option')[1].disabled"
    )
    check("default models need an odd number", window.evaluate_js(is_even_disabled))
    fill(window, "model-type", "real-time")
    check("real-time models don't", not window.evaluate_js(is_even_disabled))
    fill(window, "epochs-per-image", 10)
    window.evaluate_js(f"{start}.click(), 0")
    wait(window, is_hidden("training-result"))
    wait(window, finished, 200)
    click(window, "save-model")
    check(
        "a real-time model was saved",
        lambda: get_message(window) == f"Saved the model to {folder / 'real-time.pth'}",
    )
    metadata = load_model(str(model))[2:4]
    check("its type is correct", metadata == (10, "real-time"), str(metadata))
    fill(window, "model-type", "default")
    shown = window.evaluate_js("document.getElementById('epochs-per-image').value")
    check("the number of epochs is odd again", shown == "9", shown)


def make_edf(path, labels):
    """Create an EDF file with a minute of noise in each channel"""
    n_channels, n_records, rate = len(labels), 60, 256
    fields = [
        (labels, 16), ("", 80), ("uV", 8), (-100, 8), (100, 8), (-32768, 8), (32767, 8),
        ("", 80), (rate, 8), ("", 32),
    ]  # fmt: skip
    header = "0".ljust(8) + " " * 160 + "01.01.2600.00.00"
    header += str(256 * (n_channels + 1)).ljust(8) + " " * 44
    header += str(n_records).ljust(8) + "1".ljust(8) + str(n_channels).ljust(4)
    for value, width in fields:
        values = value if isinstance(value, list) else [value] * n_channels
        header += "".join(str(v).ljust(width) for v in values)
    noise = np.random.default_rng(0).normal(0, 3000, (n_records, n_channels * rate))
    path.write_bytes(header.encode() + noise.astype("<i2").tobytes())


def check_channels(window, folder):
    """Channels in lists should be used, even if we would have guessed something else"""
    recording = folder / "recording.edf"
    make_edf(recording, ["EEG 1", "EEG 2", "EMG"])
    channels = {"eeg_channel": "EEG 2", "emg_channel": "EMG"}
    recordings = [Recording(1, str(recording), **channels)]
    path, saved = folder / "edf.json", folder / "saved_edf.json"
    save_recording_list(str(path), recordings)
    drop(window, path)
    wait(window, f"!{is_hidden('details-channels')}")
    menu = "document.getElementById('details-eeg')"
    shown = window.evaluate_js(f"{menu}.selectedOptions[0].textContent")
    check("the channel is from the list", shown.startswith("EEG 2"), shown)
    window.create_file_dialog = lambda *_, **__: (str(saved),)
    click(window, "save-list")
    check("the list with channels was saved", saved.exists)
    check("its channels are correct", load_recording_list(str(saved)) == recordings)


def check_calibration(window, folder):
    """Create a calibration file for the recording that's selected"""
    path = folder / "new_calibration.csv"
    names = []

    def answer(kind, directory="", save_filename="", **_):
        names.append(save_filename)
        return (str(path),)

    window.create_file_dialog = answer
    failed = has_new_error(window)
    click(window, "create-calibration")
    location = json.dumps(str(path))
    element = "document.getElementById('details-calibration')"
    seconds = wait(window, f"{element}.textContent === {location} || {failed}")
    problem = get_message(window) if window.evaluate_js(failed) else ""
    check("a calibration file was created", problem == "", f"{seconds:.1f} s {problem}")
    check("its name was suggested", names == ["recording_calibration.csv"], str(names))
    # it has the same labels as the one from make_calibration_file()
    actual, expected = (
        pd.read_csv(folder / name)
        for name in ("new_calibration.csv", "calibration.csv")
    )
    check("it's correct", np.allclose(actual, expected, rtol=1e-3))


def check_batch(window, folder):
    """Score a list of recordings, and then look at one of them"""
    old, new = folder / "old.csv", folder / "training" / "Day1" / "new.csv"
    calibration = str(folder / "calibration.csv")
    recordings = [
        Recording(1, str(folder / "recording.parquet"), str(old), calibration, 512),
        Recording(2, str(new.with_name("recording.parquet")), str(new), "", 512),
    ]
    shutil.copy(folder / "training" / "Day1" / "labels.csv", old)
    old_contents = old.read_bytes()
    path = folder / "list.json"
    save_recording_list(str(path), recordings)

    click(window, "batch-tab")
    drop(window, path)
    start = "document.getElementById('start-batch')"
    is_ready = f"{is_hidden('batch-model-status')} && !{start}.disabled"
    wait(window, f"{NAMES}.length === 2 && {is_ready}")
    text = window.evaluate_js(f"{start}.textContent")
    check("a list can be dropped", text == "Score 1 of 2 recordings", text)
    window.create_file_dialog = lambda *_, **__: (calibration,)
    window.evaluate_js("document.querySelectorAll('#recording-list li')[1].click(), 0")
    location = get_text(window, "details-labels")
    check("the second one was selected", location.startswith(str(new)), location)
    click(window, "choose-calibration")
    wait(window, f"{start}.textContent === 'Score' && {is_ready}")

    # the second one doesn't have labels yet, but the first one does
    click(window, "create-calibration")
    problem = get_message(window)
    check("calibration needs a label file", "label file first" in problem, problem)
    select = "document.querySelectorAll('#recording-list li')"
    window.evaluate_js(f"{select}[0].click(), 0")
    window.evaluate_js(
        "document.querySelector('#message-log > div:last-child button').click(), 0"
    )
    selected = window.evaluate_js(f"{select}[1].getAttribute('aria-selected')")
    check("a message can select its recording", selected == "true", selected)
    window.evaluate_js(f"{select}[0].click(), 0")
    check_calibration(window, folder)
    recordings[0].calibration_file = str(folder / "new_calibration.csv")
    window.evaluate_js(f"{select}[1].click(), 0")
    wait(window, is_ready)
    window.evaluate_js(f"{start}.click(), 0")
    dialog = "document.getElementById('confirm')"
    wait(window, f"{dialog}.open")
    items = (
        f"[...{dialog}.querySelectorAll('li')].map((item) => item.textContent).join()"
    )
    names = window.evaluate_js(items)
    check("files that would be replaced are listed", names == str(old), names)
    check("nothing has changed yet", old.read_bytes() == old_contents)
    failed = has_new_error(window)
    window.evaluate_js(f"{dialog}.querySelectorAll('button')[1].click(), 0")
    newest = "document.querySelector('#message-log > div:last-child').textContent"
    seconds = wait(window, f"{newest}.includes(' scored.') || {failed}")
    text = get_message(window)
    check("both were scored", text == "2 recordings were scored.", f"{seconds:.1f} s")
    labels = [pd.read_csv(name) for name in (old, new)]
    same = labels[0]["brain_state"].equals(labels[1]["brain_state"])
    check("the labels are the same", same)
    check("every epoch has a label", (labels[0]["brain_state"] > 0).all())

    saved = folder / "saved.json"
    window.create_file_dialog = lambda *_, **__: (str(saved),)
    click(window, "save-list")
    check("the list was saved", saved.exists)
    recordings[1].calibration_file = calibration
    check("the list is correct", load_recording_list(str(saved)) == recordings)

    # the page is reloaded after closing a recording, but these should still be there
    messages = get_text(window, "message-log")
    check("saving labels was logged", f"Saved labels to {new}" in messages, messages)
    click(window, "open-recording")
    wait(window, f"!{is_hidden('scoring')}")
    name = get_text(window, "label-name")
    check("a recording in the list can be opened", name == new.name, name)
    click(window, "close-recording")
    wait(window, f"!{is_hidden('workspace')}")
    wait_for_text(window, "details-status", "Scored.")
    location = get_text(window, "details-calibration")
    check("the list is the same after closing it", location == calibration, location)
    text = get_text(window, "message-log")
    check("the messages are the same", text == messages, text)
    click(window, "training-tab")
    warning = is_hidden("training-warning")
    check("labels from a model are noticed", not window.evaluate_js(warning))
    click(window, "batch-tab")


def second_run(app, folder):
    window = app.window
    window.create_file_dialog = lambda *_, **__: (str(folder / "recording.parquet"),)
    wait(window, "!!document.getElementById('workspace')")
    check(
        "the settings are kept",
        window.evaluate_js("document.documentElement.dataset.theme") == "dark",
    )
    # first_run() turned this off
    check("updates aren't checked if that's turned off", fetches == [])
    hidden = window.evaluate_js(is_hidden("update"))
    check("there isn't a message about them", hidden)

    check_training(window, folder)
    check_batch(window, folder)
    # that reloaded the page, so this also checks that drops still work afterwards
    drop(window, folder / "model.pth")
    is_chosen = "document.getElementById('batch-use-model-file').checked"
    wait(window, f"{is_chosen} && {is_hidden('batch-model-status')}")
    name = window.evaluate_js(
        "document.getElementById('batch-model-file').files[0].name"
    )
    check("a model can be dropped", name == "model.pth", name)
    check_channels(window, folder)

    click(window, "remove-recording")
    wait_for_text(window, "details-recording", "None")
    labels = folder / "recording_labels.csv"
    drop(window, labels, folder / "recording.parquet")
    wait_for_text(window, "details-labels", labels)
    click(window, "open-recording")
    wait(window, f"!{is_hidden('scoring')}")
    check(
        "unsaved labels can be restored",
        lambda: window.evaluate_js("document.getElementById('recover').open"),
    )

    # save them to the file that was dropped
    questions = []
    window.create_file_dialog = lambda *_, **__: questions.append("save")
    window.evaluate_js("document.getElementById('recover-restore').click(), 0")
    old = pd.read_csv(labels)
    press(window, "s", 1)
    check(
        "labels are saved to the file they came from",
        lambda: pd.read_csv(labels)["brain_state"][0] == 1,
        f"{old['brain_state'][0]} -> 1",
    )
    new = pd.read_csv(labels)
    check(
        "only that label changed",
        new["brain_state"][1:].equals(old["brain_state"][1:]),
    )
    # confidence scores are rounded when they're stored
    difference = (new["confidence_score"] - old["confidence_score"]).abs().max()
    check("the confidence scores are the same", difference < 1e-4, f"{difference:.1g}")
    check("saving doesn't ask for a location", questions == [])
    app.close()


def run(folder, function):
    # don't use the real settings
    updates = Updates(fetch_files)
    installation = Installation(folder / "update")
    app = App(
        folder / "storage.json",
        folder / "config.json",
        updates=updates,
        installation=installation,
    )

    def run_safely():
        try:
            function(app, folder)
        except Exception as error:
            check(f"finished ({type(error).__name__}: {error})", False)
            app.is_closing = True
            app.window.destroy()

    def give_up():
        print("FAIL took too long", flush=True)
        os._exit(1)

    timer = threading.Timer(280, give_up)
    timer.daemon = True
    timer.start()
    app.run(run_safely, gui=options.gui)


if options.installed:
    package = Path(accusleepy.__file__).resolve().parent
    is_installed = package.parent.name == "site-packages"
    check("the installed package is used", is_installed, package)
    check("its own page is used", package / "window" / "page" == PAGE, PAGE)

if options.restarted_in:
    run(options.restarted_in, second_run)
else:
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name).resolve()
        shutil.copy(options.recording, folder / "recording.parquet")
        make_calibration_file(folder)
        make_training_folder(folder)
        make_config(folder)
        run(folder, first_run)
        # a window can only be opened once in each process
        command = [sys.executable, *sys.argv, "--restarted-in", str(folder)]
        if subprocess.run(command).returncode != 0:
            failures.append("second run")
print("failures:", failures)
sys.exit(1 if failures else 0)
