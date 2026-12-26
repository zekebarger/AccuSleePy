"""Check that the window works in this operating system's web engine

    python tests/window/check.py RECORDING [--gui qt]

Run "npm run build" in web/ first. pytest doesn't run this, since it needs a display.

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
from accusleepy.window.app import App
from accusleepy.window.scoring import model_lock

parser = argparse.ArgumentParser()
parser.add_argument("recording", type=Path)
parser.add_argument("--gui")
parser.add_argument("--restarted-in", type=Path)
options = parser.parse_args()
failures = []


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


def check_settings(window, folder):
    """The settings should come from the same file as the Qt interface's"""
    window.evaluate_js("document.querySelector('[data-settings]').click(), 0")
    field = "document.getElementById('default-epochs-shown')"
    shown = window.evaluate_js(f"{field}.value")
    check("the settings came from config.json", shown == "7", shown)
    window.evaluate_js(f"""{field}.value = 9
      document.querySelector('#settings [type=submit]').click(), 0""")
    config = folder / "config.json"
    check(
        "changing the settings updates config.json",
        lambda: json.loads(config.read_text())["epochs_to_show"] == 9,
    )
    is_open = "document.getElementById('settings').open"
    check("the settings were closed", not window.evaluate_js(is_open))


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
    wait(window, "!!document.getElementById('open')")
    print("web engine:", window.evaluate_js("navigator.userAgent"))
    check("the page has a secure context", window.evaluate_js("isSecureContext"))
    check_server(app.server)

    hidden = [
        window.evaluate_js(f"document.getElementById('{name}').offsetParent === null")
        for name in ("welcome",)
    ]
    check("messages for the hosted app are hidden", all(hidden), str(hidden))

    check_settings(window, folder)

    # open a recording
    window.evaluate_js("document.getElementById('recording').click(), 0")
    size = recording.stat().st_size / 1e6
    seconds = wait(window, "document.getElementById('recording').files.length === 1")
    check(
        "recording was chosen with our dialog",
        True,
        f"{size:.0f} MB, {seconds:.2f} s",
    )
    window.evaluate_js("""document.getElementById('sampling-rate').value = 512
      document.getElementById('epoch-length').value = 2.5
      document.querySelector('#open [type=submit]').click(), 0""")
    seconds = wait(window, "!document.getElementById('scoring').hidden", 200)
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
    """Train a model, starting from the first screen"""
    model = folder / "model.pth"
    added = str(folder / "training" / "Day1" / "recording.parquet")
    text = "document.getElementById('{}').textContent"
    hidden = "document.getElementById('{}').hidden"

    def answer(kind, directory="", save_filename="", **_):
        return (str(model if save_filename else folder / "training"),)

    window.create_file_dialog = answer
    window.evaluate_js("document.getElementById('open-training').click(), 0")
    window.evaluate_js("""document.getElementById('training-sampling-rate').value = 512
      document.getElementById('add-folder').click(), 0""")
    row = "document.querySelector('#training-table tbody tr')"
    wait(window, f"!!{row}")
    name = window.evaluate_js(f"{row}.querySelector('th').textContent")
    check("a folder was added", name == added, name)
    start = "document.getElementById('start-training')"
    wait(window, f"!{start}.disabled")
    status = window.evaluate_js(f"{row}.textContent")
    check("the labels were matched and counted", "REM: " in status, status)

    # add it again, by dropping it on the window
    window.evaluate_js("document.getElementById('clear-training').click(), 0")
    check("the recording was removed", not window.evaluate_js(f"!!{row}"))
    drop(window, folder / "training")
    wait(window, f"!!{row} && !{start}.disabled")
    name = window.evaluate_js(f"{row}.querySelector('th').textContent")
    check("folders can be dropped", name == added, name)

    # cancel it, which closes the connection to Python
    window.evaluate_js(f"{start}.click(), 0")
    progress = "document.querySelector('#training-progress progress')"
    is_training = f"{text.format('training-progress')}.includes('Training…')"
    wait(window, f"{is_training} && {progress}.value > 0")
    check("training started", model_lock.locked())
    window.evaluate_js("document.getElementById('cancel-training').click(), 0")
    check("training can be canceled", lambda: not model_lock.locked())
    check(
        "the page is ready to start again",
        lambda: window.evaluate_js(hidden.format("training-progress")),
    )

    window.evaluate_js(f"{start}.click(), 0")
    finished = f"!{hidden.format('training-result')}"
    failed = f"!{hidden.format('training-error')}"
    seconds = wait(window, f"{finished} || {failed}", 200)
    problem = window.evaluate_js(text.format("training-error"))
    check("a model was trained", problem == "", f"{seconds:.1f} s {problem}")
    window.evaluate_js("document.getElementById('save-model').click(), 0")
    saved = text.format("model-save-status")
    check(
        "the model was saved",
        lambda: window.evaluate_js(saved) == "Saved to model.pth",
    )
    check("the model can be opened", load_model(str(model))[1] == 2.5)
    window.evaluate_js("document.getElementById('close-training').click(), 0")
    check(
        "the first screen is shown again",
        lambda: not window.evaluate_js(hidden.format("start")),
    )


def check_batch(window, folder):
    """Score a list of recordings, starting from the first screen"""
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

    window.evaluate_js("document.getElementById('open-batch').click(), 0")
    drop(window, path)
    row = "document.querySelectorAll('#batch-table tbody tr')"
    start = "document.getElementById('start-batch')"
    error = "document.getElementById('batch-error')"
    model_status = "document.getElementById('batch-model-status')"
    wait(window, f"{row}.length === 2 && {model_status}.hidden && !{start}.disabled")
    text = window.evaluate_js(f"{start}.textContent")
    check("a list can be dropped", text == "Score 1 of 2 recordings", text)
    window.create_file_dialog = lambda *_, **__: (calibration,)
    window.evaluate_js("""{
      const [menu] = document.querySelectorAll('tr:nth-child(2) [aria-label^="Calibration file"]')
      menu.value = 'choose'
      menu.dispatchEvent(new Event('input', { bubbles: true }))
    }""")
    wait(window, f"{start}.textContent === 'Score' && !{start}.disabled")
    window.evaluate_js(f"{start}.click(), 0")
    dialog = "document.getElementById('confirm')"
    wait(window, f"{dialog}.open")
    items = (
        f"[...{dialog}.querySelectorAll('li')].map((item) => item.textContent).join()"
    )
    names = window.evaluate_js(items)
    check("files that would be replaced are listed", names == str(old), names)
    check("nothing has changed yet", old.read_bytes() == old_contents)
    window.evaluate_js(f"{dialog}.querySelectorAll('button')[1].click(), 0")
    message = "document.getElementById('batch-message')"
    seconds = wait(window, f"!{message}.hidden || !{error}.hidden")
    text = window.evaluate_js(f"{message}.textContent + {error}.textContent")
    check("both were scored", text == "2 recordings were scored.", f"{seconds:.1f} s")
    labels = [pd.read_csv(name) for name in (old, new)]
    check("the labels are the same", labels[0].equals(labels[1]))
    check("every epoch has a label", (labels[0]["brain_state"] > 0).all())

    saved = folder / "saved.json"
    window.create_file_dialog = lambda *_, **__: (str(saved),)
    window.evaluate_js("document.getElementById('save-list').click(), 0")
    check("the list was saved", saved.exists)
    recordings[1].calibration_file = calibration
    check("the list is correct", load_recording_list(str(saved)) == recordings)
    window.evaluate_js("document.getElementById('close-batch').click(), 0")
    wait(window, "!document.getElementById('start').hidden")


def second_run(app, folder):
    window = app.window
    window.create_file_dialog = lambda *_, **__: (str(folder / "recording.parquet"),)
    wait(window, "!!document.getElementById('open')")
    check(
        "the settings are kept",
        window.evaluate_js("document.documentElement.dataset.theme") == "dark",
    )
    # this comes with the page
    window.evaluate_js("document.getElementById('open-sample').click(), 0")
    wait(window, "!document.getElementById('scoring').hidden")
    name = window.evaluate_js("document.getElementById('label-name').textContent")
    check("the sample recording can be opened", name == "sample_labels.csv", name)
    window.evaluate_js("document.getElementById('close-recording').click(), 0")
    wait(window, "document.getElementById('scoring').hidden")

    check_training(window, folder)
    check_batch(window, folder)
    # the page was reloaded after closing the sample, so this also checks that drops still work
    labels = folder / "recording_labels.csv"
    drop(window, folder / "model.pth")
    error = "document.getElementById('error')"
    wait(window, f"!{error}.hidden")
    problem = window.evaluate_js(f"{error}.textContent")
    check("other files can't be dropped here", "model.pth" in problem, problem)
    drop(window, labels, folder / "recording.parquet")
    selected = "['recording', 'labels'].map((id) => document.getElementById(id).files[0]?.name)"
    wait(window, f"!{selected}.includes(undefined)")
    names = window.evaluate_js(f"{selected}.join()")
    check("files can be dropped", names == f"recording.parquet,{labels.name}", names)
    check("the error is gone", window.evaluate_js(f"{error}.hidden"))
    window.evaluate_js("""document.getElementById('sampling-rate').value = 512
      document.getElementById('epoch-length').value = 2.5
      document.querySelector('#open [type=submit]').click(), 0""")
    wait(window, "!document.getElementById('scoring').hidden", 200)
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
    app = App(folder / "storage.json", folder / "config.json")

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
