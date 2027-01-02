# AccuSleePy web app

An interface for labeling recordings manually or automatically, and training classification
models. It's used in two ways: the hosted app at https://accusleep.info, and the desktop app, which
shows it in a [native window](#native-window). The hosted app is entirely static, and recordings
never leave the user's computer.

Current versions of Chrome, Firefox, and Safari are supported. Only Chrome (and
others based on it, like Edge) can save to the same file repeatedly. The others
download a new copy each time, and the app explains this to the user.

## Development

This requires Node 20.19 or later.

```shell
cd web
npm install
npm run dev
```

The first run downloads numpy and scipy for [Pyodide](https://pyodide.org)
(about 17 MB) to `public/pyodide`.

| Command | Purpose |
|---|---|
| `npm run dev` | Start a development server |
| `npm run build` | Check types and create the static site in `dist/` |
| `npm run build:package` | Do the same thing, and copy the page into the Python package |
| `npm run lint` | Check for common mistakes and formatting |
| `npm run format` | Fix formatting |
| `npm test` | Run the unit tests |
| `npm run test:e2e` | Test the contents of `dist/` in Chromium, Firefox, and WebKit |

The browser tests need `npm run build` first, and `npx playwright install` the
first time.

## Deployment

When changes are pushed to `main`, `.github/workflows/web.yml` runs the tests. If they
all pass, it publishes the build to GitHub Pages. This requires the source to be
"GitHub Actions" in the Pages section of the repository's settings.

GitHub Pages hosts the app in a subdirectory, so all of its URLs have to be relative.
The browser tests check this.

## Test recordings

Run this from the root of the repository to generate a synthetic recording and
its labels. Files in `web/synthetic` are ignored by git.

```shell
poetry run python web/scripts/make_recording.py web/synthetic/short.parquet
```

The script's `--help` has the command for the 48-hour stress test.

The sample recording in `public/sample`, which visitors to the hosted app can try, is real. It's the
first hour of Mouse01, Day1 from the 4-hour recordings in the
[public AccuSleep dataset](https://osf.io/py5eb/), created by
`scripts/make_sample.py`. If you change its settings, update `SAMPLE` in `src/main.ts`.

`scripts/make_test_model.py` creates the classification model used by the tests. Its
weights are random, so its labels are meaningless. `scripts/make_expected_scores.py`
scores the sample recording with `accusleepy/services.py`, which uses PyTorch, and a browser test checks that
the web app gets the same results. `scripts/make_training_fixture.py` trains a model for a
few steps with PyTorch, and a unit test checks that the web app does the same thing. Run
`npm run format` after creating any of these files.

To see how long it takes to load files and update the plots, add `?performance`
to the URL. This also lets the browser tests see the app's state.

## Native window

The same page can be shown in a window, where Python opens and scores recordings and trains models,
instead of Pyodide and ONNX Runtime. This is the desktop app, which people install from PyPI.
After `npm run build`, run this from the root of the repository:

```shell
poetry run python -m accusleepy
```

`tests/window/check.py` opens the window and checks that everything works in the system's web
engine. It answers the file dialogs itself, and doesn't use your own settings.
`.github/workflows/window.yml` runs it on macOS, Windows, and Linux, with the package installed instead
of using the repository.

`tests/window/check_update.py` checks that an installed copy can update itself, from one test version to
another. It replaces the package in the environment that it uses, so make a new one for it:

```shell
python -m venv environment
environment/bin/python -m pip install dist/*.whl
environment/bin/python tests/window/check_update.py dist/*.whl
```

Add `--by-hand` to click the buttons yourself. To do that on another computer, copy the wheel, `check_update.py`,
and `packages.py` to the same folder.

### Building the package

The wheel needs the page, which isn't committed. From the root of the repository:

```shell
(cd web && npm install && npm run build:package)
poetry build
python web/scripts/check_package.py dist
```

This copies `dist/` to `accusleepy/window/page`, without the parts that only the hosted app uses, like
Pyodide and the sample recording. The copy is only for building the package. In the repository, the window always uses `web/dist`.
`check_package.py` fails if the page is missing. `.github/workflows/build.yml` does all of this for pull
requests and releases, and saves the wheel so that it can be tried. Installing AccuSleePy directly from
GitHub doesn't include the page.

## Trained models

`public/models` has a trained model for each epoch length in `INCLUDED_EPOCH_LENGTHS`
(in `src/model.ts`), so that people can score recordings without training their own.
They're the same as the ones at https://osf.io/py5eb/, but `ssann_2(5)s.pth` was
renamed. They use 9 epochs at a time, and their brain states are REM, wake, and NREM.

## How it works

- `src/backend.ts` describes what the page needs from the code that processes files. There are two versions:
  `src/worker/backend.ts` uses the web worker, and `src/local/backend.ts` uses Python on the same
  computer, when the page is in the native window.
- `src/local/` is the page's half of the native window, and `accusleepy/window/` is the other half.
  Python shows the file dialogs, and the page refers to files by ID, so it can only use the ones that
  the user chose. It also gets their locations, but only to display them.
  Signals are sent in blocks, and Python frees them afterwards. Its server only accepts requests from
  the window. `src/local/drop.ts` decides what to do with files that are dropped on the window. The
  page can't find out where those are either, so Python gets the drop event from pywebview.
- Labels are saved to the file they came from in the native window, unless it has other columns that
  would be lost. Browsers don't let the page do this.
- `src/worker/` runs in a web worker. It reads the files, then uses Pyodide to
  run the same preprocessing code as the desktop app (`accusleepy/preprocessing.py`
  and the modules it needs, which are copied into the page during the build).
  Signals are stored outside of Python, and passed in one chunk at a time.
- `src/worker/inference.ts` runs classification models with ONNX Runtime. Its WebAssembly
  file is only downloaded when someone opens a model. Users open the same `.pth` files as in the
  desktop app: `accusleepy/model_file.py` gets the weights, which are inputs to a fixed
  ONNX file, `ssann.onnx`. If the layers in `accusleepy/models.py` ever change, update
  `scripts/make_model_graph.py` and run it.
- `src/workspace.ts` is the screen with a list of recordings, and the things that can be done with all of
  them. It's the first screen in the native window. In the hosted app, it's only for training models.
  Closing a recording reloads the page, so in the native window, the list is kept in session storage.
- `src/recordings.ts` is the list, and the panel with the details of the recording that's selected. There's always
  at least one recording in the list, which might not have any files yet. Their names are only numbers. In the
  native window, it can open and save lists of recordings, including ones from versions before 1.0.0. Lists also
  have the names of the channels to use in EDF files.
- `src/message-log.ts` is the box with messages on that screen. In the native window, it's in session storage too. The
  messages are about things that happened. Anything that's true until the user changes something, like why a button
  is disabled, is shown next to what it's about instead, where it can't move the controls. If a message is about a
  problem with a recording, it has a button for selecting it.
- `src/training.ts` trains a model with the recordings in the list. It keeps the processed version of each
  one, so that nothing has to be processed twice. In the native window, Python keeps them.
- `src/batch.ts` scores all of the recordings in the list. This is only in the native window, because it
  saves labels next to each recording. Python processes, scores, and saves one recording at a time
  (`score_file()` in `accusleepy/window/scoring.py`), and the page only gets the labels.
- `src/checking.ts` identifies files by their contents, and checks everything it can without reading the
  signals. In the native window, `identify_file()` in `accusleepy/recording_reader.py` identifies files.
- `src/worker/training.ts` trains models. ONNX Runtime can't calculate gradients in browsers, so `training_step.onnx` has
  a whole training step written out as ordinary operations. It's created by
  `scripts/make_training_graph.py`, and also depends on the layers. `accusleepy/training.py`
  creates the starting weights and calibrates confidence scores, and
  `accusleepy/model_file.py` saves the result as a `.pth` file. The native window trains models with
  PyTorch instead (`accusleepy/window/training.py`). Only the window can train
  models for real-time scoring.
- `src/automatic.ts` is the dialog for automatic scoring. It uses `src/worker/client.ts` to
  wait for the worker to open models, create calibration files, and score the recording.
  The worker keeps the spectrogram and EMG power in Python for this. `src/model.ts` checks
  that a model matches the recording and settings.
- `src/worker/preparation.ts` reads a recording and gets it ready to be plotted or used for
  training. Python only keeps track of one recording at a time, so training replaces the one
  that's open. The two can't happen together, since closing a recording reloads the page.
- `src/readers/` reads CSV, Parquet, and EDF files incrementally. The EEG and EMG can
  have different sampling rates in EDF files, and are never resampled to match.
- `src/channels.ts` has the menus for choosing which channels in an EDF file to use.
- `src/state.ts` keeps track of the labels, their history, and which epochs are
  visible.
- `src/shortcuts.ts` decides what each key does, and `src/scoring.ts` does it.
- `src/config.ts` has the settings. They're kept in the browser's local storage, or in
  `config.json` for the native window. The format is the same, and hasn't changed since before 1.0.0.
- `src/settings.ts` is the dialog for changing them. Each group of settings has an item in a list, and a
  panel. Errors from `src/config.ts` say which group they're about, so that the dialog can show it.
- `src/updates.ts` shows a message in the native window if there's a new version. `accusleepy/window/updates.py` gets
  the list of versions from PyPI once, when the window opens, and explains how to install the new one. The setting
  for this is `check_for_updates`. Tests replace the function that contacts PyPI.
- If the user clicks "Update and restart", `accusleepy/window/installation.py` downloads everything that would
  change, while the window is still open. After the window closes, `accusleepy/window/installer.py` installs it in
  another process, and opens the app again. That only uses the standard library, since the other packages could be
  replaced. If the app can't open anymore, it explains what to do in the browser. On Linux, that page comes from
  a local server that runs for an hour, since Ubuntu's version of Firefox can't open files in hidden folders. pip's
  output is in `log.txt`, in the `update` folder of the user's cache folder for AccuSleePy.
- `src/recovery.ts` keeps a copy of unsaved labels in local storage, so they can be
  restored if the page closes or an export is canceled. Recordings are never stored.
- `src/storage.ts` chooses where to keep everything except the settings. The native window can't use local storage, so
  Python keeps it in a file.
- The user guides are in `index.html`. There's one for the first screen, and one for scoring manually.
- `src/plots/` draws everything on canvases. Moving between epochs and changing
  labels never involves Python.
