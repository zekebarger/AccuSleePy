# Web app plan

Status: phase 1 is complete, and phase 2 is built but not deployed (see
[`web/`](../web/README.md)).

### Where we left off (December 21, 2026)

All of the planned phase 2 features work, and the automated tests pass. Saving has
been tried by hand in Safari, Firefox, and Chrome. The work is on the `web-app-plan`
branch, which has a draft pull request. Merging it to `main` will deploy it to GitHub
Pages (`.github/workflows/web.yml`).

Next steps:

1. Zeke: do more testing by hand (`npm run dev` in `web/`). Score a real recording for
   about 10 minutes, and note anything that's slower or more awkward than the desktop
   app. Then polish based on what we find.
2. Check that the tests pass on GitHub. Pull requests run them without deploying.
3. Zeke: when testing is finished, and before merging, turn on GitHub Pages. In the
   repository's settings, under Pages, set the source to "GitHub Actions". This is
   waiting on purpose. Until it's done, the deployment job will fail on `main`.
4. Merge, then try the sample at <https://zekebarger.github.io/AccuSleePy/>.
5. Move it to accusleep.info, which currently redirects to the project's GitHub page.
   Settings and unsaved labels are stored separately for each address, so do this
   before telling people about the app.

Playwright shouldn't be used to launch the installed copy of Firefox
(`channel: 'moz-firefox'`). Trying this seems to have triggered a pending update.

## Goals

1. **Hosted app:** a public page where anyone can score recordings with no
   installation, account, or setup. Manual labeling comes first, then
   calibration and automatic scoring.
2. **Modern interface:** a new design that isn't shaped by the original MATLAB
   GUIDE layout, eventually replacing the Qt interface on the desktop too.

### Requirements

- Recordings never leave the user's computer. The app is static files only,
  with no backend.
- Manual scoring feels at least as responsive as the current Qt window.
- Files are interchangeable with the desktop app: same recording, label, and
  calibration formats.
- The Qt app keeps working, and stays the supported version, until phase 4.

### Out of scope

- Model training in the browser
- Accounts, cloud storage, or collaborative scoring
- Phone support
- A redesign of the Qt interface (small, cheap fixes are fine)

## Architecture

```
Browser tab
├── UI thread (TypeScript)
│   ├── label state, undo/redo, keyboard shortcuts
│   ├── canvas plots
│   └── file open/save
└── Web Worker
    ├── Pyodide: existing accusleepy preprocessing code
    └── ONNX Runtime Web: model inference (phase 3)
```

Python runs when a recording is opened, calibrated, or scored. It is **not**
involved in moving between epochs, zooming, or labeling, so those interactions
never wait on it.

| Concern | Proposed choice | Reason |
|---|---|---|
| Language and build | TypeScript + Vite | Static output, little configuration |
| UI framework | None so far | The settings and menus only needed standard HTML elements; reconsider in phase 3 |
| Plots | Custom Canvas 2D | Few plot types, very specific interactions; use WebGL only if measurements call for it |
| Preprocessing | `accusleepy` in Pyodide | Reuses tested code and avoids numerical drift from a JavaScript port |
| Inference | ONNX Runtime Web | PyTorch isn't a practical dependency in the browser |
| Tests | Vitest + Playwright | Logic and browser behavior, respectively |
| Hosting | GitHub Pages | Free and static |

The code would live in `web/` in this repository, so the shared Python code and
its reference tests stay in sync.

## What the existing code gives us

**Reusable in Pyodide:** `signal_processing.py`, `multitaper.py`, `bouts.py`,
`validation.py`, `brain_state_set.py`, and the parsing in `fileio.py`. None of
these import Qt or PyTorch. The `multiprocess=True` argument passed to the
spectrogram function currently has no effect, so it isn't an obstacle.

**Needs small refactors in the Python package:**

- `classification.py` imports PyTorch at the top and mixes preprocessing with
  inference in `score_recording`. Move the image preparation and the conversion
  of model output to labels and confidence scores into a PyTorch-free module.
- `create_calibration` is in `services.py`, which imports the PyTorch model
  class. Make the calibration path importable without PyTorch.
- `create_upper_emg_signal`, `transform_eeg_emg`, and similar display helpers
  are in `gui/manual_scoring.py`, which imports Qt. Move the pure functions out.
- The package requires PyTorch and PySide6. In Pyodide, install the wheel
  without dependencies and load only the needed packages.

**Needs rewriting in TypeScript:** `ManualScoringWindow` and `MplWidget`
behavior. Port `decimate_for_display` (min/max per pixel column) for the
traces.

## Long recordings

Stress test: **48 hours at 1000 Hz**, EEG and EMG (172.8 million samples per
channel). This is higher than the sampling rate anyone needs, but it sets a
clear upper bound.

Estimated sizes, using 2.5 s epochs and 5 s spectrogram windows:

| Data | Size |
|---|---|
| Both signals, 32-bit | 1.4 GB |
| Both signals, 64-bit | 2.8 GB |
| Spectrogram window indices, all at once | 2.8 GB |
| Spectrogram windowed data, all at once | 2.8 GB |

Pyodide can address at most 4 GB, so the current whole-recording preprocessing
won't fit. Instead:

- Keep signals outside Pyodide as 32-bit arrays, and pass in one chunk at a time
  (start with about an hour).
- Compute the spectrogram in chunks, overlapped so that every window sees the
  same samples as before. Windows are independent, so results should match.
- Filter the EMG in overlapping chunks and discard the edges. This is an
  approximation, so choose the overlap by comparing with the unchunked result.
- Resample and trim to whole epochs without copying the full recording into
  Pyodide.
- Read files incrementally: Parquet by row group, CSV as a stream. Recommend
  Parquet for long recordings.
- Shrink the spectrogram to screen resolution when zoomed out. At about 69,000
  epochs, it is too wide to draw as a single canvas image.
- Offer optional downsampling on load (e.g. to 250 Hz, about 350 MB). Leave it
  off by default, since it loses trace detail and could slightly change scores.

Put chunked preprocessing in the shared Python code, so the desktop app's memory
use drops too.

## Phase 1: labeling prototype

Answers the main question: can this feel as good as the current window?

- [x] Scaffold `web/`
- [x] Generate synthetic recordings: a short one for development, and the
      48 h, 1000 Hz stress test (generated locally, not committed)
- [x] Open a recording (CSV or Parquet) and an optional label CSV
- [x] Enter sampling rate and epoch length
- [x] Add chunked spectrogram and EMG processing to the Python package, with
      tests against the current unchunked results
- [x] Preprocess in the worker, with progress and clear errors
- [x] Upper plots: labels, spectrogram, EMG power, current-epoch marker
- [x] Lower plots: EEG and EMG traces, labels
- [x] Arrow keys, digits, backspace, click to jump, scroll to zoom
- [x] Save labels to CSV

**Check before continuing:**

- [x] Side-by-side comparison with the Qt window on a real recording
- [x] Holding down an arrow key stays smooth (target: under 16 ms per update)
- [x] The 48 h, 1000 Hz Parquet recording opens without running out of memory on
      a 16 GB computer; record peak memory and load time in each browser
- [x] Moving between epochs is as fast in that recording as in a short one
- [x] First-load and preprocessing times are acceptable (for now; the download size
      could be revisited later)
- [x] Saved labels load correctly in the desktop app

If responsiveness or memory can't be fixed, stop here and reconsider.

### Phase 1 results

Measured on an M3 Mac with 16 GB of memory, using synthetic recordings and
browsers controlled by Playwright. Firefox and WebKit were Playwright's builds,
not the released Firefox and Safari.

| 48 h, 1000 Hz Parquet recording (2.8 GB) | Chrome | Firefox | WebKit |
|---|---|---|---|
| Time to open | 38 s | 44 s | 41 s |
| Peak memory, whole browser | 3.2 GB | 3.4 GB | 2.8 GB |
| Drawing one arrow key update, median | 1.3 ms | 3–4 ms | 1–2 ms |
| Key press to updated plots, median | 9–11 ms | 12–14 ms | 9–12 ms |

- With a key held down (30 presses per second), all three stayed at 60 frames
  per second. Updates took about as long in a 2 h recording, except that Firefox
  was slower there (13–14 ms to draw).
- Python takes 3–5 s to load from a local server. The download is about 30 MB,
  so the first visit will depend on the user's connection.
- Spectrograms, EMG power, and trace scaling match the desktop app to within
  single-precision rounding error.
- Lines with thousands of segments are very slow to draw as a single path
  without a GPU (about 200 ms), so traces are drawn as many small shapes.
- Parquet files are read by a JavaScript library (hyparquet), which keeps the
  signals out of Python's memory.
- The needed modules are copied from `accusleepy/` into the page, instead of
  installing a wheel. They can't get out of date, and pandas isn't needed.
- Pyodide, numpy, and scipy are hosted with the app instead of loaded from a CDN,
  so the page makes no requests to other sites.
- Not tested: CSV recordings longer than an hour, and Parquet files where
  one row group contains the whole recording. Row groups are read one at a time,
  so a very large one would need more memory.

## Phase 2: public labeling app

- [x] Remaining manual scoring features:
  - [x] Undo and redo
  - [x] Shift + digit, then drag to label a range; Escape to cancel
  - [x] Jump to next/previous different or undefined epoch
  - [x] Pan, zoom, and reset for traces; spectrogram brightness
  - [x] Epoch boundary markers, autoscroll, number of epochs shown
  - [x] Confidence score display, preserved on save
- [x] Editable brain states and EMG filter settings, stored in the browser, with
      import/export compatible with the desktop `config.json`
- [x] Label validation using the existing `validation.py` rules
- [x] Unsaved-changes warning and crash recovery (autosave to browser storage)
- [x] Explain how saving works in browsers that can't overwrite files
- [x] Sample recording so visitors can try it immediately
- [x] User guide, including a statement that data stays local
- [x] Keyboard and color accessibility pass
  - [x] Every action is available from the keyboard, except labeling a range and moving
        the EEG or EMG up and down
  - [x] Automated checks (axe) of each screen, in each browser
  - [x] Try it with simulated color blindness
  - [x] Try it with a screen reader (briefly, with VoiceOver)
- [x] CI for lint, tests, and build
- [x] Try the released versions of Firefox and Safari, and saving in Chrome. The
      automated tests use Playwright's builds, and can't use Chrome's file dialog.
- [ ] Deploy to GitHub Pages from `main`, then use accusleep.info
  - [x] Add a deployment workflow, and run the browser tests in a subdirectory like
        the one GitHub Pages uses
  - [ ] Turn on GitHub Pages and deploy, after more testing by hand
  - [ ] Use accusleep.info

### Phase 2 decisions

- No more work on screen reader support is planned, since scoring is an entirely visual
  process. The basic support that's already there seemed to work in VoiceOver.
- Chrome, Firefox, and Safari are fully supported.
- Firefox and Safari can't overwrite files, so saving downloads a new copy. This
  is explained before opening a recording, after saving, and in the guide. The
  button is also labeled "Export labels" there ("Download" sounded like the data had
  been uploaded). Both browsers have a setting that asks where to put each download,
  which lets the user replace the old file.
- Confidence scores describe the model's labels, so editing a label doesn't change
  its score. The desktop scoring code also keeps scores for epochs that the user
  labeled. (The desktop manual scoring window removes all scores when saving.)
- Ctrl + arrow keys switch desktops on a Mac, so U and Shift + U also jump to
  undefined epochs.
- Settings can only be changed before opening a recording, since some of them
  affect how it's processed.

**Done when:** someone who has never installed AccuSleePy can score a recording
from start to finish using only the page and its guide.

## Phase 3: calibration and automatic scoring

- [ ] Do the PyTorch-free refactors listed above
- [ ] Export models to ONNX with their metadata: epoch length, epochs per image,
      model type, brain states, and calibration status
- [ ] Include temperature scaling in the exported graph for calibrated models
- [ ] Add ONNX export to the desktop app, so users can convert `.pth` models
- [ ] Offer converted versions of the published models
- [ ] Create, save, and load calibration files
- [ ] Score a recording, with overwrite, confidence, and minimum bout length
      options
- [ ] Check compatibility between model, epoch length, and brain states

**Done when:** on reference recordings, browser and desktop labels match and
confidence scores agree within a small tolerance. Investigate any mismatched
label.

## Phase 4: desktop interface

- [ ] Serve the same frontend from a local Python server
      (`python -m accusleepy`), bound to localhost and protected by a token
- [ ] Put file access and computation behind an interface with two
      implementations: browser-only and local Python
- [ ] Add desktop-only features: recording lists, batch scoring, training
- [ ] Solve local file selection, since browsers don't expose real file paths
- [ ] Release alongside the Qt interface, gather feedback, then retire Qt

Revisit this phase after phase 2. A native window around the same frontend
(e.g. pywebview) may be a better fit, and would provide native file dialogs.

## Design direction

Organize the interface around what the user is trying to do, instead of showing
every control at once:

1. **Open:** drop in files, with sampling rate and epoch length alongside
2. **Score:** the plots take up most of the screen; secondary controls stay
   out of the way
3. **Automate:** calibration and automatic scoring appear when relevant
4. **Settings:** brain states, filter, and defaults, separate from daily work

Keep the existing shortcuts wherever the browser allows. Sketch the Open and
Score screens before starting phase 2.

## Risks

| Risk | Response |
|---|---|
| Plots feel slower than Qt | Test first, in phase 1; cache the spectrogram as an image and redraw only what changed |
| Long recordings exhaust memory | Process in chunks (see [Long recordings](#long-recordings)); stress test in phase 1; document per-browser limits if needed |
| Slow first load from Pyodide | Load it in the background while the user picks files, and cache it |
| Parquet support in Pyodide | Confirm early; otherwise read it with a JavaScript library |
| Results differ from desktop | Shared Python code plus reference tests in CI |
| Saving varies by browser | Save in place in Chrome and Edge; download a copy in Safari and Firefox |
| Browser reserves shortcuts | Ctrl/Cmd + W can't be reliably overridden, so rely on the unsaved-changes warning; test the others per browser |
| Two interfaces to maintain | Limit Qt to bug fixes and set a retirement point in phase 4 |

## Open questions

- [x] If a browser fails the 48 h, 1000 Hz stress test, what is the smallest limit
      we would accept there? *None of them failed.*
- [x] Which browsers must be fully supported? *Chrome, Firefox, and Safari.*
- [x] Is download-only saving acceptable in Safari and Firefox? *Yes, if it's clear
      to the user.*
- [x] Can a real recording be shared publicly as the sample, or should it be
      synthetic? *Real: an hour from the public AccuSleep dataset.*
- [x] Should the app live at a project GitHub Pages address or a custom domain?
      *accusleep.info, eventually.*

## First step

Build the phase 1 prototype with a synthetic recording. Start with the plots and
keyboard navigation, since responsiveness decides whether the rest is worth
doing.
