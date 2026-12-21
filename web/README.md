# AccuSleePy web app

A prototype of a browser-based interface for labeling recordings. It's phase 1
of the [web app plan](../docs/web-app-plan.md). The page is entirely static, and
recordings never leave the user's computer.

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
| `npm test` | Run the unit tests |
| `npm run test:e2e` | Test the contents of `dist/` in Chromium, Firefox, and WebKit |

The browser tests need `npm run build` first, and `npx playwright install` the
first time.

## Test recordings

Run this from the root of the repository to generate a synthetic recording and
its labels. Files in `web/synthetic` are ignored by git.

```shell
poetry run python web/scripts/make_recording.py web/synthetic/short.parquet
```

The script's `--help` has the command for the 48-hour stress test.

To see how long it takes to load files and update the plots, add `?performance`
to the URL.

## How it works

- `src/worker/` runs in a web worker. It reads the files, then uses Pyodide to
  run the same preprocessing code as the desktop app (`accusleepy/preprocessing.py`
  and the modules it needs, which are copied into the page during the build).
  Signals are stored outside of Python, and passed in one chunk at a time.
- `src/readers/` reads CSV and Parquet files incrementally.
- `src/state.ts` keeps track of the labels and which epochs are visible.
- `src/plots/` draws everything on canvases. Moving between epochs and changing
  labels never involves Python.
