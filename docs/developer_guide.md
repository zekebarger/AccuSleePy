# Developer guide

## Getting started

This project uses [Poetry](https://python-poetry.org/docs/#installation) for its dependencies, and
pre-commit hooks to maintain a consistent style. The interface is a web page, so building it
requires [Node](https://nodejs.org/) 20.19 or later.

1. Install Poetry and Node
2. Clone the repository, and set up a virtual environment
3. Run `poetry install` to install the dependencies
4. Run `pre-commit install` to set up the git hooks
5. Build the page:

   ```shell
   cd web
   npm install
   npm run build
   ```

6. Go back to the root of the repository, and run `poetry run python -m accusleepy`

This uses your real settings. To avoid that, add `--config` and `--storage`, each with the
location of a file to use instead. `--debug` adds the web engine's developer tools.

If you change anything in `web/`, run `npm run build` again to see it in the app.

## Where things are

| Folder | Contents |
|---|---|
| `accusleepy/` | Reading and processing recordings, scoring them, and training models |
| `accusleepy/window/` | The desktop app's window, and the local server that lets its page use Python |
| `web/` | The page. The desktop app and [accusleep.info](https://accusleep.info) both use it. |
| `tests/` | Tests for the Python code |

[`web/README.md`](../web/README.md) explains how the page works, how it communicates with Python, how
to run its tests, and how to build the package.

People also use the modules in `accusleepy/` in their own code, like for
[real-time scoring](../accusleepy/real_time_scoring_example.py), so avoid changing how they work.

## Before opening a pull request

| Command | What it checks |
|---|---|
| `poetry run pytest` | The Python code |
| `poetry run ruff check` and `poetry run ruff format --check` | Its style |
| `npm run lint` and `npm test`, in `web/` | The page's style and unit tests |

GitHub also runs slower tests, which use real browsers and open the window on each operating system.
