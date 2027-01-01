# AccuSleePy

[![Supported Python versions](https://img.shields.io/pypi/pyversions/accusleepy)](https://pypi.org/project/accusleepy/)
[![PyPI version](https://img.shields.io/pypi/v/accusleepy)](https://pypi.org/project/accusleepy/)

## Description

AccuSleePy is a graphical user interface for scoring rodent sleep
using EEG and EMG recordings.
It offers the following improvements over the MATLAB version (AccuSleep):

- Up to 10 brain states can be configured through the user interface
- Classification models can be trained through the user interface
    - Model files contain useful metadata (brain state configuration,
      epoch length, number of epochs)
    - Models optimized for real-time scoring can be trained
- Confidence scores can be saved and visualized
- Lists of recordings can be saved and opened again for repeatable batch processing
- EDF files can be scored without converting them
- Labels can be undone and redone during manual scoring

If you use AccuSleep in your research, please cite our
[publication](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0224642):

Barger, Z., Frye, C. G., Liu, D., Dan, Y., & Bouchard, K. E. (2019). Robust, automated sleep scoring by a compact neural network with distributional shift correction. *PLOS ONE, 14*(12), 1–18.

The data and models associated with AccuSleep are available at https://osf.io/py5eb/

Please contact zekebarger (at) gmail (dot) com with any questions or comments about the software.


## Installation

A web version is now available at [accusleep.info](https://accusleep.info). It can score recordings manually or automatically, and train models. If you want to score recordings in batches or train models for real-time scoring, follow the instructions below to install the desktop app.

- make sure you have python 3.11, 3.12, 3.13, or 3.14 (but not 3.14.1)
- on Linux, install the system libraries that the app's window needs. For Ubuntu 24.04:
    - `sudo apt install python3-venv libxcb-cursor0`
    - on ARM computers, also run `sudo apt install libsnappy1v5 libminizip1t64`
- (recommended) create a new virtual environment (using
[venv](https://docs.python.org/3/library/venv.html),
[conda](https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html),
etc.)
- `pip install accusleepy`

Classification models for epoch lengths of 2.5, 4, 5, and 10 seconds are included.

There have been issues reported with installing pytorch on M1 Macs. Please contact us if you have trouble with this.


## Usage

`python -m accusleepy` will open the app.

To learn how to use it, click "Guide" at the bottom of the window. The screen for scoring a
recording manually has its own guide. If you don't have any recordings yet, you can try a sample
recording at [accusleep.info](https://accusleep.info).

Your settings are saved to a platform-specific location
(e.g., `~/Library/Application Support/accusleepy/config.json` on macOS)

## Developer guide
If you want to contribute to the project or modify the code for your own use,
please consult the [developer guide](docs/developer_guide.md).

## Changelog

- 1.0.0: New desktop interface, EDF support, built-in classification models,
    in-app updates. **`accusleepy.gui` was removed.**
- 0.14.0: Automatic scoring and model training in the web app, more accurate confidence scores, bugfixes
- 0.13.1: First version of web app, improve memory efficiency, bugfixes
- 0.13.0: Add support for python 3.14, use cross-platform visual style
- 0.12.0-0.12.2: Bugfixes, more plot interactivity
- 0.11.2: Simplify GUI editing
- 0.11.1: Add integration tests
- 0.11.0: Store config file in a user directory
- 0.10.0-0.10.1: Improved zoom behavior, updated dependencies
- 0.7.0-0.9.3: Bugfixes, code cleanup, additional config settings
- 0.6.0: Confidence scores can now be displayed and saved. Retraining your models is recommended
    since the new calibration feature will make the confidence scores more accurate.
- 0.4.5: Add support for python 3.13, **remove support for python 3.10.**
- 0.1.0-0.4.4: Early development versions

## Screenshots

List of recordings
![A list of recordings, with options for scoring all of them automatically](docs/images/recordings.png)

Manual scoring
![A recording's brain states, EEG spectrogram, EMG power, and signals](docs/images/scoring.png)

## Acknowledgements

We would like to thank [Franz Weber](https://www.med.upenn.edu/weberlab/) for creating an
early version of the manual labeling interface. The code that
creates spectrograms comes from the
[Prerau lab](https://github.com/preraulab/multitaper_toolbox/blob/master/python/multitaper_spectrogram_python.py)
with only minor modifications.
Jim Bohnslav's [deepethogram](https://github.com/jbohnslav/deepethogram) served as an
incredibly useful reference when reimplementing this project in python.
The model calibration code added in version 0.6.0 comes from Geoff Pleiss'
[temperature scaling repo](https://github.com/gpleiss/temperature_scaling).
