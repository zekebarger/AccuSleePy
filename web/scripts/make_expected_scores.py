"""Score the sample recording with the desktop app's code, for the web app's tests

Usage, from the root of the repository:

    poetry run python web/scripts/make_expected_scores.py

This uses the sample's own labels for calibration, and the included model.
"""

import tempfile
from pathlib import Path

import pandas as pd

from accusleepy.brain_state_set import BrainState, BrainStateSet
from accusleepy.constants import CONFIDENCE_SCORE_COL, UNDEFINED_LABEL
from accusleepy.fileio import EMGFilter, Recording
from accusleepy.models import load_model
from accusleepy.services import LoadedModel, create_calibration, score_recording_list

WEB_FOLDER = Path(__file__).parents[1]
SAMPLE_FOLDER = WEB_FOLDER / "public" / "sample"
MODEL = WEB_FOLDER / "public" / "models" / "ssann_2.5s.pth"
OUTPUT = WEB_FOLDER / "tests" / "fixtures" / "sample_scores.csv"
EPOCH_LENGTH = 2.5
MIN_BOUT_LENGTH = 5
SAMPLING_RATE = 256


def main():
    model, epoch_length, epochs_per_img, _, brain_states = load_model(str(MODEL))
    assert epoch_length == EPOCH_LENGTH
    brain_state_set = BrainStateSet(
        [BrainState(**state) for state in brain_states], UNDEFINED_LABEL
    )
    emg_filter = EMGFilter(order=8, bp_lower=20, bp_upper=50)
    with tempfile.TemporaryDirectory() as folder:
        recording = Recording(
            recording_file=str(SAMPLE_FOLDER / "sample.parquet"),
            label_file=str(SAMPLE_FOLDER / "sample_labels.csv"),
            calibration_file=str(Path(folder) / "calibration.csv"),
            sampling_rate=SAMPLING_RATE,
        )
        result = create_calibration(
            recording,
            EPOCH_LENGTH,
            brain_state_set,
            emg_filter,
            recording.calibration_file,
        )
        assert result.success, result.error
        # don't overwrite the sample
        recording.label_file = str(OUTPUT)
        OUTPUT.unlink(missing_ok=True)
        result = score_recording_list(
            recordings=[recording],
            loaded_model=LoadedModel(model, epoch_length, epochs_per_img),
            epoch_length=EPOCH_LENGTH,
            only_overwrite_undefined=False,
            save_confidence_scores=True,
            min_bout_length=MIN_BOUT_LENGTH,
            brain_state_set=brain_state_set,
            emg_filter=emg_filter,
        )
        assert result.success and not result.warnings, result
    scores = pd.read_csv(OUTPUT)
    scores[CONFIDENCE_SCORE_COL] = scores[CONFIDENCE_SCORE_COL].round(5)
    scores.to_csv(OUTPUT, index=False)


if __name__ == "__main__":
    main()
