"""Create the sample recording that's included with the web app

Usage, from the root of the repository:

    poetry run python web/scripts/make_sample.py recording.parquet labels.csv

The input is a recording at 512 Hz, with labels for 2.5-second epochs. The output
is the beginning of the recording, at 256 Hz. Values are rounded to whole numbers,
which makes the file about five times smaller. Epochs near the end are left
undefined, so that visitors can try to score them.
"""

import argparse
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet
from scipy.signal import resample_poly

from accusleepy.constants import EEG_COL, EMG_COL, UNDEFINED_LABEL
from accusleepy.fileio import load_labels, load_recording, save_labels

OUTPUT_FOLDER = Path(__file__).parents[1] / "public" / "sample"
INPUT_SAMPLING_RATE = 512
DOWNSAMPLING_FACTOR = 2
EPOCH_LENGTH = 2.5
MINUTES = 60
UNDEFINED_MINUTES = 15


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("recording", help="recording file")
    parser.add_argument("labels", help="label file")
    args = parser.parse_args()

    n_samples = MINUTES * 60 * INPUT_SAMPLING_RATE // DOWNSAMPLING_FACTOR
    columns = {}
    for name, signal in zip(
        [EEG_COL, EMG_COL], load_recording(args.recording), strict=True
    ):
        # this includes an anti-aliasing filter
        downsampled = resample_poly(signal, 1, DOWNSAMPLING_FACTOR)
        columns[name] = np.rint(downsampled[:n_samples]).astype(np.int32)

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    pa.parquet.write_table(
        pa.table(columns),
        OUTPUT_FOLDER / "sample.parquet",
        compression="zstd",
        use_dictionary=False,
        column_encoding="DELTA_BINARY_PACKED",
    )

    labels = load_labels(args.labels)[0][: round(MINUTES * 60 / EPOCH_LENGTH)].copy()
    labels[-round(UNDEFINED_MINUTES * 60 / EPOCH_LENGTH) :] = UNDEFINED_LABEL
    save_labels(labels, str(OUTPUT_FOLDER / "sample_labels.csv"))


if __name__ == "__main__":
    main()
