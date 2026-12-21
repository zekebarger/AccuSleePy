"""Generate synthetic EEG/EMG recordings for testing the web app

Examples, run from the root of the repository:

    # short recording for development
    poetry run python web/scripts/make_recording.py web/synthetic/short.parquet

    # stress test (creates a 2.8 GB file)
    poetry run python web/scripts/make_recording.py web/synthetic/stress.parquet \
        --hours 48 --sampling-rate 1000

The output has the same format as a real recording: a CSV or Parquet file with
"eeg" and "emg" columns. The brain states used to generate the signals are
saved next to it, as <name>_labels.csv.
"""

import argparse
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv
import pyarrow.parquet
from scipy.signal import butter, sosfilt

from accusleepy.fileio import save_labels

REM, WAKE, NREM = 1, 2, 3  # digits in the default configuration
# typical bout length (sec), and probabilities of the next state
BOUT_LENGTHS = {REM: 60, WAKE: 150, NREM: 180}
TRANSITIONS = {REM: {WAKE: 1.0}, WAKE: {NREM: 1.0}, NREM: {WAKE: 0.6, REM: 0.4}}
# amplitude of the EEG in each frequency band (Hz), and of the EMG
EEG_BANDS = {
    (0.5, 4): {REM: 15, WAKE: 25, NREM: 110},
    (6, 9): {REM: 60, WAKE: 25, NREM: 15},
}
BROADBAND_EEG = 12
EMG_AMPLITUDE = {REM: 6, WAKE: 45, NREM: 12}

EPOCHS_PER_CHUNK = 400


def make_labels(rng: np.random.Generator, n_epochs: int, epoch_length: float):
    """Generate a sequence of brain states with realistic bout lengths"""
    labels = np.empty(n_epochs, dtype=int)
    state = WAKE
    epoch = 0
    while epoch < n_epochs:
        bout = 1 + round(rng.exponential(BOUT_LENGTHS[state]) / epoch_length)
        labels[epoch : epoch + bout] = state
        epoch += bout
        state = rng.choice(
            list(TRANSITIONS[state].keys()), p=list(TRANSITIONS[state].values())
        )
    return labels


def make_chunks(rng, labels, samples_per_epoch: int, sampling_rate: float):
    """Generate the signals a few epochs at a time"""
    filters = [
        butter(2, band, btype="bandpass", fs=sampling_rate, output="sos")
        for band in EEG_BANDS
    ]
    # compensate for the power removed by each filter
    gains = [np.sqrt(sampling_rate / 2 / (high - low)) for low, high in EEG_BANDS]
    states = [np.zeros((sos.shape[0], 2)) for sos in filters]

    for start in range(0, len(labels), EPOCHS_PER_CHUNK):
        chunk_labels = np.repeat(
            labels[start : start + EPOCHS_PER_CHUNK], samples_per_epoch
        )
        n = len(chunk_labels)

        def amplitude(by_state, chunk_labels=chunk_labels):
            lookup = np.zeros(max(by_state) + 1)
            lookup[list(by_state.keys())] = list(by_state.values())
            return lookup[chunk_labels]

        eeg = rng.normal(scale=BROADBAND_EEG, size=n)
        for i, by_state in enumerate(EEG_BANDS.values()):
            band, states[i] = sosfilt(filters[i], rng.normal(size=n), zi=states[i])
            eeg += band * gains[i] * amplitude(by_state)
        emg = rng.normal(size=n) * amplitude(EMG_AMPLITUDE)
        yield pa.table({"eeg": eeg, "emg": emg})


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("output", type=Path, help="output filename (.csv or .parquet)")
    parser.add_argument("--hours", type=float, default=2)
    parser.add_argument("--sampling-rate", type=float, default=512)
    parser.add_argument("--epoch-length", type=float, default=2.5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    writers = {".csv": pa.csv.CSVWriter, ".parquet": pa.parquet.ParquetWriter}
    if args.output.suffix not in writers:
        parser.error("the output must be a .csv or .parquet file")
    samples_per_epoch = args.sampling_rate * args.epoch_length
    if samples_per_epoch % 1:
        parser.error("sampling rate x epoch length must be a whole number")

    rng = np.random.default_rng(args.seed)
    n_epochs = round(args.hours * 3600 / args.epoch_length)
    labels = make_labels(rng, n_epochs, args.epoch_length)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema({"eeg": pa.float64(), "emg": pa.float64()})
    with writers[args.output.suffix](args.output, schema) as writer:
        for table in make_chunks(
            rng, labels, int(samples_per_epoch), args.sampling_rate
        ):
            writer.write_table(table)
    save_labels(labels, str(args.output.with_name(f"{args.output.stem}_labels.csv")))


if __name__ == "__main__":
    main()
