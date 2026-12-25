"""Prepare training data, and train models with PyTorch for comparison

Usage, from the root of the repository:

    poetry run python web/prototypes/training/reference.py DATASET OUTPUT_FOLDER

DATASET is the folder of 4-hour recordings. Models are trained on Day 1 of all 10 mice.
Everything that the browser needs is saved, including the starting weights and the order
of the images, so that both can do exactly the same calculations.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn, optim

from accusleepy.brain_state_set import BRAIN_STATES_KEY, BrainState, BrainStateSet
from accusleepy.constants import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_LEARNING_RATE,
    DEFAULT_MOMENTUM,
    DEFAULT_TRAINING_EPOCHS,
    UNDEFINED_LABEL,
)
from accusleepy.fileio import load_config, load_labels, load_recording
from accusleepy.inference import (
    create_model_input,
    format_img,
    get_mixture_values,
    mixture_z_score_img,
)
from accusleepy.models import SSANN
from accusleepy.signal_processing import create_eeg_emg_image, resample_and_standardize

EPOCH_LENGTH = 2.5
SAMPLING_RATE = 512
EPOCHS_PER_IMG = 9
SEEDS = [0, 1, 2]
# compare single steps starting from these points
CHECKED_STEPS = [0, 900, 5000]


def get_state(model, optimizer):
    """Get everything that a training step changes"""
    state = {
        name: value.detach().numpy().astype(np.float32).copy()
        for name, value in model.state_dict().items()
        if "num_batches" not in name
    }
    for name, parameter in model.named_parameters():
        velocity = optimizer.state[parameter].get("momentum_buffer")
        state[f"{name}.velocity"] = (
            np.zeros(parameter.shape, dtype=np.float32)
            if velocity is None
            else velocity.numpy().copy()
        )
    return state


def save_state(state, filename):
    contents = {
        k: {"shape": v.shape, "data": v.ravel().tolist()} for k, v in state.items()
    }
    filename.write_text(json.dumps(contents))


def main(dataset, output):
    config = json.loads(
        (Path(__file__).parents[3] / "accusleepy" / "default_config.json").read_text()
    )
    states = BrainStateSet(
        [BrainState(**s) for s in config[BRAIN_STATES_KEY]], UNDEFINED_LABEL
    )
    emg_filter = load_config().emg_filter

    train_images, train_labels = [], []
    test = {}
    for mouse in range(1, 11):
        calibration = None
        for day in ("Day1", "Day2"):
            folder = dataset / f"Mouse{mouse:02}" / day
            eeg, emg = load_recording(str(folder / "recording.parquet"))
            eeg, emg, rate = resample_and_standardize(
                eeg, emg, SAMPLING_RATE, EPOCH_LENGTH
            )
            labels = states.convert_digit_to_class(
                load_labels(str(folder / "labels.csv"))[0]
            ).astype(np.int64)
            img = create_eeg_emg_image(eeg, emg, rate, EPOCH_LENGTH, emg_filter)
            # Day 1 is also used to calibrate Day 2, as a user would
            if calibration is None:
                calibration = get_mixture_values(img, labels, states)
            img, _ = mixture_z_score_img(
                img, states, mixture_means=calibration[0], mixture_sds=calibration[1]
            )
            img = format_img(img, EPOCHS_PER_IMG, add_padding=True)
            if day == "Day1":
                train_images.append(img)
                train_labels.append(labels)
            else:
                test[f"image{mouse}"], test[f"labels{mouse}"] = img, labels
        print(f"mouse {mouse}: {img.shape}", flush=True)
    np.savez(output / "test.npz", **test)
    np.concatenate([i.ravel() for i in train_images]).tofile(output / "images.bin")
    labels = np.concatenate(train_labels)
    labels.astype(np.uint8).tofile(output / "labels.bin")
    balance = np.bincount(labels) / labels.size
    class_weights = (balance**-1).astype("float32")
    n_batches = int(np.ceil(labels.size / DEFAULT_BATCH_SIZE))
    manifest = {
        "height": train_images[0].shape[0],
        "epochsPerImage": EPOCHS_PER_IMG,
        "recordingWidths": [i.shape[1] for i in train_images],
        "classWeights": class_weights.tolist(),
        "learningRate": DEFAULT_LEARNING_RATE,
        "momentum": DEFAULT_MOMENTUM,
        "batchSize": DEFAULT_BATCH_SIZE,
        "passes": DEFAULT_TRAINING_EPOCHS,
        "seeds": SEEDS,
        "checkedSteps": CHECKED_STEPS,
    }
    (output / "manifest.json").write_text(json.dumps(manifest))

    images = torch.from_numpy(
        np.concatenate(
            [
                create_model_input(i, EPOCHS_PER_IMG).astype(np.uint8)
                for i in train_images
            ]
        )
    )
    targets = torch.from_numpy(labels)
    torch.set_num_threads(1)
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = SSANN(n_classes=states.n_classes)
        model.train()
        optimizer = optim.SGD(
            model.parameters(), lr=DEFAULT_LEARNING_RATE, momentum=DEFAULT_MOMENTUM
        )
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights))
        order = np.concatenate(
            [
                torch.randperm(labels.size).numpy()
                for _ in range(DEFAULT_TRAINING_EPOCHS)
            ]
        )
        order.astype(np.uint32).tofile(output / f"order{seed}.bin")
        save_state(get_state(model, optimizer), output / f"initial{seed}.json")
        losses = []
        start = time.perf_counter()
        step = 0
        for i in range(DEFAULT_TRAINING_EPOCHS):
            pass_order = torch.from_numpy(
                order[i * labels.size : (i + 1) * labels.size]
            )
            for j in range(n_batches):
                batch = pass_order[
                    j * DEFAULT_BATCH_SIZE : (j + 1) * DEFAULT_BATCH_SIZE
                ]
                check = seed == 0 and step in CHECKED_STEPS
                if check:
                    save_state(
                        get_state(model, optimizer), output / f"before{step}.json"
                    )
                optimizer.zero_grad()
                loss = criterion(model(images[batch]), targets[batch])
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
                if check:
                    save_state(
                        get_state(model, optimizer), output / f"after{step}.json"
                    )
                step += 1
        seconds = time.perf_counter() - start
        save_state(get_state(model, optimizer), output / f"torch{seed}.json")
        (output / f"torch{seed}_losses.json").write_text(
            json.dumps({"seconds": seconds, "losses": losses})
        )
        print(
            f"seed {seed}: {seconds:.0f} s, {step} steps, last loss {losses[-1]:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
