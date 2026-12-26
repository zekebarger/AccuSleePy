"""Create data to check that the web app trains models correctly

Usage, from the root of the repository:

    poetry run python web/scripts/make_training_fixture.py

This trains a model with PyTorch for a few steps, using random images. The web app's
tests do the same thing, starting from the same parameters. PyTorch uses double
precision here, so that its own rounding errors don't matter.
"""

import base64
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn, optim

from accusleepy.constants import IMAGE_HEIGHT
from accusleepy.models import SSANN
from accusleepy.training import create_initial_parameters

OUTPUT_FILE = Path(__file__).parents[1] / "tests" / "fixtures" / "training.json"
N_CLASSES = 3
EPOCHS_PER_IMG = 9
# the last batch in each pass through the data is usually smaller
BATCH_SIZES = [16, 16, 5]
CLASS_WEIGHTS = [10, 3, 2]
# these are higher than the defaults, so that each step has more of an effect
LEARNING_RATE = 1e-2
MOMENTUM = 0.95


def encode(array):
    return base64.b64encode(array.tobytes()).decode()


def encode_all(parameters):
    return [
        [name, value.shape, encode(value.astype(np.float32))]
        for name, value in parameters.items()
    ]


def main():
    rng = np.random.default_rng(0)
    initial = create_initial_parameters(N_CLASSES, rng)
    model = SSANN(N_CLASSES).double()
    # SSANN converts its input to single precision, so convert it back
    model.conv1.register_forward_pre_hook(lambda _, inputs: (inputs[0].double(),))
    model.load_state_dict(
        {name: torch.from_numpy(value) for name, value in initial.items()},
        strict=False,
    )
    model.train()
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(CLASS_WEIGHTS, dtype=torch.float64)
    )
    optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM)

    batches = []
    for size in BATCH_SIZES:
        images = rng.integers(
            0, 256, (size, 1, IMAGE_HEIGHT, EPOCHS_PER_IMG), dtype=np.uint8
        )
        labels = rng.integers(0, N_CLASSES, size, dtype=np.uint8)
        optimizer.zero_grad()
        loss = criterion(
            model(torch.from_numpy(images)), torch.from_numpy(labels.astype(np.int64))
        )
        loss.backward()
        optimizer.step()
        batches.append(
            {"images": encode(images), "labels": encode(labels), "loss": loss.item()}
        )

    state = model.state_dict()
    contents = {
        "height": IMAGE_HEIGHT,
        "learningRate": LEARNING_RATE,
        "momentum": MOMENTUM,
        "classWeights": CLASS_WEIGHTS,
        "initial": encode_all(initial),
        "batches": batches,
        "trained": encode_all({name: state[name].numpy() for name in initial}),
    }
    OUTPUT_FILE.write_text(json.dumps(contents) + "\n")


if __name__ == "__main__":
    main()
