"""Create a classification model for the web app's tests

Usage, from the root of the repository:

    poetry run python web/scripts/make_test_model.py

The model isn't trained, so its labels are meaningless. model.json has the weights
that the app should get from the model file, and PyTorch's output for a random image.
"""

import base64
import json
from pathlib import Path

import numpy as np
import torch

from accusleepy.brain_state_set import BRAIN_STATES_KEY, BrainState, BrainStateSet
from accusleepy.constants import DEFAULT_MODEL_TYPE, IMAGE_HEIGHT, UNDEFINED_LABEL
from accusleepy.inference import create_model_input, format_img
from accusleepy.model_file import read_model_file
from accusleepy.models import SSANN, load_model, save_model
from accusleepy.temperature_scaling import ModelWithTemperature

OUTPUT_FOLDER = Path(__file__).parents[1] / "tests" / "fixtures"
DEFAULT_CONFIG = Path(__file__).parents[2] / "accusleepy" / "default_config.json"
EPOCH_LENGTH = 2.5
# not the default, to check that this can vary
EPOCHS_PER_IMG = 11
N_EPOCHS = 300


def encode(array):
    return base64.b64encode(array.tobytes()).decode()


def main():
    torch.manual_seed(0)
    states = json.loads(DEFAULT_CONFIG.read_text())[BRAIN_STATES_KEY]
    brain_state_set = BrainStateSet([BrainState(**s) for s in states], UNDEFINED_LABEL)
    img = np.random.default_rng(0).random((IMAGE_HEIGHT, N_EPOCHS))
    img = format_img(img, epochs_per_img=EPOCHS_PER_IMG, add_padding=True)
    images = torch.from_numpy(create_model_input(img, EPOCHS_PER_IMG))

    model = SSANN(n_classes=brain_state_set.n_classes)
    model.train()
    model(images)  # update the batch normalization statistics
    filename = str(OUTPUT_FOLDER / "model.pth")
    save_model(
        model=ModelWithTemperature(model),
        filename=filename,
        epoch_length=EPOCH_LENGTH,
        epochs_per_img=EPOCHS_PER_IMG,
        model_type=DEFAULT_MODEL_TYPE,
        brain_state_set=brain_state_set,
        is_calibrated=True,
    )

    model = load_model(filename)[0].eval()
    with torch.no_grad():
        logits = model(images).numpy()
    weights = read_model_file(filename).weights
    contents = {
        "epochsPerImage": EPOCHS_PER_IMG,
        "image": encode(img),
        "weights": [[name, w.shape, encode(w)] for name, w in weights.items()],
        "logits": encode(logits),
    }
    (OUTPUT_FOLDER / "model.json").write_text(json.dumps(contents) + "\n")


if __name__ == "__main__":
    main()
