"""Compare the results of run.mjs with PyTorch

Usage, from the root of the repository:

    poetry run python web/prototypes/training/compare.py DATA_FOLDER
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from accusleepy.inference import create_model_input
from accusleepy.models import SSANN

BROWSERS = ["chromium", "firefox", "webkit"]


def load(contents):
    return {
        k: np.array(v["data"], dtype=np.float64).reshape(v["shape"])
        for k, v in contents.items()
    }


def read(path):
    return json.loads(path.read_text())


def evaluate(state, test):
    """Get the fraction of correct labels for Day 2 of each mouse"""
    model = SSANN(n_classes=3)
    weights = {k: torch.tensor(v, dtype=torch.float32) for k, v in state.items()}
    model.load_state_dict(
        {k: v for k, v in weights.items() if "velocity" not in k}, strict=False
    )
    model.eval()
    predictions, labels = [], []
    for mouse in range(1, 11):
        with torch.no_grad():
            images = torch.from_numpy(create_model_input(test[f"image{mouse}"], 9))
            predictions.append(model(images).argmax(1).numpy())
        labels.append(test[f"labels{mouse}"])
    return np.concatenate(predictions), np.concatenate(labels)


def main(folder):
    print(
        "Single steps: largest error, relative to the largest change in that parameter"
    )
    for browser in BROWSERS:
        path = folder / f"{browser}_check0.json"
        if not path.exists():
            continue
        for step, result in read(path).items():
            before, after = (
                load(read(folder / f"{when}{step}.json"))
                for when in ("before", "after")
            )
            state = load(result["state"])
            errors = {}
            for name in after:
                change = np.abs(after[name] - before[name]).max()
                errors[name] = np.abs(state[name] - after[name]).max() / max(
                    change, 1e-30
                )
            # these gradients are always zero, except for rounding errors
            zero = {
                k
                for k in errors
                if k.startswith("conv") and ".bias" in k and "_bn" not in k
            }
            worst = max(errors.keys() - zero, key=errors.get)
            absolute = max(np.abs(state[k] - after[k]).max() for k in zero)
            print(
                f"  {browser} step {step}: {errors[worst]:.1e} ({worst}); "
                f"conv biases, absolute: {absolute:.1e}"
            )

    test = np.load(folder / "test.npz")
    results = {}
    for name in ["torch", *(f"{b}_train" for b in BROWSERS)]:
        for seed in range(3):
            path = folder / f"{name}{seed}.json"
            if path.exists():
                contents = read(path)
                state = load(contents.get("state", contents))
                results[name, seed], labels = evaluate(state, test)
    print(
        "Finished models: % of Day 2 labels that are correct (total, then each state)"
    )
    for (name, seed), predictions in results.items():
        correct = predictions == labels
        by_class = [100 * correct[labels == i].mean() for i in range(3)]
        same = 100 * (predictions == results["torch", seed]).mean()
        print(
            f"  {name} {seed}: {100 * correct.mean():.2f} "
            f"({', '.join(f'{c:.1f}' for c in by_class)}); "
            f"same as PyTorch with this seed: {same:.2f}"
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
