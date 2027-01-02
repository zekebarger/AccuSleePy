"""Model training and brain state classification."""

import os
from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.io import read_image
from tqdm import trange

import accusleepy.constants as c
from accusleepy.brain_state_set import BrainStateSet
from accusleepy.fileio import EMGFilter, Hyperparameters
from accusleepy.inference import (
    create_model_input,
    format_img,
    interpret_model_output,
    mixture_z_score_img,
)
from accusleepy.models import SSANN
from accusleepy.signal_processing import create_eeg_emg_image

# number of epochs to score at once, which limits how much memory is needed
SCORING_BATCH_SIZE = 1024


class AccuSleepImageDataset(Dataset):
    """Dataset for loading AccuSleep training images"""

    def __init__(
        self, annotations_file, img_dir, transform=None, target_transform=None
    ):
        self.img_labels = pd.read_csv(annotations_file)
        self.img_dir = img_dir
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.img_labels)

    def __getitem__(self, idx):
        img_path = str(
            os.path.join(self.img_dir, self.img_labels.at[idx, c.FILENAME_COL])
        )
        image = read_image(img_path)
        label = self.img_labels.at[idx, c.LABEL_COL]
        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            label = self.target_transform(label)
        return image, label


def get_device():
    """Get accelerator, if one is available"""
    return (
        torch.accelerator.current_accelerator().type
        if torch.accelerator.is_available()
        else "cpu"
    )


def create_dataloader(
    annotations_file: str,
    img_dir: str,
    hyperparameters: Hyperparameters,
    shuffle: bool = True,
) -> DataLoader:
    """Create DataLoader for a dataset of training or calibration images

    :param annotations_file: file with information on each training image
    :param img_dir: training image location
    :param hyperparameters: model training hyperparameters
    :param shuffle: reshuffle data for every epoch
    :return: DataLoader for the data

    """
    image_dataset = AccuSleepImageDataset(
        annotations_file=annotations_file,
        img_dir=img_dir,
    )
    return DataLoader(
        image_dataset, batch_size=hyperparameters.batch_size, shuffle=shuffle
    )


def train_ssann(
    annotations_file: str,
    img_dir: str,
    training_class_balance: np.ndarray,
    n_classes: int,
    hyperparameters: Hyperparameters,
) -> SSANN:
    """Train a SSANN classification model for sleep scoring

    :param annotations_file: file with information on each training image
    :param img_dir: training image location
    :param training_class_balance: proportion of each class in the training set
    :param n_classes: number of classes the model will learn
    :param hyperparameters: model training hyperparameters
    :return: trained Sleep Scoring Artificial Neural Network model
    """
    train_dataloader = create_dataloader(
        annotations_file=annotations_file,
        img_dir=img_dir,
        hyperparameters=hyperparameters,
    )
    return train_with_batches(
        train_dataloader, training_class_balance, n_classes, hyperparameters
    )


def train_with_batches(
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
    training_class_balance: np.ndarray,
    n_classes: int,
    hyperparameters: Hyperparameters,
    after_batch: Callable[[torch.Tensor], object] | None = None,
) -> SSANN:
    """Train a SSANN classification model, using images from any source

    :param batches: images and their classes. This is used once per training epoch, and
        should be in a different order each time.
    :param training_class_balance: proportion of each class in the training set
    :param n_classes: number of classes the model will learn
    :param hyperparameters: model training hyperparameters
    :param after_batch: called with the loss of each batch. If this is None, progress is
        shown in the terminal instead.
    :return: trained Sleep Scoring Artificial Neural Network model
    """
    device = get_device()
    model = SSANN(n_classes=n_classes)
    model.to(device)
    model.train()

    # correct for class imbalance
    weight = torch.tensor((training_class_balance**-1).astype("float32")).to(device)

    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = optim.SGD(
        model.parameters(),
        lr=hyperparameters.learning_rate,
        momentum=hyperparameters.momentum,
    )

    for _ in trange(hyperparameters.training_epochs, disable=after_batch is not None):
        for data in batches:
            inputs, labels = data
            (inputs, labels) = (inputs.to(device), labels.to(device))
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            if after_batch is not None:
                after_batch(loss.detach())

    return model


def run_model(
    model: nn.Module,
    img: np.ndarray,
    epochs_per_img: int,
    on_progress: Callable[[float], object] = lambda _: None,
) -> np.ndarray:
    """Get a model's output for each epoch of a recording

    :param model: classification model
    :param img: formatted EEG + EMG image, with padding - see format_img()
    :param epochs_per_img: number of epochs for the model to consider
    :param on_progress: called with the proportion that's done
    :return: logits, with shape (epochs, classes)
    """
    device = get_device()
    model = model.to(device)
    model.eval()
    n_padding = epochs_per_img - 1
    n_epochs = img.shape[1] - n_padding
    outputs = []
    with torch.no_grad():
        for start in range(0, n_epochs, SCORING_BATCH_SIZE):
            stop = min(start + SCORING_BATCH_SIZE, n_epochs)
            images = create_model_input(
                img[:, start : stop + n_padding], epochs_per_img
            )
            outputs.append(model(torch.from_numpy(images).to(device)).cpu().numpy())
            on_progress(stop / n_epochs)
    return np.concatenate(outputs)


def score_recording(
    model: SSANN,
    eeg: np.ndarray,
    emg: np.ndarray,
    mixture_means: np.ndarray,
    mixture_sds: np.ndarray,
    sampling_rate: int | float,
    epoch_length: int | float,
    epochs_per_img: int,
    brain_state_set: BrainStateSet,
    emg_filter: EMGFilter,
) -> tuple[np.ndarray, np.ndarray]:
    """Use classification model to get brain state labels for a recording

    This assumes signals have been preprocessed to contain an integer
    number of epochs.

    :param model: classification model
    :param eeg: EEG signal
    :param emg: EMG signal
    :param mixture_means: mixture means, for calibration
    :param mixture_sds: mixture standard deviations, for calibration
    :param sampling_rate: sampling rate, in Hz
    :param epoch_length: epoch length, in seconds
    :param epochs_per_img: number of epochs for the model to consider
    :param brain_state_set: set of brain state options
    :param emg_filter: EMG filter parameters
    :return: brain state labels, confidence scores
    """
    # create and scale eeg+emg spectrogram
    img = create_eeg_emg_image(eeg, emg, sampling_rate, epoch_length, emg_filter)
    img, _ = mixture_z_score_img(
        img,
        mixture_means=mixture_means,
        mixture_sds=mixture_sds,
        brain_state_set=brain_state_set,
    )
    img = format_img(img=img, epochs_per_img=epochs_per_img, add_padding=True)

    # perform classification
    return interpret_model_output(
        run_model(model, img, epochs_per_img), brain_state_set
    )
