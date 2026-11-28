"""
CIFAR-10.1 Natural Distribution Shift Dataset Module

CIFAR-10.1 (Recht et al., 2018 / 2019):
An independent, new test set built by exactly replicating the Tiny Images search-engine
protocol used to collect the CIFAR-10 test set.
Version v6 contains 2,000 test images and their labels.

This module:
1. Downloads the CIFAR-10.1 v6 data from the official GitHub repository (if missing).
2. Converts the data from NumPy format into a PyTorch Dataset.
3. Applies the same normalization as CIFAR-10.
"""

import os
import urllib.request
from typing import Optional, Callable
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

from src.data.cifar10 import CIFAR10_MEAN, CIFAR10_STD

CIFAR10_1_URL_DATA = "https://raw.githubusercontent.com/modestyachts/CIFAR-10.1/master/datasets/cifar10.1_v6_data.npy"
CIFAR10_1_URL_LABELS = "https://raw.githubusercontent.com/modestyachts/CIFAR-10.1/master/datasets/cifar10.1_v6_labels.npy"


class CIFAR10Point1Dataset(Dataset):
    """
    PyTorch Dataset class for the CIFAR-10.1 v6 test set.
    """

    def __init__(
        self,
        root: str = "./data",
        transform: Optional[Callable] = None,
        download: bool = True,
    ):
        """
        Args:
            root: Base directory where the files are stored.
            transform: Image transforms.
            download: Download automatically if the data is missing?
        """
        self.root = os.path.join(root, "cifar10_1")
        self.transform = transform
        os.makedirs(self.root, exist_ok=True)

        data_path = os.path.join(self.root, "cifar10.1_v6_data.npy")
        labels_path = os.path.join(self.root, "cifar10.1_v6_labels.npy")

        if download and (not os.path.exists(data_path) or not os.path.exists(labels_path)):
            self._download(data_path, labels_path)

        if not os.path.exists(data_path) or not os.path.exists(labels_path):
            raise RuntimeError(
                f"CIFAR-10.1 data not found in {self.root}. "
                "Please set download=True."
            )

        self.data = np.load(data_path)  # (2000, 32, 32, 3) uint8
        self.targets = np.load(labels_path).astype(np.int64)  # (2000,) int64

        assert len(self.data) == len(self.targets) == 2000, (
            f"CIFAR-10.1 v6 contains {len(self.data)} samples instead of the expected 2000!"
        )

    def _download(self, data_path: str, labels_path: str) -> None:
        """Downloads the data and label files from the official GitHub repository."""
        if not os.path.exists(data_path):
            print(f"Downloading CIFAR-10.1 v6 images -> {data_path}...")
            urllib.request.urlretrieve(CIFAR10_1_URL_DATA, data_path)

        if not os.path.exists(labels_path):
            print(f"Downloading CIFAR-10.1 v6 labels -> {labels_path}...")
            urllib.request.urlretrieve(CIFAR10_1_URL_LABELS, labels_path)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        img_arr = self.data[idx]
        target = self.targets[idx]

        # Convert the NumPy array to a PIL image
        img = Image.fromarray(img_arr)

        if self.transform is not None:
            img = self.transform(img)

        return img, target


def get_cifar10_1_dataloader(
    data_dir: str = "./data",
    batch_size: int = 128,
    num_workers: int = 2,
    download: bool = True,
) -> DataLoader:
    """
    Returns a DataLoader for CIFAR-10.1.
    """
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    dataset = CIFAR10Point1Dataset(
        root=data_dir,
        transform=test_transform,
        download=download,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return loader

