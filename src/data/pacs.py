"""
PACS Style/Domain Shift Dataset Module

PACS dataset (Li et al., ICCV 2017):
Contains 4 different styles/domains:
- Photo (P)
- Art Painting (A)
- Cartoon (C)
- Sketch (S)

7 categories (classes):
dog, elephant, giraffe, guitar, horse, house, person

This module:
1. Reads the PACS directory structure or the standard split files.
2. Offers resizing to 32x32 (fully compatible with the ResNet-18 CIFAR architecture) and
   normalization options.
3. Provides a PyTorch Dataset and DataLoader interface.
"""

import os
from typing import Optional, Callable, List
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from src.data.cifar10 import CIFAR10_MEAN, CIFAR10_STD

PACS_DOMAINS = ["photo", "art_painting", "cartoon", "sketch"]
PACS_CLASSES = ["dog", "elephant", "giraffe", "guitar", "horse", "house", "person"]


class PACSDataset(Dataset):
    """
    PACS style/domain shift Dataset class.
    Images can be read in directory format (root/domain/class/image.jpg) or list format.
    """

    def __init__(
        self,
        domain: str,
        root: str = "./data/PACS",
        transform: Optional[Callable] = None,
        image_size: int = 32,
    ):
        """
        Args:
            domain: 'photo', 'art_painting', 'cartoon', or 'sketch'
            root: Root directory containing the PACS data
            transform: Optional image transforms
            image_size: CIFAR-10 compatible spatial size (default: 32)
        """
        domain_lower = domain.lower()
        if domain_lower not in PACS_DOMAINS:
            raise ValueError(f"Invalid PACS domain: '{domain}'. Valid options: {PACS_DOMAINS}")

        self.domain = domain_lower
        self.root = root
        self.image_size = image_size
        self.transform = transform

        self.samples: List[tuple] = []
        self._load_samples()

    def _load_samples(self) -> None:
        """Walks the directory hierarchy and loads image paths and labels."""
        domain_dir = os.path.join(self.root, self.domain)
        if not os.path.exists(domain_dir):
            # Check for file-system case sensitivity
            alt_dirs = [d for d in os.listdir(self.root) if d.lower() == self.domain] if os.path.exists(self.root) else []
            if alt_dirs:
                domain_dir = os.path.join(self.root, alt_dirs[0])
            else:
                return

        for class_idx, class_name in enumerate(PACS_CLASSES):
            class_dir = os.path.join(domain_dir, class_name)
            if not os.path.exists(class_dir):
                continue

            for fname in os.listdir(class_dir):
                if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    fpath = os.path.join(class_dir, fname)
                    self.samples.append((fpath, class_idx))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        fpath, target = self.samples[idx]
        with open(fpath, "rb") as f:
            img = Image.open(f).convert("RGB")

        if self.transform is not None:
            img = self.transform(img)

        return img, target


def get_pacs_dataloader(
    domain: str,
    root: str = "./data/PACS",
    batch_size: int = 128,
    num_workers: int = 2,
    image_size: int = 32,
) -> DataLoader:
    """
    Returns a DataLoader for a given PACS style/domain.
    Resizes images to the CIFAR-10 compatible 32x32 size and applies standard CIFAR-10 normalization.
    """
    test_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    dataset = PACSDataset(
        domain=domain,
        root=root,
        transform=test_transform,
        image_size=image_size,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return loader

