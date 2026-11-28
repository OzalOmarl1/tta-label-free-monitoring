"""
Dirichlet Class Imbalance and Stream Sampler Module

This module:
1. Draws a class probability vector p ~ Dir(alpha * 1_C) from a symmetric Dirichlet distribution.
   - alpha = infinity: perfectly balanced class distribution (uniform p_c = 1/C)
   - alpha = 0.1: extreme class imbalance (some classes dominate, others are nearly absent)
2. Builds a test stream from a given test set (CIFAR-10, CIFAR-10.1, CIFAR-10-C, etc.) by
   sampling or reweighting it according to this probability vector.
3. Supports variable batch sizes (batch size N in {1, 4, 16, 64, 200}).
"""

import math
from typing import List, Optional, Tuple, Iterator
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler, DataLoader


class DirichletClassSampler(Sampler[int]):
    """
    PyTorch Sampler that samples classes with a given Dirichlet
    concentration parameter (alpha).
    
    Protocol:
    - alpha == float('inf') or alpha >= 1e4: balanced distribution (equal count per class)
    - alpha < 1e4: draw p ~ Dirichlet(alpha * ones(num_classes)).
      A total of len(dataset) samples are selected according to this distribution.
    """

    def __init__(
        self,
        targets: List[int],
        num_classes: int = 10,
        alpha: float = float("inf"),
        seed: int = 42,
        total_samples: Optional[int] = None,
    ):
        """
        Args:
            targets: Label list of all samples in the dataset.
            num_classes: Total number of classes (10 for CIFAR).
            alpha: Dirichlet concentration parameter (0.1, 1.0, 10.0, inf, etc.).
            seed: Seed for reproducibility.
            total_samples: Total number of samples to generate (len(targets) if None).
        """
        super().__init__()
        self.targets = np.array(targets)
        self.num_classes = num_classes
        self.alpha = alpha
        self.seed = seed
        self.total_samples = total_samples if total_samples is not None else len(self.targets)

        # Group indices by class
        self.class_indices = {
            c: np.where(self.targets == c)[0]
            for c in range(self.num_classes)
        }

        self.indices = self._generate_indices()

    def _generate_indices(self) -> List[int]:
        rng = np.random.default_rng(self.seed)

        if math.isinf(self.alpha) or self.alpha >= 1e4:
            # Balanced distribution: every class is represented in exactly equal numbers
            base_count = self.total_samples // self.num_classes
            rem = self.total_samples % self.num_classes
            class_counts = np.full(self.num_classes, base_count, dtype=int)
            if rem > 0:
                class_counts[:rem] += 1
        else:
            # Draw class probabilities from the Dirichlet distribution
            class_probs = rng.dirichlet(np.ones(self.num_classes) * self.alpha)
            # Split the total sample count across classes according to these probabilities
            class_counts = rng.multinomial(self.total_samples, class_probs)

        sampled_indices = []
        for c in range(self.num_classes):
            n_c = class_counts[c]
            if n_c > 0:
                available = self.class_indices[c]
                if len(available) == 0:
                    continue
                # Sample with replacement if needed
                replace = n_c > len(available)
                chosen = rng.choice(available, size=n_c, replace=replace)
                sampled_indices.extend(chosen.tolist())

        # Shuffle the sampled stream (stream ordering)
        rng.shuffle(sampled_indices)
        return sampled_indices

    def __iter__(self) -> Iterator[int]:
        return iter(self.indices)

    def __len__(self) -> int:
        return len(self.indices)


def get_imbalanced_stream_dataloader(
    dataset: Dataset,
    batch_size: int = 64,
    alpha: float = float("inf"),
    num_classes: int = 10,
    seed: int = 42,
    num_workers: int = 0,
) -> DataLoader:
    """
    Returns a test-stream DataLoader configured with a given batch size (N) and
    Dirichlet imbalance (alpha).
    
    In particular, for N=1 it uses batch_size=1 and drop_last=False.
    """
    targets = getattr(dataset, "targets", None)
    if targets is None:
        raise AttributeError("Dataset must have a 'targets' list/array.")

    sampler = DirichletClassSampler(
        targets=targets,
        num_classes=num_classes,
        alpha=alpha,
        seed=seed,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
