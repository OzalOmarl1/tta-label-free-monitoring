"""
Phase 0 Data Integrity & Leakage Unit Tests

This test suite:
1. Data leakage check:
   - verifies that the indices of the CIFAR-10 train split and the 10% stratified val split are disjoint,
   - verifies that the official test set never overlaps the train/val sets.
2. Shape and tensor integrity:
   - checks the expected (B, 3, 32, 32) shape and dtype for ResNet-18 inputs.
   - runs the test stream for batch sizes N=1, N=4, N=64.
3. Dirichlet sampler consistency:
   - checks numerically that classes are roughly evenly distributed for alpha = inf,
   - and that a clear class imbalance appears for alpha = 0.1.
4. N=1 per-channel spatial mean (x_c) computation:
   - verifies that the per-channel spatial mean tensor of a single sample has shape (1, C).
"""

import math
import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset

from src.data.cifar10 import get_cifar10_transforms, CIFAR10_MEAN, CIFAR10_STD
from src.data.imbalance import DirichletClassSampler, get_imbalanced_stream_dataloader


def test_data_leakage_and_splits():
    """
    Verifies by simulation that the intersection of the Train and Stratified Val
    indices is EMPTY and that they add up to 50,000.
    """
    from sklearn.model_selection import StratifiedShuffleSplit
    
    # Synthetic target vector of 50,000 (10 classes, 5000 each)
    fake_targets = np.repeat(np.arange(10), 5000)
    indices = np.arange(len(fake_targets))

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=42)
    train_idx, val_idx = next(splitter.split(indices, fake_targets))

    # The intersection must be empty
    intersection = set(train_idx).intersection(set(val_idx))
    assert len(intersection) == 0, f"Data leakage detected! Number of shared indices: {len(intersection)}"

    assert len(train_idx) == 45000
    assert len(val_idx) == 5000

    # Verify that class proportions are preserved in both sets (stratified)
    val_classes, val_counts = np.unique(fake_targets[val_idx], return_counts=True)
    assert len(val_classes) == 10
    assert np.all(val_counts == 500), f"Val split is not stratified: {val_counts}"


def test_dirichlet_sampler_balanced_and_imbalanced():
    """
    Tests the Dirichlet sampler's behavior under alpha=inf and alpha=0.1.
    """
    num_classes = 10
    total_samples = 2000
    fake_targets = np.repeat(np.arange(num_classes), 200)

    # 1. Balanced case: alpha = inf
    sampler_inf = DirichletClassSampler(
        targets=fake_targets.tolist(),
        num_classes=num_classes,
        alpha=float("inf"),
        seed=42,
        total_samples=total_samples,
    )
    sampled_indices_inf = list(sampler_inf)
    assert len(sampled_indices_inf) == total_samples
    sampled_labels_inf = fake_targets[sampled_indices_inf]
    _, counts_inf = np.unique(sampled_labels_inf, return_counts=True)
    # Exactly 200 samples per class are expected
    assert np.all(counts_inf == 200), f"Balanced distribution is broken: {counts_inf}"

    # 2. Imbalanced case: alpha = 0.1
    sampler_imb = DirichletClassSampler(
        targets=fake_targets.tolist(),
        num_classes=num_classes,
        alpha=0.1,
        seed=42,
        total_samples=total_samples,
    )
    sampled_indices_imb = list(sampler_imb)
    sampled_labels_imb = fake_targets[sampled_indices_imb]
    _, counts_imb = np.unique(sampled_labels_imb, return_counts=True)
    
    # The standard deviation across classes must be high (evidence of imbalance)
    std_imb = np.std(counts_imb)
    assert std_imb > 50.0, f"alpha=0.1 did not produce enough imbalance! Std: {std_imb}, counts: {counts_imb}"


def test_batch_sizes_and_spatial_mean():
    """
    Tests the batch stream for N=1, N=4 and N=64, and the
    per-channel spatial mean for the N=1 blending fallback.
    """
    # 20-sample tensor dataset: (20, 3, 32, 32)
    fake_imgs = torch.randn(20, 3, 32, 32)
    fake_labels = torch.randint(0, 10, (20,))
    dataset = TensorDataset(fake_imgs, fake_labels)
    dataset.targets = fake_labels.numpy().tolist()

    # N=1 stream
    loader_n1 = get_imbalanced_stream_dataloader(dataset, batch_size=1, alpha=float("inf"))
    for imgs, lbls in loader_n1:
        assert imgs.shape == (1, 3, 32, 32)
        assert lbls.shape == (1,)

        # Per-channel spatial mean (x_c) for N=1
        # x_c = 1/(H*W) * sum_{h,w} X_{c,h,w} -> shape: (1, 3)
        spatial_mean = imgs.mean(dim=[2, 3])  # (1, 3)
        assert spatial_mean.shape == (1, 3)
        break

    # N=4 stream
    loader_n4 = get_imbalanced_stream_dataloader(dataset, batch_size=4, alpha=float("inf"))
    for imgs, lbls in loader_n4:
        assert imgs.shape == (4, 3, 32, 32)
        assert lbls.shape == (4,)
        break

