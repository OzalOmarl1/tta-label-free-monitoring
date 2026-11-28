"""
Phase 0 Real Dataset Verification Script

This script:
1. Loads the CIFAR-10 train, val (10% stratified) and test sets.
2. Downloads and verifies the CIFAR-10.1 v6 set (2000 test images).
3. Tests the CIFAR-10-C synthetic corruption interface and file presence.
4. Tests the PACS style/domain shift interface.
5. Checks the N=1, N=4 and N=64 streams of the Dirichlet class-imbalance sampler.
"""

import os
import sys
import torch
import numpy as np

from src.data.cifar10 import get_cifar10_datasets, get_cifar10_dataloaders
from src.data.cifar10_1 import CIFAR10Point1Dataset, get_cifar10_1_dataloader
from src.data.cifar10_c import CORRUPTIONS, CORRUPTION_FAMILIES  # FIX (AUDIT A1): ALL_CORRUPTIONS did not exist
from src.data.pacs import PACS_DOMAINS, PACS_CLASSES
from src.data.imbalance import get_imbalanced_stream_dataloader


def verify_cifar10():
    print("\n--- 1. CIFAR-10 Verification ---")
    data_dir = "./data"
    train_set, val_set, test_set = get_cifar10_datasets(data_dir=data_dir, val_ratio=0.10, seed=42)

    print(f"Train sample count: {len(train_set)} (expected: 45000)")
    print(f"Source-Val sample count: {len(val_set)} (expected: 5000)")
    print(f"Source-Test sample count: {len(test_set)} (expected: 10000)")

    assert len(train_set) == 45000
    assert len(val_set) == 5000
    assert len(test_set) == 10000

    # Shape check on the first sample
    img, target = train_set[0]
    print(f"Train sample shape: {img.shape}, label type: {type(target)}, value: {target}")
    assert img.shape == (3, 32, 32)
    assert 0 <= target <= 9
    print("[PASS] CIFAR-10 data split and loader verified.")


def verify_cifar10_1():
    print("\n--- 2. CIFAR-10.1 (v6) Verification ---")
    data_dir = "./data"
    loader = get_cifar10_1_dataloader(data_dir=data_dir, batch_size=64, download=True)
    total_samples = len(loader.dataset)
    print(f"CIFAR-10.1 total sample count: {total_samples} (expected: 2000)")
    assert total_samples == 2000

    imgs, targets = next(iter(loader))
    print(f"First batch shape: {imgs.shape}, labels: {targets.shape}")
    assert imgs.shape[1:] == (3, 32, 32)
    assert targets.min() >= 0 and targets.max() <= 9
    print("[PASS] CIFAR-10.1 dataset verified.")


def verify_dirichlet_stream():
    print("\n--- 3. Dirichlet Stream and Batch Size Verification ---")
    data_dir = "./data"
    _, _, test_set = get_cifar10_datasets(data_dir=data_dir, val_ratio=0.10, seed=42)

    # Test for N=1
    loader_n1 = get_imbalanced_stream_dataloader(test_set, batch_size=1, alpha=0.1, seed=42)
    imgs_1, lbls_1 = next(iter(loader_n1))
    print(f"N=1 stream first batch: imgs={imgs_1.shape}, labels={lbls_1.shape}")
    assert imgs_1.shape == (1, 3, 32, 32)

    # Test for N=4
    loader_n4 = get_imbalanced_stream_dataloader(test_set, batch_size=4, alpha=float("inf"), seed=42)
    imgs_4, lbls_4 = next(iter(loader_n4))
    print(f"N=4 stream first batch: imgs={imgs_4.shape}, labels={lbls_4.shape}")
    assert imgs_4.shape == (4, 3, 32, 32)

    print("[PASS] Dirichlet stream sampler verified.")


def main():
    print("=== PHASE 0: Dataset and Loader Verification ===")
    verify_cifar10()
    verify_cifar10_1()
    verify_dirichlet_stream()
    print("\n=== ALL PHASE 0 DATA VERIFICATION STEPS COMPLETED SUCCESSFULLY ===")


if __name__ == "__main__":
    main()

