"""
Phase 0 Hardware Benchmark Script: ResNet-18 TENT Run (RTX 4050 GPU)

This script:
1. Initializes a ResNet-18 model on the local NVIDIA GeForce RTX 4050 Laptop GPU.
2. Sets up the Wang et al. (2021) TENT algorithm (BN affine optimization, lr=1e-3 [VERIFY], 1 step).
3. Over 10,000 test samples (the standard CIFAR-10 test size) it measures:
   - for different batch sizes (N in {1, 4, 16, 64, 200}),
   - CUDA time (precise millisecond timing with torch.cuda.Event),
   - peak VRAM usage (torch.cuda.max_memory_allocated).
4. Reports the measured values as JSON and as a console table.
"""

import os
import sys
import time
import json
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from src.models.resnet import get_cifar_resnet18
from src.methods.tent import configure_tent_model, collect_tent_params, TentAdapter


def benchmark_tent_on_gpu():
    if not torch.cuda.is_available():
        print("[ERROR] No CUDA-capable GPU found!")
        sys.exit(1)

    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    total_vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)

    print("=" * 70)
    print("PHASE 0 HARDWARE BENCHMARK: RESNET-18 TENT ADAPTATION RUN")
    print(f"Hardware: {gpu_name}")
    print(f"Total VRAM: {total_vram_gb:.2f} GB")
    print(f"PyTorch version: {torch.__version__}, CUDA: {torch.version.cuda}")
    print("=" * 70)

    # 10,000 test samples (CIFAR size: 32x32x3)
    total_test_samples = 10000
    batch_sizes = [1, 4, 16, 64, 200]

    # Create 10,000 synthetic samples in memory (for pure compute and memory measurement)
    synthetic_images = torch.randn(total_test_samples, 3, 32, 32, dtype=torch.float32)
    synthetic_labels = torch.randint(0, 10, (total_test_samples,), dtype=torch.int64)
    dataset = TensorDataset(synthetic_images, synthetic_labels)

    benchmark_results = {
        "gpu_name": gpu_name,
        "total_vram_gb": total_vram_gb,
        "total_samples": total_test_samples,
        "configurations": {},
    }

    for bsz in batch_sizes:
        print(f"\n>>> Testing: Batch Size N = {bsz} ({total_test_samples} samples in total)...")
        loader = DataLoader(dataset, batch_size=bsz, shuffle=False)

        # Reset the model and the TENT adapter
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        model = get_cifar_resnet18(num_classes=10).to(device)
        model = configure_tent_model(model)
        params, names = collect_tent_params(model)
        optimizer = optim.Adam(params, lr=1e-3)
        adapter = TentAdapter(model, optimizer, steps=1)

        # Warm-up: 3 batches
        warmup_loader = DataLoader(dataset, batch_size=bsz, shuffle=False)
        for i, (imgs, _) in enumerate(warmup_loader):
            if i >= 3:
                break
            imgs = imgs.to(device)
            _ = adapter.adapt_and_predict(imgs)

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

        # Precise CUDA timers
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        start_event.record()
        start_wall_time = time.time()

        for imgs, _ in loader:
            imgs = imgs.to(device)
            _ = adapter.adapt_and_predict(imgs)

        end_event.record()
        torch.cuda.synchronize()

        elapsed_cuda_ms = start_event.elapsed_time(end_event)
        elapsed_cuda_s = elapsed_cuda_ms / 1000.0
        elapsed_wall_s = time.time() - start_wall_time
        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024**2)

        samples_per_sec = total_test_samples / elapsed_cuda_s

        print(f"  -> CUDA time: {elapsed_cuda_s:.2f} seconds ({elapsed_cuda_s/60:.2f} minutes)")
        print(f"  -> Throughput: {samples_per_sec:.1f} samples/second")
        print(f"  -> Peak VRAM usage: {peak_vram_mb:.1f} MB ({peak_vram_mb / (total_vram_gb * 1024) * 100:.1f}% of total)")

        benchmark_results["configurations"][f"batch_size_{bsz}"] = {
            "batch_size": bsz,
            "elapsed_seconds": elapsed_cuda_s,
            "elapsed_minutes": elapsed_cuda_s / 60.0,
            "samples_per_sec": samples_per_sec,
            "peak_vram_mb": peak_vram_mb,
            "vram_utilization_pct": peak_vram_mb / (total_vram_gb * 1024) * 100.0,
        }

    # Save the results as JSON
    out_dir = os.path.join("results", "logs")
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "phase0_gpu_benchmark.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(benchmark_results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print(f"Benchmark finished. Results saved -> {out_file}")
    print("=" * 70)


if __name__ == "__main__":
    benchmark_tent_on_gpu()

