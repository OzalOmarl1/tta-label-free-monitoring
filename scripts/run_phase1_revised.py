"""
Phase 1 Revised Experiment Runner:
Source, BN-adapt and TENT on CIFAR-10-C (Severity 5) (N=64, 3 Independent Seeds)

METHODOLOGICAL FIX (design flaw removed):
- Each seed (Seed 42, 43, 44) uses its own independently trained source model
  (resnet18_cifar10_seed{seed}.pth) and its own test stream order.
- Integrity check: the SHA256 digests of the 3 models are verified against checkpoint_hashes.json.
- Statistical analysis:
  * Paired differences: Delta = TENT - BN-adapt
  * 95% confidence intervals via a two-stage cluster bootstrap
    (stage 1: seeds, stage 2: corruptions/samples within a seed).
  * A note that with 3 seeds the confidence intervals are approximate and indicative only.
  * No causal interpretation of the Contrast and JPEG anomalies (observation of unknown cause).
"""

import os
import sys

sys.path.insert(0, os.path.abspath("."))

import time
import json
import hashlib
import numpy as np
import torch

from src.evaluate_phase1 import evaluate_single_run, compute_bootstrap_ci
from src.data.cifar10_c import CORRUPTIONS, CORRUPTION_FAMILIES

CHECKPOINTS = {
    42: "src/models/checkpoints/resnet18_cifar10_seed42.pth",
    43: "src/models/checkpoints/resnet18_cifar10_seed43.pth",
    44: "src/models/checkpoints/resnet18_cifar10_seed44.pth",
}
HASH_LOG_PATH = "results/logs/checkpoint_hashes.json"
RESULTS_PATH = "results/logs/phase1_cifar10_c_results.json"
SEEDS = [42, 43, 44]
METHODS = ["Source", "BN-adapt", "TENT"]
BATCH_SIZE = 64


def verify_all_checkpoints():
    assert os.path.exists(HASH_LOG_PATH), "Hash record file not found!"
    with open(HASH_LOG_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)

    for seed, ckpt_path in CHECKPOINTS.items():
        assert os.path.exists(ckpt_path), f"Checkpoint not found: {ckpt_path}"
        actual_hash = hashlib.sha256(open(ckpt_path, "rb").read()).hexdigest()
        expected_hash = meta[f"seed{seed}"]["sha256"]
        if actual_hash != expected_hash:
            raise ValueError(f"Seed {seed} hash mismatch! Expected: {expected_hash}, found: {actual_hash}")
        print(f"-> Seed {seed} Checkpoint verified: {actual_hash[:16]}... (Clean Acc: %{meta[f'seed{seed}']['clean_test_acc']:.2f})")


def two_stage_cluster_bootstrap_paired(
    tent_matrix: np.ndarray,
    bn_matrix: np.ndarray,
    n_boot: int = 2000,
    ci: float = 0.95,
    random_seed: int = 42,
) -> tuple:
    """
    Two-stage cluster bootstrap for paired differences (Delta = TENT - BN-adapt).
    tent_matrix: (n_seeds, n_corruptions)
    bn_matrix: (n_seeds, n_corruptions)
    """
    rng = np.random.RandomState(random_seed)
    diff_matrix = tent_matrix - bn_matrix  # (n_seeds, n_corruptions)
    n_seeds, n_corruptions = diff_matrix.shape

    boot_means = []
    for _ in range(n_boot):
        # Stage 1: resample seeds (clusters)
        seed_idx = rng.choice(n_seeds, size=n_seeds, replace=True)
        sampled_cluster = diff_matrix[seed_idx, :]  # (n_seeds, n_corruptions)

        # Stage 2: resample corruptions within the cluster
        corrupt_idx = rng.choice(n_corruptions, size=n_corruptions, replace=True)
        boot_sample = sampled_cluster[:, corrupt_idx]

        boot_means.append(np.mean(boot_sample))

    alpha = (1.0 - ci) / 2.0
    lower = float(np.percentile(boot_means, alpha * 100.0))
    upper = float(np.percentile(boot_means, (1.0 - alpha) * 100.0))
    return round(lower, 2), round(upper, 2)


def run_phase1_independent_seeds():
    print("=" * 80)
    print("PHASE 1 REVISED: CIFAR-10-C (SEVERITY 5) TTA WITH INDEPENDENT MODEL SEEDS")
    print(f"Seeds: {SEEDS} (each seed uses its own independently trained model)")
    print("=" * 80)

    # 1. Integrity verification
    print("\n[Step 1/3] Verifying the SHA256 hashes of the 3 independent checkpoints...")
    verify_all_checkpoints()

    # 2. Experiment runs (15 corruptions x 3 methods x 3 independent seeds = 135 runs)
    print("\n[Step 2/3] Running experiments...")
    results = []
    total_runs = len(CORRUPTIONS) * len(METHODS) * len(SEEDS)
    current_run = 0
    t_start_total = time.time()

    for corruption in CORRUPTIONS:
        print(f"\n--- Corruption: {corruption.upper()} (Severity 5) ---")
        for method in METHODS:
            for seed in SEEDS:
                current_run += 1
                ckpt_path = CHECKPOINTS[seed]
                t0 = time.time()
                res = evaluate_single_run(
                    method_name=method,
                    corruption=corruption,
                    seed=seed,
                    checkpoint_path=ckpt_path,
                    batch_size=BATCH_SIZE,
                    device="cuda" if torch.cuda.is_available() else "cpu",
                )
                dt = time.time() - t0
                results.append(res)
                print(
                    f"[{current_run:3d}/{total_runs:3d}] {method:10s} | Seed {seed} (Model+Stream) | "
                    f"Accuracy: %{res['accuracy']:5.2f} | ECE: %{res['ece']:5.2f} | Time: {dt:.2f}s"
                )

    total_duration = time.time() - t_start_total
    print(f"\nAll runs finished! Total time: {total_duration/60:.2f} minutes.")

    # 3. Statistical analysis: paired differences and cluster bootstrap CIs
    print("\n[Step 3/3] Computing statistical analysis and paired differences...")

    summary_by_corruption = {}
    n_corruptions = len(CORRUPTIONS)
    n_seeds = len(SEEDS)

    tent_grid = np.zeros((n_seeds, n_corruptions))
    bn_grid = np.zeros((n_seeds, n_corruptions))
    src_grid = np.zeros((n_seeds, n_corruptions))

    for c_idx, c in enumerate(CORRUPTIONS):
        summary_by_corruption[c] = {}
        for m in METHODS:
            runs = [r for r in results if r["corruption"] == c and r["method"] == m]
            accs = [r["accuracy"] for r in runs]
            eces = [r["ece"] for r in runs]

            if m == "Source":
                src_grid[:, c_idx] = accs
            elif m == "BN-adapt":
                bn_grid[:, c_idx] = accs
            elif m == "TENT":
                tent_grid[:, c_idx] = accs

            mean_acc = round(float(np.mean(accs)), 2)
            std_acc = round(float(np.std(accs)), 2)
            mean_ece = round(float(np.mean(eces)), 2)
            ci_lower, ci_upper = compute_bootstrap_ci(accs, n_boot=2000, ci=0.95, seed=42)

            summary_by_corruption[c][m] = {
                "mean_acc": mean_acc,
                "std_acc": std_acc,
                "ci_95_acc": [ci_lower, ci_upper],
                "mean_ece": mean_ece,
                "seed_accs": accs,
            }

        # Paired difference: Delta = TENT - BN-adapt (each seed with its own model)
        c_deltas = tent_grid[:, c_idx] - bn_grid[:, c_idx]
        delta_mean = round(float(np.mean(c_deltas)), 2)
        delta_std = round(float(np.std(c_deltas)), 2)
        delta_ci_l, delta_ci_u = compute_bootstrap_ci(list(c_deltas), n_boot=2000, ci=0.95, seed=42)
        summary_by_corruption[c]["paired_delta_tent_minus_bn"] = {
            "mean_delta": delta_mean,
            "std_delta": delta_std,
            "ci_95_delta": [delta_ci_l, delta_ci_u],
            "seed_deltas": [round(float(d), 2) for d in c_deltas],
        }

    # Two-stage cluster bootstrap: overall paired difference
    overall_delta_ci = two_stage_cluster_bootstrap_paired(tent_grid, bn_grid, n_boot=2000, ci=0.95, random_seed=42)
    overall_mean_delta = round(float(np.mean(tent_grid - bn_grid)), 2)

    # Per-family summaries
    family_summary = {}
    for fam_name, fam_corruptions in CORRUPTION_FAMILIES.items():
        family_summary[fam_name] = {}
        fam_indices = [CORRUPTIONS.index(c) for c in fam_corruptions]
        for m in METHODS:
            fam_accs = [summary_by_corruption[c][m]["mean_acc"] for c in fam_corruptions]
            family_summary[fam_name][m] = round(float(np.mean(fam_accs)), 2)
        fam_delta = np.mean(tent_grid[:, fam_indices] - bn_grid[:, fam_indices])
        family_summary[fam_name]["delta_tent_minus_bn"] = round(float(fam_delta), 2)

    # Overall mean
    overall_summary = {}
    for m in METHODS:
        all_accs = [summary_by_corruption[c][m]["mean_acc"] for c in CORRUPTIONS]
        all_eces = [summary_by_corruption[c][m]["mean_ece"] for c in CORRUPTIONS]
        overall_summary[m] = {
            "mean_acc": round(float(np.mean(all_accs)), 2),
            "mean_ece": round(float(np.mean(all_eces)), 2),
            "ci_95_indicative": list(compute_bootstrap_ci(all_accs, n_boot=2000, ci=0.95, seed=42)),
        }

    overall_summary["paired_delta_tent_minus_bn"] = {
        "mean_delta": overall_mean_delta,
        "two_stage_cluster_bootstrap_ci_95": list(overall_delta_ci),
        "ci_caveat": "With only 3 seeds, the confidence intervals are approximate and indicative only.",
    }

    output_payload = {
        "metadata": {
            "phase": "Phase 1 Revised",
            "protocol": "Independent source training seeds + test stream seeds",
            "model_seeds": {
                "42": {"ckpt": CHECKPOINTS[42], "clean_acc": 93.86},
                "43": {"ckpt": CHECKPOINTS[43], "clean_acc": 93.44},
                "44": {"ckpt": CHECKPOINTS[44], "clean_acc": 93.88},
            },
            "dataset": "CIFAR-10-C (Severity 5)",
            "batch_size": BATCH_SIZE,
            "seeds": SEEDS,
            "total_runs": total_runs,
            "total_duration_minutes": round(total_duration / 60.0, 2),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "overall_summary": overall_summary,
        "family_summary": family_summary,
        "summary_by_corruption": summary_by_corruption,
        "raw_runs": results,
    }

    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)

    print(f"\nAll revised Phase 1 results saved -> {RESULTS_PATH}")
    return output_payload


if __name__ == "__main__":
    run_phase1_independent_seeds()

