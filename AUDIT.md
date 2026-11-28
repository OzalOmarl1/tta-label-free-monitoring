# AUDIT.md — Repository Audit Report

**Audit date:** 2026-11-08
**Scope:** `src/`, `scripts/`, `tests/`, `data/`, `results/` (logs + `OVERNIGHT_REPORT.md`), `Vize/` (proposal.html, sunum.html, kaynakca_dogrulama.md).
**Method:** The entire code base was read; the tests were run; claims were recomputed with real runs via `Final/scripts/verify_audit.py` (output: `Final/results/logs/audit_verification.json`). The bibliography was re-verified via API (`Final/scripts/verify_refs.py`).

Status labels: **FIXED** · **VERIFIED** (the claim turned out to be correct) · **COULD NOT BE VERIFIED** (no evidence available) · **DOCUMENTED** (cannot be fixed; reported as a limitation).

## Summary table

| # | Severity | Finding | Status |
|---|---|---|---|
| A1 | High | `scripts/verify_datasets.py` imports the non-existent `ALL_CORRUPTIONS` → the script never runs | FIXED |
| A2 | High | `src/evaluate_phase1.verify_checkpoint_integrity` expects the old single-key hash format (`meta["sha256"]`); because the hash file switched to a per-seed format, `KeyError` → `scripts/run_phase1.py` does not run | FIXED |
| A3 | Medium | `src/train_source.py` hard-codes the seed (42) and writes the log to a file without a seed suffix; the seed 43/44 models were produced with an unversioned change that is not in the repository | FIXED (CLI + seed-suffixed log; new script in Final) |
| A4 | High | In `scripts/benchmark_e2e.py` the TENT optimizer is built with `model.parameters()` BEFORE the BN conversion → the new BN affine parameters are not in the optimizer, **TENT is never updated**; the TENT timings in the proposal document come from this faulty configuration | FIXED (demonstration: V6) |
| A5 | High | `src/methods/tent.py` produces the prediction with a second forward pass AFTER the update; in the official Tent, the prediction comes from the forward pass in which the loss is computed. The Phase-1 TENT numbers were produced with this deviating protocol | FIXED (`predict` parameter; official protocol in Final; effect measured by ablation) |
| A6 | High | The per-corruption "95% CIs" are a bootstrap over n=3 seeds → on 15/15 corruptions the interval is exactly [min, max]; this is not a 95% CI | FIXED (t-CI / hierarchical bootstrap / Wilcoxon in Final) |
| A7 | High | "Noise family CI [7.09%, 9.21%]" in the report — never computed; a concatenation of the interval endpoints of two different corruptions (and the actual lower endpoint is 6.32) | FIXED (correct t-CI, n=3: [5.79, 9.84]) |
| A8 | Medium | "GATE B: seed 42 matched the previous Phase-1 with 0.00 difference" — the previous result file had been overwritten; no evidence of the comparison | COULD NOT BE VERIFIED → an independent reproduction was done instead (V3) |
| A9 | Medium | The "seed" definition conflates model + stream order; model variance and stream variance cannot be separated | FIXED (separate factors + stream ablation in Final) |
| A10 | Low | The seed 42 training time in the log is exactly 47.5 min (the others are full-precision floats) — may have been entered by hand | COULD NOT BE VERIFIED |
| A11 | High | Bibliography: Recht et al. "Do CIFAR-10 Classifiers Generalize to CIFAR-10?" is given as ICML 2019; this work is the arXiv:1806.00451 (2018) preprint (the ICML 2019 paper is the ImageNet version) | FIXED |
| A12 | Medium | `Vize/kaynakca_dogrulama.md` says "MATCH (Fixed)" but `scripts/verify_refs.py` still contains the wrong author/arXiv ID → the report cannot be produced from the script (edited by hand); the year check has a ±1 tolerance (the 2019↔2018 error is not caught); the venue is never verified | FIXED (new script; exact match; venue from the API) |
| A13 | Low | The proposal document labels the bibliography "All [VERIFY]" while the verification report says "all MATCH" — inconsistent status | FIXED (new proposal) |
| A14 | Medium | Budget model: Protocol A (60 runs) estimated at "≈8 min/seed"; measured Phase-1 135 runs = 37.17 min (≈12.4 min/seed, 45 runs) → ~2× underestimate; in Protocol B the CIFAR-10.1 runs and the 5–10 streams of the verifier cells were not budgeted; EATA 15 s assumption | DOCUMENTED (budget in Final from measured times) |
| A15 | Medium | EATA is listed as a "main experiment method" but was not implemented; the Fisher script was never run; H1 depends on EATA | DOCUMENTED (out of scope after the pivot) |
| A16 | Low | `data/cifar-10-python.tar.gz` is 2.2 MB and corrupt (gzip stream truncated midway); not used | DOCUMENTED (parquet is used; file not deleted) |
| A17 | Medium | CIFAR-10-C was downloaded from an unofficial HF mirror (YashP54/cifar10-c) via HTTP Range, assuming a fixed 128-byte npy header; no checksum | PARTIALLY VERIFIED (V4: labels 100% aligned, image correlation 0.81–0.98, Gaussian σ residual 0.0995≈0.10 → consistent with severity 5); official Zenodo checksum: COULD NOT BE VERIFIED |
| A18 | Low | No `requirements.txt`, README or run script; `Final/` and `experiments/` empty; Python `random` and DataLoader worker seeds not fixed | FIXED (Final/) |
| A19 | Low | A PACS module exists but there is no data (dead code); the Dirichlet sampler samples with replacement (at α=0.1 the same image appears in the stream many times) | DOCUMENTED (not used in Final) |
| A20 | Low | BN-adapt uses pure test-batch statistics (not the prior-weighted mixture of Schneider et al.; corresponds to the "BN" baseline in the Tent paper) — a naming nuance | DOCUMENTED |
| A21 | Low | In the Phase-1 metadata the clean accuracies are hard-coded (not read from the hash file) | DOCUMENTED (the values turned out to be correct, V2) |

## Verified claims (real runs)

| Claim (source) | Recomputed | Result |
|---|---|---|
| Checkpoint SHA256 (42/43/44) | 3/3 matched | VERIFIED |
| Clean test accuracy 93.86% / 93.44% / 93.88% | 93.86% / 93.44% / 93.88% | VERIFIED |
| Best val 94.84% (ep 46) / 93.54% (ep 50) / 93.88% (ep 47) | in-checkpoint epoch 46/50/47, val recomputation identical | VERIFIED |
| ResNet-18 ≈11.2 M parameters | 11,173,962 | VERIFIED |
| Phase-1 means (Source 54.03, BN 75.82, TENT 79.54; Δ=+3.72) consistent with the JSON | re-averaged from raw runs: no inconsistency | VERIFIED (internal consistency of the JSON) |
| Phase-1 duration 37.17 min | JSON meta: 37.17 | VERIFIED |
| Reproducibility of the Phase-1 runs | Source/BN 12/12 exact; TENT max. 0.13 pp | VERIFIED (small deviation in TENT) |
| Per-corruption 95% CI | on 15/15, CI = [min, max] (n=3) | INCORRECT (A6) |
| Noise family CI [7.09, 9.21] | actual endpoints [6.32, 9.21]; correct t-CI [5.79, 9.84] | INCORRECT (A7) |
| Benchmark TENT timings | 0 BN parameters in the optimizer, weights do not change | INVALID measurement (A4) |

### V3 — Phase-1 partial reproduction (original code path, seed 42/43 × 3 corruptions × 3 methods)

| Seed | Corruption | Method | Reported acc. | Reproduced | |diff| (pp) |
|---|---|---|---|---|---|
| 42 | gaussian_noise | Source | 23.95 | 23.95 | 0.00 |
| 42 | gaussian_noise | BN-adapt | 67.44 | 67.44 | 0.00 |
| 42 | gaussian_noise | TENT | 74.53 | 74.47 | 0.06 |
| 42 | contrast | Source | 30.49 | 30.49 | 0.00 |
| 42 | contrast | BN-adapt | 84.37 | 84.37 | 0.00 |
| 42 | contrast | TENT | 83.83 | 83.83 | 0.00 |
| 42 | jpeg_compression | Source | 72.67 | 72.67 | 0.00 |
| 42 | jpeg_compression | BN-adapt | 72.02 | 72.02 | 0.00 |
| 42 | jpeg_compression | TENT | 75.79 | 75.79 | 0.00 |
| 43 | gaussian_noise | Source | 29.57 | 29.57 | 0.00 |
| 43 | gaussian_noise | BN-adapt | 63.93 | 63.93 | 0.00 |
| 43 | gaussian_noise | TENT | 71.73 | 71.86 | 0.13 |
| 43 | contrast | Source | 27.53 | 27.53 | 0.00 |
| 43 | contrast | BN-adapt | 82.60 | 82.60 | 0.00 |
| 43 | contrast | TENT | 82.51 | 82.49 | 0.02 |
| 43 | jpeg_compression | Source | 74.56 | 74.56 | 0.00 |
| 43 | jpeg_compression | BN-adapt | 70.00 | 70.00 | 0.00 |
| 43 | jpeg_compression | TENT | 75.64 | 75.64 | 0.00 |

**Conclusion:** 12/12 of the Source and BN-adapt runs were reproduced exactly (0.00 pp). In the TENT runs the largest difference is 0.13 pp (mean 0.035 pp) — consistent with backpropagation on the GPU not being bitwise deterministic. The Phase-1 numbers are therefore **reproducible in practice**, but the report's claim of "exactly 0.00 difference in all 45 runs" was **not verified** for TENT (A8).

## Fixes made (per file)

* `scripts/verify_datasets.py` — import fixed (A1).
* `src/evaluate_phase1.py` — hash verification supports the per-seed format (A2); TENT protocol explicitly `after_update` (for reproducing Phase-1) (A5).
* `src/methods/tent.py` — `predict={"official","after_update"}` parameter; default is the official protocol (A5).
* `src/train_source.py` — `--seed/--epochs` CLI, seed-suffixed log (A3).
* `scripts/benchmark_e2e.py` — the TENT optimizer is built after the conversion (A4).
* `scripts/run_phase1.py` — deprecated (fake seeds with a single checkpoint + overwriting the same file) (A2/A8).
* New clean project `Final/`: thermal guard, deterministic seeding, separate model/stream factors, correct statistics, preregistration, API-based generation of the bibliography, README, requirements, run script.
* The old proposal and presentation (`Vize/proposal.html`, `Vize/sunum.html`, `Vize/kaynakca_dogrulama.md`) were moved under `Arsiv/eski_konu_vize/` (not deleted) because the topic overlapped with a classmate's; an audit note was added at the top of `results/OVERNIGHT_REPORT.md`.

## Situations encountered and documented during execution

* The original CPU-based training data pipeline continually drove the CPU (ACPI thermal zone) to 85 °C on this laptop; the thermal guard paused the workload repeatedly. The interrupted seed-45 run (epoch 23) and 90 preliminary runs taken with the old BN implementation were moved under `Final/_aborted/` without being deleted; they were not used in the final results.
* The new models (45, 46) were trained with the same protocol, but with augmentation on the GPU (same distribution, different RNG stream).
