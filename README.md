<div align="center">

# Can We Trust the Adapted Model Without Labels?

**Validity of Label-Free Accuracy Estimators after Test-Time Adaptation and an Adapt-or-Not Gate**

[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.11](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA 12.8](https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![NumPy 2.5](https://img.shields.io/badge/NumPy-2.5-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![pandas 3.1](https://img.shields.io/badge/pandas-3.1-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![SciPy 1.18](https://img.shields.io/badge/SciPy-1.18-8CAAE6?logo=scipy&logoColor=white)](https://scipy.org/)
[![scikit-learn 1.9](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Matplotlib 3.11](https://img.shields.io/badge/Matplotlib-3.11-11557C)](https://matplotlib.org/)
[![Preregistered](https://img.shields.io/badge/study-preregistered-blueviolet)](Final/PREREGISTRATION.md)
[![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](Final/tests/test_core.py)
[![Data](https://img.shields.io/badge/data-CIFAR--10%20%7C%20CIFAR--10--C%20%7C%20CIFAR--10.1-lightgrey)](data/README.md)
[![Weights](https://img.shields.io/badge/weights-v1.0%20release-blue?logo=github&logoColor=white)](https://github.com/OzalOmarl1/tta-label-free-monitoring/releases/tag/v1.0)

</div>

---

## Overview

This repository contains the code, preregistration and results of a study on how well the accuracy of a model can be estimated without labels after test-time adaptation (TTA). Five independent CIFAR ResNet-18 models were run with Source, BN-adapt and TENT on clean CIFAR-10, 15 CIFAR-10-C corruptions (severity 5) and CIFAR-10.1, under i.i.d. and label-sorted streams. The errors of the AC, AC-TS, DoC, ATC-MC, ATC-NE and GDE estimators were then measured with preregistered hypothesis tests, and a label-free "adapt / do not adapt" gate was evaluated.

## Results at a glance

All numbers: 5 independent ResNet-18 models (mean ± std), 16 shifted domains (15 CIFAR-10-C corruptions + CIFAR-10.1), test batches of 64 samples. **iid64** = shuffled test stream, **sorted64** = label-sorted test stream.

### 1. Test-time adaptation works on i.i.d. streams

![Per-domain accuracy of Source, BN-adapt and TENT](assets/figures/1_per_domain_accuracy.png)

On the i.i.d. stream, TENT is more accurate than the unadapted model on all 15 corruptions; mean shifted accuracy goes from **56.3%** (Source) to **76.6%** (BN-adapt) and **79.8%** (TENT). On the label-sorted stream, BN-adapt and TENT collapse to **21.0%** and **19.7%**, and on the natural shift CIFAR-10.1 neither surpasses the unadapted model.

### 2. How wrong are label-free accuracy estimates?

![Mean absolute error of label-free estimators](assets/figures/2_estimator_error_heatmap.png)

Mean absolute error (percentage points) of each label-free accuracy estimator. After i.i.d. adaptation, agreement between independent models (**GDE**) is the most accurate estimator (**1.4–1.6 pp**). On label-sorted streams, every estimator is off by **26–64 pp** for the adapted models.

### 3. Estimates vs. true accuracy

![Label-free estimate vs. true accuracy](assets/figures/3_estimate_vs_true.png)

Domain-level estimates on the i.i.d. stream (5-model average). The dashed line is a perfect estimate; points above it mean the estimator overestimates accuracy.

### 4. A label-free "adapt or not" gate

![Regret of the adapt-or-not gate](assets/figures/4_adapt_or_not_gate_regret.png)

Regret relative to an oracle that always picks the best option (lower is better). The mean regret of the GDE gate is **0.06 pp** (pooled over both conditions) and that of the confidence-based gates at most **3.6 pp** in either condition, while every fixed policy incurs a large mean regret in one condition: **23.7 pp** for always Source (i.i.d.), **35.3 pp** for always BN-adapt and **36.6 pp** for always TENT (label-sorted).

Full result table and hypothesis decisions: [`Final/README.md`](Final/README.md).

## Repository structure

```
Final/                  main project (ttamon package)
  ttamon/               data, models, methods, estimators, metrics, statistics, thermal guard
  scripts/              training, prediction collection, analysis, figures, audit checks
  tests/                pytest unit tests
  results/              all_runs.csv, summary.json, tables/, logs/   (raw logits: see Releases)
  figures/              analysis figures
  thermal/              notes on the thermal guard
  PREREGISTRATION.md    preregistered hypotheses and deviations
src/, scripts/, tests/  pilot (audited) code base, used by Final/scripts/verify_audit.py
results/                logs of the pilot code base (incl. training curves for seeds 42–44)
AUDIT.md                audit findings for the pilot code base
assets/figures/         the English result figures shown in this README
data/                   datasets (not in the repository; see data/README.md)
```

## Large files (GitHub Releases)

Model weights and raw logits are not stored in the repository. They are attached to the **Releases** page (`v1.0`):

| File | Where to put it |
|---|---|
| `resnet18_cifar10_seed42.pth` … `seed46.pth` | `src/models/checkpoints/` |
| `raw_logits.zip` | extract into `Final/results/` (→ `Final/results/raw/`) |
| `SHA256SUMS.txt` | to verify the downloaded files |

The checkpoint SHA256 values match `Final/results/logs/checkpoint_hashes_final.json`.

If you are viewing an anonymized copy of this repository, the Releases page is not accessible; the checkpoints and raw logits will be made publicly available upon publication. All tables and statistics can still be checked against `Final/results/all_runs.csv` and `Final/results/summary.json`.

## Installation

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r Final\requirements.txt --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple
cd Final
..\.venv\Scripts\python.exe -m pytest -q
```

## Reproduction

* **Tables and figures only** (no GPU or retraining needed): download the datasets as described in `data/README.md` (labels are read from them), extract `raw_logits.zip` into `Final/results/`, then run `python scripts/analyze.py` and `python scripts/make_figures.py` inside `Final/`.
* **Full pipeline:** download the datasets as described in `data/README.md`, place the checkpoints, and run `Final/run_all.ps1` (Windows) or `Final/run_all.sh`.

All reported numbers are generated automatically into `Final/results/summary.json` and `Final/results/tables/`. Seeds, environment and hardware details are in `Final/README.md`.

## Data note

The CIFAR-10, CIFAR-10-C and CIFAR-10.1 datasets are not included in this repository and are subject to the terms of their original sources.
