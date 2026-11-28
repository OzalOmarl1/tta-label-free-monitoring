# Preregistration — Written before the main experiments were run

**Date:** 2026-11-08 (before the main experiments and the additional models [seed 45, 46] were completed)
**Project:** Can We Trust the Adapted Model Without Labels? Validity of Label-Free Accuracy Estimators after TTA

## Transparency note
In the Phase-1 pilot (original topic), the Source/BN-adapt/TENT accuracies and ECE values on CIFAR-10-C severity 5
were seen (TENT ECE ≈ BN-adapt ECE). H1 is therefore not completely "blind". None of the measurements related
to H2–H5 (estimator errors, agreement, gate regret, non-i.i.d. stream, N=16) were available at the time
of writing.

## Units and design
* 5 independent source models (seeds 42–46), 17 domains (clean, 15× CIFAR-10-C severity 5, CIFAR-10.1),
  3 methods (Source, BN-adapt, TENT [Adam, lr=1e-3, 1 step, official prediction protocol]),
  3 conditions: `iid64` (main), `sorted64` (label-sorted, non-i.i.d. stream), `iid16`.
* All models see the same stream (stream seed 2026); stream-order variance is measured in a separate ablation.
* Statistical unit: **domain** (n = 16 shifted domains; the clean domain is reported separately). Seeds are averaged
  within a domain (pseudo-replication is avoided); the across-seed std is reported separately.
* Tests: two-sided Wilcoxon signed-rank test, Holm correction (within each hypothesis family), α = 0.05.
  Effect size: matched-pairs rank-biserial correlation. CI: domain→seed hierarchical bootstrap (10,000).

## Hypotheses
* **H1 (Calibration):** In `iid64`, on the shifted domains, TENT's overconfidence (mean confidence − accuracy)
  is larger than BN-adapt's. Test: Wilcoxon (TENT vs BN-adapt), n=16.
* **H2 (Estimator validity):** The absolute estimation error of source-referenced confidence-based estimators (AC, AC-TS, DoC,
  ATC-MC, ATC-NE) is larger for the TENT-adapted model than for BN-adapt.
  Test: Wilcoxon for each estimator (|error|_TENT vs |error|_BN), n=16, Holm (5 tests).
* **H3 (Agreement robustness):** The MAE of the GDE estimator, based on agreement between independent models, is lower for the
  adapted models (BN-adapt and TENT) than the MAE of the best confidence-based estimator.
  Because the "best" estimator is selected by the mean MAE on the test domains, not on the *clean validation set*,
  this comparison is conservative against GDE. Test: Wilcoxon, n=16, Holm (2 tests).
* **H4 (Non-i.i.d. stream):** In the `sorted64` condition, BN-adapt and TENT fall below Source, and
  the MAE of the confidence-based estimators increases relative to `iid64`. Test: Wilcoxon, n=16.
* **H5 (Label-free adapt-or-not gate):** For each (condition, domain, model), a gate that selects, from {Source, BN-adapt, TENT},
  the one with the highest estimated accuracy has a lower mean regret (oracle − selected accuracy) than the best *fixed* policy
  (pooled over conditions). Test: Wilcoxon, n = 3 conditions × 16 domains = 48 (after deviation: 2 conditions × 16 = 32; see Deviations).

**Additional clarification (added while writing the analysis code, before any gate/estimator result was seen):**
The *primary* gate in H5 uses the GDE (agreement) estimates; gates built with the other estimators are
exploratory. The "best confidence-based estimator" in H3 is the one with the lowest test MAE among
5 estimators × 2 reference types (source / matched) = 10 candidates. Primary measurement for H4: (i) BN-adapt and TENT accuracy
vs Source, (ii) mean |error| of the 5 confidence-based estimators (source-referenced) `sorted64` vs `iid64`;
these 4 tests are Holm-corrected together.

## Decision rule
Holm-corrected p < 0.05 **and** effect direction consistent with the hypothesis → "supported"; p ≥ 0.05 → "not supported
(insufficient evidence)"; significant and in the opposite direction → "refuted". All results (including negative ones) are reported.

## Exploratory analyses
TENT learning rate (1e-4, 1e-2), the "post-update prediction" protocol of the original code, reference type
(source model vs method-matched validation), stream-order variance, per-class error analysis.

## Deviations — 2026-11-08, before any hypothesis result was analyzed
1. **The `iid16` condition was removed from scope.** Reason: Because the CPU and GPU share cooling on the laptop,
   the thermal guard (CPU 85 °C / GPU 80 °C) frequently paused the workload; the full plan would have taken ~10 hours. The N=16 TENT
   runs were the most expensive item. Consequence: H1–H4 are already defined on `iid64`/`sorted64`; **the H5 pool is tested over
   2 conditions × 16 domains = 32 units instead of 3**.
2. **The TENT lr=1e-4 ablation was removed** (exploratory; the lr=1e-2 and post-update prediction ablations are kept).
3. **Source was removed from the stream-order ablation** (the Source prediction is mathematically independent of stream order).
When these deviations were written, only the first ~80 runs of the iid64 condition for seeds 42–44 were available, and none of them had been analyzed.
