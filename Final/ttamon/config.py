"""Experiment design: all constants in one place (preregistration: PREREGISTRATION.md)."""

MODEL_SEEDS = [42, 43, 44, 45, 46]        # 5 independently trained source models
MAIN_STREAM_SEED = 2026                    # all models see the SAME stream (model and stream effects are separated)
STREAM_ABLATION_SEEDS = [11, 12, 13]       # stream-order variance (model 42 only)
STREAM_ABLATION_MODEL = 42

# condition name -> (stream type, batch size)
CONDITIONS = {
    "iid64": ("iid", 64),        # main condition: i.i.d. stream, N=64
    "sorted64": ("sorted", 64),  # non-i.i.d. (label-sorted) stream, N=64
}
# DEVIATION (PREREGISTRATION.md §Deviations): the "iid16" (N=16) condition and the TENT lr=1e-4 ablation were
# dropped from scope because of thermal constraints, before any results were seen.
DROPPED_CONDITIONS = {"iid16": ("iid", 16)}

MAIN_METHODS = ["Source", "BN-adapt", "TENT"]

# method variant name -> (base method, kwargs)
VARIANTS = {
    "Source": ("Source", {}),
    "BN-adapt": ("BN-adapt", {}),
    "TENT": ("TENT", {"lr": 1e-3, "steps": 1, "predict": "official"}),
    "TENT-after": ("TENT", {"lr": 1e-3, "steps": 1, "predict": "after_update"}),  # behaviour of the original code
    "TENT-lr1e-4": ("TENT", {"lr": 1e-4, "steps": 1, "predict": "official"}),
    "TENT-lr1e-2": ("TENT", {"lr": 1e-2, "steps": 1, "predict": "official"}),
}
ABLATION_VARIANTS = ["TENT-after", "TENT-lr1e-2"]   # iid64 only
STREAM_METHODS = ["BN-adapt", "TENT"]   # Source predictions do not depend on stream order
