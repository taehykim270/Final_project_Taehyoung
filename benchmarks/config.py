"""Benchmark settings (docs/ADEMP.md). Change STUDY_ID when settings change."""

STUDY_ID = "focused-v1"
MASTER_SEED = 607
N_TIMING = 3          # fits per (replicate, method, budget); the median time is kept

# Each scenario changes one factor from "base". separation = typical distance
# between cluster centers, in units of the within-cluster SD.
SCENARIOS = {
    "base": dict(n=100_000, d=16, k=20, separation=2.0),
    "separated": dict(n=100_000, d=16, k=20, separation=6.0),
    "small-low-d": dict(n=10_000, d=2, k=10, separation=2.0),
}

# Replicates per scenario, from a 10-replicate pilot: n_sim = (SD / 0.25)^2 for
# an MCSE of 0.25 percentage points on the mean loss gap, at least 20.
N_REPS = {"base": 20, "separated": 100, "small-low-d": 100}

# Budget = Lloyd iterations (KMeans) or passes over the data (the others).
BUDGETS = {
    "KMeans": (1, 2, 3, 5, 10, 25),
    "MiniBatchKMeans": (1, 2, 3, 5, 10),
    "EMeans": (1, 2, 3, 5, 10),
    "EMeans-no-revival": (1, 2, 3, 5, 10),
}
TARGET = ("KMeans", 25)   # its loss in the same replicate is the target loss

# Quick mode (make quick): a smoke test of the whole pipeline in under a minute.
# n is scaled down but kept >= 5000: one MiniBatchKMeans pass needs n >= its
# batch size (1024), or it takes zero steps and fails.
QUICK = dict(n_reps=3, n_scale=0.1, n_min=5_000, n_timing=1)
