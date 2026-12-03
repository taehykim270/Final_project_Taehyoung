"""Benchmark: data-generating mechanism, summary logic, reproducibility."""

import numpy as np
import pandas as pd
import pytest

from benchmarks import config
from benchmarks.dgp import make_mixture
from benchmarks.run import run_replicate
from benchmarks.summarize import loss_time_table, ratio_of_means, time_to_target


def test_mixture_has_intended_separation_and_spread():
    X, labels, centers = make_mixture(n=20_000, d=16, k=200, separation=3.0,
                                      rng=np.random.default_rng(0))
    assert X.shape == (20_000, 16) and centers.shape == (200, 16)
    # E||c_i - c_j||^2 = separation^2 over ~20,000 pairs.
    diff = centers[:, None, :] - centers[None, :, :]
    pair_sq = np.einsum("ijk,ijk->ij", diff, diff)[np.triu_indices(200, 1)]
    assert pair_sq.mean() == pytest.approx(9.0, rel=0.05)
    # Unit within-cluster SD.
    assert (X - centers[labels]).std() == pytest.approx(1.0, rel=0.02)


def _raw(times, gaps, method, budget, reps=(0, 1, 2)):
    return pd.DataFrame(dict(scenario="s", rep=list(reps), method=method,
                             budget=budget, time_s=times, gap=gaps,
                             status="ok"))


def test_time_to_target_picks_fastest_qualifying_budget():
    raw = pd.concat([
        _raw([4.0, 4.0, 4.0], [0.0, 0.0, 0.0], "KMeans", 25),
        _raw([1.0, 1.0, 1.0], [0.05, 0.05, 0.05], "KMeans", 5),
        _raw([2.0, 2.2, 1.8], [-0.01, -0.02, -0.01], "EMeans", 2),
        _raw([1.0, 1.1, 0.9], [-0.01, -0.01, -0.02], "EMeans", 3),  # faster
        _raw([0.5, 0.5, 0.5], [0.10, 0.12, 0.08], "EMeans", 1),     # too high
        _raw([3.0, 3.0, 3.0], [0.02, 0.03, 0.02], "MiniBatchKMeans", 5),
    ])
    ttt = time_to_target(raw, loss_time_table(raw), tolerance=0.0)
    ttt = ttt.set_index("method")
    assert ttt.loc["EMeans", "budget"] == 3
    assert ttt.loc["EMeans", "speedup_vs_kmeans"] == pytest.approx(4.0)
    assert ttt.loc["KMeans", "budget"] == 25
    assert not ttt.loc["MiniBatchKMeans", "reached"]


def test_ratio_of_means_se_is_zero_for_proportional_pairs():
    ratio, se = ratio_of_means([2.0, 4.0, 6.0], [1.0, 2.0, 3.0])
    assert ratio == pytest.approx(2.0) and se == pytest.approx(0.0)


def test_replicate_is_reproducible_and_complete():
    params = dict(n=2_500, d=2, k=3, separation=4.0)
    a = run_replicate("test", params, rep=0, n_timing=1)
    b = run_replicate("test", params, rep=0, n_timing=1)
    n_tasks = sum(len(budgets) for budgets in config.BUDGETS.values())
    assert len(a) == n_tasks and (a.status == "ok").all()
    pd.testing.assert_series_equal(a.loss, b.loss)
    target = a[(a.method == config.TARGET[0]) & (a.budget == config.TARGET[1])]
    assert target.gap.item() == 0.0
