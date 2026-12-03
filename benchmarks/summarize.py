"""Summarize raw benchmark rows into tables with Monte Carlo standard errors.

Usage: python -m benchmarks.summarize [--quick]

Reads results/raw/benchmark.csv and writes, in results/tables/:
- loss_time.csv: mean time and mean loss gap per (scenario, method, budget)
- time_to_target.csv: time to reach the target loss, and speed-up vs KMeans
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

RAW_DIR = Path("results/raw")
TABLE_DIR = Path("results/tables")
# Target loss, or within 1% of it.
TOLERANCES = (0.0, 0.01)


def mcse(values):
    """Monte Carlo SE of a mean."""
    values = np.asarray(values, dtype=float)
    return values.std(ddof=1) / np.sqrt(values.size)


def ratio_of_means(a, b):
    """mean(a) / mean(b) for paired samples, with a delta-method SE."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ratio = a.mean() / b.mean()
    return ratio, mcse(a - ratio * b) / b.mean()


def loss_time_table(raw):
    """Mean time and mean relative loss gap per (scenario, method, budget)."""
    ok = raw[raw.status == "ok"]
    groups = ok.groupby(["scenario", "method", "budget"])
    table = pd.DataFrame({
        "n_reps": groups.size(),
        "time_mean": groups.time_s.mean(),
        "time_mcse": groups.time_s.agg(mcse),
        "gap_mean": groups.gap.mean(),
        "gap_mcse": groups.gap.agg(mcse),
        "reach_rate": groups.gap.agg(lambda g: float((g <= 0).mean())),
    })
    failed = raw[raw.status != "ok"].groupby(
        ["scenario", "method", "budget"]).size()
    table["n_failed"] = failed.reindex(table.index, fill_value=0)
    return table.reset_index()


def time_to_target(raw, table, tolerance):
    """Fastest budget whose mean gap is below the tolerance with confidence.

    A budget qualifies if gap_mean + 2 gap_mcse <= tolerance. Among those,
    the one with the smallest mean time is chosen (more epochs can be faster
    for EMeans, whose batch size grows with the number of epochs). The
    speed-up is mean KMeans time / mean method time at the chosen budgets,
    paired by replicate.
    """
    ok = raw[raw.status == "ok"]
    rows = []
    for (scenario, method), sub in table.groupby(["scenario", "method"]):
        good = sub[sub.gap_mean + 2 * sub.gap_mcse <= tolerance]
        row = dict(scenario=scenario, tolerance=tolerance, method=method,
                   reached=not good.empty)
        if not good.empty:
            best = good.loc[good.time_mean.idxmin()]
            row.update(budget=int(best.budget), time_mean=best.time_mean,
                       time_mcse=best.time_mcse, gap_mean=best.gap_mean,
                       gap_mcse=best.gap_mcse)
        rows.append(row)
    result = pd.DataFrame(rows)

    # Speed-up vs KMeans, paired by replicate.
    result["speedup_vs_kmeans"] = np.nan
    result["speedup_mcse"] = np.nan
    for scenario, sub in result.groupby("scenario"):
        ref = sub[sub.method == config.TARGET[0]]
        if ref.empty or not ref.reached.item():
            continue
        ref_times = ok[(ok.scenario == scenario)
                       & (ok.method == config.TARGET[0])
                       & (ok.budget == ref.budget.item())].set_index("rep").time_s
        for i, row in sub[sub.reached].iterrows():
            times = ok[(ok.scenario == scenario) & (ok.method == row.method)
                       & (ok.budget == row.budget)].set_index("rep").time_s
            paired = pd.concat([ref_times, times], axis=1, join="inner")
            speedup, se = ratio_of_means(paired.iloc[:, 0], paired.iloc[:, 1])
            result.loc[i, ["speedup_vs_kmeans", "speedup_mcse"]] = speedup, se
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    stem = "_quick" if args.quick else ""

    raw = pd.read_csv(RAW_DIR / f"benchmark{stem}.csv")
    table = loss_time_table(raw)
    ttt = pd.concat([time_to_target(raw, table, tol) for tol in TOLERANCES],
                    ignore_index=True)

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLE_DIR / f"loss_time{stem}.csv", index=False)
    ttt.to_csv(TABLE_DIR / f"time_to_target{stem}.csv", index=False)

    show = ttt.assign(time_ms=1e3 * ttt.time_mean, gap_pct=100 * ttt.gap_mean)
    cols = ["scenario", "tolerance", "method", "budget", "time_ms", "gap_pct",
            "speedup_vs_kmeans", "speedup_mcse"]
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(show[cols].to_string(index=False))


if __name__ == "__main__":
    main()
