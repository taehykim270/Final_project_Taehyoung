"""Run the benchmark and save one raw row per (scenario, replicate, method, budget).

Usage: python -m benchmarks.run [--quick] [--n-reps R] [--scenarios NAME ...]

Writes results/raw/benchmark.csv (or benchmark_quick.csv) and a JSON file with
the settings, seed rule, git commit and package versions next to it.
"""

import argparse
import hashlib
import json
import platform
import subprocess
import time
import warnings
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import config
from .dgp import make_mixture
from .methods import full_loss, make_estimator

RAW_DIR = Path("results/raw")
SEED_RULE = ("SeedSequence([MASTER_SEED, *sha256(json([scenario, rep, task]))[:16] "
             "as 4 uint32]); tasks: data, init, method, order")


def rng_for(scenario, rep, task):
    """Independent stream for one task of one replicate, keyed by what it is."""
    label = json.dumps([scenario, rep, task], separators=(",", ":"))
    words = np.frombuffer(hashlib.sha256(label.encode()).digest()[:16],
                          dtype="<u4").tolist()
    return np.random.default_rng(
        np.random.SeedSequence([config.MASTER_SEED, *words]))


def replicate_inputs(scenario, params, rep):
    """Data, initial centroids and method seed of one replicate."""
    X, _, _ = make_mixture(**params, rng=rng_for(scenario, rep, "data"))
    rows = rng_for(scenario, rep, "init").choice(len(X), params["k"],
                                                 replace=False)
    seed = int(rng_for(scenario, rep, "method").integers(2**31 - 1))
    return X, X[rows], seed


def fit_once(method, k, init, budget, seed, X):
    """Fit one estimator; return (seconds, estimator, warning messages)."""
    est = make_estimator(method, k, init, budget, seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        start = time.perf_counter()
        est.fit(X)
        seconds = time.perf_counter() - start
    return seconds, est, sorted({str(w.message) for w in caught})


def run_replicate(scenario, params, rep, n_timing):
    """All (method, budget) fits of one replicate, in a random order."""
    X, init, seed = replicate_inputs(scenario, params, rep)
    tasks = [(m, b) for m, budgets in config.BUDGETS.items() for b in budgets]
    order = rng_for(scenario, rep, "order").permutation(len(tasks))
    rows = []
    for i in order:
        method, budget = tasks[i]
        row = dict(scenario=scenario, rep=rep, method=method, budget=budget,
                   seed_key=f"{scenario}/{rep}", **params)
        try:
            times = []
            for _ in range(n_timing):
                seconds, est, messages = fit_once(method, params["k"], init,
                                                  budget, seed, X)
                times.append(seconds)
            row.update(time_s=float(np.median(times)),
                       loss=full_loss(X, est.cluster_centers_),
                       status="ok", message=" | ".join(messages))
        except Exception as exc:  # keep failures as rows
            row.update(time_s=np.nan, loss=np.nan, status="error",
                       message=f"{type(exc).__name__}: {exc}")
        rows.append(row)
    rows = pd.DataFrame(rows)
    target = rows.loc[(rows.method == config.TARGET[0])
                      & (rows.budget == config.TARGET[1]), "loss"].item()
    rows["target"] = target
    rows["gap"] = rows["loss"] / target - 1
    return rows


def warm_up(scenario, params):
    """One untimed fit per method, so the first timed fit pays no start-up cost."""
    X, init, seed = replicate_inputs(scenario, params, rep=-1)
    for method in config.BUDGETS:
        fit_once(method, params["k"], init, 1, seed, X)


def provenance():
    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    try:
        git_info = {"commit": git("rev-parse", "HEAD"),
                    "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        git_info = {"commit": "unavailable", "dirty": None}
    packages = ("numpy", "scipy", "scikit-learn", "pandas", "threadpoolctl",
                "sklearn-emeans")
    return {"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "python": platform.python_version(),
            "machine": f"{platform.system()} {platform.machine()} "
                       f"{platform.processor()}",
            "packages": {p: metadata.version(p) for p in packages},
            "git": git_info}


def save_atomic(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--n-reps", type=int)
    parser.add_argument("--scenarios", nargs="+", choices=config.SCENARIOS)
    args = parser.parse_args()

    names = args.scenarios or list(config.SCENARIOS)
    scenarios = {name: dict(config.SCENARIOS[name]) for name in names}
    n_reps = {name: args.n_reps or (config.QUICK["n_reps"] if args.quick
                                    else config.N_REPS[name])
              for name in names}
    n_timing = config.QUICK["n_timing"] if args.quick else config.N_TIMING
    if args.quick:
        for params in scenarios.values():
            params["n"] = max(int(params["n"] * config.QUICK["n_scale"]),
                              config.QUICK["n_min"])

    start = time.perf_counter()
    frames = []
    with threadpool_limits(limits=1):  # BLAS and OpenMP: one thread each
        for scenario, params in scenarios.items():
            warm_up(scenario, params)
            for rep in range(n_reps[scenario]):
                frames.append(run_replicate(scenario, params, rep, n_timing))
                print(f"{scenario}: replicate {rep + 1}/{n_reps[scenario]}",
                      flush=True)
    raw = pd.concat(frames, ignore_index=True)

    stem = "benchmark_quick" if args.quick else "benchmark"
    save_atomic(raw, RAW_DIR / f"{stem}.csv")
    meta = {"study_id": config.STUDY_ID, "n_reps": n_reps, "n_timing": n_timing,
            "scenarios": scenarios, "budgets": config.BUDGETS,
            "target": config.TARGET, "threads": 1,
            "generator": "PCG64", "master_seed": config.MASTER_SEED,
            "seed_rule": SEED_RULE,
            "elapsed_s": round(time.perf_counter() - start, 1), **provenance()}
    (RAW_DIR / f"{stem}_config.json").write_text(json.dumps(meta, indent=2))
    n_failed = int((raw.status != "ok").sum())
    print(f"saved {len(raw)} rows ({n_failed} failed) in {meta['elapsed_s']} s")


if __name__ == "__main__":
    main()
