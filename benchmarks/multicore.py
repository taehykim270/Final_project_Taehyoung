"""Fit times on one thread and on all cores, for one replicate of "base".

Usage: python -m benchmarks.multicore [--repeats R]

The benchmark runs every method on one thread (docs/ADEMP.md). This script
shows how much each method gains from more cores: KMeans with 25 Lloyd
iterations (the target), EMeans with 2 epochs (its time-to-target budget) and
MiniBatchKMeans with 1 epoch. Prints the median of R fits after a warm-up;
writes no files. Times depend on the machine.
"""

import argparse
import contextlib
import os

import numpy as np
from threadpoolctl import threadpool_limits

from .config import SCENARIOS
from .run import fit_once, replicate_inputs

FITS = [("KMeans", 25), ("EMeans", 2), ("MiniBatchKMeans", 1)]


def median_time(method, budget, k, init, seed, X, repeats):
    fit_once(method, k, init, budget, seed, X)  # warm-up
    return float(np.median([fit_once(method, k, init, budget, seed, X)[0]
                            for _ in range(repeats)]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    X, init, seed = replicate_inputs("base", SCENARIOS["base"], rep=0)
    k = len(init)
    settings = {"1 thread": lambda: threadpool_limits(limits=1),
                f"{os.cpu_count()} cores": contextlib.nullcontext}
    times = {}
    for label, limit in settings.items():
        with limit():
            for method, budget in FITS:
                times[label, method] = median_time(method, budget, k, init,
                                                   seed, X, args.repeats)

    print(f"base scenario, replicate 0, median of {args.repeats} fits (ms)")
    print(f"{'method':24}" + "".join(f"{label:>12}" for label in settings))
    for method, budget in FITS:
        name = f"{method} ({budget})"
        print(f"{name:24}" + "".join(f"{1e3 * times[label, method]:12.1f}"
                                     for label in settings))
    print(f"{'EMeans vs KMeans':24}" + "".join(
        f"{times[label, 'KMeans'] / times[label, 'EMeans']:11.1f}x"
        for label in settings))


if __name__ == "__main__":
    main()
