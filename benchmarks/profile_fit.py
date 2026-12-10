"""Time and profile EMeans.fit at a few representative sizes.

Usage: python benchmarks/profile_fit.py [--repeats R] [--no-profile]

Prints the median and quartiles of the fit time over R repeats (after one
warm-up fit), then a cProfile table for the middle-sized problem. BLAS is
limited to one thread so timings compare algorithms, not core counts.
"""

import argparse
import time
from cProfile import Profile
from pstats import SortKey, Stats

import numpy as np
from sklearn.datasets import make_blobs
from threadpoolctl import threadpool_limits

from emeans import EMeans

# (name, n, d, k): small, low d, middle d, high d.
PROBLEMS = [
    ("small", 10_000, 2, 10),
    ("low-d", 100_000, 2, 10),
    ("mid", 100_000, 16, 50),
    ("high-d", 100_000, 128, 100),
]
PROFILE_PROBLEM = "mid"
N_EPOCHS = 5


def make_data(n, d, k, seed=0):
    X, _ = make_blobs(n_samples=n, centers=k, n_features=d,
                      center_box=(-10, 10), cluster_std=2.0,
                      random_state=seed)
    return X


def time_fit(X, k, repeats):
    model = EMeans(n_clusters=k, n_epochs=N_EPOCHS, random_state=0)
    model.fit(X)  # warm-up
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model.fit(X)
        times.append(time.perf_counter() - start)
    return np.array(times), model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--no-profile", action="store_true")
    args = parser.parse_args()

    with threadpool_limits(limits=1, user_api="blas"):
        print(f"EMeans.fit, n_epochs={N_EPOCHS}, 1 BLAS thread, "
              f"{args.repeats} repeats")
        print(f"{'problem':8} {'n':>7} {'d':>4} {'k':>4} {'B':>6} "
              f"{'median s':>9} {'q25':>7} {'q75':>7}")
        for name, n, d, k in PROBLEMS:
            X = make_data(n, d, k)
            times, model = time_fit(X, k, args.repeats)
            q25, med, q75 = np.quantile(times, [0.25, 0.5, 0.75])
            print(f"{name:8} {n:7d} {d:4d} {k:4d} {model.batch_size_:6d} "
                  f"{med:9.3f} {q25:7.3f} {q75:7.3f}")

        if not args.no_profile:
            name, n, d, k = next(p for p in PROBLEMS
                                 if p[0] == PROFILE_PROBLEM)
            X = make_data(n, d, k)
            model = EMeans(n_clusters=k, n_epochs=N_EPOCHS, random_state=0)
            model.fit(X)
            print(f"\ncProfile, problem '{name}' (sorted by own time)")
            with Profile() as prof:
                model.fit(X)
            Stats(prof).strip_dirs().sort_stats(SortKey.TIME).print_stats(12)


if __name__ == "__main__":
    main()
