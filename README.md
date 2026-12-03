# sklearn-emeans

**Status: in development (STATS 607 final project, Fall 2026).**

A NumPy-only reimplementation of **e-means** (Bessa et al., 2026,
[arXiv:2611.09501](https://arxiv.org/abs/2611.09501)), an exponential-moving-average
mini-batch k-means, packaged as a scikit-learn estimator so it can replace
`sklearn.cluster.KMeans` directly. The reference implementation ships only inside FAISS
(`faiss.contrib.e_means`). This project:

1. reimplements it without FAISS, following scikit-learn's estimator conventions,
2. speeds it up based on profiling, and
3. benchmarks wall-clock time to a target loss against scikit-learn `KMeans` and
   `MiniBatchKMeans` on small-k, low-dimensional statistical data.

## Setup

Requires Python ≥ 3.11 (developed and tested on Python 3.14.7, macOS) and `make`.

```bash
make setup             # creates .venv, installs requirements.txt and the package (editable)
make setup-optional    # optional: installs faiss-cpu for the cross-check tests
make test
```

## Repository layout

```
src/emeans/     the package (estimator, algorithm core, scaling laws)
benchmarks/     simulation study (run, summarize, figures) and profile_fit.py
tests/          pytest suite
notebooks/      demo notebook
docs/           ALGORITHM.md (spec), DECISIONS.md, BASELINE.md and OPTIMIZATION.md (speed work),
                ADEMP.md (benchmark design)
results/        generated outputs (git-ignored, rebuilt by make)
```

## Usage

`EMeans` works like `sklearn.cluster.KMeans`. You choose only the number of clusters and the
number of epochs; the batch size and step size come from the paper's scaling laws.

```python
from emeans import EMeans

em = EMeans(n_clusters=50, n_epochs=5, random_state=0).fit(X)
em.cluster_centers_      # (50, n_features)
em.labels_               # last-epoch labels
em.predict(X_new)        # nearest center
```

It passes scikit-learn's `check_estimator`, so it works with `clone`, `Pipeline` and
`GridSearchCV`. See [docs/ALGORITHM.md](docs/ALGORITHM.md) for the algorithm and
[docs/DECISIONS.md](docs/DECISIONS.md) for how it differs from the paper and from FAISS.

## Demo

```bash
make demo     # runs notebooks/demo.ipynb top to bottom, about 15 seconds
```

The notebook fits `EMeans` and `KMeans` on the same data, uses `EMeans` in a scikit-learn
`Pipeline`, and runs a small version of the benchmark with its figure. To open it
interactively: `.venv/bin/jupyter notebook notebooks/demo.ipynb`.

## Benchmark

```bash
make quick    # whole pipeline at small sizes, a few seconds
make all      # full benchmark, about 12 minutes on one core: raw rows, tables, figure
```

`make all` writes `results/raw/benchmark.csv` (one row per scenario, replicate, method and
budget) with `benchmark_config.json` (settings, seeds, git commit, package versions),
`results/tables/loss_time.csv` and `time_to_target.csv`, and
`results/figures/loss_vs_time.pdf`. The design is in [docs/ADEMP.md](docs/ADEMP.md). Loss
values are reproducible exactly; timings depend on the machine.
