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
benchmarks/     simulation study: DGPs, methods, run, summarize, figures
tests/          pytest suite
notebooks/      demo notebook
docs/           ALGORITHM.md (spec), DECISIONS.md
results/        generated outputs (git-ignored, rebuilt by make)
```

## Usage

_To be written once `EMeans` exists._
