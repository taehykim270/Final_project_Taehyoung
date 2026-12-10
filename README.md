# sklearn-emeans

STATS 607 final project, Fall 2026.

A NumPy-only reimplementation of **e-means** (Bessa et al., 2026,
[arXiv:2611.09501](https://arxiv.org/abs/2611.09501)), an exponential-moving-average
mini-batch k-means, as a scikit-learn estimator with the same interface as
`sklearn.cluster.KMeans` (`fit`, `predict`, `score` and the fitted attributes). Until now it shipped only inside FAISS. The project reimplements it, speeds it up
based on profiling, and benchmarks it against `KMeans` and `MiniBatchKMeans`.

**Key finding.** On one thread, `EMeans` reaches the loss of 25 Lloyd iterations about 4 times
sooner than `KMeans` on mid-size data (100,000 points, 16 dimensions, 20 clusters), but is
slower on small 2-D data. With all cores, the mid-size speed-up drops to about 1.3×.

## Setup

Requires Python ≥ 3.11 (tested on 3.14.7, macOS) and `make`. No external data is needed.

```bash
make setup             # creates .venv and installs the package with its requirements
make setup-optional    # optional: faiss-cpu, for the tests that compare with FAISS
make test              # about 5 seconds
```

## Usage

`EMeans` works like `KMeans`. You choose the number of clusters and of epochs; the batch size
and step size come from the paper's scaling laws.

```python
from emeans import EMeans

em = EMeans(n_clusters=50, n_epochs=5, random_state=0).fit(X)
em.cluster_centers_      # (50, n_features)
em.labels_               # last-epoch labels
em.predict(X_new)        # nearest center
```

It passes scikit-learn's `check_estimator`, so it works in `Pipeline` and `GridSearchCV`.
[docs/ALGORITHM.md](docs/ALGORITHM.md) describes the algorithm and
[docs/DECISIONS.md](docs/DECISIONS.md) how it differs from the paper and FAISS.

## Demo

```bash
make demo     # runs notebooks/demo.ipynb, about 30 seconds
```

It compares `EMeans` with `KMeans`, uses `EMeans` in a `Pipeline`, and runs a small benchmark.

## Benchmark and other targets

| command | what it does | time |
|---|---|---|
| `make quick` | benchmark pipeline at small sizes | under 10 s |
| `make all` | full benchmark: raw rows, tables, figures in `results/` | 12 min |
| `make reproduce` | `setup`, `clean`, `test` and `all` from a fresh clone | 15 min |
| `make profile` | timing table and cProfile of `EMeans.fit` | 8 s |
| `make multicore` | fit times on one thread vs all cores, one replicate | 10 s |
| `make report` | `report/report-KIM.pdf`; needs LaTeX and the figure from `make all` | |
| `make clean` | delete generated results | |

Times are on an Apple M5 laptop; the benchmark uses one thread. Its design is in
[docs/ADEMP.md](docs/ADEMP.md). Loss values reproduce exactly; timings depend on the machine.

## Layout

```
src/emeans/     the package
benchmarks/     simulation study and profiling script
tests/          pytest suite
notebooks/      demo
docs/           algorithm spec, decisions, speed-up notes, benchmark design
report/         project report
```

## AI use

I used Claude Code (Anthropic) to revise code and documents. I wrote the first drafts and
skeleton code, verified the revisions, and reread them to point out wording to change.
