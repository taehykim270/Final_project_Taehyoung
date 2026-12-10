# Baseline performance

Measured on the code at git tag `baseline`, before any speed work, with
`benchmarks/profile_fit.py` (`make profile`, added in the next commit).

**Setup.** Apple M5 laptop (10 cores, 16 GB, macOS), Python 3.14.7, NumPy 2.5.5, one BLAS
thread. Gaussian blobs (`k` true clusters, `cluster_std = 2`, centers in `[-10, 10]^d`),
`EMeans(n_clusters=k, n_epochs=5, random_state=0)`. Each time is the median of 7 fits
after one warm-up fit (quartiles in brackets).

## Run time

| problem | n | d | k | batch B | EMeans 5 epochs | KMeans, 25 Lloyd iterations | MiniBatchKMeans (defaults) |
|---|---|---|---|---|---|---|---|
| low-d | 100,000 | 2 | 10 | 512 | 0.069 s [0.068, 0.069] | 0.058 s | 0.086 s |
| mid | 100,000 | 16 | 50 | 512 | 0.347 s [0.347, 0.349] | 0.228 s | 0.195 s |
| high-d | 100,000 | 128 | 100 | 8192 | 3.08 s [3.07, 3.13] | 0.68 s | 0.48 s |

The scikit-learn times (median of 5, one thread, random init) are for context only. The
loss each method reaches is compared in the benchmark, not here.

## Profile

cProfile of one fit, sorted by own time (`tottime`). Share = own time / total.

| function | low-d | mid | high-d | what it is |
|---|---|---|---|---|
| `nearest_centroid` (own) | 41% | 56% | 58% | `X[:, None, :] - C[None]`: builds a `(rows, k, d)` array |
| `einsum` (inside it) | 17% | 21% | 29% | squares and sums that array over `d` |
| `ufunc.at` (`np.add.at`) | 10% | 11% | 9% | per-cluster sums of the batch |
| `emeans_fit` (own) | 11% | 5% | 2% | loop overhead, fancy indexing `X[index]` |
| `_ema_update` | 8% | 2% | <1% | EMA of counts and centroids |
| `argmin` | 3% | 3% | <1% | |
| `_revive`, schedule, validation | <2% | <1% | <1% | |

Total fit time: 0.071 s, 0.363 s, 3.05 s.

**Bottleneck: the assignment step**, 65–88% of the time. The second one, `np.add.at`, takes
about 10%. Revival and input validation are negligible.

## Complexity

Each epoch processes all `n` points once, in `ceil(n/B)` batches.

| step | per epoch | note |
|---|---|---|
| assignment | O(n k d) | baseline forms the `(rows, k, d)` difference array explicitly: 3 passes over `n k d` values, and no BLAS |
| batch sums (`np.add.at`) | O(n d) | unbuffered scatter-add with a large constant |
| EMA update | O((n/B) k d) | small unless `B` is small |
| revival | O((n/B) k log k) / 5 | |

The assignment step is the only O(n k d) term, which matches the profile: its share grows
with `k d`. The `(rows, k, d)` temporary is capped at 2^22 values (32 MB in float64) by
processing rows in blocks.

## Numerical checks

- The test suite passes with warnings turned into errors (`pytest -W error`).
- No convergence issues to report: the algorithm runs a fixed number of epochs.
