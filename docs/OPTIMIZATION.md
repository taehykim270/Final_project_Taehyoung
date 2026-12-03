# Optimization

Starting point: git tag `baseline`, documented in [BASELINE.md](BASELINE.md). Same machine and
setup (one BLAS thread, `n_epochs=5`, median of repeated fits after a warm-up). Each change was
made alone, timed, and followed by the full test suite. The regression tests are
`test_vectorized_core_matches_reference` (fast loop vs the literal reference implementation)
and `test_replays_faiss_numpy_emeans` (exact replay of a FAISS run).

## Summary

Fit time (`make profile` for the three `n = 100,000` problems):

| step | n=1e4, d=2, k=10 | n=1e4, d=16, k=10 | low-d (1e5, 2, 10) | mid (1e5, 16, 50) | high-d (1e5, 128, 100) |
|---|---|---|---|---|---|
| baseline | 14.7 ms | 21.1 ms | 66 ms | 347 ms | 3.06 s |
| 1. assignment as a matrix product | 15.6 ms | 21.5 ms | 43 ms | 116 ms | 0.48 s |
| 2. batch sums as a one-hot product | 16.2 ms | 17.8 ms | 42 ms | 79 ms | 0.23 s |
| 3. EMA update without masks | 14.0 ms | – | 40 ms | 78 ms | 0.23 s |
| 4. no distances in the training loop | 11.8 ms | – | 33 ms | 71 ms | 0.22 s |
| **final** | **11.7 ms** | **12.9 ms** | **33 ms** | **69 ms** | **0.21 s** |
| speed-up | 1.3× | 1.6× | 2.0× | 5.0× | 14.4× |

Intermediate small-problem times come from separate runs (– = not measured). The gain grows
with `k d` because the changes removed O(nkd) work done without BLAS. Small
problems gain least: there the time is fixed cost per batch (see "What is left").

## 1. Assignment as a matrix product

**Problem.** The assignment step took 65–88% of the time (BASELINE.md). It formed the
`(rows, k, d)` array of differences `x − c`, squared it and summed over `d`: three passes over
`n k d` values per epoch, without BLAS.

**Solution.** Expand the squared distance. `‖x‖²` is the same for every centroid, so it does
not change the argmin:

```python
# before
diff = X[start:stop, None, :] - centroids[None, :, :]
dist = np.einsum("ijk,ijk->ij", diff, diff)

# after
dist = block @ centroids.T     # (rows, k), one BLAS call
dist *= -2
dist += c_sq                   # ||c||^2, computed once per call
```

The temporary is now `(rows, k)` instead of `(rows, k, d)`, capped at 2²² values.

**Impact.** 1.6× (low-d), 3.0× (mid), 6.4× (high-d).

**Trade-offs.** The expansion subtracts large, nearly equal numbers when points are far from
the origin. Two consequences, both handled and recorded as D11 in [DECISIONS.md](DECISIONS.md):

- `predict` and `score` work on raw data, unlike `fit` (which centers, D9). In float32 with an
  offset of 1000, 1.2% of `predict` labels were wrong. They now shift `X` and the centers by the
  centers' mean first, and a test checks exact labels in that setting.
- In float32 the rounding differs from the reference, which matters only for near-ties. Right
  after a revival split, the two children are about `2δ|c|` apart, so such ties are common. The
  float32 regression test now runs with revival off (exact match); float64 still matches the
  reference to 1e-10 with revival on.

## 2. Batch sums as a one-hot product

**Problem.** After change 1, `np.add.at` became the top item: 33% (mid) and 60% (high-d) of
the time. `ufunc.at` is unbuffered and handles one element at a time, and it is slower still
for float32 input.

**Solution.** Build a `(k, B)` one-hot matrix of the labels and multiply it by the batch:

```python
# before
sums = np.zeros((k, d))
np.add.at(sums, labels, batch)

# after
one_hot = np.zeros((k, B))
one_hot[labels, np.arange(B)] = 1.0
sums = one_hot @ batch
```

This does `k` times more arithmetic, but in one BLAS call. Rows are taken in blocks so the
one-hot matrix also stays under 2²² values.

**Impact.** mid 116 → 79 ms, high-d 0.48 → 0.23 s; low-d unchanged.

**Tried and rejected.** Per-batch time of the batch sums (µs, float64):

| (B, k, d) | `np.add.at` | one-hot | `bincount` per column | flat `bincount` | sort + `reduceat` | SciPy sparse (CSC) |
|---|---|---|---|---|---|---|
| (512, 10, 2) | 7.6 | 9.4 | 3.1 | 4.4 | 14.0 | 6.9 |
| (512, 50, 16) | 36.5 | 14.4 | 19.2 | 14.1 | 20.5 | 7.6 |
| (8192, 100, 128) | 4679 | 733 | 2480 | 1398 | 1944 | 162 |

A sparse CSC one-hot matrix is fastest in isolation, but building it costs a few
microseconds per call. In full fits this matters, because the batch law picks tiny batches
for small `n` and `d ≤ 16` (`B = 64` at `n = 10^4`):

| problem | `np.add.at` | one-hot | flat `bincount` | sparse CSC |
|---|---|---|---|---|
| n=1e4, d=2, k=10, B=64 | 15.6 ms | 15.8 ms | 15.9 ms | 22.3 ms |
| n=1e4, d=16, k=50, B=64 | 25.2 ms | 22.4 ms | 23.4 ms | 27.1 ms |
| n=1e5, d=16, k=50, B=512 | 103 ms | 79 ms | 79 ms | 74 ms |
| n=1e5, d=128, k=100, B=8192 | 492 ms | 229 ms | 264 ms | 191 ms |

Sparse wins only at `d = 128`, outside the range this project studies, and it is slowest on
small problems. The one-hot product is best or close everywhere and needs only NumPy.

## 3. EMA update without masks

**Problem.** On small problems (`n = 10^4`, `B = 64`), `_ema_update` was the largest single item
(about 6 µs of the 20 µs per batch). It made several boolean-mask copies (`centroids[hit]`,
`counts[hit]`, …) of tiny arrays.

**Solution.** With `w = α n_j / N_j`, the update `c + w (mean − c)` equals
`(1 − w) c + (α / N_j) s_j`. This works on all clusters at once. A cluster with no points has
`w = 0` and `s_j = 0`, so it keeps its centroid exactly. The `α = 1` (Lloyd) case keeps the
exact assignment `c = mean`.

**Impact.** 2× faster per call (5.8 → 3.5 µs at k = 10, 28 → 15 µs at k = 100). Small problem
16.2 → 14.0 ms; larger problems change by less than the noise. Matches the old update to 1e-13.

## 4. No distances in the training loop

**Problem.** `nearest_centroid` also returned squared distances (an extra einsum for `‖x‖²`,
a gather and a clip), and the training loop discarded them.

**Solution.** A keyword `return_distance=False`, used by the training loop. `predict` and
`score` still get distances.

**Impact.** 3.5 µs per batch at `(64, 10, 2)`. Small problem 14.0 → 11.8 ms, low-d 40 → 33 ms,
mid 78 → 71 ms.

## Tried and rejected: permuting X once per epoch

Each batch is gathered by fancy indexing, `X[order[start:stop]]`, which copies. Permuting all
of `X` once per epoch would make every batch a view. It gained only 2–4% and needs a second
copy of `X` in memory (1 GB for `n = 10^6`, `d = 128` in float64), so it was reverted.

## What is left

Profile of the mid problem after all changes (share of own time): assignment matrix product
and argmin 43%, loop overhead and fancy indexing 21%, batch sums 17%, EMA update 9%. No single
step dominates. On small problems the time is mostly the fixed cost of about a dozen NumPy calls
per batch (about 15 µs per batch at `B = 64`). Reducing it further would need compiled code
(Numba, Cython), which is outside the scope of a NumPy implementation.

For context (one thread, same data, not a comparison of loss): at `n = 10^4, d = 2, k = 10`,
`KMeans` with 25 Lloyd iterations takes 6.3 ms and `MiniBatchKMeans` 11.0 ms, against 11.7 ms
for `EMeans` with 5 epochs. Whether `EMeans` reaches a given loss sooner is the benchmark's
question.
