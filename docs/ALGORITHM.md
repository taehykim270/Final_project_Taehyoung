# e-means: algorithm specification

This file specifies the algorithm this package implements. It was checked against two sources:

- **Paper**: Bessa et al., *e-means: outperforming k-means (in one-tenth the epochs)*,
  arXiv:2611.09501v1.
- **Source**: `faiss.contrib.e_means` in `faiss-cpu==1.16.0` (MIT license), mainly `base.py`
  and `e_means.py` (`NumpyEmeans`).

Where they disagree, we follow the source (§6). Each choice is logged in
[DECISIONS.md](DECISIONS.md).

**Notation.** `n` points in `R^d`, `k` clusters, `T` epochs (passes over the data), batch size
`B`, step size `α`.

---

## 1. Idea

Each cluster `j` keeps an exponential moving average (EMA) of the **count** `N_j` and the
**sum** `S_j` of the points assigned to it. Its centroid is `c_j = S_j / N_j`. For each batch,
with `n_j` and `s_j` the count and sum of the batch points assigned to `j`:

```
N_j <- (1 - α) N_j + α n_j
S_j <- (1 - α) S_j + α s_j
```

## 2. Hyperparameters

The user chooses only `k` and `T`. The batch size and initial step come from scaling laws.

**Batch size.** `B_raw = C · k^0.134749 · n^0.876473 · T^0.813344`, with

| law | `C` | used when |
|---|---|---|
| throughput | 0.035134 | `d > 16` |
| quality | 0.00439175 (throughput / 8) | `d ≤ 16` |

`B_raw` is rounded to the nearest power of two (measured by ratio), then capped at
`round_pow2(n/2)` (throughput) or `n // 2` (quality), and finally clipped to `[1, n]`.

**Initial step.** `α0 = 0.8244 · k^−0.4617 · B^0.9003 · n^−0.4498 · T^−0.1057`, clipped to
`[1e−4, 1]`.

**Schedule.** Each epoch has `ceil(n/B)` batches (the last one may be smaller), so there are
`M = T · ceil(n/B)` updates in total. At update `t = 0, …, M−1`:

```
α(t) = α0 · (0.1 + 0.9 · (1 + cos(π t / M)) / 2)
```

so `α` decays from `α0` to about `0.1 · α0`.

## 3. Training loop

```
c   <- k distinct random rows of X;  N_j <- 2^-16 for all j
for each epoch:
    shuffle the data
    for each batch:
        assign each point to its nearest centroid
        update N and S (or equivalently N and c) as in §1
        in the last epoch only: record each point's label and accumulate
            per-cluster counts and sums
        after every 5th update: revive dead clusters (§4)
finalize: replace each centroid by the mean of its points in the last epoch
          (clusters with no points in the last epoch keep their centroid)
return centroids and last-epoch labels
```

A cluster that receives no points in a batch keeps its centroid; only its count decays.

**Lloyd as a special case.** With `B = n`, a constant `α = 1` and no revival, every update
sets each centroid to the mean of its assigned points, which is exactly one Lloyd iteration.

## 4. Dead-cluster revival

Every 5 updates:

1. A cluster is **dead** if `N_j < τ · mean(N)`, with `τ = 0.1`. (The source turns revival off
   when `d ≤ 2`.)
2. Pair each dead cluster with a live **donor**: a cluster that gives up half of itself
   (the paper's term). Donors are drawn without replacement with probability proportional
   to `N_j`, so large clusters are split most often. This uses Gumbel top-m: each live
   cluster gets the key `log N_j` plus Gumbel noise, and the donor with the largest key goes
   to the dead cluster with the lowest index, and so on. If there are fewer donors than dead
   clusters, only that many are revived.
3. **Split** the donor's centroid `c` into two nearly identical "child" centroids: with
   `σ = (+1, −1, +1, …)` and `δ = 1e−4`, the donor gets `c ⊙ (1 − δσ)` and the dead cluster
   gets `c ⊙ (1 + δσ)`. Each gets half of the donor's count, and over the next batches the
   two divide the donor's points between them.

The split is **multiplicative**, so its size depends on where the origin is (§7).

## 5. Outputs

- **Centroids**: the last-epoch means (§3).
- **Labels**: the last-epoch assignments, so a few may differ from the nearest final centroid
  (D4).

The paper also proposes a "slow-EMA" finalization for held-out error. `NumpyEmeans` does not
implement it, and neither does this package.

## 6. Paper vs source

| Item | Paper | Source (followed here) |
|---|---|---|
| Initial count `N_j` | `1e-10` | `2^-16` |
| Split size `δ` | `2^-7` (bfloat16 machine epsilon) | `1e-4` |
| Last, smaller batch of an epoch | dropped | kept |
| Smaller ("quality") batch law used when | `n > 2·10^6` | `d ≤ 16` |
| Revival | always on | off when `d ≤ 2` |
| Batch cap | `n` | about `n/2` |
| `α0` range | `≤ 1` | `[1e-4, 1]` |
| Law coefficients | rounded (Table 2) | refitted, more digits |
| Default epochs | not stated | 5 |

According to comments in the source, the low-dimension rules come from the authors' own
follow-up experiments: about 30,000 synthetic problems with `n ∈ [1e5, 1e6]` and
`k ∈ [10, 1e4]` for the batch law, and 2-D datasets for revival.

## 7. Observations

**Translation dependence.** Because the split is multiplicative, a donor centroid near the
origin barely splits, so shifting the data changes the result. This never happens with Lloyd.
A one-off check with the reference implementation (same random choices on `X` and `X + c`,
`n = 4000`, 20 seeds, shifts of 10 and 1000; script not included) found:

- revival off: identical results in every run;
- revival on: the final loss changes in 7–19 of 20 runs, usually by less than 1%. When `k`
  equals the true number of clusters, a shift can lead to a different local optimum (loss ratio
  0.54 to 1.66), in no consistent direction.

Unit tests in `tests/test_core.py` show both cases on one setting. `EMeans` avoids the problem
by centering the data inside `fit` (D9, tested in `tests/test_estimator.py`).

**Reproducing FAISS exactly.** FAISS draws the initial rows from `RandomState(seed)`, the
shuffle of epoch `e` from `RandomState((seed · 1000003 + e) mod 2^32)`, and the revival draws
from a separate `RandomState(seed)`. Feeding these same draws to our reference implementation
reproduces a FAISS run: identical labels, the same number of splits, and centroids equal to
float32 precision (FAISS computes in float32, we compute in float64).
