# e-means: algorithm specification

What this package implements, checked against two sources:

- **Paper**: Bessa et al., *e-means: outperforming k-means (in one-tenth the epochs)*,
  arXiv:2611.09501v1 (Algorithm 1, §3, Table 2, Appendices C, D.2, H).
- **Source**: `faiss.contrib.e_means` in `faiss-cpu==1.16.0` (MIT license), files `base.py`
  (recipe, schedule, lifecycle) and `e_means.py` (`NumpyEmeans`, the FP32 NumPy reference).

Where the two disagree, this package follows the **source** (the maintained, shipped recipe,
called `canonical_v1` in the code). Each difference is listed in §7 and recorded in
[DECISIONS.md](DECISIONS.md).

Notation: `n` points `x_i ∈ R^d`, `k` clusters, `T` epochs (one epoch = one pass over all `n`
points), batch size `B`, step `α = 1 − γ` (γ is the EMA decay).

---

## 1. State

Each cluster `j` keeps an EMA **mass** `N_j > 0` and an EMA **sum** `S_j ∈ R^d`. The centroid is
read off as `c_j = S_j / N_j` (paper Eq. 4). The source stores `(N_j, c_j)` instead of `(N_j, S_j)`,
which is algebraically equivalent; this package does the same.

## 2. Hyperparameters from scaling laws

The user sets only `k` and `T`. `B` and `α0` come from log-linear laws fitted by the authors.

**Batch law** (paper Eq. 7): `B_raw = C_B · k^0.134749 · n^0.876473 · T^0.813344`

| law | `C_B` | used when (source default `batch_law="auto"`) |
|---|---|---|
| throughput | 0.035134 | `d > 16` |
| quality | 0.00439175 (= throughput / 8) | `d ≤ 16` |

Then `B = round_pow2(B_raw)`, where `round_pow2` rounds to the nearest power of two by
**ratio** (`low` if `v/low < high/v`, else `high`; returns 1 for `v ≤ 1`). Caps:

- throughput: `B = min(B, round_pow2(n/2))`
- quality: `B = min(B, n // 2)`
- both: `B = max(1, min(B, n))`

**Step law** (paper Eq. 6), evaluated at the resolved `B`:

`α0 = clip(0.8244 · k^−0.4617 · B^0.9003 · n^−0.4498 · T^−0.1057, 1e−4, 1)`

## 3. Schedule

Steps per epoch `= ceil(n / B)` (the last, smaller batch of each epoch is **kept**).
Total steps `M = T · ceil(n / B)` for integer `T`. For step `t = 0, …, M−1` (paper Eq. 5):

`α(t) = α0 · (ε + (1 − ε) · ½ (1 + cos(π t / M))),   ε = 0.1`

So `α(0) = α0` and `α` approaches `0.1 · α0` at the end.

## 4. Training loop

```
init:   c_j  <- k distinct rows of X chosen at random           (Alg. 1 line 1)
        N_j  <- 2^-16 for all j                                  (source; paper: 1e-10)
        t    <- 0
for epoch e = 0 .. T-1:
    order <- fresh random permutation of 0..n-1
    for each consecutive slice b of `order` of length B (last may be shorter):
        α <- α(t)                                                (Eq. 5)
        a(x) <- argmin_j ||x - c_j||^2  for x in batch           (current centroids)
        n_j <- #{x in batch : a(x) = j};  s_j <- sum of those x
        if e is the last epoch:
            P_j += n_j;  Q_j += s_j;  record labels a(x)         (for finalization)
        N_j <- (1 - α) N_j                     for ALL j
        for j with n_j > 0:                                      (Eq. 2, rewritten)
            N_new <- N_j + α n_j
            c_j   <- c_j + (α n_j / N_new) (s_j / n_j - c_j)
            N_j   <- N_new
        if (t + 1) mod 5 == 0:  revive dead clusters (§5)
        t <- t + 1
finalize: c_j <- Q_j / P_j for j with P_j > 0; other c_j unchanged   (Alg. 1 line 11)
return  c, last-epoch labels
```

Why the rewritten update equals Eq. 2: with `S_j = N_j c_j`,
`S_new / N_new = ((1−α) S_j + α s_j) / ((1−α) N_j + α n_j)`, which expands to the line above.
For clusters with `n_j = 0`, both `S_j` and `N_j` shrink by `1−α`, so `c_j` is unchanged.

When `α = 1` the source sets `N_new = n_j` and `c_j = s_j / n_j` directly (avoids round-off).

## 5. Dead-cluster revival (paper App. H.1, source `_choose_splits`, `_apply_splits`)

Every 5 updates:

1. Threshold `θ = τ · (Σ_i N_i) / k`, with `τ = 0.1`. **Source default: `τ = 0` (revival off) when
   `d ≤ 2`.**
2. Dead set `D = {j : N_j < θ}`. Donor candidates `L = {j : N_j ≥ θ and N_j > 0}`.
3. `m = min(|D|, |L|)`. If `m = 0`, stop.
4. Draw `m` donors from `L` **without replacement, with probability ∝ N_j** (source: Gumbel
   top-m, keys `log N_j − log(−log U_j)`, `U_j ~ Uniform(0,1)`, take the `m` largest keys in
   descending order). Targets are the first `m` dead clusters by index.
5. For each (donor `j'`, target `j`), with `σ = [+1, −1, +1, −1, …] ∈ R^d` and `δ = 1e−4`:
   - `c_j' <- c_j' ⊙ (1 − δσ)`, `c_j <- c_j' ⊙ (1 + δσ)` (both computed from the old `c_j'`)
   - if the two children are identical (e.g. `c_j' = 0`), move the child's first coordinate
     to the next representable float
   - `N_j' <- N_j' / 2`, `N_j <- N_j' / 2` (both get half of the old donor mass)

The split is **multiplicative**: each coordinate of the donor centroid is scaled by `1 ± δ`.

## 6. Outputs

- **Centroids**: last-epoch means (`Q_j / P_j`). The last-epoch assignments were made with
  centroids that were still moving, so this is not a Lloyd step on the final centroids.
  Clusters never assigned in the last epoch keep their EMA centroid.
- **Labels**: the last-epoch assignments. They are not necessarily the nearest final centroid
  for each point (source README says so explicitly; computing exact labels costs one more
  pass).
- The paper's alternative "slow-EMA" finalization (App. I), aimed at held-out error, is not in
  `NumpyEmeans` and is out of scope here.

Lloyd as a special case: with `B = n`, `α = 1` at every step (no cosine schedule) and revival
off, each update sets `c_j` to the mean of the points assigned to it, which is exactly one
Lloyd iteration (also confirmed by the authors in their OpenReview response).

## 7. Paper vs source differences

| # | Item | Paper | Source (`canonical_v1`) | This package |
|---|---|---|---|---|
| 1 | Initial mass `N_j` | `1e-10` | `2^-16` | source |
| 2 | Split perturbation `δ` | BF16 machine epsilon (`2^-7`) | `1e-4` | source |
| 3 | Partial last batch | dropped (`M = T⌊n/B⌋`) | kept (`M = T⌈n/B⌉`) | source |
| 4 | When the B/8 batch law is used | `n > 2M` | `d ≤ 16` | source |
| 5 | Revival at low `d` | always on | off for `d ≤ 2` | source |
| 6 | Batch cap | `≤ n` | `≤ round_pow2(n/2)` (throughput), `≤ n//2` (quality) | source |
| 7 | `α0` clamp | `min(·, 1)` | `clip(·, 1e-4, 1)` | source |
| 8 | Law coefficients | Table 2, rounded (0.824, −0.46, …) | refitted, more digits (0.8244, −0.4617, …) | source |
| 9 | Step index in schedule | Alg. 1 increments `t` before `γ(t)`; Eq. 5 uses `t = 0..M−1` | `t = 0..M−1` | source (agrees with Eq. 5) |
| 10 | Default epochs | not stated (experiments use 1–25) | `nepochs=5` | 5 |

The source comments justify #4 and #5 with their own experiments (30,000 synthetic
configurations with `n ∈ [1e5, 1e6]` and `k ∈ [10, 1e4]` for #4; 2-D corpora for #5).

## 8. Notes for testing and analysis

- **Translation dependence.** The multiplicative split (§5) depends on where the origin is:
  a donor centroid near 0 gets an almost zero perturbation, so its two children start
  essentially on top of each other. Shifting the data by a constant can therefore change the
  result, unlike Lloyd. This matters for centred statistical data.
- **Randomness.** The source uses legacy `np.random.RandomState`: the init permutation from
  `RandomState(seed)`, epoch `e`'s order from `RandomState((seed · 1000003 + e) mod 2^32)`, and a
  separate `RandomState(seed)` for revival draws. Matching FAISS bit for bit would require
  copying these streams (see DECISIONS.md, D2).
- **Precision.** The source keeps centroids and masses in FP32 and objectives in FP64.
