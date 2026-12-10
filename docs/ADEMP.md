# Benchmark design (ADEMP)

Plan of the simulation study in `benchmarks/`, following Morris et al. (2019). Choices made
here rather than taken from the paper are marked **[Decision]**. Run it with `make all`
(about 12 minutes) or `make quick` (a few seconds, small sizes).

## Aims

1. Does `EMeans` reach the loss of 25 Lloyd iterations in less wall-clock time than
   scikit-learn's `KMeans` and `MiniBatchKMeans`? The paper compares with mini-batch k-means
   only per epoch, not in time.
2. Does this hold outside the range the scaling laws were fitted on (the paper uses
   `k ≥ 512` and large `n`)? Here: small `k`, small `n`, low `d`, overlapping clusters.

## Data-generating mechanisms

Mixtures of `k` spherical Gaussians with unit variance and equal expected sizes
(`benchmarks/dgp.py`). Centers are `N(0, s² I)` with `s = separation / √(2d)`, so the expected
squared distance between two centers is `separation²` in any dimension.

| scenario | n | d | k | separation | role |
|---|---|---|---|---|---|
| base | 100,000 | 16 | 20 | 2 (overlapping) | typical statistical data |
| separated | 100,000 | 16 | 20 | 6 | many local optima (k = true number of clusters) |
| small-low-d | 10,000 | 2 | 10 | 2 | outside the laws' range; revival is off by default when d ≤ 2 |

**[Decision]** One factor changed at a time from `base`, not a full factorial design, to fit
the time available. The number of clusters fitted equals the true number.

## Estimands

For each fit, on the full data and outside the timer:

- **loss gap** `G = L / L_target − 1`, where `L` is the sum of squared distances to the nearest
  final center and `L_target` is the loss of `KMeans` with 25 Lloyd iterations in the same
  replicate. `G < 0` means better than the target.
- **fit time**: median of 3 timed fits (identical fits, so the spread is timing noise).

## Methods

All methods start from the same `k` random rows of `X` in a given replicate (paired design),
run on one thread (BLAS and OpenMP), and use their defaults apart from the budget
(`benchmarks/methods.py`):

| method | budget | settings |
|---|---|---|
| `KMeans(algorithm="lloyd")` | 1, 2, 3, 5, 10, 25 iterations | `tol=0`: stops early only if labels stop changing |
| `MiniBatchKMeans` | 1, 2, 3, 5, 10 passes | early stopping off; no final labeling pass |
| `EMeans` | 1, 2, 3, 5, 10 epochs | batch size and step from the scaling laws |
| `EMeans`, revival off | same | ablation of dead-cluster revival |

- **[Decision]** Random-row initialization for all, as in the paper. `KMeans` would use
  k-means++ by default; using the same start for every method removes initialization from the
  comparison.
- **[Decision]** Each budget is a separate fit. The `EMeans` schedule depends on the number of
  epochs, so a 2-epoch fit is not the first two epochs of a 5-epoch fit.
- **[Decision]** One thread for every method, to compare algorithms rather than parallel
  implementations. scikit-learn would use several cores by default, so on a multi-core machine
  its methods would gain more than `EMeans`.
- Neutrality: `MiniBatchKMeans` keeps its default batch size (1024). Skipping its final
  labeling pass favors it; `EMeans` does not make one either.
- Order: the 21 (method, budget) fits of a replicate run in a random order, so drift in machine
  speed does not favor one method.

## Performance measures

Per (scenario, method, budget): mean loss gap and mean fit time, each with its Monte Carlo SE
(MCSE), and the share of replicates with `G ≤ 0`.

**Time to target** (per scenario and method): among the budgets whose mean gap is below the
target with confidence (`mean G + 2 MCSE ≤ 0`), the one with the smallest mean time.
**[Decision]** The fastest qualifying budget, not the smallest: for `EMeans` more epochs can be
faster, because the batch size grows with the number of epochs. A second version uses a 1%
tolerance (`mean G + 2 MCSE ≤ 0.01`), which also applies to methods that level off just above
the target.

**Speed-up vs KMeans** = mean `KMeans` time at its time-to-target budget / mean method time at
its own, a ratio of means paired by replicate, with a delta-method SE.

**Number of replicates.** From a 10-replicate pilot, timing noise is negligible (SD under 2%),
so the spread of `G` decides. For an MCSE of 0.25 percentage points, `n_sim = (SD / 0.25)²`,
with at least 20:

| scenario | largest SD of G (EMeans, MiniBatchKMeans) | n_sim |
|---|---|---|
| base | 0.2% | 20 |
| separated | 2.5% | 100 |
| small-low-d | 2.4% | 100 |

## Sanity checks

- `KMeans` with 25 iterations has `G = 0` by construction (tested).
- In `small-low-d` (d = 2), revival is off by default, so `EMeans` and the revival-off ablation
  must give identical losses.
- Raw rows keep failed fits with their error message; there were none in the pilot or the
  full run.

## Reproducibility

Every replicate has its own random streams for data, initialization, method seeds and fit
order, derived from the master seed 607 and the replicate's identity (scenario, replicate),
so adding replicates or scenarios does not change existing rows. `results/raw/benchmark_config.json`
records the settings, seed rule, git commit, package versions and machine. Loss values are
reproducible exactly; times vary slightly between runs and machines.

## Limits

- One machine (Apple M5 laptop), synthetic data only.
- The target is defined by Lloyd from a random start, which is itself a local optimum.
- One thread only. `KMeans` parallelizes its passes with OpenMP and gains a lot from more
  cores at these sizes. `EMeans` gains little: each batch needs the centers updated by the
  previous one, so batches cannot run in parallel, and within a batch only the matrix products
  use more than one thread. The speed-ups
  here are therefore an upper bound for a multi-core machine. `make multicore` measures this
  on one replicate.
- `MiniBatchKMeans` is run with its default batch size; larger batches make each pass faster
  (fewer steps), but tuning it would break the "defaults for everyone" rule.
