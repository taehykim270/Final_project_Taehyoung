# Decisions

Every choice that the paper or the reference source leaves open, or where this package
deliberately departs from them. Status: **decided**, or **proposed** (to confirm when the
relevant code is written).

---

### D1. Follow the FAISS source where it differs from the paper — decided

The paper (arXiv v1) and `faiss.contrib.e_means` (faiss-cpu 1.16.0) differ in ten places
(see [ALGORITHM.md §7](ALGORITHM.md#7-paper-vs-source-differences)). The source is the
maintained, shipped recipe and the one users actually run, and following it makes direct
comparison with `NumpyEmeans` possible. The paper's values remain available through
internal options where they are cheap to support (e.g. `δ`, initial mass).

### D2. Random number generation — proposed

scikit-learn estimators take `random_state` (None, int, or `RandomState`). Internally the
package uses `numpy.random.Generator`: an int or None is passed to `default_rng`; a
`RandomState` instance is used to draw one integer seed for `default_rng`. Initialization,
epoch shuffles and revival draws get separate child streams (`SeedSequence.spawn`) so that,
for example, turning revival off does not change the shuffles.

Consequence: results will not match FAISS bit for bit for the same seed (FAISS uses legacy
`RandomState` with its own seed rules). The core routine will accept the initial centroids
and per-epoch permutations as inputs, so a test can feed FAISS's exact streams and compare
trajectories with revival off. With revival on, the comparison is statistical (final loss
over many seeds). To check against `check_estimator`.

### D3. Initialization — proposed

Default `init="random"` (k distinct rows of `X`), as in both the paper and the source; the
paper's Table 1 and App. G.1 show k-means++ helps by only ~0.1–0.2% and costs extra time at
small `T`. Also accept `init="k-means++"` (via scikit-learn's implementation) and an array of
shape `(k, d)`, matching `KMeans`'s `init` parameter. Array init is needed for the Lloyd
equivalence test and for same-start benchmark comparisons.

### D4. Meaning of `labels_` and `inertia_` — proposed

`labels_` = last-epoch assignments (paper and source behaviour, no extra pass), documented as
possibly differing from `predict(X)`. `inertia_` = `Σ_i ||x_i − c_{labels_i}||²` with the final
centroids, i.e. the training MSE the paper reports (one O(nd) pass, no new assignment).
An option to recompute exact nearest-centroid labels at the end is considered. To check
against `check_estimator`. In benchmarks, every method's loss is computed by reassigning all
points to its final centroids, outside the timer.

### D5. Floating point precision — proposed

float64 by default (scikit-learn convention, and more headroom for small masses); float32
input stays float32, as in `KMeans`. The source runs in float32, so cross-check tolerances
must allow for this.

### D6. FAISS is optional — decided

`EMeans` depends only on NumPy, SciPy and scikit-learn. `faiss-cpu` is listed in
`requirements-optional.txt` and the `[faiss]` extra; tests that need it are skipped when it
is absent.

### D7. Default number of epochs — proposed

`n_epochs=5`, the source default; its README says 5 is typically enough to beat Lloyd's
converged loss.

### D8. Lloyd-equivalence switches — proposed

The source has no way to keep `α` constant (giving `alpha0=1` still anneals to 0.1). The core
will take internal options `schedule="constant"` and `revival=False` so that `B = n`,
`α = 1` reproduces Lloyd exactly. These are private (leading underscore), not part of the
public estimator API.
