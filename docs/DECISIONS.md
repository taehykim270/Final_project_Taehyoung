# Decisions

Choices the paper or the FAISS source leave open, and places where this package departs from
them. All are implemented, and `EMeans` passes scikit-learn's `check_estimator` with them.

| ID | Decision |
|---|---|
| D1 | Follow the FAISS source where it differs from the paper |
| D2 | Random numbers: `random_state` → `numpy.random.Generator` |
| D3 | Default initialization: random rows |
| D4 | `labels_` = last-epoch labels; `inertia_` uses them |
| D5 | float64 by default; float32 input stays float32 |
| D6 | FAISS is an optional dependency |
| D7 | Default `n_epochs=5` |
| D8 | Internal switches that turn e-means into Lloyd |
| D9 | Center the data inside `fit` |
| D10 | Integer epochs only |
| D11 | Fast distance formula, computed in the input dtype |

---

**D1. Follow the source.** The paper and the source differ in nine places
([ALGORITHM.md §6](ALGORITHM.md#6-paper-vs-source)). The source is what users actually run,
and following it lets us check our results against FAISS. The paper's values for `δ` and the
initial count remain available as internal options.

**D2. Random numbers.** scikit-learn estimators accept `random_state` as None, an int or a
`RandomState`. Internally we use `numpy.random.Generator`: None or an int goes to
`default_rng`, and a `RandomState` supplies one integer seed. Initialization, shuffling and
revival each get their own stream, so turning revival off does not change the shuffles. As a
result, the same seed does not give the same run as FAISS. Tests that compare with FAISS pass
FAISS's own random draws to the reference implementation instead (ALGORITHM.md §7).

**D3. Initialization.** The default is `init="random"` (k distinct rows of `X`), as in the
paper and the source. The paper finds that k-means++ improves the loss by only 0.1–0.2% and
costs extra time when there are few epochs. Like `KMeans`, we also accept `"k-means++"` and an
array of initial centroids. An array is needed for the Lloyd test and for benchmarks that
start every method from the same centroids.

**D4. `labels_` and `inertia_`.** `labels_` holds the last-epoch labels, as in the paper and the
source, so no extra pass is needed. They can differ from `predict(X)`, and the docstring says
so (about 0.5–1% of points in a test with n = 100,000, k = 50). `inertia_` is the sum of
squared distances from each point to the final centroid of its label. This is the training
loss the paper reports, and it costs O(nd). Benchmarks compute every method's loss by
reassigning all points to the final centroids, outside the timer.

**D5. Precision.** Computation is in float64 by default, as in scikit-learn. float32 input stays
float32, as in `KMeans`. FAISS uses float32, so comparisons with it use float32 tolerances.

**D6. FAISS is optional.** `EMeans` needs only NumPy, SciPy and scikit-learn. `faiss-cpu` is in
`requirements-optional.txt` and the `[faiss]` extra. Tests that need it are skipped without it.

**D7. Default epochs.** `n_epochs=5`, the source default. Its README says 5 epochs are usually
enough to beat the loss of Lloyd run to convergence.

**D8. Lloyd switches.** The source cannot keep `α` constant: even with `alpha0=1` the schedule
lowers it to 0.1. Our algorithm has internal options for a constant step and no revival. With
`B = n` and `α = 1` they reproduce `KMeans(algorithm="lloyd")` to 1e-10. They are not part of
the public API.

**D9. Center the data.** Revival makes the result depend on where the origin is
(ALGORITHM.md §7). `fit` subtracts the column means and adds them back to the centroids. Then
fitting `X + c` gives the centroids of `X` shifted by `c`, as with Lloyd (tested).
`KMeans` also centers its input internally, for numerical accuracy. The cost is one O(nd) pass.
On uncentered data, results will then differ from FAISS for the same random draws. On centered
data the two agree.

**D10. Integer epochs.** FAISS accepts fractional epoch counts such as 2.5. `n_epochs` must be
an integer ≥ 1, like `max_iter` in scikit-learn. Fractional counts can be added if the
benchmark needs them.

**D11. Distance formula.** The nearest centroid is found with
`‖x − c‖² = ‖x‖² − 2 x·c + ‖c‖²`, one matrix product per batch, as in `KMeans` and FAISS
([OPTIMIZATION.md](OPTIMIZATION.md)). It is computed in the input dtype. This has two
consequences:

- **Accuracy far from the origin.** The formula subtracts large, nearly equal numbers when the
  points are far from the origin compared with their spread. `fit` already works on centered
  data (D9). `predict` and `score` shift `X` and the centers by the centers' mean first. Without
  this shift, float32 data offset by 1000 got 1.2% of `predict` labels wrong (tested).
- **float32 ties after a split.** Right after a revival, the two children are only about
  `2δ|c|` apart, so float32 rounding decides points between them. In float32, a run with revival
  can then differ from the float64 reference in a few labels (7 of 3000 in the test case, loss
  changed by 0.006%). float64 matches the reference to 1e-10 with revival on, and float32
  matches it exactly with revival off; both are tested.
