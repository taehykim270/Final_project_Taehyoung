# Decisions

Choices the paper or the FAISS source leave open, and places where this package departs from
them. **Decided** choices are implemented. **Proposed** ones will be confirmed when the
estimator is written.

| ID | Decision | Status |
|---|---|---|
| D1 | Follow the FAISS source where it differs from the paper | decided |
| D2 | Random numbers: `random_state` → `numpy.random.Generator` | proposed |
| D3 | Default initialization: random rows | proposed |
| D4 | `labels_` = last-epoch labels; `inertia_` uses them | proposed |
| D5 | float64 by default; float32 input stays float32 | proposed |
| D6 | FAISS is an optional dependency | decided |
| D7 | Default `n_epochs=5` | proposed |
| D8 | Internal switches that turn e-means into Lloyd | decided |
| D9 | Centre the data inside `fit` | proposed |
| D10 | Integer epochs only | proposed |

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
source, so no extra pass is needed. They can differ from `predict(X)`, and the docstring will
say so. `inertia_` is the sum of squared distances from each point to the final centroid of
its label. This is the training loss the paper reports, and it costs O(nd). An option to
compute exact labels may be added. Benchmarks compute every method's loss by reassigning all
points to the final centroids, outside the timer.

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

**D9. Centre the data.** Revival makes the result depend on where the origin is
(ALGORITHM.md §7). We propose subtracting the column means inside `fit` and adding them back to
the centroids. Then fitting `X + c` gives the centroids of `X` shifted by `c`, as with Lloyd.
`KMeans` also centres its input internally, for numerical accuracy. The cost is one O(nd) pass.
On uncentred data, results will then differ from FAISS for the same random draws. On centred
data the two agree.

**D10. Integer epochs.** FAISS accepts fractional epoch counts such as 2.5. `n_epochs` must be
an integer ≥ 1, like `max_iter` in scikit-learn. Fractional counts can be added if the
benchmark needs them.
