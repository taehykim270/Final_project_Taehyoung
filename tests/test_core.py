"""Algorithm: Lloyd equivalence, key properties, core vs reference, FAISS replay."""

import numpy as np
import pytest
from sklearn.cluster import KMeans

from emeans._core import emeans_fit
from emeans._reference import emeans_reference
from emeans._schedule import resolve_recipe
from helpers import blobs, faiss_streams, random_streams


@pytest.mark.parametrize("implementation", ["reference", "core"])
@pytest.mark.parametrize("n_epochs", [1, 10])
def test_full_batch_unit_step_equals_lloyd(n_epochs, implementation):
    # B = n, alpha = 1 constant, no revival: each epoch is one Lloyd iteration.
    # Well-separated blobs so that no cluster empties (sklearn handles empty
    # clusters differently). The core takes its exact alpha = 1 branch here.
    X, _ = blobs(n=500, k=5, d=3, seed=1)
    init, perms, _ = random_streams(X, 5, n_epochs, seed=2)
    kw = dict(schedule="constant", revival_threshold=0)
    if implementation == "reference":
        ours = emeans_reference(X, init, perms, batch_size=len(X), alpha0=1.0,
                                **kw)
    else:
        ours = emeans_fit(X, init, n_epochs, batch_size=len(X), alpha0=1.0,
                          shuffle_rng=np.random.default_rng(2), **kw)
    km = KMeans(n_clusters=5, init=init, n_init=1, max_iter=n_epochs, tol=0,
                algorithm="lloyd").fit(X)
    np.testing.assert_allclose(ours.centroids, km.cluster_centers_,
                               rtol=0, atol=1e-10)


def test_final_centroids_are_last_epoch_means():
    X, _ = blobs(n=2_000, k=6, d=4, seed=7, cluster_std=1.5)
    k, n_epochs = 8, 3
    init, perms, uniform = random_streams(X, k, n_epochs, seed=8)
    r = resolve_recipe(len(X), k, X.shape[1], n_epochs)
    res = emeans_reference(X, init, perms, r.batch_size, r.alpha0,
                           revival_threshold=0.1, revival_uniform=uniform)
    assert res.centroids.shape == (k, X.shape[1])
    assert set(np.unique(res.labels)) <= set(range(k))
    for j in np.unique(res.labels):
        np.testing.assert_allclose(res.centroids[j],
                                   X[res.labels == j].mean(axis=0), atol=1e-12)


def test_dead_cluster_is_revived():
    # One initial centroid far from all data never receives points; revival
    # must move it into the data.
    X, _ = blobs(n=1_000, k=3, d=3, seed=11)
    init, perms, uniform = random_streams(X, 4, 2, seed=12)
    init[0] = 1e3
    res = emeans_reference(X, init, perms, batch_size=64, alpha0=0.3,
                           revival_threshold=0.1, revival_uniform=uniform)
    assert res.n_splits >= 1
    assert np.all(np.abs(res.centroids) < 100)


def test_without_revival_shifting_data_shifts_centroids():
    # Every step without revival is translation equivariant. (With revival
    # the multiplicative split breaks this; see docs/ALGORITHM.md section 7.)
    X, _ = blobs(n=800, k=4, d=3, seed=13, cluster_std=1.5)
    shift = np.array([5.0, -20.0, 100.0])
    init, perms, _ = random_streams(X, 6, 3, seed=14)
    kw = dict(batch_size=32, alpha0=0.4, revival_threshold=0)
    a = emeans_reference(X, init, perms, **kw)
    b = emeans_reference(X + shift, init + shift, perms, **kw)
    np.testing.assert_array_equal(a.labels, b.labels)
    np.testing.assert_allclose(b.centroids, a.centroids + shift, atol=1e-9)


def test_with_revival_shifting_data_changes_the_result():
    # The multiplicative split makes the result depend on where the origin
    # is (docs/ALGORITHM.md section 7). EMeans centers the data to avoid this
    # (test_estimator.py::test_shifting_data_shifts_centers).
    X, _ = blobs(n=2_000, k=5, d=4, seed=0, cluster_std=1.0)
    shift = np.array([1e3, -50.0, 7.0, 0.0])
    init, perms, _ = random_streams(X, 20, 3, seed=2)
    kw = dict(batch_size=64, alpha0=0.3, revival_threshold=0.1)
    a = emeans_reference(X, init, perms,
                         revival_uniform=np.random.default_rng(1).random, **kw)
    b = emeans_reference(X + shift, init + shift, perms,
                         revival_uniform=np.random.default_rng(1).random, **kw)
    assert a.n_splits > 0
    assert not np.array_equal(a.labels, b.labels)


@pytest.mark.parametrize("dtype, atol, threshold", [
    (np.float64, 1e-10, 0.1),
    # Revival off: right after a split the two children are only about
    # 2e-4 |c| apart, so float32 rounding decides points between them.
    (np.float32, 1e-4, 0.0),
])
def test_vectorized_core_matches_reference(dtype, atol, threshold):
    # Same data, initial centroids, shuffles and revival draws.
    X, _ = blobs(n=3_000, k=5, d=8, seed=15, cluster_std=0.5)
    X = X.astype(dtype)
    k, n_epochs = 20, 3
    r = resolve_recipe(len(X), k, X.shape[1], n_epochs)
    init = X[np.random.default_rng(16).choice(len(X), k, replace=False)]
    shuffle = np.random.default_rng(17)
    perms = [shuffle.permutation(len(X)) for _ in range(n_epochs)]

    ref = emeans_reference(X, init, perms, r.batch_size, r.alpha0,
                           revival_threshold=threshold,
                           revival_uniform=np.random.default_rng(18).random)
    core = emeans_fit(X, init, n_epochs, r.batch_size, r.alpha0,
                      shuffle_rng=np.random.default_rng(17),
                      revival_threshold=threshold,
                      revival_rng=np.random.default_rng(18))
    assert core.n_splits == ref.n_splits
    assert (core.n_splits > 0) == (threshold > 0)
    assert core.centroids.dtype == dtype
    np.testing.assert_array_equal(core.labels, ref.labels)
    np.testing.assert_allclose(core.centroids, ref.centroids, rtol=0,
                               atol=atol)


@pytest.mark.parametrize("n, k, d, n_epochs, seed, cluster_std", [
    (2_000, 20, 8, 3, 0, 0.5),     # quality law, 4 revivals
    (3_000, 20, 32, 2, 1, 2.0),    # throughput law, 8 revivals
])
def test_replays_faiss_numpy_emeans(n, k, d, n_epochs, seed, cluster_std):
    """Same init, shuffles and revival draws as FAISS give the same run.

    FAISS computes in float32 and we compute in float64, so centroids agree
    to float32 precision; labels agree exactly unless a point lies within
    rounding error of a cluster boundary (not the case for these seeds).
    """
    e_means = pytest.importorskip("faiss.contrib.e_means")
    X, _ = blobs(n=n, k=5, d=d, seed=seed, cluster_std=cluster_std,
                 dtype=np.float32)
    em = e_means.NumpyEmeans(d, k, nepochs=n_epochs, seed=seed)
    faiss_centroids, faiss_labels = em.train(X)

    init, perms, uniform = faiss_streams(X, k, n_epochs, seed)
    recipe = resolve_recipe(n, k, d, n_epochs)
    ours = emeans_reference(
        X, init, perms, recipe.batch_size, recipe.alpha0,
        revival_threshold=em.recipe["unused_threshold"],
        revival_uniform=uniform,
    )
    assert ours.n_splits == em.n_splits > 0
    np.testing.assert_array_equal(ours.labels, faiss_labels)
    np.testing.assert_allclose(ours.centroids, faiss_centroids,
                               rtol=1e-4, atol=1e-4)
