"""Shared test data and utilities."""

import numpy as np
from sklearn.datasets import make_blobs


def blobs(n=600, k=4, d=3, seed=0, cluster_std=0.5, dtype=np.float64):
    """Gaussian blobs with centres in a +-10 box, returned with true labels."""
    X, y = make_blobs(n_samples=n, centers=k, n_features=d,
                      cluster_std=cluster_std, center_box=(-10, 10),
                      random_state=seed)
    return X.astype(dtype), y


def random_streams(X, k, n_epochs, seed=0):
    """Initial centroids, per-epoch permutations and a revival uniform source."""
    rng = np.random.default_rng(seed)
    n = len(X)
    init = X[rng.choice(n, size=k, replace=False)]
    perms = [rng.permutation(n) for _ in range(n_epochs)]
    revival_rng = np.random.default_rng([seed, 1])
    return init, perms, revival_rng.random


def faiss_streams(X, k, n_epochs, seed):
    """Reproduce the random streams of faiss NumpyEmeans.train(X) for ``seed``.

    Initial rows from RandomState(seed), epoch e's order from
    RandomState(_epoch_seed(seed, e)), revival draws from a separate
    RandomState(seed).
    """
    from faiss.contrib.e_means.base import _epoch_seed

    n = len(X)
    init = X[np.random.RandomState(seed).permutation(n)[:k]]
    perms = [np.random.RandomState(_epoch_seed(seed, e)).permutation(n)
             for e in range(n_epochs)]
    revival_rng = np.random.RandomState(seed)
    return init, perms, revival_rng.random_sample
