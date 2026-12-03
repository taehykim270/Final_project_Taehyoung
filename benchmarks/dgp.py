"""Data-generating mechanism: spherical Gaussian mixtures."""

import numpy as np


def make_mixture(n, d, k, separation, rng):
    """Draw a mixture of k unit-variance spherical Gaussians in R^d.

    Centers are N(0, s^2 I) with s = separation / sqrt(2 d), so the expected
    squared distance between two centers is separation^2: ``separation`` is
    the typical center distance in units of the within-cluster SD, whatever
    the dimension. Labels are uniform over the k clusters.

    Draw order (fixed; changing it changes the data): centers, labels, noise.

    Parameters
    ----------
    n, d, k : int
    separation : float
    rng : numpy.random.Generator

    Returns
    -------
    X : ndarray of shape (n, d)
    labels : ndarray of shape (n,)
    centers : ndarray of shape (k, d)
    """
    scale = separation / np.sqrt(2 * d)
    centers = scale * rng.standard_normal((k, d))
    labels = rng.integers(k, size=n)
    X = centers[labels] + rng.standard_normal((n, d))
    return X, labels, centers
