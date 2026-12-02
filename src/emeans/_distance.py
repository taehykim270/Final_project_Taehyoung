"""Nearest-centroid assignment."""

import numpy as np

# Rows per block, chosen so a (rows, k, d) temporary stays near 2**22 values.
_BLOCK_VALUES = 2**22


def nearest_centroid(X, centroids):
    """Index of and squared distance to the nearest centroid for each row.

    Parameters
    ----------
    X : ndarray of shape (n, d)
    centroids : ndarray of shape (k, d)

    Returns
    -------
    labels : ndarray of shape (n,), dtype intp
    sq_dist : ndarray of shape (n,), same dtype as X
        Ties go to the lowest centroid index.
    """
    n = X.shape[0]
    k, d = centroids.shape
    labels = np.empty(n, dtype=np.intp)
    sq_dist = np.empty(n, dtype=X.dtype)
    rows = max(1, _BLOCK_VALUES // (k * d))
    for start in range(0, n, rows):
        stop = min(start + rows, n)
        diff = X[start:stop, None, :] - centroids[None, :, :]
        dist = np.einsum("ijk,ijk->ij", diff, diff)
        labels[start:stop] = np.argmin(dist, axis=1)
        sq_dist[start:stop] = dist[np.arange(stop - start), labels[start:stop]]
    return labels, sq_dist
