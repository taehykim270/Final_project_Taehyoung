"""Nearest-centroid assignment."""

import numpy as np

# Size cap for (rows, k) temporaries: 2**22 values is 32 MB in float64.
BLOCK_VALUES = 2**22


def nearest_centroid(X, centroids, *, return_distance=True):
    """Index of (and squared distance to) the nearest centroid for each row.

    Uses ||x - c||^2 = ||x||^2 - 2 x.c + ||c||^2, so the main cost is one
    matrix product (BLAS). The expansion loses accuracy when the points are
    far from the origin compared with their spread; callers should center X
    and the centroids first (``EMeans`` does).

    Parameters
    ----------
    X : ndarray of shape (n, d)
    centroids : ndarray of shape (k, d)
    return_distance : bool, default=True
        Also return the squared distances. The training loop needs only
        the labels.

    Returns
    -------
    labels : ndarray of shape (n,), dtype intp
        Ties go to the lowest centroid index.
    sq_dist : ndarray of shape (n,), same dtype as X
        Only if ``return_distance`` is True.
    """
    n = X.shape[0]
    k = centroids.shape[0]
    c_sq = np.einsum("ij,ij->i", centroids, centroids)
    labels = np.empty(n, dtype=np.intp)
    if return_distance:
        sq_dist = np.empty(n, dtype=X.dtype)
    rows = max(1, BLOCK_VALUES // k)
    for start in range(0, n, rows):
        stop = min(start + rows, n)
        block = X[start:stop]
        # ||c||^2 - 2 x.c: the ||x||^2 term does not change the argmin.
        dist = block @ centroids.T
        dist *= -2
        dist += c_sq
        lab = np.argmin(dist, axis=1)
        labels[start:stop] = lab
        if return_distance:
            nearest = dist[np.arange(stop - start), lab]
            nearest += np.einsum("ij,ij->i", block, block)
            np.maximum(nearest, 0, out=nearest)
            sq_dist[start:stop] = nearest
    if return_distance:
        return labels, sq_dist
    return labels
