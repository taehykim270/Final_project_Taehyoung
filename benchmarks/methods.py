"""Methods compared in the benchmark, and the common loss."""

from sklearn.cluster import KMeans, MiniBatchKMeans

from emeans import EMeans
from emeans._distance import nearest_centroid


def make_estimator(method, k, init, budget, seed):
    """Unfitted estimator for one (method, budget), started from ``init``.

    Every method uses its defaults except what makes the budget exact:
    KMeans runs Lloyd for ``budget`` iterations (tol=0, so it stops early
    only if the labels stop changing); MiniBatchKMeans runs ``budget``
    passes with early stopping off and without the extra labeling pass
    (EMeans does not make one either).
    """
    if method == "KMeans":
        return KMeans(k, init=init, n_init=1, max_iter=budget, tol=0.0,
                      algorithm="lloyd")
    if method == "MiniBatchKMeans":
        return MiniBatchKMeans(k, init=init, n_init=1, max_iter=budget,
                               max_no_improvement=None, tol=0.0,
                               compute_labels=False, random_state=seed)
    if method == "EMeans":
        return EMeans(k, n_epochs=budget, init=init, random_state=seed)
    if method == "EMeans-no-revival":
        return EMeans(k, n_epochs=budget, init=init, revival_threshold=0.0,
                      random_state=seed)
    raise ValueError(f"unknown method {method!r}")


def full_loss(X, centers):
    """Sum of squared distances from every point to its nearest center."""
    shift = centers.mean(axis=0)
    _, sq_dist = nearest_centroid(X - shift, centers - shift)
    return float(sq_dist.sum())
