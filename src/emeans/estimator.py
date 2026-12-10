"""scikit-learn estimator for e-means."""

import numbers
import warnings

import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.cluster import kmeans_plusplus
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils.validation import (check_array, check_is_fitted,
                                      validate_data)

from ._core import emeans_fit
from ._distance import nearest_centroid
from ._schedule import resolve_recipe, resolve_revival_threshold


class EMeans(ClusterMixin, BaseEstimator):
    """e-means clustering: mini-batch k-means with EMA centroid updates.

    A NumPy implementation of e-means (Bessa et al., 2026,
    arXiv:2611.09501) with the same interface as
    :class:`sklearn.cluster.KMeans`. Each cluster keeps an exponential moving
    average of the count and sum of its points; the batch size and step size
    are set automatically from the number of samples, clusters and epochs.

    Parameters
    ----------
    n_clusters : int, default=8
        Number of clusters.
    n_epochs : int, default=5
        Number of passes over the data.
    init : {"random", "k-means++"} or array of shape (n_clusters, n_features), \
            default="random"
        Initial centroids: random distinct rows of X, k-means++ seeding, or
        given centroids.
    batch_size : int, default=None
        Batch size. None uses the scaling law.
    alpha0 : float, default=None
        Initial step size in (0, 1]. None uses the scaling law.
    batch_law : {"auto", "throughput", "quality"}, default="auto"
        Scaling law for the batch size when ``batch_size`` is None. "auto"
        uses "quality" (a batch about 8 times smaller) when n_features <= 16.
    revival_threshold : float, default=None
        Revive clusters whose count falls below this fraction of the mean
        count. 0 turns revival off. None means 0.1, or 0 when n_features <= 2.
    random_state : int, RandomState instance or None, default=None
        Controls initialization, shuffling and revival.

    Attributes
    ----------
    cluster_centers_ : ndarray of shape (n_clusters, n_features)
        Final centroids: for each cluster, the mean of the points assigned to
        it during the last epoch.
    labels_ : ndarray of shape (n_samples,)
        Assignments made during the last epoch. The centroids were still
        moving then, so a few labels may differ from ``predict(X)``.
    inertia_ : float
        Sum of squared distances from each sample to the center of its
        cluster in ``labels_``.
    n_iter_ : int
        Number of epochs run.
    batch_size_ : int
        Batch size used.
    alpha0_ : float
        Initial step size used.
    n_splits_ : int
        Number of dead clusters revived.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Feature names, if X has them.

    Notes
    -----
    The data are centered before training and the mean is added back to the
    centroids. Revival splits centroids multiplicatively, so without
    centering the result would depend on where the origin is.

    Examples
    --------
    >>> import numpy as np
    >>> from emeans import EMeans
    >>> X = np.array([[1, 2], [1, 4], [1, 0], [10, 2], [10, 4], [10, 0]])
    >>> em = EMeans(n_clusters=2, init="k-means++", random_state=0).fit(X)
    >>> sorted(em.cluster_centers_[:, 0].round(1).tolist())
    [1.0, 10.0]
    """

    def __init__(self, n_clusters=8, *, n_epochs=5, init="random",
                 batch_size=None, alpha0=None, batch_law="auto",
                 revival_threshold=None, random_state=None):
        self.n_clusters = n_clusters
        self.n_epochs = n_epochs
        self.init = init
        self.batch_size = batch_size
        self.alpha0 = alpha0
        self.batch_law = batch_law
        self.revival_threshold = revival_threshold
        self.random_state = random_state

    def fit(self, X, y=None):
        """Compute e-means clustering.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : Ignored
            Not used, present for API consistency.

        Returns
        -------
        self : EMeans
            Fitted estimator.
        """
        X = validate_data(self, X, dtype=[np.float64, np.float32])
        n, d = X.shape
        k = self._check_n_clusters(n)
        recipe = resolve_recipe(n, k, d, self._check_n_epochs(),
                                batch_size=self.batch_size, alpha0=self.alpha0,
                                batch_law=self.batch_law)
        threshold = resolve_revival_threshold(self.revival_threshold, d)
        init_rng, shuffle_rng, revival_rng = _spawn_rngs(self.random_state, 3)

        mean = X.mean(axis=0)
        Xc = X - mean
        init = self._initial_centroids(Xc, k, init_rng, mean)
        result = emeans_fit(Xc, init, self.n_epochs, recipe.batch_size,
                            recipe.alpha0, shuffle_rng=shuffle_rng,
                            revival_threshold=threshold,
                            revival_rng=revival_rng)

        self.cluster_centers_ = result.centroids + mean
        self.labels_ = result.labels
        diff = Xc - result.centroids[result.labels]
        self.inertia_ = float(np.einsum("ij,ij->", diff, diff))
        self.n_iter_ = self.n_epochs
        self.batch_size_ = recipe.batch_size
        self.alpha0_ = recipe.alpha0
        self.n_splits_ = result.n_splits

        n_found = len(np.unique(self.labels_))
        if n_found < k:
            warnings.warn(
                f"Number of distinct clusters ({n_found}) found smaller than "
                f"n_clusters ({k}). Possibly due to duplicate points in X.",
                ConvergenceWarning,
                stacklevel=2,
            )
        return self

    def predict(self, X):
        """Index of the nearest cluster center for each sample.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        labels : ndarray of shape (n_samples,)
        """
        labels, _ = self._nearest(X)
        return labels

    def score(self, X, y=None):
        """Opposite of the sum of squared distances to the nearest center.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : Ignored

        Returns
        -------
        score : float
            Larger is better.
        """
        _, sq_dist = self._nearest(X)
        return -float(sq_dist.sum(dtype=np.float64))

    # --- helpers ------------------------------------------------------------

    def _check_n_clusters(self, n_samples):
        k = self.n_clusters
        if not isinstance(k, numbers.Integral) or isinstance(k, bool) or k < 1:
            raise ValueError(f"n_clusters must be an integer >= 1, got {k!r}")
        if k > n_samples:
            raise ValueError(
                f"n_samples={n_samples} should be >= n_clusters={k}."
            )
        return int(k)

    def _check_n_epochs(self):
        t = self.n_epochs
        if not isinstance(t, numbers.Integral) or isinstance(t, bool) or t < 1:
            raise ValueError(f"n_epochs must be an integer >= 1, got {t!r}")
        return int(t)

    def _initial_centroids(self, Xc, k, rng, mean):
        """Initial centroids in centered coordinates."""
        n, d = Xc.shape
        if isinstance(self.init, str) and self.init == "random":
            return Xc[rng.choice(n, size=k, replace=False)]
        if isinstance(self.init, str) and self.init == "k-means++":
            seed = int(rng.integers(np.iinfo(np.int32).max))
            centers, _ = kmeans_plusplus(Xc, k, random_state=seed)
            return centers
        if isinstance(self.init, str):
            raise ValueError(
                f"init must be 'random', 'k-means++' or an array, "
                f"got {self.init!r}"
            )
        # check_array rejects NaN, inf and non-2-D input, as KMeans does.
        init = check_array(self.init, dtype=Xc.dtype)
        if init.shape != (k, d):
            raise ValueError(
                f"init array must have shape ({k}, {d}), got {init.shape}"
            )
        return init - mean

    def _nearest(self, X):
        """Validate X, then find the nearest center of each row.

        X and the centers are shifted by the centers' mean first: the fast
        distance formula loses accuracy far from the origin (D11).
        """
        check_is_fitted(self)
        X = validate_data(self, X, dtype=[np.float64, np.float32],
                          reset=False)
        shift = self.cluster_centers_.mean(axis=0)
        centers = (self.cluster_centers_ - shift).astype(X.dtype, copy=False)
        return nearest_centroid(X - shift.astype(X.dtype), centers)


def _spawn_rngs(random_state, count):
    """Independent Generators derived from a scikit-learn ``random_state``.

    None or an int seeds a SeedSequence directly; a RandomState instance
    supplies one integer seed (and advances, as in scikit-learn).
    """
    if isinstance(random_state, np.random.RandomState):
        random_state = int(random_state.randint(np.iinfo(np.int32).max))
    elif random_state is not None and not isinstance(
            random_state, numbers.Integral):
        raise ValueError(
            f"random_state must be None, an int or a RandomState, "
            f"got {random_state!r}"
        )
    children = np.random.SeedSequence(random_state).spawn(count)
    return [np.random.default_rng(child) for child in children]
