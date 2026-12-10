"""EMeans: scikit-learn conventions, input errors, centering, accuracy."""

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score
from sklearn.utils.estimator_checks import parametrize_with_checks

from emeans import EMeans
from helpers import blobs


@parametrize_with_checks([EMeans()])
def test_sklearn_compatible(estimator, check):
    check(estimator)


@pytest.mark.parametrize("params, message", [
    (dict(n_clusters=11), "n_clusters"),
    (dict(n_clusters=0), "n_clusters"),
    (dict(n_epochs=0), "n_epochs"),
    (dict(init="kmeans"), "init"),
    (dict(init=np.zeros((3, 2))), "shape"),
    (dict(n_clusters=2, init=np.full((2, 3), np.nan)), "NaN"),
])
def test_invalid_parameters_raise(params, message):
    X, _ = blobs(n=10, k=2, d=3)
    with pytest.raises(ValueError, match=message):
        EMeans(**params).fit(X)


def test_shifting_data_shifts_centers():
    # Revival is on (d > 2). Centering inside fit makes the result independent
    # of where the origin is (docs/DECISIONS.md, D9).
    X, _ = blobs(n=2_000, k=5, d=4, seed=0, cluster_std=1.0)
    shift = np.array([1e3, -50.0, 7.0, 0.0])
    a = EMeans(n_clusters=20, n_epochs=3, random_state=1).fit(X)
    b = EMeans(n_clusters=20, n_epochs=3, random_state=1).fit(X + shift)
    assert a.n_splits_ > 0
    np.testing.assert_array_equal(a.labels_, b.labels_)
    np.testing.assert_allclose(b.cluster_centers_, a.cluster_centers_ + shift,
                               atol=1e-8)


def test_predict_is_exact_far_from_origin():
    # The fast distance formula loses float32 accuracy far from the origin;
    # predict shifts the data first (docs/DECISIONS.md, D11).
    X, _ = blobs(n=5_000, k=10, d=8, seed=4, cluster_std=1.0)
    X = (X + 1e3).astype(np.float32)
    em = EMeans(n_clusters=10, random_state=5).fit(X)
    diff = X.astype(np.float64)[:, None, :] - em.cluster_centers_[None]
    exact = np.einsum("ijk,ijk->ij", diff, diff).argmin(axis=1)
    np.testing.assert_array_equal(em.predict(X), exact)


def test_recovers_well_separated_clusters():
    X, y = blobs(n=3_000, k=6, d=8, seed=2, cluster_std=0.5)
    em = EMeans(n_clusters=6, init="k-means++", random_state=3).fit(X)
    assert adjusted_rand_score(y, em.labels_) == 1.0
    assert adjusted_rand_score(y, em.predict(X)) == 1.0
