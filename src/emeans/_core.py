"""Vectorized e-means training loop used by the estimator.

Same algorithm as :mod:`emeans._reference` (docs/ALGORITHM.md section 3),
written with array operations. It stores counts N_j and centroids c_j
instead of sums S_j = N_j c_j, which is algebraically the same.
"""

from dataclasses import dataclass

import numpy as np

from ._distance import BLOCK_VALUES, nearest_centroid
from ._schedule import INIT_MASS, REVIVAL_EVERY, SPLIT_DELTA, cosine_alpha


@dataclass
class CoreResult:
    """Output of :func:`emeans_fit`.

    Attributes
    ----------
    centroids : ndarray of shape (k, d)
        Final centroids (last-epoch means).
    labels : ndarray of shape (n,)
        Last-epoch assignments.
    n_splits : int
        Number of dead-cluster revivals.
    min_mass : float
        Smallest count N_j seen after any update (numerical check).
    """

    centroids: np.ndarray
    labels: np.ndarray
    n_splits: int
    min_mass: float


def emeans_fit(X, init_centroids, n_epochs, batch_size, alpha0, *,
               shuffle_rng, revival_threshold=0.1, revival_rng=None,
               schedule="cosine", split_delta=SPLIT_DELTA,
               init_mass=INIT_MASS):
    """Train e-means on X.

    Parameters
    ----------
    X : ndarray of shape (n, d), float32 or float64
        Training data (already validated).
    init_centroids : ndarray of shape (k, d)
        Initial centroids.
    n_epochs : int
        Number of passes over the data.
    batch_size : int
        Batch size B.
    alpha0 : float
        Initial step in (0, 1].
    shuffle_rng : numpy.random.Generator
        ``shuffle_rng.permutation(n)`` gives each epoch's order.
    revival_threshold : float
        Revive clusters with N_j < threshold * mean(N); 0 turns revival off.
    revival_rng : numpy.random.Generator, optional
        Source of revival draws; required when revival is on.
    schedule : {"cosine", "constant"}
        Step schedule; "constant" is for the Lloyd special case.
    split_delta, init_mass : float
        Split size delta and initial count N_j.

    Returns
    -------
    CoreResult
    """
    n, d = X.shape
    centroids = np.array(init_centroids, dtype=X.dtype)
    k = centroids.shape[0]
    if revival_threshold > 0 and revival_rng is None:
        raise ValueError("revival_rng is required when revival is on")

    mass = np.full(k, init_mass)
    total_steps = n_epochs * -(-n // batch_size)
    step = 0
    n_splits = 0
    min_mass = np.inf

    for epoch in range(n_epochs):
        last_epoch = epoch == n_epochs - 1
        if last_epoch:
            labels_out = np.empty(n, dtype=np.intp)
            pass_counts = np.zeros(k)
            pass_sums = np.zeros((k, d))
        order = shuffle_rng.permutation(n)

        for start in range(0, n, batch_size):
            index = order[start:start + batch_size]
            batch = X[index]
            if schedule == "cosine":
                alpha = cosine_alpha(alpha0, step, total_steps)
            else:
                alpha = alpha0

            labels = nearest_centroid(batch, centroids, return_distance=False)
            counts = np.bincount(labels, minlength=k).astype(np.float64)
            sums = _batch_sums(labels, batch, k)

            if last_epoch:
                labels_out[index] = labels
                pass_counts += counts
                pass_sums += sums

            _ema_update(centroids, mass, counts, sums, alpha)
            min_mass = min(min_mass, mass.min())

            if revival_threshold > 0 and (step + 1) % REVIVAL_EVERY == 0:
                n_splits += _revive(centroids, mass, revival_threshold,
                                    split_delta, revival_rng)
            step += 1

    seen = pass_counts > 0
    centroids[seen] = pass_sums[seen] / pass_counts[seen, None]
    return CoreResult(centroids=centroids, labels=labels_out,
                      n_splits=n_splits, min_mass=float(min_mass))


def _batch_sums(labels, batch, k):
    """Per-cluster sums of the batch rows, shape (k, d), in float64.

    One-hot (k, B) matrix times the batch: one BLAS call instead of the
    slow unbuffered ``np.add.at`` (docs/OPTIMIZATION.md). Rows are taken in
    blocks so the one-hot matrix stays near 2**22 values.
    """
    n_rows = len(labels)
    rows = max(1, BLOCK_VALUES // k)
    if n_rows <= rows:
        one_hot = np.zeros((k, n_rows))
        one_hot[labels, np.arange(n_rows)] = 1.0
        return one_hot @ batch
    sums = np.zeros((k, batch.shape[1]))
    for start in range(0, n_rows, rows):
        sums += _batch_sums(labels[start:start + rows],
                            batch[start:start + rows], k)
    return sums


def _ema_update(centroids, mass, counts, sums, alpha):
    """Apply the EMA to counts and centroids in place (Eq. 2).

    With w = alpha n_j / N_j(new), the update c + w (mean - c) equals
    (1 - w) c + (alpha / N_j) s_j. This form needs no boolean-mask copies,
    and clusters with no points in the batch keep c exactly (w = 0, s_j = 0).
    """
    mass *= 1.0 - alpha
    mass += alpha * counts
    hit = counts > 0
    if alpha == 1.0:
        # Exact Lloyd step: the centroid becomes the batch mean.
        centroids[hit] = sums[hit] / counts[hit, None]
        return
    # A cluster with no points can have mass 0 after a step with alpha = 1.
    scale = np.divide(alpha, mass, out=np.zeros_like(mass), where=hit)
    centroids *= (1.0 - scale * counts)[:, None]
    centroids += scale[:, None] * sums


def _revive(centroids, mass, threshold, delta, rng):
    """Split donor clusters into dead ones in place; return the number of splits.

    Donors are drawn without replacement with probability proportional to
    their count (Gumbel top-m) and paired, in descending key order, with the
    dead clusters in index order (docs/ALGORITHM.md section 4).
    """
    k, d = centroids.shape
    dead = mass < threshold * mass.sum() / k
    can_donate = ~dead & (mass > 0)
    m = min(int(dead.sum()), int(can_donate.sum()))
    if m == 0:
        return 0

    u = np.maximum(rng.random(k), np.finfo(np.float64).tiny)
    keys = np.full(k, -np.inf)
    keys[can_donate] = np.log(mass[can_donate]) - np.log(-np.log(u[can_donate]))
    donors = np.argsort(keys)[-m:][::-1]
    targets = np.flatnonzero(dead)[:m]

    sign = np.ones(d)
    sign[1::2] = -1.0
    parent = centroids[donors].copy()
    centroids[donors] = parent * (1 - delta * sign)
    centroids[targets] = parent * (1 + delta * sign)
    same = np.all(centroids[donors] == centroids[targets], axis=1)
    if same.any():
        # Zero parent: nudge one coordinate so the children differ.
        rows = targets[same]
        nudged = np.nextafter(centroids[rows, 0], np.inf)
        nudged = np.where(np.isfinite(nudged), nudged,
                          np.nextafter(centroids[rows, 0], -np.inf))
        centroids[rows, 0] = nudged
    half = mass[donors] / 2
    mass[donors] = half
    mass[targets] = half
    return m
