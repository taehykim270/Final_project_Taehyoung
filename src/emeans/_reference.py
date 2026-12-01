"""Slow, literal reference implementation of e-means (for tests only).

Written for clarity, not speed: explicit loops over clusters, and the EMA of
docs/ALGORITHM.md sections 1 and 3 applied to sums S_j and masses N_j exactly as in
the paper's Equation 2. All randomness is supplied by the caller (initial
centroids, per-epoch permutations, revival uniforms), so a run can be
replayed exactly, including against other implementations.
"""

from dataclasses import dataclass

import numpy as np

from ._schedule import INIT_MASS, REVIVAL_EVERY, SPLIT_DELTA, cosine_alpha


@dataclass
class ReferenceResult:
    """Output of :func:`emeans_reference`.

    Attributes
    ----------
    centroids : ndarray of shape (k, d)
        Final centroids: last-epoch means (EMA centroid if never assigned).
    labels : ndarray of shape (n,)
        Last-epoch assignments (made while the centroids were moving).
    ema_centroids : ndarray of shape (k, d)
        EMA centroids S_j / N_j before finalization.
    mass : ndarray of shape (k,)
        Final EMA masses N_j.
    n_splits : int
        Total number of revivals (donor splits).
    epoch_objective : list of float
        Per epoch, sum of squared distances at assignment time (moving pass).
    min_mass : float
        Smallest mass seen after any update (numerical diagnostic).
    """

    centroids: np.ndarray
    labels: np.ndarray
    ema_centroids: np.ndarray
    mass: np.ndarray
    n_splits: int
    epoch_objective: list
    min_mass: float


def emeans_reference(X, init_centroids, permutations, batch_size, alpha0, *,
                     schedule="cosine", revival_threshold=0.1,
                     revival_uniform=None, revival_every=REVIVAL_EVERY,
                     split_delta=SPLIT_DELTA, init_mass=INIT_MASS):
    """Run e-means with every random choice supplied by the caller.

    Parameters
    ----------
    X : array-like of shape (n, d)
        Data. Computation is in float64.
    init_centroids : array-like of shape (k, d)
        Initial centroids.
    permutations : sequence of arrays of shape (n,)
        One permutation of ``range(n)`` per epoch; its length is the number
        of epochs T.
    batch_size : int
        Batch size B; each epoch is split into ceil(n / B) consecutive slices.
    alpha0 : float
        Initial step in (0, 1].
    schedule : {"cosine", "constant"}
        "cosine" anneals alpha from alpha0 to 0.1 * alpha0 (Eq. 5);
        "constant" keeps alpha0 (with B = n and alpha0 = 1 this is Lloyd).
    revival_threshold : float
        tau; clusters with N_j < tau * mean(N) are revived. 0 disables.
    revival_uniform : callable, optional
        ``revival_uniform(k)`` returns k Uniform(0, 1) draws. Called only
        when a revival actually splits something. Required if revival is on.
    revival_every : int
        Revival runs after updates 5, 10, 15, ... (1-based).
    split_delta : float
        Relative perturbation delta of a donor split.
    init_mass : float
        Initial mass N_j.

    Returns
    -------
    ReferenceResult
    """
    X = np.asarray(X, dtype=np.float64)
    centroids = np.array(init_centroids, dtype=np.float64)
    n, d = X.shape
    k = centroids.shape[0]
    if centroids.shape != (k, d):
        raise ValueError(
            f"init_centroids must have shape (k, {d}), got {centroids.shape}"
        )
    if schedule not in ("cosine", "constant"):
        raise ValueError(f"schedule must be 'cosine' or 'constant', got {schedule!r}")
    if revival_threshold > 0 and revival_uniform is None:
        raise ValueError("revival_uniform is required when revival is on")
    for perm in permutations:
        if len(perm) != n:
            raise ValueError(f"each permutation must have length n={n}")

    n_epochs = len(permutations)
    steps_per_epoch = -(-n // batch_size)
    total_steps = n_epochs * steps_per_epoch

    mass = np.full(k, init_mass)
    sums = mass[:, None] * centroids          # S_j = N_j c_j
    step = 0
    n_splits = 0
    min_mass = np.inf
    epoch_objective = []

    for epoch, perm in enumerate(permutations):
        last_epoch = epoch == n_epochs - 1
        if last_epoch:
            labels_out = np.full(n, -1, dtype=np.intp)
            pass_counts = np.zeros(k)
            pass_sums = np.zeros((k, d))
        objective = 0.0

        for start in range(0, n, batch_size):
            index = np.asarray(perm[start:start + batch_size])
            batch = X[index]
            if schedule == "cosine":
                alpha = cosine_alpha(alpha0, step, total_steps)
            else:
                alpha = alpha0

            # Assign every batch point to its nearest current centroid.
            dist = np.empty((len(batch), k))
            for j in range(k):
                diff = batch - centroids[j]
                dist[:, j] = np.sum(diff * diff, axis=1)
            labels = np.argmin(dist, axis=1)
            objective += dist[np.arange(len(batch)), labels].sum()

            # EMA update of sums and masses (Eq. 2), one cluster at a time.
            for j in range(k):
                members = batch[labels == j]
                n_j = len(members)
                s_j = members.sum(axis=0)
                sums[j] = (1 - alpha) * sums[j] + alpha * s_j
                mass[j] = (1 - alpha) * mass[j] + alpha * n_j
                if n_j > 0:
                    centroids[j] = sums[j] / mass[j]
                if last_epoch:
                    pass_counts[j] += n_j
                    pass_sums[j] += s_j
            if last_epoch:
                labels_out[index] = labels
            min_mass = min(min_mass, mass.min())

            if revival_threshold > 0 and (step + 1) % revival_every == 0:
                n_splits += _revive(centroids, mass, revival_threshold,
                                    split_delta, revival_uniform)
                sums = mass[:, None] * centroids
            step += 1
        epoch_objective.append(objective)

    ema_centroids = centroids.copy()
    final = centroids.copy()
    for j in range(k):
        if pass_counts[j] > 0:
            final[j] = pass_sums[j] / pass_counts[j]

    return ReferenceResult(
        centroids=final,
        labels=labels_out,
        ema_centroids=ema_centroids,
        mass=mass,
        n_splits=n_splits,
        epoch_objective=epoch_objective,
        min_mass=float(min_mass),
    )


def _revive(centroids, mass, threshold, delta, uniform):
    """Split donors into dead clusters in place; return the number of splits.

    Donors are drawn without replacement with probability proportional to
    their mass (Gumbel top-m), and paired in descending key order with the
    dead clusters in index order (docs/ALGORITHM.md section 4).
    """
    k, d = centroids.shape
    cutoff = threshold * mass.sum() / k
    dead = mass < cutoff
    can_donate = ~dead & (mass > 0)
    m = min(int(dead.sum()), int(can_donate.sum()))
    if m == 0:
        return 0

    u = np.maximum(uniform(k), np.finfo(np.float64).tiny)
    keys = np.full(k, -np.inf)
    keys[can_donate] = np.log(mass[can_donate]) - np.log(-np.log(u[can_donate]))
    donors = np.argsort(keys)[-m:][::-1]
    targets = np.flatnonzero(dead)[:m]

    sign = np.ones(d)
    sign[1::2] = -1.0
    for donor, target in zip(donors, targets):
        parent = centroids[donor].copy()
        centroids[donor] = parent * (1 - delta * sign)
        centroids[target] = parent * (1 + delta * sign)
        if np.array_equal(centroids[donor], centroids[target]):
            # Zero parent: nudge one coordinate so the children differ.
            value = centroids[target, 0]
            nudged = np.nextafter(value, np.inf)
            if not np.isfinite(nudged):
                nudged = np.nextafter(value, -np.inf)
            centroids[target, 0] = nudged
        half = mass[donor] / 2
        mass[donor] = half
        mass[target] = half
    return m
