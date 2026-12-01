"""Scaling laws, step schedule and fixed constants of e-means.

Values follow the shipped FAISS recipe (``faiss.contrib.e_means``,
``canonical_v1``); see docs/ALGORITHM.md sections 2 and 6.
"""

import math
from dataclasses import dataclass

# Cosine schedule floor: alpha decays from alpha0 to ALPHA_FLOOR * alpha0.
ALPHA_FLOOR = 0.1
# Revival runs after every REVIVAL_EVERY updates.
REVIVAL_EVERY = 5
# A cluster is dead when its mass is below REVIVAL_THRESHOLD * mean mass.
REVIVAL_THRESHOLD = 0.1
# Default revival is off at or below this dimension.
NO_REVIVAL_MAX_D = 2
# batch_law="auto" picks the quality law at or below this dimension.
QUALITY_MAX_D = 16
# Initial EMA mass of every cluster (the paper uses 1e-10).
INIT_MASS = 2.0**-16
# Relative coordinate perturbation used when splitting a donor cluster.
SPLIT_DELTA = 1e-4

# Batch law B = C * k**b_k * n**b_n * T**b_T, as (C, b_k, b_n, b_T).
BATCH_LAWS = {
    "throughput": (0.035134, 0.134749, 0.876473, 0.813344),
    "quality": (0.00439175, 0.134749, 0.876473, 0.813344),
}
# Step law alpha0 = C * k**a_k * B**a_B * n**a_n * T**a_T,
# as (C, a_k, a_B, a_n, a_T).
STEP_LAW = (0.8244, -0.4617, 0.9003, -0.4498, -0.1057)
ALPHA0_MIN = 1e-4


@dataclass(frozen=True)
class Recipe:
    """Resolved training plan for one run.

    Attributes
    ----------
    batch_size : int
        Batch size B, in [1, n].
    alpha0 : float
        Initial EMA step, in (0, 1].
    batch_law : str or None
        Law that chose B ("throughput" or "quality"), None if B was given.
    steps_per_epoch : int
        ceil(n / B); the last, shorter batch of each epoch is kept.
    total_steps : int
        n_epochs * steps_per_epoch.
    """

    batch_size: int
    alpha0: float
    batch_law: str | None
    steps_per_epoch: int
    total_steps: int


def round_power_of_two(value):
    """Round a positive number to the nearest power of two, by ratio.

    Returns ``low`` when ``value / low < high / value`` and ``high``
    otherwise, where ``low <= value < high = 2 * low``. Values <= 1 give 1.

    >>> round_power_of_two(2.8), round_power_of_two(2.9)
    (2, 4)
    """
    if value <= 1:
        return 1
    low = 2 ** math.floor(math.log2(value))
    high = 2 * low
    return low if value / low < high / value else high


def resolve_batch_law(batch_law, d):
    """Return "throughput" or "quality"; "auto" chooses from dimension ``d``."""
    if batch_law == "auto":
        return "quality" if d <= QUALITY_MAX_D else "throughput"
    if batch_law not in BATCH_LAWS:
        raise ValueError(
            f"batch_law must be 'auto', 'throughput' or 'quality', "
            f"got {batch_law!r}"
        )
    return batch_law


def batch_size_law(n, k, n_epochs, law):
    """Batch size from the fitted batch law, rounded and capped (ALGORITHM §2)."""
    coef, k_exp, n_exp, t_exp = BATCH_LAWS[law]
    raw = coef * k**k_exp * n**n_exp * n_epochs**t_exp
    batch_size = round_power_of_two(raw)
    # The two shipped recipes cap differently; this reproduces both.
    if law == "throughput":
        batch_size = min(batch_size, round_power_of_two(n / 2))
    else:
        batch_size = min(batch_size, n // 2)
    return max(1, min(batch_size, n))


def step_law(n, k, n_epochs, batch_size):
    """Initial EMA step from the fitted step law, clipped to [1e-4, 1]."""
    coef, k_exp, b_exp, n_exp, t_exp = STEP_LAW
    alpha0 = (
        coef
        * k**k_exp
        * batch_size**b_exp
        * n**n_exp
        * n_epochs**t_exp
    )
    return min(max(alpha0, ALPHA0_MIN), 1.0)


def resolve_revival_threshold(threshold, d):
    """Revival threshold tau; None means 0.1, or 0 (off) when d <= 2."""
    if threshold is None:
        return 0.0 if d <= NO_REVIVAL_MAX_D else REVIVAL_THRESHOLD
    threshold = float(threshold)
    if not threshold >= 0:
        raise ValueError(
            f"revival threshold must be >= 0 (0 disables revival), "
            f"got {threshold}"
        )
    return threshold


def cosine_alpha(alpha0, step, total_steps, floor=ALPHA_FLOOR):
    """EMA step at update ``step`` (0-based) of ``total_steps`` (Eq. 5)."""
    fraction = min(step, total_steps) / max(1, total_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * fraction))
    return alpha0 * (floor + (1.0 - floor) * cosine)


def resolve_recipe(n, k, d, n_epochs, batch_size=None, alpha0=None,
                   batch_law="auto"):
    """Resolve batch size and initial step for a problem of size (n, k, d).

    ``batch_size`` and ``alpha0`` override the laws. Given only
    ``batch_size``, the step law is evaluated at that batch size.

    Parameters
    ----------
    n, k, d : int
        Number of samples, clusters and features. Require 1 <= k <= n.
    n_epochs : int
        Number of passes over the data, >= 1.
    batch_size : int, optional
        Batch size; values above n are clipped to n.
    alpha0 : float, optional
        Initial step, in (0, 1].
    batch_law : {"auto", "throughput", "quality"}
        Batch law used when ``batch_size`` is None.

    Returns
    -------
    Recipe

    >>> r = resolve_recipe(n=10_000, k=10, d=2, n_epochs=5)
    >>> r.batch_law, r.batch_size
    ('quality', 64)
    """
    n, k, d = int(n), int(k), int(d)
    if n < 1 or d < 1:
        raise ValueError(f"need n >= 1 and d >= 1, got n={n}, d={d}")
    if not 1 <= k <= n:
        raise ValueError(f"need 1 <= k <= n, got k={k}, n={n}")
    if int(n_epochs) != n_epochs or n_epochs < 1:
        raise ValueError(f"n_epochs must be an integer >= 1, got {n_epochs}")
    n_epochs = int(n_epochs)

    if batch_size is None:
        law = resolve_batch_law(batch_law, d)
        batch_size = batch_size_law(n, k, n_epochs, law)
    else:
        law = None
        if int(batch_size) != batch_size or batch_size < 1:
            raise ValueError(
                f"batch_size must be an integer >= 1, got {batch_size}"
            )
        batch_size = min(int(batch_size), n)

    if alpha0 is None:
        alpha0 = step_law(n, k, n_epochs, batch_size)
    elif not 0 < alpha0 <= 1:
        raise ValueError(f"alpha0 must be in (0, 1], got {alpha0}")

    steps_per_epoch = -(-n // batch_size)
    return Recipe(
        batch_size=batch_size,
        alpha0=float(alpha0),
        batch_law=law,
        steps_per_epoch=steps_per_epoch,
        total_steps=n_epochs * steps_per_epoch,
    )
