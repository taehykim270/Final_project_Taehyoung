"""Scaling laws and the cosine schedule."""

import math

import pytest

from emeans._schedule import ALPHA_FLOOR, cosine_alpha, resolve_recipe

# (n, k, d, n_epochs) covering both batch laws, both caps and the alpha0 clip.
CASES = [
    (50, 10, 2, 5),               # quality law, capped at n // 2
    (1_000, 10, 16, 2),           # quality law (d <= 16)
    (1_000, 10, 17, 2),           # throughput law (d > 16)
    (10_000, 10, 32, 5),          # alpha0 clipped at 1
    (100_000, 100, 2, 2),
    (3_000_000, 1_000, 128, 1),
    (1_000, 2, 1, 25),
    (10_000, 1_000, 64, 25),
]


@pytest.mark.parametrize("n, k, d, t", CASES)
def test_recipe_is_in_valid_range(n, k, d, t):
    r = resolve_recipe(n, k, d, t)
    assert 1 <= r.batch_size <= n
    assert 0 < r.alpha0 <= 1
    assert r.total_steps == t * math.ceil(n / r.batch_size)


@pytest.mark.parametrize("n, k, d, t", CASES)
def test_recipe_matches_faiss(n, k, d, t):
    base = pytest.importorskip("faiss.contrib.e_means.base")
    law, _ = base._resolve_batch_law("auto", d)
    batch_size, alpha0 = base._resolve_recipe(n, k, t, law, None, None)
    r = resolve_recipe(n, k, d, t)
    assert (r.batch_size, r.alpha0) == (batch_size, alpha0)


def test_cosine_schedule_decays_from_alpha0_to_floor():
    alpha0, total = 0.6, 100
    values = [cosine_alpha(alpha0, t, total) for t in range(total)]
    assert values[0] == alpha0
    assert all(a >= b for a, b in zip(values, values[1:]))
    assert values[-1] == pytest.approx(ALPHA_FLOOR * alpha0, rel=0.01)


@pytest.mark.parametrize("kwargs", [
    dict(n=10, k=11, d=2, n_epochs=1),             # k > n
    dict(n=10, k=0, d=2, n_epochs=1),              # k < 1
    dict(n=10, k=2, d=2, n_epochs=0),              # no epochs
    dict(n=10, k=2, d=2, n_epochs=1, alpha0=1.5),  # step outside (0, 1]
])
def test_invalid_recipe_arguments_raise(kwargs):
    with pytest.raises(ValueError):
        resolve_recipe(**kwargs)
