"""The integer solver and GPTQ against brute force on tiny problems."""
import itertools

import numpy as np
import pytest

from kround import descent
from kround.gptq import gptq


def spd(n, rng):
    a = rng.normal(size=(n, n + 2))
    return a @ a.T / n + 0.1 * np.eye(n)


def model(d, scale, grad, g, h, c=1.0):
    return descent.model_value(d * scale[:, None], grad, g, h, c)


@pytest.mark.parametrize("seed", range(5))
def test_never_increases_and_stays_in_box(seed):
    rng = np.random.default_rng(seed)
    rows, n = 3, 5
    g, h = spd(rows, rng), spd(n, rng)
    grad, scale = rng.normal(size=(rows, n)), rng.uniform(0.5, 1.5, rows)
    z0 = rng.integers(-4, 4, size=(rows, n)).astype(float)
    z, _ = descent.solve(z0, scale, grad, g, h, 1.0, -4, 3)
    assert z.min() >= -4 and z.max() <= 3 and np.all(z == np.rint(z))
    assert model(z - z0, scale, grad, g, h) <= 1e-12


def test_reaches_a_one_move_local_minimum():
    rng = np.random.default_rng(7)
    rows, n = 2, 4
    g, h = spd(rows, rng), spd(n, rng)
    grad, scale = 3 * rng.normal(size=(rows, n)), np.ones(rows)
    z0 = np.zeros((rows, n))
    z, _ = descent.solve(z0, scale, grad, g, h, 1.0, -8, 7, sweeps=200)
    best = model(z - z0, scale, grad, g, h)
    for j, k, step in itertools.product(range(rows), range(n), (-1, 1)):
        y = z.copy()
        y[j, k] += step
        if -8 <= y[j, k] <= 7:
            assert model(y - z0, scale, grad, g, h) >= best - 1e-9


def test_matches_brute_force_on_one_row_often():
    """Coordinate descent is a local method: it should find the exact optimum on most tiny instances."""
    hits = 0
    for seed in range(20):
        rng = np.random.default_rng(100 + seed)
        n = 4
        g, h = np.eye(1), spd(n, rng)
        grad, scale = 2 * rng.normal(size=(1, n)), np.ones(1)
        z, _ = descent.solve(np.zeros((1, n)), scale, grad, g, h, 1.0, -2, 1, sweeps=200)
        values = [model(np.array([c], float), scale, grad, g, h) for c in itertools.product(range(-2, 2), repeat=n)]
        hits += model(z, scale, grad, g, h) <= min(values) + 1e-9
    assert hits >= 14


def test_gptq_beats_nearest_rounding_on_correlated_inputs():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(2000, 16)) @ rng.normal(size=(16, 16))
    h = x.T @ x / len(x)
    w = rng.normal(size=(8, 16))
    scale = np.abs(w).max(1) / 7
    err = lambda z: (((z * scale[:, None] - w) @ h) * (z * scale[:, None] - w)).sum()  # noqa: E731
    assert err(gptq(w, scale, h, -8, 7)) < err(np.clip(np.rint(w / scale[:, None]), -8, 7))


def test_per_weight_bounds_are_kept():
    rng = np.random.default_rng(11)
    rows, n = 3, 6
    g, h = spd(rows, rng), spd(n, rng)
    grad, scale = 5 * rng.normal(size=(rows, n)), np.ones(rows)
    lo = rng.integers(-3, 1, size=(rows, n)).astype(float)
    z0, hi = lo.copy(), lo + 1
    z, _ = descent.solve(z0, scale, grad, g, h, 1.0, lo, hi)
    assert np.all((z >= lo) & (z <= hi))
    assert model(z - z0, scale, grad, g, h) <= 1e-12


def test_knwq_box_stays_inside_grid():
    """Relaxed codes start at the float weights (or the grid end); the box is [0, 1], so h(1-h) is never negative."""
    from kround.knwq import relax
    from kround.quant import nearest
    w = np.array([[9.3, -7.6, 0.4, 2.5, -4.0, 3.0, -3.2]])
    lc = nearest(w, 3, scale=np.array([1.0]))
    base, h = relax(w, lc)
    assert np.all((h >= 0) & (h <= 1))
    assert np.all(base >= lc.lo) and np.all(base + 1 <= lc.hi)
    assert np.allclose(base + h, np.clip(w, lc.lo, lc.hi))
