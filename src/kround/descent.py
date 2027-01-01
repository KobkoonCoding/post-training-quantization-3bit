"""Integer coordinate descent on a Kronecker-factored quadratic model of the output error.

For one layer with weight W (rows = output channels), per-row scales s and integer codes Z, a change of codes
D (integers) changes the weight by E = diag(s) D. The model of the change in the loss is

    m(E) = <g, E> + c * tr(G E H E'),

with g the true gradient of the loss at the current weights, H the second moment of the layer input, G the
output-side Gauss-Newton matrix and c > 0 a damping factor. This module minimizes m over integer D, with the
codes kept inside the grid, by exact one-coordinate moves.
"""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def _sweeps(z, r, s, g, h, c, lo, hi, sweeps):
    """`r` is the gradient of m at the current E, g + 2c G E H, kept up to date. Returns the number of moves."""
    rows, n = z.shape
    delta = np.zeros(rows)
    total = 0
    for _ in range(sweeps):
        moves = 0
        for k in range(n):
            hkk = h[k, k]
            if hkk <= 0.0:
                continue
            changed = False
            for j in range(rows):
                delta[j] = 0.0
                curv = c * g[j, j] * hkk * s[j] * s[j]
                if curv <= 0.0:
                    continue
                step = -r[j, k] * s[j] / (2.0 * curv)
                q = min(max(np.rint(z[j, k] + step), lo[j, k]), hi[j, k])
                m = q - z[j, k]
                if m == 0.0:
                    continue
                e = m * s[j]
                if r[j, k] * e + c * g[j, j] * hkk * e * e >= 0.0:
                    continue
                z[j, k] = q
                delta[j] = e
                moves += 1
                changed = True
                for i in range(rows):
                    r[i, k] += 2.0 * c * g[i, j] * e * hkk
            if changed:
                for i in range(rows):
                    gi = 0.0
                    for j in range(rows):
                        gi += g[i, j] * delta[j]
                    if gi != 0.0:
                        keep = r[i, k]
                        f = 2.0 * c * gi
                        for m2 in range(n):
                            r[i, m2] += f * h[k, m2]
                        r[i, k] = keep
        total += moves
        if moves == 0:
            break
    return total


def solve(z: np.ndarray, scale: np.ndarray, grad: np.ndarray, g: np.ndarray, h: np.ndarray, c: float,
          lo, hi, sweeps: int = 50) -> tuple[np.ndarray, int]:
    """New codes that lower m from the current codes `z`. `lo` and `hi` are the grid ends, or arrays of per-weight
    bounds (for the control that may only round each weight down or up). Inputs are not changed."""
    z = np.array(z, dtype=np.float64)
    r = np.array(grad, dtype=np.float64)
    lo = np.broadcast_to(np.asarray(lo, np.float64), z.shape).copy()
    hi = np.broadcast_to(np.asarray(hi, np.float64), z.shape).copy()
    moves = _sweeps(z, r, np.asarray(scale, np.float64), np.ascontiguousarray(g, np.float64),
                    np.ascontiguousarray(h, np.float64), float(c), lo, hi, sweeps)
    return z, moves


def model_value(e: np.ndarray, grad: np.ndarray, g: np.ndarray, h: np.ndarray, c: float = 1.0) -> float:
    return float((grad * e).sum() + c * ((g @ e @ h) * e).sum())
