"""K-FAC continuation for network-wise soft rounding (an extension; not part of the study's comparison).

Relax every code to floor(w/s) + h with h in a box inside [0, 1] (the two rounding candidates). Minimize

    F(h) = L(W(h)) + mu * sum h (1 - h),     W(h) = s * (floor + h)

where L is the network output squared error. The penalty is concave, so its linearization at the current h is an
upper bound (a majorize-minimize step). With the Kronecker model L(W + E) ~ L + <g, E> + tr(G E H E'), one damped
step for a layer is

    E* = -(1 / 2c) (G + lambda I)^-1 (g + mu (1 - 2h) / s) (H + lambda I)^-1,   dh = E* / s, projected to the box.

All layers step together; a step is kept only if the measured F falls (otherwise c rises, Levenberg-Marquardt).
mu grows geometrically (continuation) until the codes sit at 0 or 1; then h is rounded and KGN polishes the codes.
Sources: NWQ (Wang et al. 2022) for the network-wise objective; K-FAC (Martens and Grosse 2015, Grosse and Martens
2016); penalty continuation for binary quadratic programs (e.g. Murray and Ng 2010, "An algorithm for nonlinear
optimization problems with binary variables").
"""
from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

from . import curvature
from .kgn import Log, Problem, kgn_seq
from .quant import LayerCodes, layers, load_into


def _weights(state: dict[str, LayerCodes], floor: dict, h: dict) -> dict[str, LayerCodes]:
    return {k: lc.with_codes(floor[k] + h[k]) for k, lc in state.items()}  # codes may be fractional here


def _objective(qnet, prob: Problem, mu: float, h: dict) -> tuple[float, float]:
    loss = curvature.output_loss(qnet, prob.inputs, prob.targets)
    pen = sum(float((v * (1 - v)).sum()) for v in h.values())
    return loss + mu * pen, loss


def relax(w: np.ndarray, lc: LayerCodes) -> tuple[np.ndarray, np.ndarray]:
    """Base codes and relaxed offsets h in [0, 1]: base and base + 1 both lie inside the grid, and base + h is the
    float weight in grid units (or the nearest grid end for weights outside it)."""
    t = w / lc.scale[:, None]
    base = np.clip(np.floor(t), lc.lo, lc.hi - 1)
    return base, np.clip(t - base, 0.0, 1.0)


def _inv(m: np.ndarray, damp: float) -> np.ndarray:
    n = len(m)
    return np.linalg.inv(m + damp * np.trace(m) / n * np.eye(n))


def knwq(qnet: nn.Module, fnet_codes: dict[str, LayerCodes], weights: dict[str, np.ndarray], prob: Problem,
         rounds: int = 150, mu0: float = 1e-3, grow: float = 1.08, refresh: int = 5, damp: float = 1e-3,
         c0: float = 1.0, polish: int = 2, kind: str = "expand", seed: int = 0) -> tuple[dict[str, LayerCodes], Log]:
    """`fnet_codes` gives scales and grid; `weights` the float weights (rows x cols) of each layer."""
    mods = {k: m for k, m in layers(qnet).items() if k in fnet_codes}
    floor, lo_h, hi_h, h = {}, {}, {}, {}
    for k, lc in fnet_codes.items():
        floor[k], h[k] = relax(weights[k], lc)
        lo_h[k], hi_h[k] = np.zeros_like(h[k]), np.ones_like(h[k])
    load_into(qnet, _weights(fnet_codes, floor, h))
    log, c, t0 = Log(), c0, time.time()
    m = curvature.measure(qnet, mods, prob.inputs, prob.targets, curvature=True, seed=seed, kind=kind)
    penalty0 = max(sum(float((v * (1 - v)).sum()) for v in h.values()), 1e-12)
    load_into(qnet, {k: lc.with_codes(np.clip(np.rint(weights[k] / lc.scale[:, None]), lc.lo, lc.hi))
                     for k, lc in fnet_codes.items()})
    loss_nearest = curvature.output_loss(qnet, prob.inputs, prob.targets)
    load_into(qnet, _weights(fnet_codes, floor, h))
    mu = mu0 * loss_nearest / penalty0  # at the start the penalty is mu0 times the loss of nearest rounding
    inv = {k: (_inv(m.g[k], damp), _inv(m.h[k], damp)) for k in mods}
    loss = m.loss
    for r in range(rounds):
        if r and r % refresh == 0:
            m = curvature.measure(qnet, mods, prob.inputs, prob.targets, curvature=True, seed=seed + r, kind=kind)
            inv = {k: (_inv(m.g[k], damp), _inv(m.h[k], damp)) for k in mods}
        elif r:
            m = curvature.measure(qnet, mods, prob.inputs, prob.targets, curvature=False)
        base, _ = _objective(qnet, prob, mu, h)
        for _ in range(6):
            cand = {}
            for k, lc in fnet_codes.items():
                s = lc.scale[:, None]
                ghat = m.grad[k] + mu * (1 - 2 * h[k]) / s
                gi, hi = inv[k]
                e = -(gi @ ghat @ hi) / (2 * c)
                cand[k] = np.clip(h[k] + e / s, lo_h[k], hi_h[k])
            load_into(qnet, _weights(fnet_codes, floor, cand))
            new, loss = _objective(qnet, prob, mu, cand)
            if new < base:
                h, c = cand, max(c / 2, 1e-4)
                break
            load_into(qnet, _weights(fnet_codes, floor, h))
            c *= 4
        frac = float(np.mean(np.concatenate([np.minimum(v, 1 - v).ravel() for v in h.values()]) < 0.01))
        if r % 5 == 0 or frac > 0.999:
            log.add(round=r, mu=mu, c=c, objective=base, loss=loss, settled=frac, sec=time.time() - t0)
        if frac > 0.999:
            break
        mu *= grow
    codes = {k: lc.with_codes(np.clip(floor[k] + np.rint(h[k]), lc.lo, lc.hi)) for k, lc in fnet_codes.items()}
    load_into(qnet, codes)
    if polish:
        codes, _ = kgn_seq(qnet, codes, prob, sweeps=polish, kind=kind, seed=seed)
    return codes, log
