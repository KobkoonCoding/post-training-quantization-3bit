"""KGN rounding: damped Kronecker Gauss-Newton steps on the integer weight codes.

Each step measures the true output loss, its gradient for every layer and the Kronecker factors at the current
quantized weights, then lowers the quadratic model of a layer (or of every layer at once) by integer coordinate
moves (descent.py). A step is kept only if the measured loss on the fitting images goes down and the loss on the
held-back check images (part of the calibration set) does not go up; otherwise it is undone and the damping
factor c of that layer is raised. c follows the Levenberg-Marquardt rule on the ratio of actual to predicted decrease.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from . import curvature, descent
from .quant import LayerCodes, layers, load_into

Batches = list[torch.Tensor]


@dataclass
class Log:
    rows: list[dict] = field(default_factory=list)

    def add(self, **kw) -> None:
        self.rows.append(kw)
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in kw.items()), flush=True)


@dataclass(frozen=True)
class Problem:
    inputs: Batches
    targets: Batches
    check_inputs: Batches
    check_targets: Batches
    bounds: dict[str, tuple[np.ndarray, np.ndarray]] | None = None  # per-weight code limits, else the grid

    def limits(self, k: str, lc: LayerCodes):
        return self.bounds[k] if self.bounds else (lc.lo, lc.hi)

    def check(self, net: nn.Module) -> float:
        return curvature.output_loss(net, self.check_inputs, self.check_targets) if self.check_inputs else 0.0


def _damp(c: float, rho: float) -> float:
    return max(c / 2, 1e-3) if rho > 0.75 else (c * 2 if rho < 0.25 else c)


def kgn(qnet: nn.Module, state: dict[str, LayerCodes], prob: Problem, rounds: int = 30, c0: float = 1.0,
        tries: int = 6, sweeps: int = 30, seed: int = 0, kind: str = "expand",
        trace: list | None = None) -> tuple[dict[str, LayerCodes], Log]:
    """All layers step together. `qnet` holds the weights of `state` on its device and is changed in place."""
    mods = {k: m for k, m in layers(qnet).items() if k in state}
    log, c, t0 = Log(), c0, time.time()
    held = prob.check(qnet)
    for r in range(rounds):
        m = curvature.measure(qnet, mods, prob.inputs, prob.targets, curvature=True, seed=seed + r, kind=kind)
        accepted = False
        for _ in range(tries):
            cand, pred, moves = {}, 0.0, 0
            for k, lc in state.items():
                lo, hi = prob.limits(k, lc)
                z, mv = descent.solve(lc.codes, lc.scale, m.grad[k], m.g[k], m.h[k], c, lo, hi, sweeps)
                e = (z - lc.codes) * lc.scale[:, None]
                pred -= descent.model_value(e, m.grad[k], m.g[k], m.h[k])
                cand[k], moves = lc.with_codes(z), moves + mv
            if moves == 0:
                break
            load_into(qnet, cand)
            new = curvature.output_loss(qnet, prob.inputs, prob.targets)
            new_held = prob.check(qnet)
            rho = (m.loss - new) / max(pred, 1e-30)
            log.add(round=r, c=c, moves=moves, loss=m.loss, new=new, check=new_held, rho=rho, sec=time.time() - t0)
            if new < m.loss and new_held <= held:
                state, held, accepted = cand, new_held, True
                if trace is not None:
                    trace.append((new, held))
                c = _damp(c, rho)
                break
            load_into(qnet, state)
            c *= 4
        if not accepted:
            break
    return state, log


def kgn_seq(qnet: nn.Module, state: dict[str, LayerCodes], prob: Problem, sweeps: int = 4, c0: float = 1.0,
            tries: int = 4, inner: int = 30, seed: int = 0, kind: str = "expand",
            trace: list | None = None) -> tuple[dict[str, LayerCodes], Log]:
    """Layer by layer (block Gauss-Seidel). The Kronecker factors are measured once per sweep; the gradient is
    measured again after every accepted layer step, so each layer sees the changes already made to the others.
    Every layer has its own damping factor."""
    mods = {k: m for k, m in layers(qnet).items() if k in state}
    log, t0 = Log(), time.time()
    c = {k: c0 for k in state}
    held = prob.check(qnet)
    for s in range(sweeps):
        curv = curvature.measure(qnet, mods, prob.inputs, prob.targets, curvature=True, seed=seed + s, kind=kind)
        cur, start, moved = curv, curv.loss, 0
        for k in state:
            lc = state[k]
            lo, hi = prob.limits(k, lc)
            for _ in range(tries):
                z, mv = descent.solve(lc.codes, lc.scale, cur.grad[k], curv.g[k], curv.h[k], c[k], lo, hi, inner)
                if mv == 0:
                    break
                e = (z - lc.codes) * lc.scale[:, None]
                pred = -descent.model_value(e, cur.grad[k], curv.g[k], curv.h[k])
                load_into(qnet, {k: lc.with_codes(z)})
                new = curvature.measure(qnet, mods, prob.inputs, prob.targets, curvature=False)
                new_held = prob.check(qnet) if new.loss < cur.loss else held
                rho = (cur.loss - new.loss) / max(pred, 1e-30)
                if new.loss < cur.loss and new_held <= held:
                    state = {**state, k: lc.with_codes(z)}
                    cur, held, moved = new, new_held, moved + mv
                    if trace is not None:  # every accepted state: fitting loss and held-back loss
                        trace.append((cur.loss, held))
                    c[k] = _damp(c[k], rho)
                    break
                load_into(qnet, {k: lc})
                c[k] *= 4
        log.add(sweep=s, loss=start, new=cur.loss, check=held, moves=moved,
                c_median=float(np.median(list(c.values()))), sec=time.time() - t0)
        if moved == 0:
            break
    return state, log
