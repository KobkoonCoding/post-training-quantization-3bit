"""Every rounding method behind one signature: method(fnet, state, data, **options) -> new state.

`fnet` is the float network on its device, `state` the nearest-rounding codes with the shared scales, `data` the
calibration inputs (list of batches) and the float outputs for them.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import curvature, descent, softround
from .gptq import gptq
from .kgn import Problem, kgn, kgn_seq
from .quant import LayerCodes, apply, flat_weight, layers, load_into


@dataclass(frozen=True)
class Data:
    inputs: list[torch.Tensor]
    targets: list[torch.Tensor]


def calib_data(fnet: nn.Module, inputs: list[torch.Tensor]) -> Data:
    with torch.no_grad():
        return Data(inputs, [fnet(x) for x in inputs])


def rtn(fnet, state, data, **_) -> dict[str, LayerCodes]:
    return state


def gptq_seq(fnet, state, data, damp: float = 0.01, **_) -> dict[str, LayerCodes]:
    """GPTQ layer after layer, each layer's input moment measured with all earlier layers already quantized."""
    out: dict[str, LayerCodes] = {}
    qnet = copy.deepcopy(fnet)
    mods = layers(qnet)
    for k, lc in state.items():
        h = curvature.input_moments(qnet, {k: mods[k]}, data.inputs)[k]
        out[k] = lc.with_codes(gptq(flat_weight(layers(fnet)[k]), lc.scale, h, lc.lo, lc.hi, damp))
        load_into(qnet, {k: out[k]})
    return out


def kron_oneshot(fnet, state, data, sweeps: int = 50, kind: str = "expand", init: str = "rtn", **_) -> dict[str, LayerCodes]:
    """The YAQA objective tr(G E H E') with G, H at the float network and no first-order term, solved once by
    the same integer coordinate descent as KGN, starting from nearest rounding (init "rtn") or from GPTQ."""
    if init == "gptq":
        state = gptq_seq(fnet, state, data)
    probe = copy.deepcopy(fnet)
    m = curvature.measure(probe, layers(probe), data.inputs, data.targets, kind=kind)
    out = {}
    for k, lc in state.items():
        w = flat_weight(layers(fnet)[k])
        grad = 2 * m.g[k] @ (lc.weight() - w) @ m.h[k]  # gradient of tr(G E H E') at E = W_q - W
        z, _ = descent.solve(lc.codes, lc.scale, grad, m.g[k], m.h[k], 1.0, lc.lo, lc.hi, sweeps)
        out[k] = lc.with_codes(z)
    return out


def codes_from(path: str | Path, state: dict[str, LayerCodes]) -> dict[str, LayerCodes]:
    """Codes saved by an earlier run (results/.../seedN.npz), on the same scales."""
    saved = np.load(path)
    return {k: lc.with_codes(saved[f"codes/{k}"].astype(np.float64)) for k, lc in state.items()}


def start_codes(fnet, state, data, init: str, kind: str = "expand") -> dict[str, LayerCodes]:
    if init == "rtn":
        return state
    if init == "gptq":
        return gptq_seq(fnet, state, data)
    if init == "kron":
        return kron_oneshot(fnet, state, data, kind=kind)
    return codes_from(init, state)


def split(data: Data, every: int = 8) -> tuple[Data, Data]:
    """The last 1/`every` of the calibration batches is held back as the acceptance check of KGN."""
    n = max(1, len(data.inputs) // every)
    return Data(data.inputs[:-n], data.targets[:-n]), Data(data.inputs[-n:], data.targets[-n:])


def updown_bounds(fnet, state) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Control: each code may only be the float weight rounded down or up, as in AdaRound."""
    out = {}
    for k, lc in state.items():
        f = np.floor(flat_weight(layers(fnet)[k]) / lc.scale[:, None])
        out[k] = (np.clip(f, lc.lo, lc.hi), np.clip(f + 1, lc.lo, lc.hi))
    return out


def problem(fnet, state, data, updown: bool, holdout: bool) -> Problem:
    fit, held = split(data) if holdout else (data, Data([], []))
    return Problem(fit.inputs, fit.targets, held.inputs, held.targets,
                   updown_bounds(fnet, state) if updown else None)


def _clip_to(bounds, start: dict[str, LayerCodes]) -> dict[str, LayerCodes]:
    if bounds is None:
        return start
    return {k: lc.with_codes(np.clip(lc.codes, *bounds[k])) for k, lc in start.items()}


def kgn_method(fnet, state, data, rounds: int = 30, init: str = "gptq", kind: str = "expand", seed: int = 0,
               updown: bool = False, holdout: bool = True, **_) -> dict[str, LayerCodes]:
    """Joint KGN: all layers step together."""
    prob = problem(fnet, state, data, updown, holdout)
    start = _clip_to(prob.bounds, start_codes(fnet, state, data, init, kind))
    out, _ = kgn(apply(fnet, start), start, prob, rounds=rounds, kind=kind, seed=seed)
    return out


def kgn_seq_method(fnet, state, data, rounds: int = 4, init: str = "gptq", kind: str = "expand", seed: int = 0,
                   updown: bool = False, holdout: bool = True, **_) -> dict[str, LayerCodes]:
    """Layer-by-layer KGN; `rounds` is the number of sweeps over the layers."""
    prob = problem(fnet, state, data, updown, holdout)
    start = _clip_to(prob.bounds, start_codes(fnet, state, data, init, kind))
    out, _ = kgn_seq(apply(fnet, start), start, prob, sweeps=rounds, kind=kind, seed=seed)
    return out


def pv_step(fnet, state, data, rounds: int = 30, frac: float = 0.01, init: str = "gptq", **_) -> dict[str, LayerCodes]:
    """PV-Tuning-style code step: the true gradient with one scalar step, moving by one level only the fraction
    `frac` of all codes in the network with the largest |gradient| (one cut over every layer, so a step may leave
    whole layers alone), kept only if the loss falls; otherwise the fraction is halved, down to a single code."""
    state = start_codes(fnet, state, data, init)
    qnet = apply(fnet, state)
    mods = layers(qnet)
    total = sum(lc.codes.size for lc in state.values())
    for _ in range(rounds):
        m = curvature.measure(qnet, mods, data.inputs, data.targets, curvature=False)
        g = {k: m.grad[k] * lc.scale[:, None] for k, lc in state.items()}
        flat = np.sort(np.concatenate([np.abs(v).ravel() for v in g.values()]))[::-1]
        count, done = max(1, int(frac * total)), False
        while count >= 1 and not done:
            cut = flat[count - 1]
            cand = {k: lc.with_codes(np.clip(lc.codes - np.where(np.abs(g[k]) >= cut, np.sign(g[k]), 0.0), lc.lo, lc.hi))
                    for k, lc in state.items()}
            load_into(qnet, cand)
            if curvature.output_loss(qnet, data.inputs, data.targets) < m.loss:
                state, done = cand, True
            else:
                load_into(qnet, state)
                count //= 2
        if not done:
            break
    return state


def adaround(fnet, state, data, net_units=None, cfg=None, seed: int = 0, **_) -> dict[str, LayerCodes]:
    return softround.reconstruct(fnet, copy.deepcopy(fnet), state, net_units("layer"), data.inputs,
                                 cfg or softround.Settings(), seed)


def brecq(fnet, state, data, net_units=None, cfg=None, seed: int = 0, **_) -> dict[str, LayerCodes]:
    return softround.reconstruct(fnet, copy.deepcopy(fnet), state, net_units("block"), data.inputs,
                                 cfg or softround.Settings(), seed)


def nwq(fnet, state, data, cfg=None, seed: int = 0, init: str = "float", **_) -> dict[str, LayerCodes]:
    """NWQ rounding. init "float": candidates floor/ceil, as published. Any other init (e.g. "gptq"): candidates
    code-1, code, code+1 around those codes, started near them (a control)."""
    base = None if init == "float" else start_codes(fnet, state, data, init)
    return softround.nwq(fnet, copy.deepcopy(fnet), state, data.inputs, cfg or softround.Settings(lr=0.01), seed,
                         base=base)


METHODS = {"rtn": rtn, "gptq": gptq_seq, "kron1": kron_oneshot, "kgn": kgn_method, "kgnseq": kgn_seq_method,
           "pv": pv_step, "adaround": adaround, "brecq": brecq, "nwq": nwq}


def run(name: str, fnet, state, data, **kw) -> tuple[dict[str, LayerCodes], float]:
    t = time.time()
    out = METHODS[name](fnet, state, data, **kw)
    if next(fnet.parameters()).device.type == "xpu":
        torch.xpu.synchronize()
    return out, time.time() - t


def knwq_method(fnet, state, data, rounds: int = 150, kind: str = "expand", seed: int = 0, holdout: bool = True,
                **_) -> dict[str, LayerCodes]:
    """Extension, development data only: K-FAC continuation on relaxed codes, then a KGN polish (src/kround/knwq.py)."""
    from .knwq import knwq
    prob = problem(fnet, state, data, False, holdout)
    weights = {k: flat_weight(m) for k, m in layers(fnet).items() if k in state}
    out, _ = knwq(copy.deepcopy(fnet), state, weights, prob, rounds=rounds, kind=kind, seed=seed)
    return out


METHODS["knwq"] = knwq_method
