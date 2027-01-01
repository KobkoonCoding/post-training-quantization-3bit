"""Soft-rounding baselines: AdaRound (layer units), BRECQ (block units) and NWQ (whole network).

AdaRound and BRECQ follow the official BRECQ code (github.com/yhhhli/BRECQ, MIT): rectified sigmoid with
zeta = 1.1, gamma = -0.1, alpha initialized so that the soft value equals the fractional part, loss
sum_channels (y_q - y)^2 averaged over the rest plus weight * sum(1 - |2h - 1|^b), b decayed linearly from 20 to 2
after a 20% warm-up without the rounding term, Adam with lr 1e-3, batch 32, 20 000 iterations, inputs from the
partly quantized network and targets from the float network ("asym"), hard rounding (alpha >= 0) at the end.

NWQ (Wang et al., NeurIPS 2022) rounding part: a softmax over {floor, floor + 1} with temperature decayed
linearly from 1 to 0.01, initialized from the inverse distance to each candidate, Adam lr 0.01, loss = squared
error of the output plus the layer-wise activation regularization (sum of squared errors of every layer output),
20 000 iterations, batch 32. Its activation-quantization parts (AMixup) do not apply to weight-only quantization.

Two options that are not in the published methods, for fair tuning and for cost:
- `norm`: the reconstruction loss is divided by its value at nearest rounding and the rounding penalty is a mean
  instead of a sum, so one penalty weight means the same for every unit.
- `crop`: each iteration uses one window per batch of the cached unit inputs, and the loss is taken on the
  window's interior only. A unit's output there depends only on inputs inside the window, so the objective is the
  exact unit error on a random patch. Windows stay inside the picture. Used for large decoder feature maps.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parametrize

from .quant import LayerCodes, layers, load_into

ZETA, GAMMA = 1.1, -0.1


class SoftWeight(nn.Module):
    """weight = scale * clip(base + h, lo, hi); `h` soft during optimization, hard afterwards.

    sigmoid mode (AdaRound/BRECQ): base = floor(w/s), h in [0, 1]. softmax mode (NWQ): base + sum_i p_i offset_i
    over candidate offsets; published NWQ uses base = floor(w/s), offsets (0, 1)."""

    def __init__(self, lc: LayerCodes, w: torch.Tensor, mode: str, base: np.ndarray | None = None,
                 spread: float = 0.05) -> None:
        super().__init__()
        s = torch.as_tensor(lc.scale, dtype=w.dtype, device=w.device).view(-1, *[1] * (w.dim() - 1))
        self.register_buffer("s", s)
        self.lo, self.hi, self.mode, self.soft, self.tau, self.nearest = lc.lo, lc.hi, mode, True, 1.0, False
        self.register_buffer("rnd", torch.round(w / s))
        if base is None:
            self.register_buffer("base", torch.floor(w / s))
            rest = (w / s - self.base).clamp(1e-6, 1 - 1e-6)
            offsets = [0.0, 1.0]
        else:
            self.register_buffer("base", torch.as_tensor(base, dtype=w.dtype, device=w.device).reshape(w.shape))
            offsets = [-1.0, 0.0, 1.0]
        self.register_buffer("offsets", torch.tensor(offsets, dtype=w.dtype, device=w.device))
        if mode == "sigmoid":
            self.alpha = nn.Parameter(-torch.log((ZETA - GAMMA) / (rest - GAMMA) - 1))
        elif base is None:  # NWQ init: log of normalized inverse distances to the two candidates
            inv = torch.stack([1 / rest, 1 / (1 - rest)])
            self.alpha = nn.Parameter(torch.log(inv / inv.sum(0)))
        else:  # started at the given codes
            p = torch.tensor([spread, 1 - 2 * spread, spread], dtype=w.dtype, device=w.device)
            self.alpha = nn.Parameter(torch.log(p).view(3, *[1] * w.dim()).expand(3, *w.shape).clone())

    def h(self) -> torch.Tensor:
        if self.mode == "sigmoid":
            return torch.clamp(torch.sigmoid(self.alpha) * (ZETA - GAMMA) + GAMMA, 0, 1)
        p = torch.softmax(self.alpha / self.tau, 0)
        return (p * self.offsets.view(-1, *[1] * (p.dim() - 1))).sum(0)

    def hard(self) -> torch.Tensor:
        if self.mode == "sigmoid":
            return (self.alpha >= 0).to(self.base.dtype)
        return self.offsets[self.alpha.argmax(0)]

    def forward(self, _: torch.Tensor) -> torch.Tensor:
        if self.nearest:
            return self.s * torch.clamp(self.rnd, self.lo, self.hi)
        up = self.h() if self.soft else self.hard()
        return self.s * torch.clamp(self.base + up, self.lo, self.hi)

    def codes(self) -> np.ndarray:
        return torch.clamp(self.base + self.hard(), self.lo, self.hi).flatten(1).double().cpu().numpy()


@dataclass(frozen=True)
class Unit:
    """A piece of the network: the layers it owns, the module whose input feeds it, how to run it, and how far
    (in pixels) an output depends on its input (for crops; units do not change the resolution)."""

    layers: tuple[str, ...]
    entry: str
    call: Callable[[nn.Module, torch.Tensor], torch.Tensor]
    radius: int = 0


@dataclass
class Settings:
    iters: int = 20000
    batch: int = 32
    lr: float = 1e-3
    weight: float = 0.01
    b_start: float = 20.0
    b_end: float = 2.0
    warmup: float = 0.2
    tau_start: float = 1.0
    tau_end: float = 0.01
    norm: bool = False
    crop: int = 0
    ar: bool = True
    checkpoint: str = ""     # file to save progress to and resume from
    max_minutes: float = 0.0  # stop (after saving) once a job has run this long; 0 = no limit


class Partial(Exception):
    """Raised after saving a checkpoint when the time limit is reached; run the same command again to resume."""


def _save(cfg: Settings, payload: dict) -> None:
    path = Path(cfg.checkpoint)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)


def _load(cfg: Settings) -> dict | None:
    if cfg.checkpoint and Path(cfg.checkpoint).exists():
        return torch.load(cfg.checkpoint, map_location="cpu", weights_only=True)
    return None


def _out_of_time(cfg: Settings, t_start: float) -> bool:
    return bool(cfg.checkpoint and cfg.max_minutes and time.time() - t_start > cfg.max_minutes * 60)


class _Stop(Exception):
    pass


def _capture(net: nn.Module, entry: str, call, inputs: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Input of `entry` and output of the unit, for every calibration batch. The forward pass stops at `entry`."""
    module = net.get_submodule(entry)
    got: list[torch.Tensor] = []

    def hook(_, args):
        got.append(args[0].detach())
        raise _Stop

    handle = module.register_forward_pre_hook(hook)
    try:
        with torch.no_grad():
            for x in inputs:
                try:
                    net(x)
                except _Stop:
                    pass
    finally:
        handle.remove()
    xs = torch.cat(got)
    with torch.no_grad():
        ys = torch.cat([call(net, b) for b in xs.split(16)])
    return xs, ys


def _rec_loss(pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    return (pred - tgt).pow(2).sum(1).mean()


def _attach(net: nn.Module, state: dict[str, LayerCodes], names, mode: str, base=None) -> dict[str, SoftWeight]:
    mods = layers(net)
    soft = {}
    for k in names:
        sw = SoftWeight(state[k], mods[k].weight.detach(), mode, None if base is None else base[k].codes)
        parametrize.register_parametrization(mods[k], "weight", sw, unsafe=True)
        soft[k] = sw
    return soft


def _detach(net: nn.Module, soft: dict[str, SoftWeight], state: dict[str, LayerCodes]) -> dict[str, LayerCodes]:
    mods = layers(net)
    out = dict(state)
    for k, sw in soft.items():
        sw.soft, sw.nearest = False, False
        out[k] = state[k].with_codes(sw.codes())
        with torch.no_grad():
            hard = sw(None)
        parametrize.remove_parametrizations(mods[k], "weight", leave_parametrized=False)
        with torch.no_grad():
            mods[k].weight.copy_(hard)
    return out


class Sampler:
    """Random batches (and windows, if `crop`) of the cached unit inputs and outputs."""

    def __init__(self, xs: torch.Tensor, ys: torch.Tensor, cfg: Settings, radius: int, gen: torch.Generator):
        self.xs, self.ys, self.cfg, self.r, self.gen = xs, ys, cfg, radius, gen
        self.crop = cfg.crop if cfg.crop and xs.dim() == 4 and xs.shape[-1] > cfg.crop + 2 * radius else 0

    def __call__(self) -> tuple[torch.Tensor, torch.Tensor, slice]:
        idx = torch.randperm(len(self.xs), generator=self.gen)[: self.cfg.batch].to(self.xs.device)
        if not self.crop:
            return self.xs[idx], self.ys[idx], slice(None)
        r, c = self.r, self.crop
        hi = self.xs.shape[-1] - c - 2 * r
        i, j = (int(v) for v in torch.randint(0, hi + 1, (2,), generator=self.gen))
        x = self.xs[idx, :, i:i + c + 2 * r, j:j + c + 2 * r]
        y = self.ys[idx, :, i + r:i + r + c, j + r:j + r + c]
        return x, y, slice(r, r + c)


def _unit_loss(u: Unit, qnet, x, y, inner: slice) -> torch.Tensor:
    out = u.call(qnet, x)
    if inner != slice(None):
        out = out[..., inner, inner]
    return _rec_loss(out, y)


def reconstruct(fnet: nn.Module, qnet: nn.Module, state: dict[str, LayerCodes], units: list[Unit],
                inputs: list[torch.Tensor], cfg: Settings, seed: int = 0, log=print) -> dict[str, LayerCodes]:
    """AdaRound / BRECQ: units in order. `qnet` starts as a float copy; finished units hold hard-rounded weights."""
    gen = torch.Generator().manual_seed(seed)
    t0 = time.time()
    ck = _load(cfg)
    first, resume = 0, None
    if ck is not None:  # finished units keep their codes; the current one continues where it stopped
        state = {**state, **{k: state[k].with_codes(v.double().numpy()) for k, v in ck["done"].items()}}
        load_into(qnet, {k: state[k] for k in ck["done"]})
        first, resume = ck["unit"], ck
        gen.set_state(ck["gen"])
        log(f"resumed at unit {first} iteration {ck['it']}")
    for ui, u in enumerate(units):
        if ui < first:
            continue
        t1 = time.time()
        xs, _ = _capture(qnet, u.entry, u.call, inputs)
        _, ys = _capture(fnet, u.entry, u.call, inputs)
        sample = Sampler(xs, ys, cfg, u.radius, gen)
        soft = _attach(qnet, state, u.layers, "sigmoid")
        count = sum(sw.alpha.numel() for sw in soft.values())
        scale = 1.0
        if resume is not None:
            scale = resume["scale"]
        elif cfg.norm:
            for sw in soft.values():
                sw.nearest = True
            with torch.no_grad():
                scale = float(np.mean([_unit_loss(u, qnet, *sample()).item() for _ in range(8)])) or 1.0
            for sw in soft.values():
                sw.nearest = False
        opt = torch.optim.Adam([sw.alpha for sw in soft.values()], lr=cfg.lr)
        it0 = 0
        if resume is not None:
            with torch.no_grad():
                for k, sw in soft.items():
                    sw.alpha.copy_(resume["alpha"][k].to(sw.alpha.device))
            opt.load_state_dict(resume["opt"])
            it0, resume = resume["it"], None
        start = cfg.warmup * cfg.iters
        rec = torch.zeros(())
        t2 = time.time()
        for it in range(it0, cfg.iters):
            if it % 200 == 0 and it > it0 and _out_of_time(cfg, t0):
                done = {k: torch.from_numpy(state[k].codes) for un in units[:ui] for k in un.layers}
                _save(cfg, {"done": done, "unit": ui, "it": it, "gen": gen.get_state(), "scale": scale,
                            "alpha": {k: sw.alpha.detach().cpu() for k, sw in soft.items()}, "opt": opt.state_dict()})
                raise Partial(f"unit {ui} iteration {it}")
            rec = _unit_loss(u, qnet, *sample()) / scale
            loss = rec
            if it >= start:
                b = cfg.b_end + (cfg.b_start - cfg.b_end) * max(0.0, 1 - (it - start) / (cfg.iters - start))
                pen = sum((1 - (2 * sw.h() - 1).abs().pow(b)).sum() for sw in soft.values())
                loss = rec + cfg.weight * (pen / count if cfg.norm else pen)
            opt.zero_grad()
            loss.backward()
            opt.step()
        state = _detach(qnet, soft, state)
        log(f"unit {u.entry} layers {len(u.layers)} rec {float(rec.detach()):.4g} capture {t2 - t1:.1f}s "
            f"iters {time.time() - t2:.1f}s total {time.time() - t0:.0f}s")
    return state


def nwq(fnet: nn.Module, qnet: nn.Module, state: dict[str, LayerCodes], inputs: list[torch.Tensor],
        cfg: Settings, seed: int = 0, log=print, base: dict[str, LayerCodes] | None = None) -> dict[str, LayerCodes]:
    """Network-wise soft rounding (NWQ, weight-only part). `cfg.ar` adds the layer-wise activation
    regularization; `base` starts from given codes with candidates code-1, code, code+1."""
    gen = torch.Generator().manual_seed(seed)
    names = list(state)
    xs = torch.cat(inputs)
    fmods, qmods = layers(fnet), layers(qnet)
    soft = _attach(qnet, state, names, "softmax", base)
    acts: dict[str, dict[str, torch.Tensor]] = {"f": {}, "q": {}}
    hooks = []
    if cfg.ar:
        hooks += [fmods[k].register_forward_hook(lambda _, __, o, k=k: acts["f"].__setitem__(k, o.detach()))
                  for k in names]
        hooks += [qmods[k].register_forward_hook(lambda _, __, o, k=k: acts["q"].__setitem__(k, o)) for k in names]
    opt = torch.optim.Adam([sw.alpha for sw in soft.values()], lr=cfg.lr)
    t0 = time.time()
    it0 = 0
    ck = _load(cfg)
    if ck is not None:
        with torch.no_grad():
            for k, sw in soft.items():
                sw.alpha.copy_(ck["alpha"][k].to(sw.alpha.device))
        opt.load_state_dict(ck["opt"])
        gen.set_state(ck["gen"])
        it0 = ck["it"]
        log(f"resumed at iteration {it0}")
    try:
        for it in range(it0, cfg.iters):
            if it % 200 == 0 and it > it0 and _out_of_time(cfg, t0):
                _save(cfg, {"it": it, "gen": gen.get_state(), "opt": opt.state_dict(),
                            "alpha": {k: sw.alpha.detach().cpu() for k, sw in soft.items()}})
                raise Partial(f"iteration {it}")
            tau = (cfg.tau_end - cfg.tau_start) * it / cfg.iters + cfg.tau_start
            for sw in soft.values():
                sw.tau = tau
            idx = torch.randperm(len(xs), generator=gen)[: cfg.batch].to(xs.device)
            x = xs[idx]
            if cfg.crop and x.dim() == 4 and x.shape[-1] > cfg.crop:  # latent window: a smaller picture
                i, j = (int(v) for v in torch.randint(0, x.shape[-1] - cfg.crop + 1, (2,), generator=gen))
                x = x[..., i:i + cfg.crop, j:j + cfg.crop]
            with torch.no_grad():
                yf = fnet(x)
            loss = _rec_loss(qnet(x), yf)
            if cfg.ar:
                loss = loss + sum(_rec_loss(acts["q"][k], acts["f"][k]) for k in names)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if it % 2000 == 0:
                log(f"nwq it {it} loss {float(loss.detach()):.4g} tau {tau:.3f} sec {time.time() - t0:.0f}")
    finally:
        for hd in hooks:
            hd.remove()
    return _detach(qnet, soft, state)
