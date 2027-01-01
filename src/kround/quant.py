"""Quantized weights of a network: per-output-channel scales and integer codes for each conv or linear layer."""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

Layer = nn.Conv2d | nn.Linear


def layers(net: nn.Module) -> dict[str, Layer]:
    return {n: m for n, m in net.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))}


def flat_weight(layer: Layer) -> np.ndarray:
    return layer.weight.detach().flatten(1).double().cpu().numpy()


@dataclass(frozen=True)
class LayerCodes:
    scale: np.ndarray  # (rows,)
    codes: np.ndarray  # (rows, cols), integers stored as float64
    bits: int

    @property
    def lo(self) -> int:
        return -(2 ** (self.bits - 1))

    @property
    def hi(self) -> int:
        return 2 ** (self.bits - 1) - 1

    def weight(self) -> np.ndarray:
        return self.codes * self.scale[:, None]

    def with_codes(self, codes: np.ndarray) -> "LayerCodes":
        return LayerCodes(self.scale, codes, self.bits)


def mse_scale(w: np.ndarray, bits: int, steps: int = 200) -> np.ndarray:
    """Per-row scale minimizing the squared error of nearest rounding, by grid search over the clipping ratio."""
    top = 2 ** (bits - 1)
    peak = np.maximum(np.abs(w).max(1), 1e-12)
    best, err = peak / top, np.full(len(w), np.inf)
    for r in np.linspace(0.2, 1.2, steps):
        s = peak * r / (top - 0.5)
        e = ((np.clip(np.rint(w / s[:, None]), -top, top - 1) * s[:, None] - w) ** 2).sum(1)
        best, err = np.where(e < err, s, best), np.minimum(e, err)
    return best.astype(np.float32).astype(np.float64)  # exactly representable in a float32 file


def nearest(w: np.ndarray, bits: int, scale: np.ndarray | None = None) -> LayerCodes:
    scale = mse_scale(w, bits) if scale is None else scale
    top = 2 ** (bits - 1)
    return LayerCodes(scale, np.clip(np.rint(w / scale[:, None]), -top, top - 1), bits)


def apply(net: nn.Module, state: dict[str, LayerCodes]) -> nn.Module:
    """A copy of `net` whose quantized layers hold scale * codes. Layers not in `state` stay as they are."""
    out = copy.deepcopy(net)
    mods = layers(out)
    with torch.no_grad():
        for name, lc in state.items():
            w = mods[name].weight
            w.copy_(torch.from_numpy(lc.weight()).reshape(w.shape).to(w.dtype))
    return out


def load_into(net: nn.Module, state: dict[str, LayerCodes]) -> None:
    mods = layers(net)
    with torch.no_grad():
        for name, lc in state.items():
            w = mods[name].weight
            w.copy_(torch.from_numpy(lc.weight()).reshape(w.shape).to(w.device, w.dtype))
