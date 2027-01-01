"""One pass over the calibration set: output loss, its gradient for each layer weight, and Kronecker factors.

Loss: L = (1/N) sum_n ||f_q(x_n) - f(x_n)||^2, the squared error of the quantized network output against the
float output. The Gauss-Newton matrix of L for one layer weight is approximated by 2 (G kron H) as in K-FAC for
convolutions (Grosse and Martens, 2016): H is the second moment of the layer input over samples and positions, G
is (1/N) sum over samples and positions of u u', u = J'v the back-propagated random probe v ~ N(0, I) of the
output. Then L(W + E) ~ L + <g, E> + tr(G E H E').
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .quant import Layer


def input_rows(layer: Layer, x: torch.Tensor) -> torch.Tensor:
    if isinstance(layer, nn.Linear):
        return x.reshape(-1, x.shape[-1])
    if layer.groups != 1:
        raise NotImplementedError("grouped convolution")
    return F.unfold(x, layer.kernel_size, layer.dilation, layer.padding, layer.stride).transpose(1, 2).flatten(0, 1)


def output_rows(y: torch.Tensor) -> torch.Tensor:
    return y.transpose(0, 1).flatten(1) if y.dim() == 4 else y.T


@dataclass
class Pass:
    loss: float
    grad: dict[str, np.ndarray]
    h: dict[str, np.ndarray]
    g: dict[str, np.ndarray]


def output_loss(net: nn.Module, inputs: list[torch.Tensor], targets: list[torch.Tensor]) -> float:
    n = sum(len(x) for x in inputs)
    with torch.no_grad():
        return float(sum(((net(x) - t) ** 2).sum().item() for x, t in zip(inputs, targets)) / n)


def measure(net: nn.Module, mods: dict[str, Layer], inputs: list[torch.Tensor], targets: list[torch.Tensor],
            curvature: bool = True, seed: int = 0, kind: str = "expand") -> Pass:
    """`net` is the quantized network (weights already scale * codes). Inputs and targets are on its device.

    kind "expand" treats every output position as a separate sample (Grosse and Martens 2016); kind "reduce" sums
    the probe gradients over positions and averages the inputs over positions before the outer products, which is
    exact when the loss acts on spatially pooled outputs (K-FAC-reduce, Eschenhagen et al., NeurIPS 2023)."""
    names = list(mods)
    n = sum(len(x) for x in inputs)
    gen = torch.Generator(device=inputs[0].device).manual_seed(seed)
    taps: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def hook_for(name: str):
        def hook(_, args, out):
            taps[name] = (args[0].detach(), out)
        return hook

    handles = [mods[k].register_forward_hook(hook_for(k)) for k in names]
    params = [mods[k].weight for k in names]
    for p in params:
        p.requires_grad_(True)
    grad = {k: 0.0 for k in names}
    h = {k: 0.0 for k in names}
    g = {k: 0.0 for k in names}
    count = {k: 0 for k in names}
    total = 0.0
    try:
        for x, t in zip(inputs, targets):
            out = net(x)
            loss = ((out - t) ** 2).sum() / n
            total += float(loss.item())
            gw = torch.autograd.grad(loss, params, retain_graph=curvature)
            for k, gr in zip(names, gw):
                grad[k] = grad[k] + gr.flatten(1).float()
            if not curvature:
                continue
            v = torch.randn(out.shape, generator=gen, device=out.device, dtype=out.dtype)
            us = torch.autograd.grad((out * v).sum(), [taps[k][1] for k in names])
            for k, u in zip(names, us):
                q = output_rows(u).float()
                rows = input_rows(mods[k], taps[k][0]).float()
                if kind == "reduce" and u.dim() == 4:
                    q = u.float().sum((2, 3)).T  # (channels, samples): probe gradient summed over positions
                    rows = rows.reshape(len(u), -1, rows.shape[1]).mean(1)  # one mean input row per sample
                g[k] = g[k] + q @ q.T / n
                h[k] = h[k] + rows.T @ rows
                count[k] += len(rows)
            taps.clear()
    finally:
        for hd in handles:
            hd.remove()
        for p in params:
            p.requires_grad_(False)
    to_np = lambda d: {k: v.cpu().numpy() for k, v in d.items()}  # noqa: E731
    if not curvature:
        return Pass(total, to_np(grad), {}, {})
    return Pass(total, to_np(grad), {k: (h[k] / count[k]).cpu().double().numpy() for k in names}, to_np(g))


@torch.no_grad()
def input_moments(net: nn.Module, mods: dict[str, Layer], inputs: list[torch.Tensor]) -> dict[str, np.ndarray]:
    """Second moment of each layer's input over samples and positions (forward passes only)."""
    h = {k: 0.0 for k in mods}
    count = {k: 0 for k in mods}

    def hook_for(name: str):
        def hook(module, args, _):
            rows = input_rows(module, args[0]).float()
            h[name] = h[name] + rows.T @ rows
            count[name] += len(rows)
        return hook

    handles = [m.register_forward_hook(hook_for(k)) for k, m in mods.items()]
    try:
        for x in inputs:
            net(x)
    finally:
        for hd in handles:
            hd.remove()
    return {k: (h[k] / count[k]).cpu().double().numpy() for k in mods}
