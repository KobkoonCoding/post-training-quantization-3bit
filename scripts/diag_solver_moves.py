"""Does the solver exploit errors of the Kronecker model? (Why expand beats reduce on ResNet-8.)

At the GPTQ start, for each layer and each factorization, take the integer step the solver proposes (damping 1) and
compare the model's quadratic term tr(G E H E') with the exact Gauss-Newton term ||J E||^2 / N. A random sparse step
is shown for reference. Ratio exact/model >> 1 means the model was blind to the chosen direction."""
import sys
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call, jvp

from kround import descent, resnet8
from kround.curvature import measure
from kround.methods import calib_data, gptq_seq
from kround.quant import apply, flat_weight, layers, nearest

bits = int(sys.argv[1]) if len(sys.argv) > 1 else 3
torch.set_num_threads(4)
fnet = resnet8.load(Path("models/pretrainedResnet.h5"))
x, _ = resnet8.cifar(Path("data/cifar/cifar-10-batches-bin"), "train")
data = calib_data(fnet, list(x[np.random.default_rng(0).permutation(45000)[:512]].split(128)))
n = sum(len(b) for b in data.inputs)
state = gptq_seq(fnet, {k: nearest(flat_weight(m), bits) for k, m in layers(fnet).items()}, data)
qnet = apply(fnet, state)
mods = layers(qnet)
params = dict(qnet.named_parameters())
fit = {kind: measure(qnet, mods, data.inputs, data.targets, kind=kind) for kind in ("expand", "reduce")}


def exact(k: str, e: np.ndarray) -> float:
    et = torch.from_numpy(e).float().reshape(mods[k].weight.shape)
    total = 0.0
    for b in data.inputs:
        f = lambda w: functional_call(qnet, {**params, f"{k}.weight": w}, (b,))  # noqa: E731
        total += float((jvp(f, (params[f"{k}.weight"].detach(),), (et,))[1] ** 2).sum()) / n
    return total


rng = np.random.default_rng(1)
print(f"{'layer':12s} {'kind':7s} {'moves':>6s} {'model':>9s} {'exact':>9s} {'exact/model':>11s} {'random':>8s}")
for k, lc in state.items():
    rand = np.where(rng.random(lc.codes.shape) < 0.01, rng.choice([-1.0, 1.0], lc.codes.shape), 0.0) * lc.scale[:, None]
    for kind, m in fit.items():
        z, mv = descent.solve(lc.codes, lc.scale, m.grad[k], m.g[k], m.h[k], 1.0, lc.lo, lc.hi, 30)
        e = (z - lc.codes) * lc.scale[:, None]
        model = float(((m.g[k] @ e @ m.h[k]) * e).sum())
        r_model = float(((m.g[k] @ rand @ m.h[k]) * rand).sum())
        ratio = exact(k, e) / max(model, 1e-30)
        print(f"{k:12s} {kind:7s} {mv:6d} {model:9.3g} {exact(k, e):9.3g} {ratio:11.3g} {exact(k, rand) / r_model:8.3g}",
              flush=True)
