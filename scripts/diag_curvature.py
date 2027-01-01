"""How well does each Kronecker factorization predict the exact Gauss-Newton term, layer by layer?

For a random sparse change E of the integer codes of one layer (1% of codes moved by one level), compare
exact ||J E||^2 / N (by a forward-mode product) with tr(G E H E') for K-FAC-expand and K-FAC-reduce."""
import sys
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call, jvp

from kround import resnet8, taesd
from kround.curvature import measure
from kround.gptq import gptq
from kround.quant import apply, flat_weight, layers, nearest

net_name, bits = sys.argv[1], int(sys.argv[2])
dev = "xpu" if net_name != "resnet8" and torch.xpu.is_available() else "cpu"
if net_name == "resnet8":
    fnet = resnet8.load(Path("models/pretrainedResnet.h5"))
    x, _ = resnet8.cifar(Path("data/cifar/cifar-10-batches-bin"), "train")
    inputs = list(x[np.random.default_rng(0).permutation(45000)[:512]].split(128))
else:
    enc, fnet = taesd.load(net_name, Path("models"))
    pool = np.load("data/imagenette_train_128.npy", mmap_mode="r")
    pix = torch.from_numpy(np.asarray(pool[:64])).permute(0, 3, 1, 2).float() / 255
    with torch.no_grad():
        inputs = list(enc(pix).split(8))
    fnet = fnet.to(dev)
    inputs = [b.to(dev) for b in inputs]
with torch.no_grad():
    targets = [fnet(b) for b in inputs]
n = sum(len(b) for b in inputs)
state = {k: nearest(flat_weight(m), bits) for k, m in layers(fnet).items()}
hf = measure(fnet, layers(fnet), inputs, targets).h
state = {k: lc.with_codes(gptq(flat_weight(layers(fnet)[k]), lc.scale, hf[k], lc.lo, lc.hi)) for k, lc in state.items()}
qnet = apply(fnet, state)
mods = layers(qnet)
ex = measure(qnet, mods, inputs, targets, kind="expand")
re = measure(qnet, mods, inputs, targets, kind="reduce")
params = dict(qnet.named_parameters())
rng = np.random.default_rng(1)
print(f"{'layer':16s} {'exactGN':>10s} {'expand':>10s} {'reduce':>10s} {'grad':>10s} {'actual':>10s}")
for k, lc in state.items():
    move = np.where(rng.random(lc.codes.shape) < 0.01, rng.choice([-1.0, 1.0], lc.codes.shape), 0.0)
    z = np.clip(lc.codes + move, lc.lo, lc.hi)
    e = (z - lc.codes) * lc.scale[:, None]
    et = torch.from_numpy(e).float().reshape(mods[k].weight.shape).to(dev)
    exact = 0.0
    for b in inputs:
        f = lambda w: functional_call(qnet, {**params, f"{k}.weight": w}, (b,))  # noqa: E731
        _, tangent = jvp(f, (params[f"{k}.weight"].detach(),), (et,))
        exact += float((tangent ** 2).sum()) / n
    quad = lambda m: float(((m.g[k] @ e @ m.h[k]) * e).sum())  # noqa: E731
    lin = float((ex.grad[k] * e).sum())
    with torch.no_grad():
        w0 = mods[k].weight.clone()
        mods[k].weight += et
        actual = sum(float(((qnet(b) - t) ** 2).sum()) for b, t in zip(inputs, targets)) / n - ex.loss
        mods[k].weight.copy_(w0)
    print(f"{k:16s} {exact:10.4g} {quad(ex):10.4g} {quad(re):10.4g} {lin:10.4g} {actual:10.4g}", flush=True)
