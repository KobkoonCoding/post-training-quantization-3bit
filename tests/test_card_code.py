"""The five lines on the card (docs/images/card.png) do what kgn_seq does in one pass without the held-back check."""
import copy

import numpy as np
import torch
from torch import nn

from kround import curvature as kc
from kround import descent
from kround.kgn import Problem, kgn_seq
from kround.quant import apply, flat_weight, layers, load_into, nearest


def _setup():
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 8, 3, padding=1), nn.ReLU(),
                        nn.Conv2d(8, 3, 3, padding=1)).double().eval().requires_grad_(False)
    inputs = [torch.randn(4, 3, 8, 8, dtype=torch.float64) for _ in range(2)]
    with torch.no_grad():
        targets = [net(x) for x in inputs]
    state = {k: nearest(flat_weight(m), 3) for k, m in layers(net).items()}
    return net, inputs, targets, state


def test_card_lines_match_kgn_seq():
    net, inputs, targets, state = _setup()
    c = 1.0

    # the card, with its helpers spelled out
    qnet = apply(net, state)
    mods = layers(qnet)
    Z = {k: lc.codes for k, lc in state.items()}
    s = {k: lc.scale for k, lc in state.items()}

    def curvature(net, inputs):
        m = kc.measure(net, mods, inputs, targets, curvature=True, seed=0)
        return m.g, m.h

    def slope(net, inputs):
        return kc.measure(net, mods, inputs, targets, curvature=False).grad

    def solve(z, s, g, G, H, c):
        return descent.solve(z, s, g, G, H, c, -4, 3, 30)[0]

    def damage(codes, k=None):
        trial = {**Z, k: codes} if k else Z
        load_into(qnet, {j: state[j].with_codes(z) for j, z in trial.items()})
        loss = kc.output_loss(qnet, inputs, targets)
        load_into(qnet, {j: state[j].with_codes(z) for j, z in Z.items()})
        return loss

    G, H = curvature(qnet, inputs)
    for k in mods:
        g = slope(qnet, inputs)[k]
        Z_new = solve(Z[k], s[k], g, G[k], H[k], c)
        if damage(Z_new, k) < damage(Z[k], k):
            Z[k] = Z_new
            load_into(qnet, {k: state[k].with_codes(Z_new)})

    # the project's function
    reference, _ = kgn_seq(apply(net, state), copy.deepcopy(state), Problem(inputs, targets, [], []),
                           sweeps=1, c0=c, tries=1, inner=30)
    moved = sum(int((Z[k] != state[k].codes).sum()) for k in Z)
    assert moved > 0
    for k in Z:
        np.testing.assert_array_equal(Z[k], reference[k].codes)
