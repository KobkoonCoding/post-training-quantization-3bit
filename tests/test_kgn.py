"""The acceptance rule of KGN (THEORY.md section 3), checked on a tiny network: every accepted
state lowers the fitting loss, never raises the held-back loss, and after the run the network holds exactly the codes
of the returned state (a rejected step is undone)."""
import numpy as np
import pytest
import torch
from torch import nn

from kround.curvature import output_loss
from kround.kgn import Problem, kgn, kgn_seq
from kround.quant import apply, flat_weight, layers, nearest


def tiny():
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 8, 3, padding=1), nn.ReLU(),
                        nn.Conv2d(8, 3, 3, padding=1)).eval()
    x = [torch.randn(4, 3, 8, 8) for _ in range(3)] + [3 * torch.rand(4, 3, 8, 8) - 1]  # held-back data differs
    with torch.no_grad():
        y = [net(b) for b in x]
    return net, x, y


@pytest.mark.parametrize("which", ["kgn", "kgn_seq"])
def test_accepted_steps_follow_the_rule(which):
    net, x, y = tiny()
    state = {k: nearest(flat_weight(m), 3) for k, m in layers(net).items()}
    prob = Problem(x[:3], y[:3], x[3:], y[3:])
    q = apply(net, state)
    start, held0 = output_loss(q, prob.inputs, prob.targets), output_loss(q, prob.check_inputs, prob.check_targets)
    trace: list = []
    run = kgn if which == "kgn" else kgn_seq
    out, _ = run(q, state, prob, trace=trace, **({"rounds": 5} if which == "kgn" else {"sweeps": 2}))
    assert trace, "no step was accepted on this problem; the test would be empty"
    losses = [start] + [t[0] for t in trace]
    helds = [held0] + [t[1] for t in trace]
    assert all(b < a for a, b in zip(losses, losses[1:])), losses
    assert all(b <= a + 1e-12 for a, b in zip(helds, helds[1:])), helds
    held_net = apply(net, out)
    for k, m in layers(q).items():
        assert torch.equal(m.weight, layers(held_net)[k].weight), k  # the network holds the returned codes
    assert np.isclose(output_loss(q, prob.inputs, prob.targets), losses[-1])
