"""Our AdaRound and BRECQ port against the official BRECQ code (tests/third_party/brecq, MIT) on ResNet-8.

Same unit, scales, calibration images and settings (3-bit, 2000 iterations, batch 32, penalty 0.01, beta 20 -> 2,
warm-up 0.2, asymmetric inputs from the network with all other layers rounded to nearest; the unit's own layers
start from their float weights on both sides). We ask for the same unit error within 10% and mostly the same codes.
"""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from kround import resnet8, units
from kround.quant import apply, flat_weight, layers, nearest
from kround.softround import Settings, reconstruct

ROOT = Path(__file__).resolve().parents[1]
THIRD = ROOT / "tests/third_party/brecq"
ITERS, BITS = 2000, 3
pytestmark = pytest.mark.skipif(not (ROOT / "models/pretrainedResnet.h5").exists(), reason="model not downloaded")


def setup():
    torch.manual_seed(0)
    torch.set_num_threads(2)
    fnet = resnet8.load(ROOT / "models/pretrainedResnet.h5")
    x, _ = resnet8.cifar(ROOT / "data/cifar/cifar-10-batches-bin", "train")
    x = x[np.random.default_rng(0).permutation(45000)[:256]]
    return fnet, x, {k: nearest(flat_weight(m), BITS) for k, m in layers(fnet).items()}


def unit_error(net, fnet, qin, x, u) -> float:
    """Squared unit error: input from `qin` (all other layers nearest), weights of `net`, float target."""
    def entry_input(model):
        got = []
        hd = model.get_submodule(u.entry).register_forward_pre_hook(lambda _, a: got.append(a[0]))
        with torch.no_grad():
            model(x)
        hd.remove()
        return got[0]
    with torch.no_grad():
        return float(((u.call(net, entry_input(qin)) - u.call(fnet, entry_input(fnet))) ** 2).sum(1).mean())


def ours(fnet, state, x, u) -> dict[str, np.ndarray]:
    start = apply(fnet, {k: lc for k, lc in state.items() if k not in u.layers})  # unit layers stay float
    out = reconstruct(fnet, start, state, [u], list(x.split(64)), Settings(iters=ITERS), seed=0, log=lambda *_: None)
    return {k: out[k].codes for k in u.layers}


OFFICIAL_NAMES = {".conv1": ".a.1", ".conv2": ".b.1", ".downsample": ".skip.1"}


def our_name(path: str) -> str:
    for theirs, mine in OFFICIAL_NAMES.items():
        if path.endswith(theirs):
            return path[: -len(theirs)] + mine
    return path


def official(fnet, state, x, unit_path: str, stacks: bool) -> dict[str, np.ndarray]:
    """Run the official code on one unit; `stacks` wraps our residual stacks as official blocks."""
    sys.path.insert(0, str(THIRD))
    try:
        from quant import QuantModel, block_reconstruction, layer_reconstruction
        from quant.quant_block import BaseQuantBlock, specials
        from quant.quant_layer import QuantModule

        class QuantStack(BaseQuantBlock):
            """Our ResNet-8 stack in the form of the official QuantBasicBlock (Keras padding kept apart)."""

            def __init__(self, st, wq, aq):
                super().__init__(aq)
                self.pad1, self.pad2 = st.a[0], st.b[0]
                self.conv1 = QuantModule(st.a[1], wq, aq)
                self.conv1.activation_function = nn.ReLU()
                self.conv2 = QuantModule(st.b[1], wq, aq, disable_act_quant=True)
                self.pad3 = st.skip[0] if st.skip is not None else None
                self.downsample = None if st.skip is None else QuantModule(st.skip[1], wq, aq, disable_act_quant=True)
                self.activation_function = nn.ReLU()

            def forward(self, x):
                residual = x if self.downsample is None else self.downsample(self.pad3(x))
                out = self.conv2(self.pad2(self.conv1(self.pad1(x))))
                return self.activation_function(out + residual)

        if stacks:
            specials[resnet8.Stack] = QuantStack
        qm = QuantModel(copy.deepcopy(fnet), {"n_bits": BITS, "channel_wise": True, "scale_method": "mse"},
                        {"n_bits": 8})
        zp = 2 ** (BITS - 1)
        by_path = {n: m for n, m in qm.model.named_modules() if isinstance(m, QuantModule)}
        ours_of = {n: our_name(n) for n in by_path}
        for n, m in by_path.items():
            shape = (-1,) + (1,) * (m.weight.dim() - 1)
            m.weight_quantizer.delta = torch.tensor(state[ours_of[n]].scale, dtype=torch.float32).view(shape)
            m.weight_quantizer.zero_point = torch.full_like(m.weight_quantizer.delta, float(zp))
            m.weight_quantizer.inited = True
        qm.set_quant_state(True, False)
        torch.manual_seed(0)
        unit = qm.model.get_submodule(unit_path)
        kw = dict(cali_data=x, iters=ITERS, weight=0.01, asym=True, b_range=(20, 2), warmup=0.2, act_quant=False,
                  opt_mode="mse", batch_size=32)
        (block_reconstruction if isinstance(unit, BaseQuantBlock) else layer_reconstruction)(qm, unit, **kw)
        out = {}
        for n, m in by_path.items():
            aq, w = m.weight_quantizer, m.org_weight.data
            if hasattr(aq, "alpha"):  # the units the official code optimized
                codes = torch.clamp(torch.floor(w / aq.delta) + (aq.alpha >= 0).float() + aq.zero_point, 0, 2 * zp - 1)
                out[ours_of[n]] = (codes - aq.zero_point).flatten(1).double().numpy()
        return out
    finally:
        sys.path.remove(str(THIRD))
        for mod in [m for m in sys.modules if m.split(".")[0] in ("quant", "linklink", "models")]:
            del sys.modules[mod]


def compare(fnet, state, x, u, mine, theirs) -> tuple[float, float, float, float]:
    qin = apply(fnet, state)
    with_codes = lambda c: apply(fnet, {**state, **{k: state[k].with_codes(c[k]) for k in u.layers}})  # noqa: E731
    e_near, e_off, e_ours = (unit_error(n, fnet, qin, x, u) for n in (qin, with_codes(theirs), with_codes(mine)))
    same = float(np.mean(np.concatenate([(mine[k] == theirs[k]).ravel() for k in u.layers])))
    print(f"{u.entry}: nearest {e_near:.4g} official {e_off:.4g} ours {e_ours:.4g} same codes {same:.3f}")
    return e_near, e_off, e_ours, same


def test_adaround_layer_matches_official_code():
    fnet, x, state = setup()
    u = next(v for v in units.resnet8("layer") if v.layers == ("s1.b.1",))
    e_near, e_off, e_ours, same = compare(fnet, state, x, u, ours(fnet, state, x, u),
                                          official(fnet, state, x, "s1.b.1", stacks=False))
    assert e_off < e_near and abs(e_ours - e_off) <= 0.10 * e_off and same > 0.85


def test_brecq_block_matches_official_code():
    fnet, x, state = setup()
    u = next(v for v in units.resnet8("block") if v.entry == "s2")
    theirs = official(fnet, state, x, "s2", stacks=True)
    assert set(theirs) == set(u.layers)
    e_near, e_off, e_ours, same = compare(fnet, state, x, u, ours(fnet, state, x, u), theirs)
    assert e_off < e_near and abs(e_ours - e_off) <= 0.10 * e_off and same > 0.85
