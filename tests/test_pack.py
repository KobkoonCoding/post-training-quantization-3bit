"""A packed file loads back to exactly the quantized network, and is about bits/32 of the float size."""
import numpy as np
import torch

from kround import pack, taesd
from kround.quant import apply, flat_weight, layers, nearest


def test_pack_round_trip(tmp_path):
    torch.manual_seed(0)
    net = taesd.decoder(4).eval()
    for bits in (3, 4):
        state = {k: nearest(flat_weight(m), bits) for k, m in layers(net).items()}
        q = apply(net, state)
        size = pack.save(net, state, tmp_path / f"w{bits}.safetensors")
        restored = taesd.decoder(4).eval()
        restored.load_state_dict(pack.load(tmp_path / f"w{bits}.safetensors"))
        x = torch.randn(1, 4, 8, 8)
        with torch.no_grad():
            assert torch.equal(q(x), restored(x))
        weights = sum(m.weight.numel() for m in layers(net).values())
        assert size < weights * bits / 8 * 1.1 + 40_000
