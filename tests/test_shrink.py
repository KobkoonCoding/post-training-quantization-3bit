"""The one-call function used by the example."""
import pytest
import torch
from torch import nn

from kround import pack
from kround.curvature import output_loss
from kround.shrink import shrink


def _net_and_inputs():
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 8, 3, padding=1), nn.ReLU(),
                        nn.Conv2d(8, 3, 3, padding=1)).eval()
    return net, torch.randn(32, 3, 8, 8)


def test_ours_is_no_worse_than_its_start_and_the_file_reloads(tmp_path):
    net, x = _net_and_inputs()
    with torch.no_grad():
        target = [net(x)]
    loss = {m: output_loss(shrink(net, x, 3, m).net, [x], target) for m in ("careless", "gptq", "ours")}
    assert loss["ours"] <= loss["gptq"] < loss["careless"]

    small = shrink(net, x, 3, "ours", passes=1)
    size = small.save(tmp_path / "small.safetensors")
    full = sum(p.numel() * 4 for p in net.parameters())
    assert size < full / 3
    rebuilt = _net_and_inputs()[0]
    rebuilt.load_state_dict(pack.load(tmp_path / "small.safetensors"))
    with torch.no_grad():
        assert torch.equal(rebuilt(x), small.net(x))
    for p_net, p_orig in zip(net.parameters(), _net_and_inputs()[0].parameters()):
        assert torch.equal(p_net, p_orig)  # the given network is left as it was


def test_bad_arguments_are_refused():
    net, x = _net_and_inputs()
    with pytest.raises(ValueError):
        shrink(net, x, 3, "fancy")
    with pytest.raises(ValueError):
        shrink(net, x, 1)
    with pytest.raises(ValueError):
        shrink(net, x[:4], 3, "ours", batch=8)
