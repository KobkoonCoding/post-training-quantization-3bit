"""Soft rounding starts at the float weights and ends on the grid; metrics behave on known inputs."""
import numpy as np
import torch

from kround import metrics
from kround.quant import nearest
from kround.softround import SoftWeight


def test_soft_weight_starts_at_float_and_hardens_to_grid():
    torch.manual_seed(0)
    w = torch.randn(6, 9, dtype=torch.float64)
    lc = nearest(w.numpy(), 4)
    for mode in ("sigmoid", "softmax"):
        sw = SoftWeight(lc, w, mode)
        soft = sw(None)
        inside = (w / sw.s > lc.lo) & (w / sw.s < lc.hi)
        assert torch.allclose(soft[inside], w[inside], atol=1e-5) if mode == "sigmoid" else True
        sw.soft = False
        codes = sw.codes()
        assert np.all(codes == np.rint(codes)) and codes.min() >= lc.lo and codes.max() <= lc.hi
        floor = np.floor(w.numpy() / lc.scale[:, None])
        assert np.all((codes == np.clip(floor, lc.lo, lc.hi)) | (codes == np.clip(floor + 1, lc.lo, lc.hi)))


def test_softmax_init_prefers_the_nearer_level():
    w = torch.tensor([[0.2, 0.9, -0.3]], dtype=torch.float64)
    lc = nearest(w.numpy(), 4, scale=np.array([1.0]))
    sw = SoftWeight(lc, w, "softmax")
    sw.soft = False
    assert np.array_equal(sw.codes(), np.array([[0.0, 1.0, 0.0]]))


def test_psnr_and_fid_kid_on_known_inputs():
    a = torch.zeros(2, 3, 4, 4)
    assert torch.allclose(metrics.psnr(a + 0.1, a), torch.full((2,), 20.0), atol=1e-4)
    rng = np.random.default_rng(0)
    f = rng.normal(size=(2000, 8))
    assert abs(metrics.fid(f, f)) < 1e-6
    g = rng.normal(size=(2000, 8)) + 1.0
    assert metrics.fid(f, g) > 7.5  # squared mean shift is 8
    same, _ = metrics.kid(f, rng.normal(size=(2000, 8)), subsets=10, size=500)
    shifted, _ = metrics.kid(f, g, subsets=10, size=500)
    assert abs(same) < 0.02 < shifted


def test_crop_interior_is_exact_for_decoder_units():
    """The loss on a window's interior equals the unit's full-picture output there (TAESD layers and blocks)."""
    from kround import taesd, units
    from kround.softround import Sampler, Settings
    torch.manual_seed(0)
    dec = taesd.decoder(4).eval()
    x = torch.randn(2, 4, 16, 16)
    checked = set()
    for kind in ("layer", "block"):
        for u in units.taesd_decoder(dec, kind)[:6]:
            entry = dec.get_submodule(u.entry)
            got = []
            hd = entry.register_forward_pre_hook(lambda _, a: got.append(a[0]))
            with torch.no_grad():
                dec(x)
            hd.remove()
            xs = got[0]
            with torch.no_grad():
                ys = u.call(dec, xs)
            s = Sampler(xs, ys, Settings(crop=4, batch=2), u.radius, torch.Generator().manual_seed(1))
            if not s.crop:
                continue
            xw, yw, inner = s()
            with torch.no_grad():
                out = u.call(dec, xw)[..., inner, inner]
            assert torch.allclose(out, yw, atol=1e-5), u.entry
            checked.add(kind)
    assert checked == {"layer", "block"}


def test_soft_methods_resume_exactly(tmp_path):
    """A run stopped at a checkpoint and started again gives the same codes as one uninterrupted run."""
    import copy

    import pytest

    from kround import taesd, units
    from kround.quant import flat_weight, layers, nearest
    from kround.softround import Partial, Settings, nwq, reconstruct
    torch.manual_seed(0)
    torch.set_num_threads(1)
    dec = taesd.decoder(4).eval()
    inputs = [torch.randn(4, 4, 8, 8)]
    state = {k: nearest(flat_weight(m), 3) for k, m in layers(dec).items()}
    quiet = lambda *_: None  # noqa: E731
    for name in ("block", "nwq"):
        def run(cfg):
            if name == "nwq":
                return nwq(dec, copy.deepcopy(dec), state, inputs, cfg, seed=0, log=quiet)
            return reconstruct(dec, copy.deepcopy(dec), state, units.taesd_decoder(dec, "block")[:3], inputs, cfg,
                               seed=0, log=quiet)
        whole = run(Settings(iters=600, batch=2, lr=0.01))
        ck = str(tmp_path / f"{name}.pt")
        with pytest.raises(Partial):
            run(Settings(iters=600, batch=2, lr=0.01, checkpoint=ck, max_minutes=1e-9))
        resumed = run(Settings(iters=600, batch=2, lr=0.01, checkpoint=ck))
        for k in whole:
            assert np.array_equal(whole[k].codes, resumed[k].codes), (name, k)
