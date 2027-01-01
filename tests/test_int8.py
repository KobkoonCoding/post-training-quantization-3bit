"""The 8-bit CPU models: exported graphs compute what PyTorch computes, and the int8 graph really runs on integer
kernels after the runtime's own graph fusion (otherwise a timing would measure float arithmetic)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from kround import int8, resnet8, taesd

ROOT = Path(__file__).resolve().parents[1]
H5 = ROOT / "models/pretrainedResnet.h5"
needs_models = pytest.mark.skipif(not H5.exists(), reason="run scripts/fetch_models.py first")


@needs_models
def test_fixed_padding_keeps_outputs() -> None:
    net = resnet8.load(H5)
    x = torch.rand(4, 3, 32, 32) * 255
    assert torch.equal(net(x), resnet8.fixed_padding(net)(x))


@needs_models
def test_resnet8_int8_graph_is_integer(tmp_path: Path) -> None:
    net = resnet8.fixed_padding(resnet8.load(H5))
    fpath = int8.export_float(net, torch.zeros(1, 3, 32, 32), tmp_path / "f.onnx")
    x = (np.random.default_rng(0).random((8, 3, 32, 32)) * 255).astype(np.float32)
    with torch.no_grad():
        ref = net(torch.from_numpy(x)).numpy()
    assert np.abs(int8.run(int8.runner(fpath, 1), x) - ref).max() < 1e-3

    qpath = int8.quantize(fpath, tmp_path / "q.onnx", [x[:4], x[4:]], "minmax")
    assert qpath.stat().st_size < fpath.stat().st_size / 2.5
    opt = tmp_path / "q_opt.onnx"
    int8.runner(qpath, 1, optimized_copy=opt)
    ops = int8.op_counts(opt)
    assert ops.get("QLinearConv") == 9 and "Conv" not in ops and ops.get("QGemm") == 1
    out = int8.run(int8.runner(qpath, 1), x)
    assert np.isfinite(out).all() and (out.argmax(1) == ref.argmax(1)).mean() >= 0.5


@needs_models
def test_decoder_export_takes_any_size(tmp_path: Path) -> None:
    dec = taesd.load("taesdxl", ROOT / "models")[1]
    fpath = int8.export_float(dec, torch.zeros(1, 4, 32, 32), tmp_path / "d.onnx", spatial=True)
    sess = int8.runner(fpath, 2)
    for side in (8, 16):
        z = np.random.default_rng(side).normal(0, 1, (1, 4, side, side)).astype(np.float32)
        with torch.no_grad():
            ref = dec(torch.from_numpy(z)).numpy()
        out = int8.run(sess, z)
        assert out.shape == (1, 3, 8 * side, 8 * side) and np.abs(out - ref).max() < 1e-3
