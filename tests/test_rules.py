"""Small rules that numbers depend on: the bootstrap interval, the scale search, and the data split."""
import sys
from pathlib import Path

import numpy as np
import pytest

from kround.quant import mse_scale

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_bootstrap_interval_is_ordered_and_covers_the_mean():
    import claim
    rng = np.random.default_rng(0)
    d = rng.normal(0.3, 1.0, 2000)
    lo, hi = claim.bootstrap(d, reps=2000)
    assert lo < d.mean() < hi
    assert 0.15 < lo < 0.3 < hi < 0.45  # standard error is about 0.022
    lo0, hi0 = claim.bootstrap(rng.normal(0.0, 1.0, 2000), reps=2000)
    assert lo0 < 0 < hi0
    half = 1.96 * d.std(ddof=1) / np.sqrt(len(d))  # a 95% interval, not a 50% or 99% one
    assert abs((hi - lo) / 2 - half) < 0.1 * half


def test_scale_search_finds_the_best_clipping_ratio():
    rng = np.random.default_rng(1)
    w = rng.standard_t(3, size=(4, 300))
    s = mse_scale(w, 3)
    top = 4
    err = lambda sc: ((np.clip(np.rint(w / sc[:, None]), -top, top - 1) * sc[:, None] - w) ** 2).sum(1)  # noqa: E731
    peak = np.abs(w).max(1)
    brute = np.min([err(peak * r / (top - 0.5)) for r in np.linspace(0.2, 1.2, 200)], axis=0)
    assert np.allclose(err(s), brute, rtol=1e-5)
    assert np.all(err(s) <= err(peak / top) + 1e-9)  # never worse than the plain maximum scale


@pytest.mark.skipif(not (ROOT / "data/cifar/cifar-10-batches-bin/test_batch.bin").exists(), reason="no data")
def test_resnet8_calibration_never_touches_dev_or_test_images():
    import experiment
    for seed in (0, 1, 2):
        pick = np.random.default_rng(seed).permutation(45000)[:1024]
        assert pick.max() < 45000  # the development images are 45000-49999 of the training set
    src = (ROOT / "scripts/experiment.py").read_text()
    assert 'permutation(45000)[:1024]' in src and 'x[45000:], y[45000:]' in src and '"test")' in src
    assert experiment.ROOT == ROOT
