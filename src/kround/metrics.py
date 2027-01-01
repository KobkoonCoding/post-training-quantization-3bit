"""Picture quality of a quantized decoder: paired against the float decoder, and against the original pictures.

- PSNR per image (range [0, 1] after clamping), against the float decoder output and against the original.
- LPIPS (AlexNet, Zhang et al. 2018, package `lpips`) per image against the float decoder output.
- FID and KID of the reconstructions against the original pictures, from Inception-v3 pool features
  (`pytorch-fid` weights, the TF-FID port). KID: unbiased polynomial-kernel MMD, mean over 100 subsets of 1000.
"""
from __future__ import annotations

import numpy as np
import torch
import re
from pathlib import Path

from scipy import linalg


def psnr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    mse = ((a - b) ** 2).flatten(1).mean(1)
    return -10 * torch.log10(mse.clamp_min(1e-12))


class Inception:
    def __init__(self, device: str) -> None:
        from pytorch_fid.inception import InceptionV3
        self.net = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> np.ndarray:
        return self.net(x)[0].squeeze(-1).squeeze(-1).double().cpu().numpy()


LPIPS_HEAD = Path(__file__).resolve().parents[2] / "models" / "lpips_alex_v0.1.safetensors"


class Lpips:
    """LPIPS v0.1 with AlexNet. The package's own head weights are an old pickle that the safe loader refuses, so
    `scripts/fetch_models.py` converts them once to safetensors (they are five 1x1 convolutions)."""

    def __init__(self, device: str) -> None:
        import lpips
        from safetensors.torch import load_file
        self.net = lpips.LPIPS(net="alex", pretrained=False, verbose=False)
        missing = set(load_file(LPIPS_HEAD)) - set(self.net.state_dict())
        result = self.net.load_state_dict(load_file(LPIPS_HEAD), strict=False)
        assert not missing and not result.unexpected_keys, result
        assert not [k for k in result.missing_keys if re.match(r"lin\d", k)], result  # lins.* are aliases
        self.net = self.net.to(device).eval()

    @torch.no_grad()
    def __call__(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.net(a * 2 - 1, b * 2 - 1).flatten()


def fid(f1: np.ndarray, f2: np.ndarray) -> float:
    m1, m2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    covmean = linalg.sqrtm(s1 @ s2)
    covmean = covmean.real
    return float(((m1 - m2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


def kid(f1: np.ndarray, f2: np.ndarray, subsets: int = 100, size: int = 1000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    d = f1.shape[1]
    vals = []
    for _ in range(subsets):
        x = f1[rng.choice(len(f1), size, replace=False)]
        y = f2[rng.choice(len(f2), size, replace=False)]
        kxx, kyy, kxy = [(a @ b.T / d + 1) ** 3 for a, b in ((x, x), (y, y), (x, y))]
        m = size
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                    - 2 * kxy.mean())
    return float(np.mean(vals)), float(np.std(vals))
