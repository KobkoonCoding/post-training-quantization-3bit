"""Image folders as tensors in [0, 1]."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

SUFFIXES = {".jpeg", ".jpg", ".png"}


def listing(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in SUFFIXES)


def center_square(path: Path, side: int) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    s = min(im.size)
    left, top = (im.width - s) // 2, (im.height - s) // 2
    return np.asarray(im.resize((side, side), Image.LANCZOS, (left, top, left + s, top + s)))


def batch(paths: list[Path], side: int) -> torch.Tensor:
    pixels = np.stack([center_square(p, side) for p in paths])
    return torch.from_numpy(pixels).permute(0, 3, 1, 2).float() / 255


def pick(folder: Path, count: int, seed: int) -> list[Path]:
    files = listing(folder)
    chosen = np.random.default_rng(seed).permutation(len(files))[:count]
    return [files[i] for i in chosen]
