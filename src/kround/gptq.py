"""GPTQ (Frantar et al., ICLR 2023) for one layer, with per-row scales fixed in advance.

Columns are quantized one at a time; the error of each column is spread over the columns not yet quantized
using the inverse of the input second moment H. Activation order and damping follow the reference code.
"""
from __future__ import annotations

import numpy as np


def gptq(w: np.ndarray, scale: np.ndarray, h: np.ndarray, lo: int, hi: int, damp: float = 0.01,
         act_order: bool = True) -> np.ndarray:
    w = np.array(w, dtype=np.float64)
    n = w.shape[1]
    h = h + damp * np.mean(np.diag(h)) * np.eye(n)
    order = np.argsort(-np.diag(h)) if act_order else np.arange(n)
    w, h = w[:, order], h[np.ix_(order, order)]
    hinv = np.linalg.cholesky(np.linalg.inv(h)).T  # upper factor, as in the reference implementation
    z = np.zeros_like(w)
    for i in range(n):
        q = np.clip(np.rint(w[:, i] / scale), lo, hi)
        z[:, i] = q
        err = (w[:, i] - q * scale) / hinv[i, i]
        w[:, i + 1:] -= np.outer(err, hinv[i, i + 1:])
    out = np.empty_like(z)
    out[:, order] = z
    return out
