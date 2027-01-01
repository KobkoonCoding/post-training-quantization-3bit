"""MLPerf Tiny image-classification ResNet-8 (CIFAR-10), loaded from the reference Keras file.

Batch normalization is folded into the convolutions, as is usual before weight quantization (BRECQ, AdaRound).
Keras 'same' padding with stride 2 pads only at the bottom and right, so it is written out explicitly.
Inputs are raw pixel values in [0, 255], as in the reference training script (mlcommons/tiny, Apache-2.0).
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class SamePad(nn.Module):
    def __init__(self, kernel: int, stride: int) -> None:
        super().__init__()
        self.kernel, self.stride = kernel, stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-1]
        out = -(-size // self.stride)
        total = max((out - 1) * self.stride + self.kernel - size, 0)
        return F.pad(x, (total // 2, total - total // 2, total // 2, total - total // 2))


def conv(n_in: int, n_out: int, kernel: int, stride: int) -> nn.Sequential:
    return nn.Sequential(SamePad(kernel, stride), nn.Conv2d(n_in, n_out, kernel, stride))


class Stack(nn.Module):
    def __init__(self, n_in: int, n_out: int, stride: int) -> None:
        super().__init__()
        self.a = conv(n_in, n_out, 3, stride)
        self.b = conv(n_out, n_out, 3, 1)
        self.skip = conv(n_in, n_out, 1, stride) if stride > 1 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.b(F.relu(self.a(x)))
        return F.relu(y + (x if self.skip is None else self.skip(x)))


class ResNet8(nn.Module):
    """Returns logits; the Keras model ends with a softmax."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = conv(3, 16, 3, 1)
        self.s1, self.s2, self.s3 = Stack(16, 16, 1), Stack(16, 32, 2), Stack(32, 64, 2)
        self.fc = nn.Linear(64, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.s3(self.s2(self.s1(F.relu(self.stem(x)))))
        return self.fc(x.mean((2, 3)))


# Keras layer names in the order of the PyTorch convolutions, with the batch norm that follows each (if any).
ORDER = [("stem", "conv2d", "batch_normalization"), ("s1.a", "conv2d_1", "batch_normalization_1"),
         ("s1.b", "conv2d_2", "batch_normalization_2"), ("s2.a", "conv2d_3", "batch_normalization_3"),
         ("s2.b", "conv2d_4", "batch_normalization_4"), ("s2.skip", "conv2d_5", None),
         ("s3.a", "conv2d_6", "batch_normalization_5"), ("s3.b", "conv2d_7", "batch_normalization_6"),
         ("s3.skip", "conv2d_8", None)]


def load(path: Path) -> ResNet8:
    net = ResNet8()
    with h5py.File(path, "r") as f:
        w = f["model_weights"]
        get = lambda layer, key: np.asarray(w[layer][layer][f"{key}:0"], dtype=np.float64)  # noqa: E731
        for name, layer, bn in ORDER:
            kernel, bias = get(layer, "kernel").transpose(3, 2, 0, 1), get(layer, "bias")
            if bn is not None:
                gamma, beta = get(bn, "gamma"), get(bn, "beta")
                mean, var = get(bn, "moving_mean"), get(bn, "moving_variance")
                k = gamma / np.sqrt(var + 1e-3)  # Keras default epsilon
                kernel, bias = kernel * k[:, None, None, None], (bias - mean) * k + beta
            module = net.get_submodule(name)[1]
            module.weight.data = torch.from_numpy(kernel).float()
            module.bias.data = torch.from_numpy(bias).float()
        net.fc.weight.data = torch.from_numpy(get("dense", "kernel").T.copy()).float()
        net.fc.bias.data = torch.from_numpy(get("dense", "bias")).float()
    return net.eval().requires_grad_(False)


def cifar(folder: Path, split: str) -> tuple[torch.Tensor, torch.Tensor]:
    """CIFAR-10 binary version: images (N, 3, 32, 32) as floats in [0, 255] and labels."""
    files = [f"data_batch_{i}.bin" for i in range(1, 6)] if split == "train" else ["test_batch.bin"]
    raw = np.concatenate([np.fromfile(folder / f, dtype=np.uint8).reshape(-1, 3073) for f in files])
    return torch.from_numpy(raw[:, 1:].reshape(-1, 3, 32, 32).astype(np.float32)), torch.from_numpy(raw[:, 0].astype(np.int64))


def fixed_padding(net: ResNet8, size: int = 32) -> ResNet8:
    """A copy whose padding is constant for `size` x `size` inputs, so an exported graph has no shape arithmetic.
    Same outputs as `net` at that size."""
    import copy
    out = copy.deepcopy(net)
    sizes: dict[str, int] = {}
    hooks = [m.register_forward_hook(lambda m, i, o, n=n: sizes.__setitem__(n, i[0].shape[-1]))
             for n, m in out.named_modules() if isinstance(m, SamePad)]
    with torch.no_grad():
        out(torch.zeros(1, 3, size, size))
    for h in hooks:
        h.remove()
    for name, pad in [(n, m) for n, m in out.named_modules() if isinstance(m, SamePad)]:
        o = -(-sizes[name] // pad.stride)
        total = max((o - 1) * pad.stride + pad.kernel - sizes[name], 0)
        parent, child = name.rsplit(".", 1)
        out.get_submodule(parent)._modules[child] = nn.ZeroPad2d((total // 2, total - total // 2,
                                                                  total // 2, total - total // 2))
    return out
