"""How AdaRound (layer units) and BRECQ (block units) cut each network. A layer unit includes the ReLU that
follows it, as BRECQ's QuantModel fuses it; a block unit includes the block's skip connection and final ReLU."""
from __future__ import annotations

import torch.nn.functional as F
from torch import nn

from .softround import Unit


def _seq(path: str, start: int, stop: int, names: tuple[str, ...], radius: int) -> Unit:
    def call(net: nn.Module, x):
        seq = net.get_submodule(path) if path else net
        for i in range(start, stop):
            x = seq[i](x)
        return x
    return Unit(names, f"{path}.{start}" if path else str(start), call, radius)


def _conv_index(dec: nn.Sequential) -> list[int]:
    return [i for i, m in enumerate(dec) if isinstance(m, nn.Conv2d)]


def taesd_decoder(dec: nn.Sequential, kind: str) -> list[Unit]:
    units = []
    for i, m in enumerate(dec):
        if isinstance(m, nn.Conv2d):
            relu = i + 1 < len(dec) and isinstance(dec[i + 1], nn.ReLU)
            units.append(_seq("", i, i + 1 + relu, (str(i),), m.kernel_size[0] // 2))
        elif type(m).__name__ == "Block":
            names = tuple(f"{i}.conv.{j}" for j in (0, 2, 4))
            if kind == "block":
                units.append(_seq("", i, i + 1, names, 3))
            else:
                units += [_seq(f"{i}.conv", 0, 2, names[:1], 1), _seq(f"{i}.conv", 2, 4, names[1:2], 1),
                          _seq(f"{i}.conv", 4, 5, names[2:], 1)]
    return units


def resnet8(kind: str) -> list[Unit]:
    stem = Unit(("stem.1",), "stem", lambda n, x: F.relu(n.stem(x)))
    fc = Unit(("fc",), "fc", lambda n, x: n.fc(x))
    units = [stem]
    for s in ("s1", "s2", "s3"):
        names = [f"{s}.a.1", f"{s}.b.1"] + ([f"{s}.skip.1"] if s != "s1" else [])
        if kind == "block":
            units.append(Unit(tuple(names), s, lambda n, x, s=s: n.get_submodule(s)(x)))
        else:
            units.append(Unit((f"{s}.a.1",), f"{s}.a", lambda n, x, s=s: F.relu(n.get_submodule(s).a(x))))
            units.append(Unit((f"{s}.b.1",), f"{s}.b", lambda n, x, s=s: n.get_submodule(s).b(x)))
            if s != "s1":
                units.append(Unit((f"{s}.skip.1",), f"{s}.skip", lambda n, x, s=s: n.get_submodule(s).skip(x)))
    return units + [fc]
