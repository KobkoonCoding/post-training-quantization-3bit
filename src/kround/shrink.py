"""One call to round the weights of a network: `shrink(net, inputs, bits=3, method="ours")`."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from . import methods, pack
from .quant import LayerCodes, apply, flat_weight, layers, nearest

# the names a user sees, and the methods behind them
METHODS = {"careless": "rtn", "gptq": "gptq", "ours": "kgnseq"}


@dataclass(frozen=True)
class Shrunk:
    net: nn.Module                    # a copy of the network that holds the rounded weights, ready to run
    codes: dict[str, LayerCodes]      # per layer: one scale per output channel and the whole-number codes
    seconds: float                    # time spent choosing the codes

    def save(self, path: str | Path) -> int:
        """Write the packed file (codes as bits, scales and biases as float32); returns its size in bytes."""
        return pack.save(self.net, self.codes, Path(path))


def shrink(net: nn.Module, inputs: torch.Tensor | list[torch.Tensor], bits: int = 3, method: str = "ours",
           passes: int = 4, batch: int = 8, seed: int = 0) -> Shrunk:
    """Round every convolution and linear layer of `net` to `bits`-bit weights.

    `inputs` are tuning inputs for the network (a tensor, or a list of batches); the rounding tries to keep the
    network's output on them the same. `method` is "careless" (nearest value), "gptq" (layer by layer) or "ours"
    (GPTQ, then whole-number steps that lower the error of the final output; `passes` over the layers, one eighth
    of the inputs held back as a check). The network itself is not changed.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {sorted(METHODS)}, not {method!r}")
    if not 2 <= bits <= 8:
        raise ValueError(f"bits must be between 2 and 8, not {bits}")
    net = net.eval().requires_grad_(False)
    batches = list(inputs.split(batch)) if isinstance(inputs, torch.Tensor) else list(inputs)
    if method == "ours" and len(batches) < 2:
        raise ValueError("'ours' holds back part of the inputs as a check: give at least two batches")
    data = methods.calib_data(net, batches)
    start = {k: nearest(flat_weight(m), bits) for k, m in layers(net).items()}
    options = {"rounds": passes, "seed": seed} if method == "ours" else {}
    codes, seconds = methods.run(METHODS[method], net, start, data, **options)
    return Shrunk(apply(net, codes), codes, seconds)
