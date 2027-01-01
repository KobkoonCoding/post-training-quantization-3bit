"""Store a quantized network in a file: b-bit codes packed as bit planes, float32 per-channel scales and biases.

`save` writes a safetensors file; `load` returns the float weights it describes, ready for `load_state_dict`.
The file size is the real model size: codes, scales, biases and every other tensor of the network.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file, save_file
from torch import nn

from .quant import LayerCodes, layers


def _planes(codes: np.ndarray, bits: int) -> np.ndarray:
    u = (codes.astype(np.int64) + 2 ** (bits - 1)).astype(np.uint8).ravel()
    return np.packbits(np.stack([(u >> b) & 1 for b in range(bits)]).astype(np.uint8), axis=1)


def _unplanes(packed: np.ndarray, bits: int, count: int) -> np.ndarray:
    planes = np.unpackbits(packed, axis=1)[:, :count].astype(np.int64)
    return sum(planes[b] << b for b in range(bits)) - 2 ** (bits - 1)


def save(net: nn.Module, state: dict[str, LayerCodes], path: Path) -> int:
    tensors, meta = {}, {}
    mods = layers(net)
    for k, lc in state.items():
        tensors[f"{k}.codes"] = _planes(lc.codes, lc.bits)
        tensors[f"{k}.scale"] = lc.scale.astype(np.float32)
        meta[k] = {"bits": lc.bits, "shape": list(mods[k].weight.shape)}
    for name, t in net.state_dict().items():
        if name.removesuffix(".weight") not in state:
            tensors[name] = t.detach().cpu().numpy().astype(np.float32)
    save_file(tensors, str(path), metadata={"layers": json.dumps(meta)})
    return path.stat().st_size


def load(path: Path) -> dict[str, torch.Tensor]:
    with open(path, "rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
    meta = json.loads(header["__metadata__"]["layers"])
    raw = load_file(str(path))
    out = {k: torch.from_numpy(v) for k, v in raw.items() if not k.endswith((".codes", ".scale"))}
    for k, m in meta.items():
        count = int(np.prod(m["shape"]))
        codes = _unplanes(raw[f"{k}.codes"], m["bits"], count).reshape(m["shape"][0], -1)
        w = codes * raw[f"{k}.scale"].astype(np.float64)[:, None]
        out[f"{k}.weight"] = torch.from_numpy(w.reshape(m["shape"])).float()
    return out
