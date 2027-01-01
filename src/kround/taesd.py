"""Tiny autoencoders for diffusion latents.

Architecture follows github.com/madebyollin/taesd (MIT). Weights are the TAESD author's safetensors files.
"""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

LATENT_CHANNELS = {"taesd": 4, "taesdxl": 4, "taesd3": 16, "taef1": 16}
URL = "https://huggingface.co/madebyollin/{}/resolve/main/diffusion_pytorch_model.safetensors"
SHA256 = {"taesd": "db169d69145ec4ff064e49d99c95fa05d3eb04ee453de35824a6d0f325513549",
          "taesdxl": "ff4824aca94dd6111e0340fa749347fb74101060d9712cb5ef1ca8f1cf17502f",
          "taesd3": "6f79c1397cb9ce1dac363722dbe70147aee0ccca75e28338f8482fe515891399",
          "taef1": "47a6c2bff850da04b267cab70fe3553fef57255eb9a8e76852baa0a87850e54d"}


def conv(n_in: int, n_out: int, **kwargs) -> nn.Conv2d:
    return nn.Conv2d(n_in, n_out, 3, padding=1, **kwargs)


class Clamp(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(x / 3) * 3


class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Sequential(conv(64, 64), nn.ReLU(), conv(64, 64), nn.ReLU(), conv(64, 64))
        self.fuse = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fuse(self.conv(x) + x)


def _stage(blocks: int) -> list[nn.Module]:
    return [*(Block() for _ in range(blocks)), nn.Upsample(scale_factor=2), conv(64, 64, bias=False)]


def decoder(latent: int) -> nn.Sequential:
    return nn.Sequential(Clamp(), conv(latent, 64), nn.ReLU(), *_stage(3), *_stage(3), *_stage(3), Block(), conv(64, 3))


def encoder(latent: int) -> nn.Sequential:
    def down() -> list[nn.Module]:
        return [conv(64, 64, stride=2, bias=False), Block(), Block(), Block()]

    return nn.Sequential(conv(3, 64), Block(), *down(), *down(), *down(), conv(64, latent))


def _part(state: dict, part: str, shift: int) -> dict:
    """Diffusers names `decoder.layers.N.*`; the original decoder has a Clamp in front, so N moves by one."""
    out = {}
    for key, value in state.items():
        if key.startswith(f"{part}.layers."):
            index, rest = key.removeprefix(f"{part}.layers.").split(".", 1)
            out[f"{int(index) + shift}.{rest}"] = value
    return out


def load(name: str, folder: Path) -> tuple[nn.Sequential, nn.Sequential]:
    state = load_file(folder / f"{name}.safetensors")
    enc, dec = encoder(LATENT_CHANNELS[name]), decoder(LATENT_CHANNELS[name])
    enc.load_state_dict(_part(state, "encoder", 0))
    dec.load_state_dict(_part(state, "decoder", 1))
    return enc.eval().requires_grad_(False), dec.eval().requires_grad_(False)


def fetch(name: str, folder: Path) -> Path:
    """The TAESD author's weights for `name`, downloaded once into `folder` and checked against their SHA-256."""
    path = Path(folder) / f"{name}.safetensors"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        with urllib.request.urlopen(URL.format(name), timeout=60) as r, open(part, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        part.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256[name]:
        raise ValueError(f"{path} is not the published {name} file (checksum differs); delete it and try again")
    return path
