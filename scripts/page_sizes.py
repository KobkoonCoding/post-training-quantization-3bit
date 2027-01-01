"""Real file sizes for the page: the float decoder/classifier as a safetensors file, and the packed 3- and 4-bit files
(codes, scales, biases) written by src/kround/pack.py and loaded back to check they give the identical network."""
import json
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

from kround import pack, resnet8, taesd
from kround.quant import apply, flat_weight, layers, nearest

ROOT = Path(__file__).resolve().parents[1]
out = {}
nets = {"taesdxl": taesd.load("taesdxl", ROOT / "models")[1], "resnet8": resnet8.load(ROOT / "models/pretrainedResnet.h5")}
with tempfile.TemporaryDirectory() as tmp:
    for name, net in nets.items():
        f = Path(tmp) / f"{name}_float.safetensors"
        save_file({k: v.contiguous() for k, v in net.state_dict().items()}, str(f))
        row = {"float32_bytes": f.stat().st_size, "weights": sum(m.weight.numel() for m in layers(net).values())}
        for bits in (3, 4):
            state = {k: nearest(flat_weight(m), bits) for k, m in layers(net).items()}
            g = Path(tmp) / f"{name}_w{bits}.safetensors"
            row[f"w{bits}_bytes"] = pack.save(net, state, g)
            back = type(net)() if name == "resnet8" else taesd.decoder(4)
            back.load_state_dict(pack.load(g))
            x = torch.randn(1, 3, 32, 32) if name == "resnet8" else torch.randn(1, 4, 8, 8)
            with torch.no_grad():
                assert torch.equal(apply(net, state).eval()(x), back.eval()(x)), name
        out[name] = row
(ROOT / "results/page/sizes.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
