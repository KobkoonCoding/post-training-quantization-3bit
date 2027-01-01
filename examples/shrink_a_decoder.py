"""A 3-bit image decoder on a photo it never saw: careless rounding against ours, in under a minute on a laptop.

The decoder is TAESD-XL (downloaded once, 10 MB, MIT license). Our 3-bit version is the file next to this script
(0.48 MB), made by the full study (docs/DETAILS.md). The photo of Grace Hopper ships with matplotlib (US Navy,
public domain). With --tune, our method also runs from scratch on 12 small crops of the same photo, its lower part
only, and is judged on the face: a small real case, several minutes on a laptop processor.

  python examples/shrink_a_decoder.py [--tune]
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import cbook
from PIL import Image

from kround import pack, taesd
from kround.shrink import shrink

HERE = Path(__file__).parent
torch.manual_seed(0)

# 1. The full decoder, and the face of a photo it never saw, turned into the decoder's input by its encoder.
encoder, decoder = taesd.load("taesdxl", taesd.fetch("taesdxl", HERE.parent / "models").parent)
picture = Image.open(cbook.get_sample_data("grace_hopper.jpg")).convert("RGB")
photo = torch.from_numpy(np.asarray(picture, np.float32) / 255).permute(2, 0, 1)[None]
face = photo[..., 24:280, 128:384]
with torch.no_grad():
    latent = encoder(face)
    full = decoder(latent).clamp(0, 1)


# 2. How close a smaller decoder comes to the full one: decibels, higher is closer.
def closeness(net: torch.nn.Module) -> tuple[float, torch.Tensor]:
    """Decibels of agreement with the full decoder's picture; higher is closer."""
    with torch.no_grad():
        out = net(latent).clamp(0, 1)
    return float(10 * torch.log10(1 / ((out - full) ** 2).mean())), out


# 3. Two 3-bit decoders of the same size: careless rounding, made here, and ours, made by the study.
ours = taesd.decoder(4).eval()
ours.load_state_dict(pack.load(HERE / "taesdxl_3bit_ours.safetensors"))
careless = shrink(decoder, latent, bits=3, method="careless")
rows = {"careless": (*closeness(careless.net), careless.save(HERE / "decoder_3bit_careless.safetensors")),
        "ours": (*closeness(ours), (HERE / "taesdxl_3bit_ours.safetensors").stat().st_size)}

# 4. Only with --tune: our method from scratch on a small real case (several minutes).
if "--tune" in sys.argv:
    lower = photo[..., 320:, :]
    corners = [(int(torch.randint(0, lower.shape[2] - 32, ())), int(torch.randint(0, lower.shape[3] - 32, ())))
               for _ in range(12)]
    with torch.no_grad():
        tuning = encoder(torch.cat([lower[..., i:i + 32, j:j + 32] for i, j in corners]))
    small = shrink(decoder, tuning, bits=3, method="ours", passes=1, batch=4)
    rows["ours, tuned here"] = (*closeness(small.net), small.save(HERE / "decoder_3bit_tuned.safetensors"))
    print(f"tuning took {small.seconds:.0f} s")

# 5. Sizes and closeness.
print(f"full decoder: {sum(p.numel() * 4 for p in decoder.parameters()) / 1e6:.2f} MB of weights")
print(f"{'rounding':18s} {'file':>8s} {'closeness':>10s}")
for name, (db, _, size) in rows.items():
    print(f"{name:18s} {size / 1e6:5.2f} MB {db:7.1f} dB")

# 6. The three pictures side by side.
shown = [("full model", full, "#111111"), (f"careless: {rows['careless'][0]:.1f} dB", rows["careless"][1], "#C8440A"),
         (f"ours: {rows['ours'][0]:.1f} dB", rows["ours"][1], "#0B4F9E")]
figure, axes = plt.subplots(1, 3, figsize=(12, 4.7), facecolor="white")
for ax, (title, image, color) in zip(axes, shown):
    ax.imshow(image[0].permute(1, 2, 0).numpy())
    ax.set_title(title, color=color, fontsize=22, fontweight="bold")
    ax.set_axis_off()
figure.tight_layout()
figure.savefig(HERE / "shrunk_decoder.png", dpi=100)
try:  # the path as seen from where you ran it
    where = os.path.relpath(HERE / "shrunk_decoder.png")
except ValueError:  # another drive
    where = (HERE / "shrunk_decoder.png").resolve()
print("picture:", where)
