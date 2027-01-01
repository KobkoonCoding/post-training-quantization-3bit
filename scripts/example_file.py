"""Write the 3-bit decoder that the example loads: our held-out run (seed 0) packed into one small file.

Reads the codes of results/codes/heldout/taesdxl/W3/kgnseq-expand/seed0.npz (made by scripts/experiment.py) and
writes examples/taesdxl_3bit_ours.safetensors with src/kround/pack.py. Checks that the file decodes the page photo
exactly as the run did (results/page/photo.npz).
  python scripts/example_file.py
"""
from pathlib import Path

import numpy as np
import torch

from kround import pack, taesd
from kround.quant import apply, flat_weight, layers, nearest

ROOT = Path(__file__).resolve().parents[1]
CODES = ROOT / "results/codes/heldout/taesdxl/W3/kgnseq-expand/seed0.npz"
OUT = ROOT / "examples/taesdxl_3bit_ours.safetensors"


def main() -> None:
    enc, dec = taesd.load("taesdxl", taesd.fetch("taesdxl", ROOT / "models").parent)
    saved = np.load(CODES)
    state = {k: lc.with_codes(saved[f"codes/{k}"].astype(np.float64))
             for k, lc in ((k, nearest(flat_weight(m), 3)) for k, m in layers(dec).items())}
    size = pack.save(dec, state, OUT)
    again = taesd.decoder(4).eval()
    again.load_state_dict(pack.load(OUT))
    stored = np.load(ROOT / "results/page/photo.npz")
    x = torch.from_numpy(stored["original"].astype(np.float32) / 255).permute(2, 0, 1)[None]
    with torch.no_grad():
        lat = enc(x)
        a = (again(lat).clamp(0, 1)[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        b = (apply(dec, state)(lat).clamp(0, 1)[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    diff = np.abs(a.astype(int) - stored["ours"].astype(int)).max()
    print(f"{OUT.relative_to(ROOT)}: {size / 1e6:.2f} MB; page photo differs by at most {diff} of 255 "
          f"(file against run), {np.abs(a.astype(int) - b.astype(int)).max()} (file against codes)")
    if diff > 1:
        raise SystemExit("the file does not reproduce the run")


if __name__ == "__main__":
    main()
