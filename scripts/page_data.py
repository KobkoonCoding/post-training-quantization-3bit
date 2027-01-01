"""Data for the page pictures (no drawing here): one held-out COCO photo through the float decoder, careless 3-bit
rounding, our method and the strongest rival, plus the enlarged detail. Writes results/page/photo.npz and .json.

The photo is chosen by rule, not by eye: among the held-out pictures whose license allows showing them anywhere
(5 of the 5000 have no known copyright restrictions; the others need the photographer's name, forbid commercial use or
changes), the one whose gain of our method over careless rounding (per-image PSNR against the float decoder) is the
median gain. The detail is the 64x64 window of
that photo where careless rounding differs most from the float decoder.
  python scripts/page_data.py [net] [split] [seed]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from kround import taesd
from kround.metrics import psnr
from kround.quant import apply, flat_weight, layers, nearest

ROOT = Path(__file__).resolve().parents[1]
net, split, seed = (sys.argv[1:] + ["taesdxl", "heldout", "0"][len(sys.argv) - 1:])[:3]
OURS, RIVAL, COMBO, BITS = "kgnseq-expand", "nwq-lr0.03-i2000", "kgnseq-expand-after-nwq", 3
if split == "dev":
    RIVAL = "nwq-i2k-lr0.03"
base = ROOT / "results" / split / net / f"W{BITS}"


def codes(label: str) -> dict:
    for f in (ROOT / "results/codes" / split / net / f"W{BITS}" / label / f"seed{seed}.npz", base / label / f"seed{seed}.npz"):
        if f.exists() and any(k.startswith("codes/") for k in np.load(f).files):
            return {k[6:]: v for k, v in np.load(f).items() if k.startswith("codes/")}
    raise SystemExit(f"no codes for {label}")


pixels = np.load(ROOT / "data" / ("coco_val2017_256.npy" if split == "heldout" else "imagenette_val500_128.npy"),
                 mmap_mode="r")
ours_psnr = np.load(base / OURS / f"seed{seed}.npz")["psnr_float"]
enc, dec = taesd.load(net, ROOT / "models")
state = {k: nearest(flat_weight(m), BITS) for k, m in layers(dec).items()}
nets = {"careless": apply(dec, state),
        "ours": apply(dec, {k: lc.with_codes(codes(OURS)[k].astype(np.float64)) for k, lc in state.items()}),
        "rival": apply(dec, {k: lc.with_codes(codes(RIVAL)[k].astype(np.float64)) for k, lc in state.items()}),
        "combo": apply(dec, {k: lc.with_codes(codes(COMBO)[k].astype(np.float64)) for k, lc in state.items()})}
careless_psnr = np.load(base / "rtn" / "seed0.npz")["psnr_float"] if (base / "rtn/seed0.npz").exists() else None
if careless_psnr is None:
    raise SystemExit("careless (rtn) result missing")
gain = ours_psnr - careless_psnr
allowed = np.arange(len(gain))
if split == "heldout":  # only photos whose license allows showing them anywhere (scripts/photo_licenses.py)
    allowed = np.array(sorted(int(k) for k in json.loads((ROOT / "results/page/licenses.json").read_text())["free"]))
pick = int(allowed[np.argsort(gain[allowed])[len(allowed) // 2]])
x = torch.from_numpy(np.asarray(pixels[pick:pick + 1])).permute(0, 3, 1, 2).float() / 255
with torch.no_grad():
    lat = enc(x)
    out = {"original": x, "float": dec(lat).clamp(0, 1)}
    out.update({k: n(lat).clamp(0, 1) for k, n in nets.items()})
err = ((out["careless"] - out["float"]) ** 2).mean(1)[0].numpy()
side, best = 64, (0, 0, -1.0)
for i in range(0, err.shape[0] - side + 1, 8):
    for j in range(0, err.shape[1] - side + 1, 8):
        e = err[i:i + side, j:j + side].mean()
        if e > best[2]:
            best = (i, j, float(e))
info = {"net": net, "split": split, "seed": int(seed), "index": pick, "detail": [best[0], best[1], side],
        "psnr_vs_float": {k: float(psnr(out[k], out["float"])[0]) for k in ("careless", "ours", "rival", "combo")},
        "gain_db": float(gain[pick]), "median_gain_all_db": float(np.median(gain)), "mean_gain_db": float(gain.mean()), "labels": {"ours": OURS, "rival": RIVAL, "combo": COMBO}}
(ROOT / "results/page").mkdir(parents=True, exist_ok=True)
np.savez_compressed(ROOT / "results/page/photo.npz", **{k: (v[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
                                                         for k, v in out.items()})
(ROOT / "results/page/photo.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info, indent=1))
