"""Figures from result files (no number typed by hand).

  python scripts/figures.py
- figures/heldout_psnr.png: held-out PSNR against the float decoder, one dot row per method, seeds as small dots,
  one panel per (decoder, width); ResNet-8 accuracy in its own panels.
- figures/pictures.png: held-out COCO crops: original, float decoder, then W3 nearest, GPTQ, NWQ, KGN.
Colors: KGN in the series blue, everything else in neutral ink (identity is the row label, not the color).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
INK, INK2, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def runs(split: str, net: str, bits: int) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for p in sorted((ROOT / "results" / split / net / f"W{bits}").glob("*/seed*.json")):
        out.setdefault(p.parent.name, []).append(json.loads(p.read_text()))
    return out


def dot_panel(ax, data: dict[str, list[dict]], key: str, scale: float, ours: str, title: str, unit: str) -> None:
    rows = sorted(((np.mean([r[key] for r in rs]) * scale, m, [r[key] * scale for r in rs])
                   for m, rs in data.items() if all(key in r for r in rs)), key=lambda t: t[0])
    for i, (mean, m, vals) in enumerate(rows):
        c = BLUE if m == ours else INK2
        ax.plot([mean], [i], "o", ms=8, color=c, zorder=3)
        ax.plot(vals, [i] * len(vals), "o", ms=3.5, color=c, alpha=0.6, zorder=2)
        ax.text(mean, i + 0.32, f"{mean:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_yticks(range(len(rows)), [m for _, m, _ in rows])
    ax.set_title(title, fontsize=9.5, color=INK, loc="left")
    ax.set_xlabel(unit)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_ylim(-0.6, len(rows) - 0.2)


def heldout_figure(ours: str) -> None:
    cells = [(n, b) for b in (3, 4) for n in ("taesdxl", "taef1")]
    have = [(n, b) for n, b in cells if runs("heldout", n, b)]
    r8 = [b for b in (3, 4) if runs("heldout", "resnet8", b)]
    panels = len(have) + len(r8)
    if not panels:
        print("no held-out results yet")
        return
    fig, axes = plt.subplots(1, panels, figsize=(3.4 * panels, 3.6), squeeze=False)
    for ax, (n, b) in zip(axes[0], have):
        dot_panel(ax, runs("heldout", n, b), "psnr_float", 1.0, ours, f"{n}, W{b}", "PSNR vs float decoder (dB)")
    for ax, b in zip(axes[0][len(have):], r8):
        dot_panel(ax, runs("heldout", "resnet8", b), "accuracy", 100.0, ours, f"ResNet-8, W{b}", "test accuracy (%)")
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "heldout_psnr.png", dpi=160)
    print("wrote", OUT / "heldout_psnr.png")


def picture_figure(ours: str, net: str = "taesdxl", picks=(11, 403, 1771, 2950)) -> None:
    import torch

    from kround import taesd
    from kround.quant import apply, flat_weight, layers, nearest
    labels = [lab for lab in ("rtn", "gptq", "nwq-lr0.03-i2000", ours)
              if (ROOT / "results/codes/heldout" / net / "W3" / lab / "seed0.npz").exists()]
    if len(labels) < 2:
        return
    pixels = np.load(ROOT / "data/coco_val2017_256.npy", mmap_mode="r")
    enc, dec = taesd.load(net, ROOT / "models")
    x = torch.from_numpy(np.asarray(pixels[list(picks)])).permute(0, 3, 1, 2).float() / 255
    with torch.no_grad():
        lat = enc(x)
        cols = [("original", x), ("float decoder", dec(lat).clamp(0, 1))]
        for lab in labels:
            path = ROOT / "results/codes/heldout" / net / "W3" / lab / "seed0.npz"
            saved = np.load(path)
            state = {k: nearest(flat_weight(m), 3) for k, m in layers(dec).items()}
            state = {k: lc.with_codes(saved[f"codes/{k}"].astype(np.float64)) for k, lc in state.items()}
            cols.append((f"W3 {path.parent.name}", apply(dec, state)(lat).clamp(0, 1)))
    fig, axes = plt.subplots(len(picks), len(cols), figsize=(1.9 * len(cols), 1.9 * len(picks)))
    for j, (name, imgs) in enumerate(cols):
        for i in range(len(picks)):
            ax = axes[i, j]
            ax.imshow(imgs[i].permute(1, 2, 0).numpy()[64:192, 64:192])  # center 128x128, to see detail
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(name, fontsize=8, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "pictures.png", dpi=130)
    print("wrote", OUT / "pictures.png")


if __name__ == "__main__":
    ours = json.loads((ROOT / "results/choices.json").read_text())["decoder"]["kgn"]["best"] or "kgnseq-expand"
    heldout_figure(ours)
    picture_figure(ours)
