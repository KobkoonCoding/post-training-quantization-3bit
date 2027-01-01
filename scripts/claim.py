"""Apply the decision rule fixed in PROTOCOL.md to the held-out results.

For a cell (network, width) and a pair (ours, baseline): average each held-out image's primary value over the
three seeds, take the per-image difference, and bootstrap the mean difference (10 000 resamples of images).
KGN wins if the mean gain is at least 0.2 dB (decoders) or 0.5 accuracy points (ResNet-8) and the 95% interval
lies above zero.

  python scripts/claim.py --ours kgnseq-expand --split heldout
Writes results/tables/claim_<split>.md and .json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PRIMARY = {"decoder": ("psnr_float", 0.2, 1.0), "resnet8": ("correct", 0.5, 100.0)}


def per_image(split: str, net: str, bits: int, label: str) -> tuple[np.ndarray | None, int]:
    folder = ROOT / "results" / split / net / f"W{bits}" / label
    key, _, scale = PRIMARY["resnet8" if net == "resnet8" else "decoder"]
    runs = [np.load(p)[key] * scale for p in sorted(folder.glob("seed*.npz"))]
    return (np.mean(runs, 0), len(runs)) if runs else (None, 0)


def bootstrap(d: np.ndarray, reps: int = 10000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(reps)])
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def cell(split: str, net: str, bits: int, ours: str, baselines: list[str]) -> list[dict]:
    mine, n_mine = per_image(split, net, bits, ours)
    _, need, _ = PRIMARY["resnet8" if net == "resnet8" else "decoder"]
    rows = []
    for b in baselines:
        theirs, n_theirs = per_image(split, net, bits, b)
        if mine is None or theirs is None:
            rows.append({"net": net, "bits": bits, "baseline": b, "status": "missing"})
            continue
        d = mine - theirs
        lo, hi = bootstrap(d)
        win = bool(d.mean() >= need and lo > 0)
        rows.append({"net": net, "bits": bits, "baseline": b, "seeds": [n_mine, n_theirs], "gain": float(d.mean()),
                     "ci95": [lo, hi], "min_gain": need, "win": win})
    return rows


def label(net: str, bits: int, method: str) -> str:
    """The exact result label of each baseline: tuned soft methods from results/choices.json, never a control."""
    if method not in ("nwq", "brecq", "adaround"):
        return method
    if net != "resnet8":
        return {"nwq": "nwq-lr0.03-i2000", "brecq": "brecq-official-i2000", "adaround": "adaround"}[method]
    best = json.loads((ROOT / "results/choices.json").read_text())["resnet8"][f"W{bits}"][method]["best"]
    return f"{method}-{best}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ours", required=True)
    p.add_argument("--split", default="heldout")
    p.add_argument("--name", default="", help="suffix of the output files (for side comparisons)")
    p.add_argument("--baselines", nargs="+", default=["rtn", "gptq", "kron1", "pv", "adaround", "brecq", "nwq"])
    p.add_argument("--cells", nargs="+", default=["taesdxl:3", "resnet8:3", "resnet8:4"],
                   help="the settings judged; the protocol named six and needed wins in five")
    p.add_argument("--rule", default="wins in 5 of the 6 settings named in the protocol", help="the decision rule, as fixed in advance")
    a = p.parse_args()
    rows = []
    for c in a.cells:
        net, bits = c.split(":")
        base = [b for b in a.baselines if net == "resnet8" or b not in ("pv", "adaround")]  # not run on decoders
        rows += cell(a.split, net, int(bits), a.ours, [label(net, int(bits), b) for b in base])
    cells: dict = {}
    for r in rows:
        cells.setdefault((r["net"], r["bits"]), []).append(r.get("status") == "missing" or r.get("win", False))
    complete = {c for c in cells if not any(r.get("status") == "missing" for r in rows if (r["net"], r["bits"]) == c)}
    verdict = {"cells_won": sum(all(cells[c]) for c in complete), "cells": len(cells), "cells_complete": len(complete),
               "needed": len(cells), "note": f"decision rule: {a.rule}; settings run: {len(cells)}; "
                                             "a setting with a missing baseline is not counted as won"}
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"claim_{a.split}{a.name}.json").write_text(json.dumps({"ours": a.ours, "rows": rows, "verdict": verdict}, indent=1))
    lines = [f"Ours: `{a.ours}`. Settings won against every baseline: {verdict['cells_won']} of {verdict['cells']} "
             f"({verdict['cells_complete']} complete; decision rule: {a.rule}; settings run: {verdict['cells']}).", "", "| net | W | baseline | gain | 95% CI | win |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("status") == "missing":
            lines.append(f"| {r['net']} | {r['bits']} | {r['baseline']} | missing | | |")
        else:
            lines.append(f"| {r['net']} | {r['bits']} | {r['baseline']} | {r['gain']:+.3f} | "
                         f"[{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] | {'yes' if r['win'] else 'no'} |")
    (out / f"claim_{a.split}{a.name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
