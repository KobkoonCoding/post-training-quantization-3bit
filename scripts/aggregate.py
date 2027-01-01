"""Collect results/<split>/**/seed*.json into tables: mean, standard deviation and count over seeds.

  python scripts/aggregate.py dev       -> results/tables/dev.csv and dev.md
  python scripts/aggregate.py heldout
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("psnr_float", "lpips_float", "psnr_orig", "fid_orig", "kid_orig", "accuracy", "agreement",
           "accuracy_perf200", "calib_loss", "calib_seconds")


def load(split: str) -> list[dict]:
    return [json.loads(p.read_text()) | {"label": p.parent.name}
            for p in sorted((ROOT / "results" / split).rglob("seed*.json"))]


def table(split: str) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in load(split):
        groups[(r["net"], r["bits"], r["label"])].append(r)
    rows = []
    for (net, bits, label), rs in sorted(groups.items()):
        row = {"net": net, "bits": bits, "method": label, "seeds": len(rs)}
        for m in METRICS:
            vals = [r[m] for r in rs if m in r]
            if vals:
                row[m] = float(np.mean(vals))
                row[m + "_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        rows.append(row)
    return rows


def write(split: str) -> list[dict]:
    rows = table(split)
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("net", "bits", "method", "seeds"), k))
    with open(out / f"{split}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    shown = [m for m in METRICS if any(m in r for r in rows)]
    lines = ["| net | W | method | n | " + " | ".join(shown) + " |", "|" + "---|" * (4 + len(shown))]
    for r in rows:
        cells = [f"{r[m]:.4g} ± {r[m + '_sd']:.2g}" if m in r else "" for m in shown]
        lines.append(f"| {r['net']} | {r['bits']} | {r['method']} | {r['seeds']} | " + " | ".join(cells) + " |")
    (out / f"{split}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


if __name__ == "__main__":
    for s in sys.argv[1:] or ["dev"]:
        print((ROOT / "results/tables" / f"{s}.md").as_posix(), len(write(s)), "rows")
