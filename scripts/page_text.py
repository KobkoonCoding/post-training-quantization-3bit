"""Write README.md (the front page) from docs/templates/README.md, filling every {{name}} from result files.

Nothing numeric is typed in the template: values come from results/ (held-out runs, tables, checks, page data).
Placeholders are written {{name}}, so that the braces of the equations stay as they are.
A value that is not available yet is written as "(pending)", so the page never shows a number without a source.
  python scripts/page_text.py
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PENDING = "(pending)"


def runs(net: str, bits: int, label: str, split: str = "heldout") -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((ROOT / "results" / split / net / f"W{bits}" / label).glob("seed*.json"))]


def mean(net, bits, label, key, scale=1.0, digits=2, split="heldout"):
    rs = runs(net, bits, label, split)
    return f"{np.mean([r[key] for r in rs]) * scale:.{digits}f}" if rs and all(key in r for r in rs) else PENDING


def count_runs() -> int:
    return sum(1 for _ in (ROOT / "results").glob("*/*/W*/*/seed*.json"))


def gpu_hours() -> str:
    secs = sum(json.loads(p.read_text()).get("calib_seconds", 0) for p in (ROOT / "results").glob("*/*/W*/*/seed*.json"))
    return f"{secs / 3600:.0f}"


def tests() -> str:
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q"], cwd=ROOT, capture_output=True, text=True)
    m = re.search(r"(\d+) tests? collected", out.stdout)
    return m.group(1) if m else PENDING


def values() -> dict[str, str]:
    sizes = json.loads((ROOT / "results/page/sizes.json").read_text())
    acc = json.loads((ROOT / "results/checks/float_accuracy.json").read_text())
    v = {
        "dec_float_mb": f"{sizes['taesdxl']['float32_bytes'] / 1e6:.1f}",
        "dec_w3_mb": f"{sizes['taesdxl']['w3_bytes'] / 1e6:.2f}",
        "dec_ratio": f"{sizes['taesdxl']['float32_bytes'] / sizes['taesdxl']['w3_bytes']:.0f}",
        "dec_weights_m": f"{sizes['taesdxl']['weights'] / 1e6:.2f}",
        "r8_full": f"{acc['test_accuracy'] * 100:.2f}",
        "r8_float_kb": f"{sizes['resnet8']['float32_bytes'] / 1e3:.0f}", "r8_w3_kb": f"{sizes['resnet8']['w3_bytes'] / 1e3:.0f}", "r8_perf200": f"{acc['perf200_accuracy'] * 100:.1f}",
        "r8_published": f"{acc['published_perf200'] * 100:.1f}",
        "runs": str(count_runs()), "compute_hours": gpu_hours(), "tests": tests(),
    }
    for lab, key in (("rtn", "rtn"), ("gptq", "gptq"), ("kron1", "kron1"), ("kgn", "kgnseq-expand"),
                     ("nwq", "nwq-lr0.03-i2000"), ("brecq", "brecq-official-i2000"), ("after", "kgnseq-expand-after-nwq"),
                     ("nwq8000", "nwq-lr0.03-i8000")):
        v[f"dec_{lab}"] = mean("taesdxl", 3, key, "psnr_float")
        v[f"dec_{lab}_lpips"] = mean("taesdxl", 3, key, "lpips_float", digits=3)
    for bits in (3, 4):
        for lab, key in (("rtn", "rtn"), ("gptq", "gptq"), ("kgn", "kgnseq-expand"), ("kron1", "kron1"), ("pv", "pv"),
                         ("kron1g", "kron1-from-gptq")):
            v[f"r8w{bits}_{lab}"] = mean("resnet8", bits, key, "accuracy", 100.0)
        choices = json.loads((ROOT / "results/choices.json").read_text())["resnet8"][f"W{bits}"]
        for m in ("nwq", "brecq", "adaround"):
            best = choices[m].get("best")
            v[f"r8w{bits}_{m}"] = mean("resnet8", bits, f"{m}-{best}", "accuracy", 100.0) if best else PENDING
    try:
        v["dec_gain_gptq"] = f"{float(v['dec_kgn']) - float(v['dec_gptq']):.1f}"
        v["r8_after_gain"] = f"{float(mean('resnet8', 3, 'kgnseq-expand-after-nwq', 'accuracy', 100.0)) - float(v['r8w3_nwq']):.2f}"
    except ValueError:
        pass
    secs = lambda lab: [r["calib_seconds"] for r in runs("taesdxl", 3, lab)]  # noqa: E731
    if secs("kgnseq-expand") and secs("nwq-lr0.03-i2000"):
        k, n = np.mean(secs("kgnseq-expand")), np.mean(secs("nwq-lr0.03-i2000"))
        v["kgn_min"], v["nwq_min"], v["time_ratio"] = f"{k / 60:.0f}", f"{n / 60:.0f}", f"{k / n:.0f}"
    if secs("kgnseq-expand-after-nwq"):
        v["after_min"] = f"{np.mean(secs('kgnseq-expand-after-nwq')) / 60:.0f}"
        v["after_runs"] = str(len(secs("kgnseq-expand-after-nwq")))
    photo = ROOT / "results/page/photo.json"
    if photo.exists():
        p = json.loads(photo.read_text())
        v["photo_index"] = str(p["index"])
        for k, name in (("careless", "photo_careless"), ("ours", "photo_ours"), ("rival", "photo_nwq"), ("combo", "photo_combo")):
            v[name] = f"{p['psnr_vs_float'][k]:.1f}"
        free = json.loads((ROOT / "results/page/licenses.json").read_text())["free"]
        v["photo_flickr"] = free[str(p["index"])]["flickr"]
    claim_rows = json.loads((ROOT / "results/tables/claim_heldout.json").read_text())["rows"]
    alone = next(r for r in claim_rows if r["net"] == "taesdxl" and r["baseline"] == "nwq-lr0.03-i2000")
    v["alone_loss"] = f"{-alone['gain']:.1f}"
    v["r8w3_after"] = mean("resnet8", 3, "kgnseq-expand-after-nwq", "accuracy", 100.0)
    ctl = ROOT / "results/tables/claim_heldout_control.json"
    if ctl.exists():
        rows = json.loads(ctl.read_text())["rows"]
        row = next((r for r in rows if r["baseline"] == "nwq-lr0.03-i8000" and "gain" in r), None)
        if row:
            v["control_gain"] = f"{row['gain']:.2f}"
            v["control_gain_1"] = f"{row['gain']:.1f}"
            v["control_ci"] = f"{row['ci95'][0]:.2f} to {row['ci95'][1]:.2f}"
    i8 = ROOT / "results/int8"
    if (i8 / "choice.json").exists() and (i8 / "timing_taesdxl.json").exists():
        choice = json.loads((i8 / "choice.json").read_text())
        q = {n: json.loads((i8 / f"quality_{n}_heldout_{choice[n]['method']}.json").read_text()) for n in choice}
        t = {n: json.loads((i8 / f"timing_{n}.json").read_text())["summary"] for n in choice}
        for n, key in (("resnet8", "i8_r8_speed"), ("taesdxl", "i8_dec_speed")):
            for th in (1, 4):
                r = t[n][f"speedup_t{th}"]
                v[f"{key}{th}"] = f"{r['median']:.1f}"
                v[f"{key.replace('speed', 'rng')}{th}"] = f"{r['min']:.1f} to {r['max']:.1f}"
        v["i8_r8_acc"], v["i8_r8_accf"] = f"{q['resnet8']['accuracy_int8']:.2f}", f"{q['resnet8']['accuracy_float']:.2f}"
        v["i8_dec_psnr"] = f"{q['taesdxl']['psnr_float']:.1f}"
    charts = ROOT / "docs/charts.json"
    if charts.exists():
        for stem, title in json.loads(charts.read_text()).items():
            v[f"{stem}_alt"] = f"Chart: {title}. Rounding methods compared on held-out data; details in the line below."
    claim = ROOT / "results/tables/claim_heldout.json"
    if claim.exists():
        c = json.loads(claim.read_text())
        v["cells_won"], v["cells"] = str(c["verdict"]["cells_won"]), str(c["verdict"]["cells"])
    return v


def fill(template: str, v: dict[str, str]) -> str:
    return re.sub(r"\{\{(\w+)\}\}", lambda m: v.get(m[1], PENDING), template)


def main() -> None:
    text = fill((ROOT / "docs/templates/README.md").read_text(encoding="utf-8"), values())
    (ROOT / "README.md").write_text(text, encoding="utf-8")
    left = text.count(PENDING)
    print("README.md written;", left, "values pending")


if __name__ == "__main__":
    main()
