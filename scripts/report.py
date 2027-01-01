"""Write the results block of docs/DETAILS.md from result files (between the results:start/end markers).

Reads results/tables/heldout.csv and the claim tables in results/tables/; nothing is typed by hand. Run after scripts/aggregate.py, scripts/claim.py and scripts/figures.py.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- results:start -->", "<!-- results:end -->"
ORDER = ["rtn", "gptq", "kron1", "pv", "adaround", "brecq", "nwq", "kgnseq", "kgn"]


def rank(method: str) -> tuple[int, str]:
    base = method.split("-")[0]
    return (ORDER.index(base) if base in ORDER else len(ORDER), method)


def table(rows: list[dict], net: str, key: str, scale: float, unit: str) -> list[str]:
    cells = sorted({(r["bits"], r["method"]) for r in rows if r["net"] == net})
    widths = sorted({b for b, _ in cells})
    methods = sorted({m for _, m in cells}, key=rank)
    get = {(r["bits"], r["method"]): r for r in rows if r["net"] == net}
    out = [f"| {net} ({unit}) | " + " | ".join(f"W{b}" for b in widths) + " |", "|---|" + "---|" * len(widths)]
    for m in methods:
        vals = []
        for b in widths:
            r = get.get((b, m))
            if r is None or not r.get(key):
                vals.append("")
                continue
            sd = float(r.get(key + "_sd") or 0) * scale
            n = int(r["seeds"])
            vals.append(f"{float(r[key]) * scale:.2f}" + (f" ± {sd:.2f}" if n > 1 else "") + f" (n={n})")
        out.append(f"| {m} | " + " | ".join(vals) + " |")
    return out


def main() -> None:
    lines: list[str] = []
    claims = [("claim_heldout", "beats every rival", "before the held-out data were opened"),
              ("claim_heldout_control", "run after NWQ, beats NWQ given the same total time (8000 steps)",
               "before its own result")]
    found = [(name, what, when, json.loads((ROOT / f"results/tables/{name}.json").read_text()))
             for name, what, when in claims if (ROOT / f"results/tables/{name}.json").exists()]
    if found:
        lines += ["Claims fixed in advance, with their outcome:", "",
                  "| claim | fixed | decision rule | outcome |", "|---|---|---|---|"]
        for name, what, when, claim in found:
            v = claim["verdict"]
            margins = sorted({(r["net"] == "resnet8", r["min_gain"]) for r in claim["rows"] if "min_gain" in r})
            margin = " and ".join(f"{m:g} points on the classifier" if cls else f"{m:g} dB on the decoder"
                                  for cls, m in margins)
            rule = v["note"].split(";")[0].removeprefix("decision rule: ")
            lines.append(f"| `{claim['ours']}` {what}, by at least {margin} | {when} | {rule} | settings won: {v['cells_won']} of "
                         f"{v['cells']} ([table](../results/tables/{name}.md)) |")
        lines += [""]
    tab = ROOT / "results/tables/heldout.csv"
    if tab.exists():
        rows = list(csv.DictReader(open(tab, encoding="utf-8")))
        for r in rows:
            r["bits"] = int(r["bits"])
        lines += ["Held-out means over calibration seeds (± standard deviation). Decoders: PSNR (dB) of the quantized "
                  "decoder against the float decoder on 5000 COCO val2017 pictures at 256x256. ResNet-8: CIFAR-10 "
                  "test accuracy (%).", ""]
        for net in ("taesdxl", "taef1", "taesd", "taesd3"):
            if any(r["net"] == net for r in rows):
                lines += table(rows, net, "psnr_float", 1.0, "PSNR dB") + [""]
        dec = [r for r in rows if r["net"] == "taesdxl" and r.get("lpips_float")]
        if dec:
            lines += ["Other measures on `taesdxl` W3 (held-out, means over seeds), and calibration time on "
                      "the same kind of GPU (Kaggle, NVIDIA):", "",
                      "| method | n | PSNR dB (higher better) | LPIPS (lower better) | FID vs photos (lower better) | "
                      "calibration seconds |", "|---|---|---|---|---|---|"]
            for r in sorted(dec, key=lambda r: rank(r["method"])):
                lines.append(f"| {r['method']} | {r['seeds']} | {float(r['psnr_float']):.2f} | {float(r['lpips_float']):.3f} | "
                             f"{float(r['fid_orig']):.1f} | {float(r['calib_seconds']):.0f} |")
            lines += [""]
        if any(r["net"] == "resnet8" for r in rows):
            lines += table(rows, "resnet8", "accuracy", 100.0, "accuracy %") + [""]
    if not lines:
        lines = ["(No held-out results yet.)"]
    details = ROOT / "docs" / "DETAILS.md"
    text = details.read_text(encoding="utf-8")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    details.write_text(head + START + "\n" + "\n".join(lines) + "\n" + END + tail, encoding="utf-8")
    print("DETAILS results block:", len(lines), "lines")


if __name__ == "__main__":
    main()
