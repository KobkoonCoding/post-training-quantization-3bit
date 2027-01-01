"""Pick each method's setting from development results, by the rule fixed in PROTOCOL.md.

For every method that is tuned (AdaRound, BRECQ, NWQ, KGN), among its four development settings take the one with
the best mean primary metric (PSNR against the float output for decoders, accuracy for ResNet-8). The decoder
choice is made on `taesd` at W3 and used for both widths; ResNet-8 is chosen per width. Decoder soft baselines
run DECODER_ITERS steps per unit (the step budget in DETAILS.md, scope and conditions).

  python scripts/choose.py   ->  results/choices.json (+ printed table)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# tag in results/dev -> command-line arguments of that setting
SOFT_DECODER = {
    "nwq": {f"i2k-lr{lr}": ["--lr", lr, "--crop", "8"] for lr in ("0.001", "0.003", "0.01", "0.03")},
    "brecq": {"i2k-official": ["--crop", "32"],
              **{f"i2k-norm{w}": ["--crop", "32", "--norm", "--weight", w] for w in ("0.01", "0.1", "1")}},
    "adaround": {"i2k-official": ["--crop", "32"],
                 **{f"i2k-norm{w}": ["--crop", "32", "--norm", "--weight", w] for w in ("0.01", "0.1", "1")}},
}
SOFT_RESNET = {
    "nwq": {f"lr{lr}": ["--lr", lr] for lr in ("0.001", "0.003", "0.01", "0.03")},
    "brecq": {"official": [], **{f"norm{w}": ["--norm", "--weight", w] for w in ("0.01", "0.1", "1")}},
    "adaround": {"official": [], **{f"norm{w}": ["--norm", "--weight", w] for w in ("0.01", "0.1", "1")}},
}
KGN = {f"{m}-{k}": [m, ["--kind", k]] for m in ("kgnseq", "kgn") for k in ("expand", "reduce")}


def score(net: str, bits: int, label: str) -> float | None:
    files = sorted((ROOT / "results/dev" / net / f"W{bits}" / label).glob("seed*.json"))
    key = "accuracy" if net == "resnet8" else "psnr_float"
    vals = [json.loads(p.read_text())[key] for p in files]
    return float(np.mean(vals)) if vals else None


def pick(net: str, bits: int, method: str, options: dict) -> dict:
    scores = {tag: score(net, bits, f"{method}-{tag}") for tag in options}
    done = {t: s for t, s in scores.items() if s is not None}
    best = max(done, key=done.get) if done else None
    return {"scores": scores, "best": best, "args": options.get(best) if best else None,
            "complete": len(done) == len(options)}


DECODER_ITERS = 2000


def main() -> None:
    out: dict = {"decoder": {}, "resnet8": {}}
    for m, opts in SOFT_DECODER.items():
        out["decoder"][m] = pick("taesd", 3, m, opts)
    kg = {tag: score("taesd", 3, tag) for tag in KGN}
    done = {t: s for t, s in kg.items() if s is not None}
    out["decoder"]["kgn"] = {"scores": kg, "best": max(done, key=done.get) if done else None,
                             "complete": len(done) == len(KGN)}
    out["decoder"]["iters"] = DECODER_ITERS
    for bits in (3, 4):
        cell = {m: pick("resnet8", bits, m, opts) for m, opts in SOFT_RESNET.items()}
        kr = {tag: score("resnet8", bits, tag) for tag in KGN}
        done = {t: s for t, s in kr.items() if s is not None}
        cell["kgn"] = {"scores": kr, "best": max(done, key=done.get) if done else None, "complete": len(done) == 4}
        out["resnet8"][f"W{bits}"] = cell
    path = ROOT / "results/choices.json"
    path.write_text(json.dumps(out, indent=1))
    for fam, block in (("decoder W3", out["decoder"]), *((f"resnet8 {w}", c) for w, c in out["resnet8"].items())):
        for m, r in block.items():
            if not isinstance(r, dict):
                print(f"{fam:12s} {m:9s} {r}")
                continue
            shown = ", ".join(f"{t}={s:.4g}" if s is not None else f"{t}=?" for t, s in r["scores"].items())
            print(f"{fam:12s} {m:9s} best={r['best']} complete={r['complete']}  [{shown}]")


if __name__ == "__main__":
    main()
