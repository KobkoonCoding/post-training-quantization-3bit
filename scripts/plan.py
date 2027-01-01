"""The held-out runs of the study, in run order, built from results/choices.json.

  python scripts/plan.py      # print every run (arguments for scripts/experiment.py), done or to do

Decoder TAESD-XL at W3, seeds 0, 1, 2: careless rounding, GPTQ, one-shot Kronecker, BRECQ, NWQ, KGN, NWQ with four
times the steps, and KGN started from NWQ. Decoder TAEF1 at W3, seed 0: the same without the last two. ResNet-8 at
W3 and W4, seeds 0, 1, 2: careless rounding, GPTQ, one-shot Kronecker (from nearest rounding and from GPTQ), the
PV step, AdaRound, BRECQ, NWQ, KGN, and KGN started from NWQ. Soft methods on decoders run DECODER_ITERS steps per
unit (scripts/choose.py).
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 2)


def choices() -> dict:
    return json.loads((ROOT / "results/choices.json").read_text())


def tagged(method: str, tag: str, extra: list[str]) -> list[str]:
    return ["--method", method, "--tag", tag, *extra]


def decoder_arms(c: dict, long_runs: bool) -> list[list[str]]:
    d = c["decoder"]
    steps = int(d["iters"])
    kgn_method, kind = d["kgn"]["best"].split("-")
    nwq = d["nwq"]["best"].replace("i2k-", "")
    arms = [["--method", "gptq"], ["--method", "kron1"], tagged(kgn_method, kind, ["--kind", kind])]
    for m in ("brecq", "nwq"):
        arms.append(tagged(m, d[m]["best"].replace("i2k-", "") + f"-i{steps}", d[m]["args"] + ["--iters", str(steps)]))
    if long_runs:
        arms += [tagged("nwq", f"{nwq}-i{4 * steps}", d["nwq"]["args"] + ["--iters", str(4 * steps)]),
                 tagged(kgn_method, f"{kind}-after-nwq", ["--kind", kind, "--init", f"from:nwq-{nwq}-i{steps}"])]
    return arms


def resnet_arms(c: dict, bits: int) -> list[list[str]]:
    r = c["resnet8"][f"W{bits}"]
    kgn_method, kind = r["kgn"]["best"].split("-")
    arms = [["--method", "gptq"], ["--method", "kron1"], tagged("kron1", "from-gptq", ["--init", "gptq"]),
            ["--method", "pv"], tagged(kgn_method, kind, ["--kind", kind])]
    for m in ("adaround", "brecq", "nwq"):
        arms.append(tagged(m, r[m]["best"], r[m]["args"]))
    arms.append(tagged(kgn_method, f"{kind}-after-nwq", ["--kind", kind, "--init", f"from:nwq-{r['nwq']['best']}"]))
    return arms


def runs() -> list[list[str]]:
    c = choices()
    out = [["--net", "taesdxl", "--bits", "3", "--seed", "0", "--method", "rtn"]]
    for seed in SEEDS:
        out += [["--net", "taesdxl", "--bits", "3", "--seed", str(seed), *a] for a in decoder_arms(c, long_runs=True)]
    out.append(["--net", "taef1", "--bits", "3", "--seed", "0", "--method", "rtn"])
    out += [["--net", "taef1", "--bits", "3", "--seed", "0", *a] for a in decoder_arms(c, long_runs=False)]
    for bits in (3, 4):
        out.append(["--net", "resnet8", "--bits", str(bits), "--seed", "0", "--method", "rtn"])
        for seed in SEEDS:
            out += [["--net", "resnet8", "--bits", str(bits), "--seed", str(seed), *a] for a in resnet_arms(c, bits)]
    return [[*r, "--split", "heldout"] for r in out]


def done(args: list[str]) -> bool:
    a = dict(zip(args[::2], args[1::2]))
    label = a["--method"] + (f"-{a['--tag']}" if "--tag" in a else "")
    return (ROOT / "results/heldout" / a["--net"] / f"W{a['--bits']}" / label / f"seed{a['--seed']}.json").exists()


def main() -> None:
    for r in runs():
        print(("done  " if done(r) else "todo  ") + " ".join(r))


if __name__ == "__main__":
    main()
