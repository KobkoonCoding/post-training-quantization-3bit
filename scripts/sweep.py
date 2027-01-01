"""Run a named list of experiments one after another (each skipped if its result exists).

  python scripts/sweep.py dev-r8-kgn
"""
import itertools
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def grid(nets, bits, methods, seeds, split, extra=()):
    return [["--net", n, "--bits", str(b), "--method", m, "--seed", str(s), "--split", split, *extra]
            for n, b, m, s in itertools.product(nets, bits, methods, seeds)]


def soft_settings(method):
    """The four settings each soft method gets on development data."""
    if method == "nwq":
        return [["--lr", lr, "--tag", f"lr{lr}"] for lr in ("0.001", "0.003", "0.01", "0.03")]
    return [["--tag", "official"]] + [["--norm", "--weight", w, "--tag", f"norm{w}"] for w in ("0.01", "0.1", "1")]


def kgn_variants():
    return [[m, ["--kind", k, "--tag", k]] for m in ("kgn", "kgnseq") for k in ("expand", "reduce")]


def tune(net, bits, methods, seeds, crop=()):
    runs = []
    for m in methods:
        for extra in soft_settings(m):
            c = list(crop) if m != "nwq" or not crop else ["--crop", "8"]
            runs += grid([net], bits, [m], seeds, "dev", c + extra)
    return runs


AFTER_NWQ = "results/dev/resnet8/W3/nwq-lr0.03/seed0.npz"

SWEEPS = {
    "dev-r8-afternwq-kgnseq": [["--net", "resnet8", "--bits", "3", "--seed", "0", "--split", "dev", "--method", "kgnseq",
                                "--kind", "expand", "--init", AFTER_NWQ, "--tag", "expand-after-nwq"]],
    "dev-r8-afternwq-kgn": [["--net", "resnet8", "--bits", "3", "--seed", "0", "--split", "dev", "--method", "kgn",
                             "--kind", "expand", "--init", AFTER_NWQ, "--tag", "expand-after-nwq"]],
    "dev-r8-kgn3": sum((grid(["resnet8"], [4, 3, 2], [m], [0, 1, 2], "dev", x) for m, x in kgn_variants()), [])
    + grid(["resnet8"], [4, 3, 2], ["rtn", "gptq", "kron1"], [0, 1, 2], "dev"),
    **{f"dev-r8-{m}-W{b}": tune("resnet8", [b], [m], [0]) for m in ("adaround", "brecq", "nwq") for b in (3, 4)},
    "dev-r8-kgn": grid(["resnet8"], [4, 3, 2], ["rtn", "gptq", "kron1"], [0], "dev")
    + grid(["resnet8"], [4, 3, 2], ["kgn", "kgnseq"], [0], "dev", ["--kind", "expand", "--tag", "expand"])
    + grid(["resnet8"], [4, 3, 2], ["kgn", "kgnseq"], [0], "dev", ["--kind", "reduce", "--tag", "reduce"]),
    "time-test": grid(["resnet8"], [4], ["rtn", "gptq"], [0], "dev"),
    "time-r8": grid(["resnet8"], [3], ["adaround", "brecq", "nwq"], [0], "dev", ["--iters", "500", "--tag", "t500"]),
    "time-cpu": grid(["taesd"], [3], ["adaround", "brecq"], [0], "dev", ["--iters", "100", "--crop", "32", "--tag", "cpu-t100c32"])
    + grid(["taesd"], [3], ["nwq"], [0], "dev", ["--iters", "100", "--crop", "8", "--tag", "cpu-t100c8"])
    + grid(["taesd"], [3], ["gptq"], [0], "dev", ["--tag", "cpu"]),
    **{f"ho-r8-fixed-W{b}-s{sd}": [["--net", "resnet8", "--bits", str(b), "--seed", str(sd), "--split", "heldout", *a]
                                  for a in (["--method", "rtn"],) * (sd == 0) + (["--method", "gptq"], ["--method", "kron1"],
                                            ["--method", "pv"], ["--method", "kgnseq", "--kind", "expand", "--tag", "expand"])]
       for b in (3, 4) for sd in (0, 1, 2)},
    "dev-taesd-a": grid(["taesd"], [3], ["rtn", "gptq", "kron1"], [0], "dev")
    + grid(["taesd"], [3], ["adaround", "brecq", "nwq"], [0], "dev", ["--iters", "200", "--tag", "t200"])
    + grid(["taesd"], [3], ["adaround", "brecq"], [0], "dev", ["--iters", "200", "--crop", "32", "--tag", "t200c32"])
    + grid(["taesd"], [3], ["nwq"], [0], "dev", ["--iters", "200", "--crop", "8", "--tag", "t200c8"]),
    "dev-taesd-b": grid(["taesd"], [3], ["kgnseq"], [0], "dev", ["--kind", "expand", "--tag", "expand"])
    + grid(["taesd"], [3], ["kgn"], [0], "dev", ["--kind", "expand", "--tag", "expand"]),
}


def _resnet_soft() -> dict:
    """Held-out ResNet-8 soft-baseline runs, one per sweep name, with settings from results/choices.json."""
    import json
    path = ROOT / "results/choices.json"
    if not path.exists():
        return {}
    c = json.loads(path.read_text())["resnet8"]
    out = {}
    for b in (3, 4):
        for m in ("nwq", "brecq", "adaround"):
            r = c[f"W{b}"][m]
            if r.get("best"):
                for sd in (0, 1, 2):
                    out[f"ho-r8-{m}-W{b}-s{sd}"] = [["--net", "resnet8", "--bits", str(b), "--seed", str(sd),
                                                    "--split", "heldout", "--method", m, "--tag", r["best"], *r["args"]]]
    return out


SWEEPS.update(_resnet_soft())
# one development tuning run per name, e.g. dev1-r8-adaround-W4-norm0.1
SWEEPS.update({f"dev1-r8-{m}-W{b}-{x[x.index('--tag') + 1]}": [run] for m in ("adaround", "brecq", "nwq") for b in (3, 4)
               for run in tune("resnet8", [b], [m], [0]) for x in [run]})


def main() -> None:
    runs = SWEEPS[sys.argv[1]]
    for i, args in enumerate(runs):
        print(f"[{i + 1}/{len(runs)}]", " ".join(args), flush=True)
        while (r := subprocess.run([PY, str(ROOT / "scripts/experiment.py"), *args], cwd=ROOT)).returncode == 3:
            print("continuing from checkpoint", flush=True)  # a soft-rounding run saved its state; resume it
        if r.returncode:
            print("FAILED", r.returncode, flush=True)


if __name__ == "__main__":
    main()
