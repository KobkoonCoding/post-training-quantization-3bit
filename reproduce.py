"""Regenerate every result of the study from the raw data, in order: the runs listed in scripts/plan.py, then the
tables, the pages and the card. Runs whose result file exists are skipped, so it can be stopped and restarted.
Expect about a day on one GPU.

  python reproduce.py            everything
  python reproduce.py --report   only tables, decision, figures and the README results (from results/)
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
sys.path.insert(0, str(ROOT / "scripts"))

DEV_SWEEPS = ["dev-r8-kgn3", *(f"dev-r8-{m}-W{b}" for m in ("adaround", "brecq", "nwq") for b in (3, 4))]


def run(*args: str) -> None:
    """Run a script; exit code 3 means a soft-rounding run saved a checkpoint, so it is started again."""
    print("+", " ".join(args), flush=True)
    while (code := subprocess.run([PY, *args], cwd=ROOT).returncode) == 3:
        print("  continuing from checkpoint", flush=True)
    if code:
        raise SystemExit(f"failed ({code}): {' '.join(args)}")


def decoder_dev() -> list[list[str]]:
    """Development runs of the decoder: tuning at 2000 iterations and the KGN variants."""
    from choose import SOFT_DECODER
    base = ["--net", "taesd", "--bits", "3", "--seed", "0", "--split", "dev"]
    runs = [[*base, "--method", m] for m in ("rtn", "gptq", "kron1")]
    for m, opts in SOFT_DECODER.items():
        runs += [[*base, "--method", m, "--iters", "2000", "--tag", tag, *args] for tag, args in opts.items()]
    runs += [[*base, "--method", m, "--kind", k, "--tag", k] for m in ("kgnseq", "kgn") for k in ("expand", "reduce")]
    return runs


def main() -> None:
    if "--report" not in sys.argv:
        run("scripts/fetch_models.py")
        run("scripts/prepare_data.py")
        run("scripts/reproduce_mlperf.py")   # the published 87.0% of the float classifier
        for s in DEV_SWEEPS:
            run("scripts/sweep.py", s)
        for args in decoder_dev():
            run("scripts/experiment.py", *args)
        run("scripts/choose.py")
        import plan
        for args in plan.runs():
            run("scripts/experiment.py", *args)
        # standard 8-bit integer models on the CPU (not our method); timing needs the machine to itself
        for net in ("resnet8", "taesdxl"):
            for method in ("minmax", "percentile", "entropy"):
                run("scripts/int8_cpu.py", "build", "--net", net, "--method", method)
                run("scripts/int8_cpu.py", "quality", "--net", net, "--method", method, "--split", "dev")
        run("scripts/int8_cpu.py", "choose")
        for net in ("resnet8", "taesdxl"):
            run("scripts/int8_cpu.py", "quality", "--net", net, "--split", "heldout")
            run("scripts/int8_cpu.py", "time", "--net", net)
        run("scripts/page_sizes.py")        # real packed file sizes
        run("scripts/photo_licenses.py")    # which held-out photos may be shown
        run("scripts/page_data.py")         # the photo on the page and the card
    for split in ("dev", "heldout"):
        run("scripts/aggregate.py", split)
    run("scripts/claim.py", "--ours", "kgnseq-expand")
    # equal-time comparison: NWQ then ours against NWQ with 4 times the steps
    run("scripts/claim.py", "--ours", "kgnseq-expand-after-nwq", "--name", "_control", "--cells", "taesdxl:3",
        "--baselines", "nwq-lr0.03-i8000", "nwq", "--rule", "a win against both NWQ runs in this setting")
    run("scripts/figures.py")
    run("scripts/report.py")
    run("scripts/int8_cpu.py", "table")
    run("scripts/page_text.py")       # the front page, every number from results/
    run("scripts/card/card.py")       # the card; skipped without pandoc and Chrome


if __name__ == "__main__":
    main()
