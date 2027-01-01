"""Quick path: ResNet-8, W3, seed 0, development split: nearest rounding, GPTQ and KGN. A few minutes on a CPU.

Results go to results/quick/ (separate from the real runs) and a small table is printed."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = [["--method", "rtn"], ["--method", "gptq"], ["--method", "kgnseq", "--kind", "expand", "--tag", "expand"]]


def main() -> None:
    for extra in RUNS:
        args = ["--net", "resnet8", "--bits", "3", "--seed", "0", "--split", "quick", *extra]
        subprocess.run([sys.executable, str(ROOT / "scripts/experiment.py"), *args], cwd=ROOT, check=True)
    print(f"{'method':16s} {'dev accuracy':>12s} {'calibration loss':>17s} {'seconds':>8s}")
    for p in sorted((ROOT / "results/quick/resnet8/W3").glob("*/seed0.json")):
        r = json.loads(p.read_text())
        print(f"{p.parent.name:16s} {100 * r['accuracy']:11.2f}% {r['calib_loss']:17.2f} {r['calib_seconds']:8.1f}")


if __name__ == "__main__":
    main()
