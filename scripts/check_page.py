"""Check README.md: every relative link and picture exists, pictures have alternative text, pandoc reads every
equation, no value is still "(pending)", and no file tracked by git is larger than 50 MB. Exits with an error if
anything fails.

  python scripts/check_page.py
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    problems = []
    for alt, target in re.findall(r"!\[([^\]]*)\]\(([^)]+)\)", text):
        if not alt.strip():
            problems.append(f"picture without alternative text: {target}")
        if not (ROOT / target).exists():
            problems.append(f"missing picture: {target}")
    for target in re.findall(r"(?<!!)\[[^\]]*\]\(([^)#]+)\)", text):
        if not target.startswith("http") and not (ROOT / target).exists():
            problems.append(f"broken link: {target}")
    if shutil.which("pandoc"):
        done = subprocess.run(["pandoc", "-f", "gfm+tex_math_dollars", "-t", "html", "--mathml"], input=text,
                              capture_output=True, text=True, encoding="utf-8")
        if done.returncode or done.stderr.strip():
            problems.append(f"pandoc cannot read the equations: {done.stderr.strip()[:300]}")
    if "(pending)" in text:
        problems.append(f"{text.count('(pending)')} values still pending")
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    for f in files:
        if (ROOT / f).exists() and (ROOT / f).stat().st_size > 50e6:
            problems.append(f"tracked file over 50 MB: {f}")
    for p in problems:
        print("FAIL", p)
    print("page check:", "passed" if not problems else f"{len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
