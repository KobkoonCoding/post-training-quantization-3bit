"""The card: title, task, result, the goal equation, three numbers and code of the project on one dark sheet.

Usage: python scripts/card/card.py   (reads card.html and results/, writes docs/images/card.png)

Every number comes from results/page/ and results/tables/. Needs pandoc for the equations and Chrome or Chromium
for the picture; without them it says so and changes nothing. Set BROWSER to the program if it is not found.
It stops when words run over the margin, letters are too small or the card gets too long.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
WIDTH, MARGIN, LONGEST, SMALLEST = 1200, 56, 2700, 38
PHOTOS = ("float", "careless", "rival", "combo")
BROWSERS = ("google-chrome", "chromium", "chromium-browser", "chrome",
            "C:/Program Files/Google/Chrome/Application/chrome.exe",
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")


def row(table: str, baseline: str) -> dict:
    rows = json.loads((ROOT / "results/tables" / table).read_text())["rows"]
    return next(r for r in rows if r["net"] == "taesdxl" and r["bits"] == 3 and r["baseline"] == baseline)


def numbers() -> dict[str, str]:
    photo = json.loads((ROOT / "results/page/photo.json").read_text())
    size = json.loads((ROOT / "results/page/sizes.json").read_text())[photo["net"]]
    db = photo["psnr_vs_float"]
    after = row("claim_heldout_control.json", "nwq-lr0.03-i8000")["gain"]
    photos = len(json.loads((ROOT / "results/page/licenses.json").read_text())["license"])
    return {"full_mb": f"{size['float32_bytes'] / 1e6:.1f}", "small_mb": f"{size['w3_bytes'] / 1e6:.2f}",
            "ratio": f"{size['float32_bytes'] / size['w3_bytes']:.0f}",
            "careless_db": f"{db['careless']:.1f}", "rival_db": f"{db['rival']:.1f}", "combo_db": f"{db['combo']:.1f}",
            "after_gain": f"{after:.1f}", "photos": f"{photos:,}"}


def photos(folder: Path) -> dict[str, str]:
    """The held-out photo as decoded by each model, saved at its own 256 x 256 pixels."""
    stored = np.load(ROOT / "results/page/photo.npz")
    out = {}
    for name in PHOTOS:
        target = folder / f"{name}.png"
        Image.fromarray(stored[name]).save(target)
        out[name] = target.as_uri()
    return out


def mathml(found: re.Match) -> str:
    done = subprocess.run(["pandoc", "-f", "latex", "-t", "html", "--mathml"], input=f"${found[1]}$",
                          capture_output=True, text=True, encoding="utf-8", check=True)
    math = re.search(r"<math.*?</math>", done.stdout, re.S)
    if not math or done.stderr:
        raise SystemExit(f"pandoc cannot read {found[1]}: {done.stderr}")
    return re.sub(r"<annotation.*?</annotation>", "", math[0], flags=re.S)


def page(folder: Path) -> str:
    text = (HERE / "card.html").read_text(encoding="utf-8")
    for key, value in numbers().items():
        text = text.replace("{{" + key + "}}", value)
    if "{{" in text:
        raise SystemExit(f"no number for {re.findall(r'{{(.*?)}}', text)}")
    small = [s for s in re.findall(r"font(?:-size)?:[^;}]*?(\d+)px", text) if int(s) < SMALLEST]
    if small:
        raise SystemExit(f"letters of {small} px cannot be read on a phone, at least {SMALLEST}")
    for name, uri in photos(folder).items():
        text = text.replace(f"[{name}]", uri)
    text = text.replace('url("fonts/', f'url("{(HERE / "fonts").as_uri()}/')
    return re.sub(r"<tex>(.*?)</tex>", mathml, text, flags=re.S)


def photograph(browser: str, folder: Path) -> Image.Image:
    source, shot = folder / "card.html", folder / "card.png"
    source.write_text(page(folder), encoding="utf-8")
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--allow-file-access-from-files",
                    f"--user-data-dir={folder / 'profile'}", f"--window-size={WIDTH},{LONGEST + 600}",
                    "--virtual-time-budget=4000", f"--screenshot={shot}", source.as_uri()],
                   capture_output=True, check=True, timeout=90)
    with Image.open(shot) as im:
        return im.convert("RGB")


def main() -> None:
    browser = os.environ.get("BROWSER") or next((b for b in BROWSERS if shutil.which(b)), None)
    if not browser or not shutil.which("pandoc"):
        print("card.png left as it is: drawing it needs pandoc and Chrome or Chromium")
        return
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        sheet = photograph(browser, Path(folder))
    left, _, right, bottom = ImageChops.difference(sheet, Image.new("RGB", sheet.size, sheet.getpixel((2, 2)))).getbbox()
    if left < MARGIN - 8 or right > WIDTH - MARGIN + 6:
        raise SystemExit(f"words run over the margin: ink from {left} to {right}, allowed {MARGIN} to {WIDTH - MARGIN}")
    if bottom + 44 > LONGEST:
        raise SystemExit(f"too long: {bottom + 44}, at most {LONGEST}. Take something out")
    out = ROOT / "docs" / "images" / "card.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    card = sheet.crop((0, 0, WIDTH, bottom + 44))
    card.save(out, optimize=True)
    print("wrote", out.relative_to(ROOT), out.stat().st_size // 1024, "KB,", WIDTH, "x", bottom + 44)


if __name__ == "__main__":
    main()
