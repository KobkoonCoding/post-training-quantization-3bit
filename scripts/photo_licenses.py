"""The license of each held-out COCO photo, so that only photos that allow it are shown on the page.

COCO images keep the Flickr license its photographer chose (cocodataset.org); the annotation file lists it per image.
Reads data/annotations_trainval2017.zip (official, cocodataset.org, 241 MB; downloaded if missing) and writes
results/page/licenses.json: the license id of every held-out photo in the order of data/coco_val2017_files.txt,
the license names, and the Flickr address of the photos without known copyright restrictions.
  python scripts/photo_licenses.py
"""
import json
import zipfile
from pathlib import Path

from fetch_models import download

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT / "data" / "annotations_trainval2017.zip"
URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
FREE = (7, 8)  # "No known copyright restrictions", "United States Government Work"


def main() -> None:
    if not ZIP.exists():
        download(URL, ZIP)
    info = json.loads(zipfile.ZipFile(ZIP).read("annotations/captions_val2017.json"))
    images = {i["file_name"]: i for i in info["images"]}
    files = (ROOT / "data" / "coco_val2017_files.txt").read_text().split()
    ids = [images[f]["license"] for f in files]
    out = {"names": {lic["id"]: lic["name"] for lic in info["licenses"]},
           "license": ids,
           "free": {k: {"file": f, "flickr": images[f]["flickr_url"]} for k, f in enumerate(files) if ids[k] in FREE}}
    target = ROOT / "results" / "page" / "licenses.json"
    target.write_text(json.dumps(out, separators=(",", ":")))
    print(f"{len(ids)} photos, {len(out['free'])} without known restrictions -> {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
