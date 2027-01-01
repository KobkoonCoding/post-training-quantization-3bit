"""Download (if missing), check and unpack the data; store picture crops as uint8 arrays.

- CIFAR-10 binary version (cs.toronto.edu): calibration pool and development set of ResNet-8, test set held out.
- Imagenette 160 px (fast.ai, Apache-2.0): decoder calibration pictures (train) and development pictures (val).
- COCO val2017 (cocodataset.org; annotations CC BY 4.0, each image under its photographer's Flickr license): the 5000
  held-out pictures, center-cropped to 256x256.

  python scripts/prepare_data.py           everything
  python scripts/prepare_data.py --quick   CIFAR-10 only (enough for scripts/quick.py)
"""
import hashlib
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from kround import images

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ARCHIVES = {
    "cifar-10-binary.tar.gz": ("https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz",
                               "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd"),
    "imagenette2-160.tgz": ("https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz",
                            "64d0c4859f35a461889e0147755a999a48b49bf38a7e0f9bd27003f10db02fe5"),
    "val2017.zip": ("http://images.cocodataset.org/zips/val2017.zip",
                    "4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05"),
}


def download(url: str, path: Path, tries: int = 8) -> None:
    """Download with a read timeout and retries (a stalled server otherwise blocks forever)."""
    import socket
    import time
    for attempt in range(1, tries + 1):
        try:
            tmp = path.with_suffix(path.suffix + ".part")
            have = tmp.stat().st_size if tmp.exists() else 0  # resume what an earlier attempt already got
            req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
            with urllib.request.urlopen(req, timeout=60) as r:
                mode = "ab" if have and r.status == 206 else "wb"
                with open(tmp, mode) as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
            tmp.replace(path)
            return
        except (OSError, socket.timeout) as e:
            print(f"download attempt {attempt} failed: {e}", flush=True)
            time.sleep(5 * attempt)
    raise SystemExit(f"could not download {url}")


def archive(name: str) -> Path:
    path = DATA / name
    url, digest = ARCHIVES[name]
    if not path.exists():
        print("download", url, flush=True)
        download(url, path)
    for attempt in range(2):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        if h.hexdigest() == digest:
            return path
        if attempt == 0:  # an earlier, broken download: fetch it once more
            print("checksum mismatch, downloading again:", path.name, flush=True)
            path.unlink()
            download(url, path)
    raise SystemExit(f"checksum mismatch: {path}")


def untar(name: str, into: Path, marker: Path) -> None:
    if not marker.exists():
        with tarfile.open(archive(name)) as t:
            t.extractall(into, filter="data")


def main() -> None:
    DATA.mkdir(exist_ok=True)
    untar("cifar-10-binary.tar.gz", DATA / "cifar", DATA / "cifar/cifar-10-batches-bin/test_batch.bin")
    print("cifar-10 ready")
    if "--quick" in sys.argv:
        return
    untar("imagenette2-160.tgz", DATA, DATA / "imagenette2-160/train")
    coco = DATA / "coco"
    if not (coco / "val2017").exists():
        with zipfile.ZipFile(archive("val2017.zip")) as z:
            z.extractall(coco)
    files = images.listing(coco / "val2017")
    assert len(files) == 5000, len(files)
    out = DATA / "coco_val2017_256.npy"
    if not out.exists():
        np.save(out, np.stack([images.center_square(p, 256) for p in files]))
    (DATA / "coco_val2017_files.txt").write_text("\n".join(p.name for p in files))
    pool = images.listing(DATA / "imagenette2-160" / "train")
    out = DATA / "imagenette_train_128.npy"
    if not out.exists():
        np.save(out, np.stack([images.center_square(p, 128) for p in pool]))
    val = images.listing(DATA / "imagenette2-160" / "val")
    pick = sorted(np.random.default_rng(0).permutation(len(val))[:500])
    out = DATA / "imagenette_val500_128.npy"
    if not out.exists():
        np.save(out, np.stack([images.center_square(val[i], 128) for i in pick]))
    print("coco", len(files), "imagenette pool", len(pool))


if __name__ == "__main__":
    main()
