"""Download the model files into models/ and check their SHA-256; convert the LPIPS head weights.

Sources (official):
- TAESD decoders: Hugging Face madebyollin/{taesd,taesdxl,taesd3,taef1}, diffusers format (MIT).
- ResNet-8: github.com/mlcommons/tiny, benchmark/training/image_classification/trained_models (Apache-2.0).
- MLPerf Tiny performance-sample list (data/mlperf/perf_samples_idxs.npy), same repository.
- LPIPS v0.1 AlexNet head: inside the `lpips` 0.1.4 package (BSD-2). It is an old pickle that the safe loader
  refuses; after its checksum matches, it is loaded once and re-saved as safetensors (five 1x1 conv weights).
"""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

from kround import taesd

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
FILES = {
    **{f"{n}.safetensors": (taesd.URL.format(n), digest) for n, digest in taesd.SHA256.items()},
    "pretrainedResnet.h5": ("https://raw.githubusercontent.com/mlcommons/tiny/master/benchmark/training/"
                            "image_classification/trained_models/pretrainedResnet.h5",
                            "5f938a8eea605438cc7360aa13c987bc6d7bd0c8d931b2917361ae7ae4eeda2f"),
}
# the 200 test images of the MLPerf Tiny accuracy figure (same repository, Apache-2.0)
DATA_FILES = {"mlperf/perf_samples_idxs.npy": ("https://raw.githubusercontent.com/mlcommons/tiny/master/benchmark/"
                                               "training/image_classification/perf_samples_idxs.npy",
                                               "3bd4a88eeb4c50fad652d0f24c8af13bc9219ba2878aea47c6536bfbeb43024d")}
LPIPS_SHA = "df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0"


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


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch() -> None:
    MODELS.mkdir(exist_ok=True)
    wanted = [(MODELS / n, u, d) for n, (u, d) in FILES.items()] + [(ROOT / "data" / n, u, d) for n, (u, d) in DATA_FILES.items()]
    for path, url, digest in wanted:
        name = path.name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            print("download", url)
            download(url, path)
        if sha256(path) != digest:
            raise SystemExit(f"checksum mismatch for {path}")
        print("ok", name)


def lpips_head() -> None:
    out = MODELS / "lpips_alex_v0.1.safetensors"
    if out.exists():
        return
    import lpips
    import torch
    from safetensors.torch import save_file
    src = Path(lpips.__file__).parent / "weights/v0.1/alex.pth"
    if sha256(src) != LPIPS_SHA:
        raise SystemExit(f"unexpected LPIPS weights {src}")
    state = torch.load(src, map_location="cpu", weights_only=False)  # checksum-verified package file
    assert all(isinstance(v, torch.Tensor) for v in state.values())
    save_file({k: v.contiguous() for k, v in state.items()}, str(out))
    print("ok", out.name)


if __name__ == "__main__":
    fetch()
    lpips_head()
