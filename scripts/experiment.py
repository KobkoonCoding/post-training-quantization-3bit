"""One run: network, bit width, rounding method, calibration seed, split. Saves codes, metrics and timing.

  python scripts/experiment.py --net taesd --bits 3 --method kgn --seed 0 --split dev
Results go to results/<split>/<net>/W<bits>/<method>[-<tag>]/seed<seed>.json (+ .npz with per-image values).
An existing result is not recomputed unless --force is given.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from kround import metrics, resnet8, softround, taesd, units
from kround.curvature import output_loss
from kround.methods import calib_data, run
from kround.quant import apply, flat_weight, layers, nearest

ROOT = Path(__file__).resolve().parents[1]
DECODERS = ("taesd", "taesdxl", "taesd3", "taef1")


def device_for(net: str) -> str:
    forced = os.environ.get("KROUND_DEVICE")
    if forced:
        return forced
    return "xpu" if net in DECODERS and torch.xpu.is_available() else "cpu"


def to_tensor(pixels: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(pixels).permute(0, 3, 1, 2).float() / 255


@torch.no_grad()
def encode(enc, pixels: np.ndarray, dev: str, batch: int = 32) -> torch.Tensor:
    enc = enc.to(dev)
    return torch.cat([enc(to_tensor(pixels[i:i + batch]).to(dev)).cpu() for i in range(0, len(pixels), batch)])


def calibration(name: str, seed: int, dev: str, fnet, enc=None):
    if name == "resnet8":
        x, _ = resnet8.cifar(ROOT / "data/cifar/cifar-10-batches-bin", "train")
        pick = np.random.default_rng(seed).permutation(45000)[:1024]
        return calib_data(fnet, list(x[pick].split(128)))
    pool = np.load(ROOT / "data/imagenette_train_128.npy", mmap_mode="r")
    pick = np.sort(np.random.default_rng(seed).permutation(len(pool))[:256])
    lat = encode(enc, np.asarray(pool[pick]), dev)
    return calib_data(fnet, [b.to(dev) for b in lat.split(8)])


@torch.no_grad()
def eval_decoder(fnet, qnet, name: str, enc, split: str, dev: str, cache: Path) -> tuple[dict, dict]:
    file = "coco_val2017_256.npy" if split == "heldout" else "imagenette_val500_128.npy"
    pixels = np.load(ROOT / "data" / file, mmap_mode="r")
    latfile = cache / f"latents_{name}_{split}.pt"
    if not latfile.exists():
        torch.save(encode(enc, np.asarray(pixels), dev), latfile)
    lat = torch.load(latfile)
    lp = metrics.Lpips(dev)
    inc = metrics.Inception(dev) if split == "heldout" else None
    per = {"psnr_float": [], "psnr_orig": [], "lpips_float": []}
    feats = []
    for i in range(0, len(lat), 16):
        z = lat[i:i + 16].to(dev)
        ref, out = fnet(z).clamp(0, 1), qnet(z).clamp(0, 1)
        orig = to_tensor(np.asarray(pixels[i:i + 16])).to(dev)
        per["psnr_float"].append(metrics.psnr(out, ref).cpu())
        per["psnr_orig"].append(metrics.psnr(out, orig).cpu())
        per["lpips_float"].append(lp(out, ref).cpu())
        if inc is not None:
            feats.append(inc(out))
    per = {k: torch.cat(v).double().numpy() for k, v in per.items()}
    summary = {k: float(v.mean()) for k, v in per.items()}
    if inc is not None:
        origfile = cache / "inception_coco_orig.npy"
        if not origfile.exists():
            f = [inc(to_tensor(np.asarray(pixels[i:i + 32])).to(dev)) for i in range(0, len(pixels), 32)]
            np.save(origfile, np.concatenate(f))
        fo, fq = np.load(origfile), np.concatenate(feats)
        summary["fid_orig"] = metrics.fid(fq, fo)
        summary["kid_orig"], summary["kid_orig_std"] = metrics.kid(fq, fo)
    return summary, per


@torch.no_grad()
def eval_resnet8(fnet, qnet, split: str) -> tuple[dict, dict]:
    if split == "heldout":
        x, y = resnet8.cifar(ROOT / "data/cifar/cifar-10-batches-bin", "test")  # "quick" uses the dev split
    else:
        x, y = resnet8.cifar(ROOT / "data/cifar/cifar-10-batches-bin", "train")
        x, y = x[45000:], y[45000:]
    ref = torch.cat([fnet(b).argmax(1) for b in x.split(1000)])
    pred = torch.cat([qnet(b).argmax(1) for b in x.split(1000)])
    per = {"correct": (pred == y).numpy(), "agree": (pred == ref).numpy()}
    summary = {"accuracy": float(per["correct"].mean()), "agreement": float(per["agree"].mean())}
    if split == "heldout":
        idx = np.load(ROOT / "data/mlperf/perf_samples_idxs.npy", allow_pickle=False)
        summary["accuracy_perf200"] = float(per["correct"][idx].mean())
    return summary, per


def _setting(value):
    """A run setting as stored in the record; file paths are given from the repository folder."""
    if not hasattr(value, "__dict__"):
        return value
    plain = dict(value.__dict__)
    if plain.get("checkpoint"):
        plain["checkpoint"] = Path(plain["checkpoint"]).resolve().relative_to(ROOT).as_posix()
    return plain


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--net", required=True, choices=(*DECODERS, "resnet8"))
    p.add_argument("--bits", type=int, required=True)
    p.add_argument("--method", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split", choices=("dev", "heldout", "quick"), default="dev")
    p.add_argument("--tag", default="")
    p.add_argument("--rounds", type=int, default=None)
    p.add_argument("--iters", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--init", default=None)
    p.add_argument("--kind", default=None, choices=("expand", "reduce"))
    p.add_argument("--weight", type=float, default=None, help="rounding penalty weight (AdaRound/BRECQ)")
    p.add_argument("--norm", action="store_true", help="soft methods: loss relative to nearest rounding")
    p.add_argument("--crop", type=int, default=None, help="soft methods: window size (decoders)")
    p.add_argument("--no-ar", action="store_true", help="NWQ: pure output loss")
    p.add_argument("--updown", action="store_true", help="KGN control: codes only rounded down or up")
    p.add_argument("--no-holdout", action="store_true", help="KGN: no held-back acceptance check")
    p.add_argument("--max-minutes", type=float, default=40.0,
                   help="soft methods: save a checkpoint and stop after this long (exit code 3); rerun to resume")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()

    label = a.method + (f"-{a.tag}" if a.tag else "")
    out = ROOT / "results" / a.split / a.net / f"W{a.bits}" / label / f"seed{a.seed}.json"
    if out.exists() and not a.force:
        print("exists", out)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    cache = ROOT / "results" / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    dev = device_for(a.net)
    if a.net == "resnet8":
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
        fnet, enc = resnet8.load(ROOT / "models/pretrainedResnet.h5"), None
        net_units = units.resnet8
    else:
        enc, fnet = taesd.load(a.net, ROOT / "models")
        fnet = fnet.to(dev)
        net_units = lambda kind: units.taesd_decoder(fnet, kind)  # noqa: E731
    data = calibration(a.net, a.seed, dev, fnet, enc)
    state = {k: nearest(flat_weight(m), a.bits) for k, m in layers(fnet).items()}

    kw: dict = {"seed": a.seed, "net_units": net_units}
    if a.rounds is not None:
        kw["rounds"] = a.rounds
    if a.init is not None:
        kw["init"] = a.init
        if a.init.startswith("from:"):  # codes of another method's run with the same net, width, seed and split
            src = ROOT / "results" / "codes" / a.split / a.net / f"W{a.bits}" / a.init[5:] / f"seed{a.seed}.npz"
            if not src.exists():
                raise SystemExit(f"missing start codes {src}")
            kw["init"] = str(src)
    if a.kind is not None:
        kw["kind"] = a.kind
    if a.updown:
        kw["updown"] = True
    if a.method in ("kgn", "kgnseq"):
        kw["holdout"] = not a.no_holdout
    if a.method in ("adaround", "brecq", "nwq"):
        cfg = softround.Settings(lr=0.01) if a.method == "nwq" else softround.Settings()
        if a.iters is not None:
            cfg.iters = a.iters
        if a.lr is not None:
            cfg.lr = a.lr
        if a.weight is not None:
            cfg.weight = a.weight
        if a.crop is not None:
            cfg.crop = a.crop
        cfg.norm, cfg.ar = a.norm, not a.no_ar
        cfg.checkpoint = str(ROOT / "results/cache/ckpt" / out.relative_to(ROOT / "results").with_suffix(".pt"))
        cfg.max_minutes = a.max_minutes
        kw["cfg"] = cfg
    spent = Path(kw["cfg"].checkpoint).with_suffix(".time") if "cfg" in kw else None
    before = float(spent.read_text()) if spent is not None and spent.exists() else 0.0
    t_run = time.time()
    try:
        state, seconds = run(a.method, fnet, state, data, **kw)
    except softround.Partial as stop:
        spent.write_text(str(before + time.time() - t_run))  # calibration time of all segments adds up
        print(f"PARTIAL: checkpoint saved at {stop}; run the same command again to continue", flush=True)
        sys.exit(3)
    seconds += before
    if spent is not None:
        for f in (Path(kw["cfg"].checkpoint), spent):
            if f.exists():
                f.unlink()
    qnet = apply(fnet, state)
    record = {"net": a.net, "bits": a.bits, "method": a.method, "tag": a.tag, "seed": a.seed, "split": a.split,
              "device": dev, "calib_seconds": seconds,
              "calib_loss": output_loss(qnet, data.inputs, data.targets),
              "calib_loss_rtn": output_loss(apply(fnet, {k: nearest(flat_weight(m), a.bits)
                                                         for k, m in layers(fnet).items()}), data.inputs, data.targets),
              "settings": {k: _setting(v) for k, v in kw.items() if k not in ("net_units",)},
              "torch": torch.__version__}
    if a.net == "resnet8":
        summary, per = eval_resnet8(fnet, qnet, a.split)
    else:
        summary, per = eval_decoder(fnet, qnet, a.net, enc, a.split, dev, cache)
    record.update(summary)
    np.savez_compressed(out.with_suffix(".npz"), **per)
    codes = ROOT / "results" / "codes" / out.relative_to(ROOT / "results").with_suffix(".npz")
    codes.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(codes, **{f"codes/{k}": lc.codes.astype(np.int8) for k, lc in state.items()})
    out.write_text(json.dumps(record, indent=1))
    print(json.dumps({k: v for k, v in record.items() if k != "settings"}))


if __name__ == "__main__":
    main()
