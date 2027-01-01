"""Standard 8-bit integer versions of ResNet-8 and the TAESD-XL decoder on an ordinary CPU (ONNX Runtime).

This is the usual 8-bit quantization of weights and activations, not this project's rounding method. It answers a
different question: does a smaller model also run faster on a CPU, and at what cost in quality?

  python scripts/int8_cpu.py build   --net resnet8 --method minmax       # float and int8 ONNX files
  python scripts/int8_cpu.py quality --net resnet8 --method minmax --split dev
  python scripts/int8_cpu.py choose                                       # calibration method by development data
  python scripts/int8_cpu.py quality --net resnet8 --split heldout        # chosen method, held-out data, once
  python scripts/int8_cpu.py time    --net resnet8                        # run alone on the machine
  python scripts/int8_cpu.py profile --net resnet8                        # where the time goes (not a reported timing)
Models go to results/cache/int8/, numbers to results/int8/.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from kround import int8, metrics, resnet8, taesd

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "results/cache/int8"
OUT = ROOT / "results/int8"
NETS = ("resnet8", "taesdxl")
METHODS = tuple(int8.CALIBRATION)
COUNT = {"resnet8": 1000, "taesdxl": 100}  # pictures per timed repeat; the decoder's is scaled to 1000 and says so


def _cifar(split: str) -> tuple[np.ndarray, np.ndarray]:
    x, y = resnet8.cifar(ROOT / "data/cifar/cifar-10-batches-bin", "test" if split == "heldout" else "train")
    if split == "dev":
        x, y = x[45000:], y[45000:]
    return x.numpy(), y.numpy()


@torch.no_grad()
def _encode(pixels: np.ndarray) -> np.ndarray:
    enc, _ = taesd.load("taesdxl", ROOT / "models")
    out = [enc(torch.from_numpy(np.asarray(pixels[i:i + 32])).permute(0, 3, 1, 2).float() / 255)
           for i in range(0, len(pixels), 32)]
    return torch.cat(out).numpy()


def _latents(split: str) -> np.ndarray:
    if split == "heldout":  # the same cached latents the rest of the project decodes
        return torch.load(ROOT / "results/cache/latents_taesdxl_heldout.pt").numpy()
    cache = MODELS / f"latents_taesdxl_{split}.npy"
    if not cache.exists():
        if split == "calib":
            pool = np.load(ROOT / "data/imagenette_train_128.npy", mmap_mode="r")
            pixels = pool[np.sort(np.random.default_rng(0).permutation(len(pool))[:256])]
        else:
            pixels = np.load(ROOT / "data/imagenette_val500_128.npy")
        np.save(cache, _encode(np.asarray(pixels)))
    return np.load(cache)


def _calibration(net: str) -> list[np.ndarray]:
    """Seed-0 calibration images of the project: CIFAR train 1024, or 256 Imagenette train latents."""
    if net == "resnet8":
        x, _ = resnet8.cifar(ROOT / "data/cifar/cifar-10-batches-bin", "train")
        pick = np.random.default_rng(0).permutation(45000)[:1024]
        return list(np.split(x.numpy()[pick], 16))
    return list(np.split(_latents("calib"), 32))


def _paths(net: str, method: str) -> tuple[Path, Path]:
    return MODELS / f"{net}_float.onnx", MODELS / f"{net}_int8_{method}.onnx"


def _chosen(net: str) -> str:
    return json.loads((OUT / "choice.json").read_text())[net]["method"]


def build(net: str, method: str) -> dict:
    MODELS.mkdir(parents=True, exist_ok=True)
    fpath, qpath = _paths(net, method)
    if net == "resnet8":
        model = resnet8.fixed_padding(resnet8.load(ROOT / "models/pretrainedResnet.h5"))
        example = torch.zeros(1, 3, 32, 32)
    else:
        model, example = taesd.load(net, ROOT / "models")[1], torch.zeros(1, 4, 32, 32)
    if not fpath.exists():
        int8.export_float(model, example, fpath, spatial=net != "resnet8")
    int8.quantize(fpath, qpath, _calibration(net), method)
    probe = np.random.default_rng(1).normal(0, 1, (2, *example.shape[1:])).astype(np.float32)
    probe = probe * 60 + 120 if net == "resnet8" else probe
    with torch.no_grad():
        torch_out = model(torch.from_numpy(probe)).numpy()
    optimized = {}
    for kind, path in (("float", fpath), ("int8", qpath)):
        copy = MODELS / f"{path.stem}_optimized.onnx"
        int8.runner(path, 1, optimized_copy=copy)
        optimized[kind] = int8.op_counts(copy)
    record = {
        "net": net, "method": method, "bytes_float": fpath.stat().st_size, "bytes_int8": qpath.stat().st_size,
        "ops_after_runtime_optimization": optimized,
        "float_onnx_vs_pytorch_max_abs": float(np.abs(int8.run(int8.runner(fpath, 1), probe) - torch_out).max()),
        "onnxruntime": ort.__version__, "calibration": "seed-0 calibration images of the project",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"build_{net}_{method}.json").write_text(json.dumps(record, indent=1))
    return record


def _outputs(sess, x: np.ndarray, batch: int) -> np.ndarray:
    return np.concatenate([int8.run(sess, x[i:i + batch]) for i in range(0, len(x), batch)])


def quality(net: str, method: str, split: str) -> dict:
    fpath, qpath = _paths(net, method)
    fs, qs = int8.runner(fpath, 4), int8.runner(qpath, 4)
    if net == "resnet8":
        x, y = _cifar(split)
        fo, qo = _outputs(fs, x, 250).argmax(1), _outputs(qs, x, 250).argmax(1)
        per = {"correct_float": fo == y, "correct_int8": qo == y, "agree": fo == qo}
        summary = {"accuracy_float": float(per["correct_float"].mean() * 100),
                   "accuracy_int8": float(per["correct_int8"].mean() * 100),
                   "agreement": float(per["agree"].mean() * 100), "images": int(len(y))}
    else:
        z = _latents(split)
        lp = metrics.Lpips("cpu")
        ps, lps = [], []
        for i in range(0, len(z), 16):
            ref = torch.from_numpy(int8.run(fs, z[i:i + 16])).clamp(0, 1)
            out = torch.from_numpy(int8.run(qs, z[i:i + 16])).clamp(0, 1)
            ps.append(metrics.psnr(out, ref))
            with torch.no_grad():
                lps.append(lp(out, ref))
        per = {"psnr_float": torch.cat(ps).double().numpy(), "lpips_float": torch.cat(lps).double().numpy()}
        summary = {"psnr_float": float(per["psnr_float"].mean()), "lpips_float": float(per["lpips_float"].mean()),
                   "images": int(len(z))}
    record = {"net": net, "method": method, "split": split, **summary}
    name = f"quality_{net}_{split}_{method}"
    (OUT / f"{name}.json").write_text(json.dumps(record, indent=1))
    np.savez_compressed(OUT / f"{name}.npz", **per)
    return record


def choose() -> dict:
    """Rule fixed before any held-out run: on development data, the classifier keeps the method with the highest
    agreement with the float model, the decoder the method with the highest PSNR against the float picture."""
    out = {}
    for net, key in (("resnet8", "agreement"), ("taesdxl", "psnr_float")):
        rows = [json.loads((OUT / f"quality_{net}_dev_{m}.json").read_text()) for m in METHODS]
        best = max(rows, key=lambda r: r[key])
        out[net] = {"method": best["method"], "by": key, "dev": {r["method"]: r[key] for r in rows}}
    (OUT / "choice.json").write_text(json.dumps(out, indent=1))
    return out


def _inputs(net: str, count: int) -> np.ndarray:
    return _cifar("heldout")[0][:count] if net == "resnet8" else _latents("heldout")[:count]


def summarize(raw: dict[str, list[float]], count: int, threads: list[int]) -> dict:
    """Seconds per 1000 pictures (median, min, max over repeats), and the speed-up as the median of the paired
    per-repeat ratios float/int8 (each repeat times both back to back, so the pairing removes slow drifts)."""
    scale = 1000 / count
    out = {k: {"median_s_per_1000": float(np.median(v) * scale), "min": float(min(v) * scale),
               "max": float(max(v) * scale)} for k, v in raw.items()}
    for t in threads:
        ratios = [a / b for a, b in zip(raw[f"float_t{t}"], raw[f"int8_t{t}"])]
        out[f"speedup_t{t}"] = {"median": float(np.median(ratios)), "min": float(min(ratios)),
                                "max": float(max(ratios)), "per_repeat": [float(r) for r in ratios]}
    return out


def timing(net: str, threads: list[int], repeats: int, warmup: int) -> dict:
    """Batch 1 (one picture at a time, as on a device). Float and int8 alternate inside every repeat, and the
    order flips each repeat, so drift and warm caches favor neither. Outputs are kept and checked."""
    method = _chosen(net)
    fpath, qpath = _paths(net, method)
    x = _inputs(net, COUNT[net])
    raw: dict[str, list[float]] = {}
    runners = {(k, t): int8.runner(p, t) for t in threads for k, p in (("float", fpath), ("int8", qpath))}
    for s in runners.values():
        for i in range(warmup):
            int8.run(s, x[i % len(x)][None])
    last: dict[tuple[str, int], np.ndarray] = {}
    for r in range(repeats):
        for t in threads:
            for kind in (("float", "int8") if r % 2 == 0 else ("int8", "float")):
                s, outs = runners[(kind, t)], []
                start = time.perf_counter()
                for i in range(len(x)):
                    outs.append(int8.run(s, x[i][None]))
                raw.setdefault(f"{kind}_t{t}", []).append(time.perf_counter() - start)
                last[(kind, t)] = np.concatenate(outs)
    checks = {}
    for t in threads:
        f, q = last[("float", t)], last[("int8", t)]
        checks[f"t{t}"] = {"finite": bool(np.isfinite(f).all() and np.isfinite(q).all()), "outputs": int(len(q)),
                           **({"agreement": float((f.argmax(1) == q.argmax(1)).mean() * 100)} if net == "resnet8"
                              else {"psnr": float(metrics.psnr(torch.from_numpy(q).clamp(0, 1),
                                                               torch.from_numpy(f).clamp(0, 1)).mean())})}
    summary = summarize(raw, len(x), threads)
    record = {"net": net, "method": method, "pictures_per_repeat": len(x), "batch": 1, "repeats": repeats,
              "warmup_runs": warmup, "raw_seconds": raw, "summary": summary, "checks": checks,
              "cpu": platform.processor(), "onnxruntime": ort.__version__}
    (OUT / f"timing_{net}.json").write_text(json.dumps(record, indent=1))
    return record


def profile(net: str, count: int) -> dict:
    """Share of time per operator type, one thread. Profiling slows the run, so these are shares, not timings."""
    method = _chosen(net)
    x = _inputs(net, count)
    out = {}
    for kind, path in zip(("float", "int8"), _paths(net, method)):
        s = int8.runner(path, 1, profile=True)
        for i in range(len(x)):
            int8.run(s, x[i][None])
        trace = Path(s.end_profiling())
        events = json.loads(trace.read_text())
        trace.unlink()
        per: dict[str, float] = {}
        for e in events:
            if e.get("cat") == "Node" and e["name"].endswith("_kernel_time"):
                op = e.get("args", {}).get("op_name", "?")
                per[op] = per.get(op, 0.0) + e["dur"]
        total = sum(per.values())
        out[kind] = {op: round(100 * d / total, 1) for op, d in sorted(per.items(), key=lambda kv: -kv[1])}
    (OUT / f"profile_{net}.json").write_text(json.dumps({"net": net, "method": method, "share_percent": out},
                                                        indent=1))
    return out


def _size(b: int) -> str:
    return f"{b / 1e6:.2f} MB" if b >= 1e6 else f"{b / 1e3:.0f} kB"


def table() -> list[str]:
    """Markdown table for docs/DETAILS.md (between the int8:start/end markers), from the result files."""
    lines = ["| network | version | file | 1 thread, s per 1000 pictures | 4 threads, s per 1000 pictures | "
             "held-out quality |", "|---|---|---|---|---|---|"]
    for net in NETS:
        method = _chosen(net)
        b = json.loads((OUT / f"build_{net}_{method}.json").read_text())
        q = json.loads((OUT / f"quality_{net}_heldout_{method}.json").read_text())
        t = json.loads((OUT / f"timing_{net}.json").read_text())["summary"]
        for kind in ("float", "int8"):
            cells = []
            for th in (1, 4):
                r = t[f"{kind}_t{th}"]
                d = 2 if r["max"] < 10 else 0
                cells.append(f"{r['median_s_per_1000']:.{d}f} ({r['min']:.{d}f} to {r['max']:.{d}f})")
            if net == "resnet8":
                qual = (f"accuracy {q['accuracy_float']:.2f}%" if kind == "float" else
                        f"accuracy {q['accuracy_int8']:.2f}%, same answer as float on {q['agreement']:.2f}%")
            else:
                qual = "reference" if kind == "float" else (f"PSNR {q['psnr_float']:.1f} dB, LPIPS "
                                                             f"{q['lpips_float']:.3f} against the float picture")
            name = {"float": "float32 (same runtime)", "int8": "8-bit integer"}[kind]
            label = "ResNet-8" if net == "resnet8" else "TAESD-XL decoder"
            lines.append(f"| {label} | {name} | {_size(b['bytes_' + kind])} | {cells[0]} | {cells[1]} | {qual} |")
        speed = []
        for th in (1, 4):
            r = t[f"speedup_t{th}"]
            word = "no measurable difference" if r["min"] < 1 < r["max"] else f"{r['median']:.1f}x faster"
            speed.append(f"{word} (ratio {r['min']:.1f} to {r['max']:.1f})")
        lines.append(f"| | 8-bit against float | {b['bytes_float'] / b['bytes_int8']:.1f}x smaller | {speed[0]} | "
                     f"{speed[1]} | |")
    return lines


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["build", "quality", "choose", "time", "profile", "table"])
    p.add_argument("--net", choices=NETS)
    p.add_argument("--method", choices=METHODS)
    p.add_argument("--split", choices=["dev", "heldout"], default="dev")
    p.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--warmup", type=int, default=20)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.step == "build":
        print(json.dumps(build(a.net, a.method), indent=1))
    elif a.step == "quality":
        print(json.dumps(quality(a.net, a.method or _chosen(a.net), a.split), indent=1))
    elif a.step == "choose":
        print(json.dumps(choose(), indent=1))
    elif a.step == "time":
        print(json.dumps(timing(a.net, a.threads, a.repeats, a.warmup)["summary"], indent=1))
    elif a.step == "profile":
        print(json.dumps(profile(a.net, 50 if a.net == "resnet8" else 5), indent=1))
    else:
        details = ROOT / "docs/DETAILS.md"
        text = details.read_text(encoding="utf-8")
        head, rest = text.split("<!-- int8:start -->", 1)
        _, tail = rest.split("<!-- int8:end -->", 1)
        details.write_text(head + "<!-- int8:start -->\n" + "\n".join(table()) + "\n<!-- int8:end -->" + tail,
                           encoding="utf-8")
        print("\n".join(table()))


if __name__ == "__main__":
    main()
