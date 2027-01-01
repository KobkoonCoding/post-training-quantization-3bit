"""Reproduce the published MLPerf Tiny ResNet-8 accuracy with our PyTorch port of the reference Keras file.
Published: 87.0% on the 200 official performance samples (MLPerf Tiny v0.7, arXiv 2106.07597).
Writes results/checks/float_accuracy.json."""
import json
from pathlib import Path

import numpy as np
import torch

from kround import resnet8

ROOT = Path(__file__).resolve().parents[1]
net = resnet8.load(ROOT / "models/pretrainedResnet.h5")
x, y = resnet8.cifar(ROOT / "data/cifar/cifar-10-batches-bin", "test")
with torch.no_grad():
    pred = torch.cat([net(b).argmax(1) for b in x.split(1000)])
idx = np.load(ROOT / "data/mlperf/perf_samples_idxs.npy", allow_pickle=False)
out = {"test_accuracy": float((pred == y).float().mean()), "perf200_accuracy": float((pred[idx] == y[idx]).float().mean()),
       "published_perf200": 0.870, "source": "MLPerf Tiny v0.7, arXiv 2106.07597"}
(ROOT / "results/checks").mkdir(parents=True, exist_ok=True)
(ROOT / "results/checks/float_accuracy.json").write_text(json.dumps(out, indent=1))
print(out)
