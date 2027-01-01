"""Standard 8-bit integer models with ONNX Runtime (not the rounding method of this project).

Follows the ONNX Runtime quantization guide: export to ONNX, pre-process (shape inference and graph optimization,
which fuses what can be fused), then static quantization in QDQ format with unsigned 8-bit activations, signed
8-bit weights and per-channel weight scales, calibrated on the same calibration images as the rest of the project. The float model
goes through the same pre-processing and runs in the same runtime with the same settings, so the baseline
is the optimized float32 build, not plain PyTorch.
"""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

INPUT = "x"
CALIBRATION = {"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
               "entropy": CalibrationMethod.Entropy}


def export_float(net: torch.nn.Module, example: torch.Tensor, path: Path, spatial: bool = False) -> Path:
    """Export with a free batch size (and free height and width if `spatial`), then pre-process as the guide
    recommends. Returns the pre-processed file."""
    raw = path.with_name(path.stem + "_raw.onnx")
    axes = {0: "n", 2: "h", 3: "w"} if spatial else {0: "n"}
    torch.onnx.export(net.eval(), (example,), str(raw), input_names=[INPUT], output_names=["y"],
                      dynamic_axes={INPUT: axes, "y": axes}, opset_version=17, dynamo=False)
    quant_pre_process(str(raw), str(path), skip_symbolic_shape=True)
    raw.unlink()
    return path


class _Reader(CalibrationDataReader):
    def __init__(self, batches: list[np.ndarray]) -> None:
        self._it: Iterator[np.ndarray] = iter(batches)

    def get_next(self) -> dict[str, np.ndarray] | None:
        item = next(self._it, None)
        return None if item is None else {INPUT: item}


def quantize(float_path: Path, out: Path, batches: list[np.ndarray], method: str) -> Path:
    """Static QDQ quantization, U8 activations and S8 weights, per-channel weights. The guide's default S8S8 left
    6 of the 9 ResNet-8 convolutions in float after the runtime's graph fusion on this ONNX Runtime; U8S8 turns all 9
    into integer kernels. The guide warns of U8S8 saturation only on CPUs without VNNI; the timing CPU (Intel Core Ultra 7 255H) has AVX-VNNI."""
    extra = {"CalibPercentile": 99.999} if method == "percentile" else {}
    quantize_static(str(float_path), str(out), _Reader([b.astype(np.float32) for b in batches]),
                    quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    per_channel=True, calibrate_method=CALIBRATION[method], extra_options=extra)
    return out


def runner(path: Path, threads: int, optimized_copy: Path | None = None,
            profile: bool = False) -> ort.InferenceSession:
    """Same settings for float and int8: all graph optimizations, fixed thread count, CPU only."""
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.log_severity_level = 3
    if optimized_copy is not None:
        so.optimized_model_filepath = str(optimized_copy)
    so.enable_profiling = profile
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def run(sess: ort.InferenceSession, x: np.ndarray) -> np.ndarray:
    return sess.run(None, {INPUT: x.astype(np.float32, copy=False)})[0]


def op_counts(path: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for node in onnx.load(str(path)).graph.node:
        counts[node.op_type] = counts.get(node.op_type, 0) + 1
    return dict(sorted(counts.items()))
