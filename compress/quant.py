"""ONNX export and int8 quantisation with ONNX Runtime (what a phone or a small server would run)."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch


def export_onnx(model: torch.nn.Module, path: Path, size: int = 224):
    model = model.eval().cpu()
    x = torch.randn(1, 3, size, size)
    kw = dict(input_names=["image"], output_names=["logits"], opset_version=17,
              dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}})
    try:
        torch.onnx.export(model, x, str(path), dynamo=False, **kw)   # classic exporter: simplest graph
    except TypeError:                                                 # older torch without the dynamo flag
        torch.onnx.export(model, x, str(path), **kw)
    return path


class _Calib:
    """Feeds calibration batches to ONNX Runtime's static quantiser."""

    def __init__(self, batches):
        self.it = iter([{"image": b} for b in batches])

    def get_next(self):
        return next(self.it, None)


def quantise_dynamic(src: Path, dst: Path, linear_only: bool = False):
    """int8 weights, activations quantised on the fly (no calibration data needed).

    ONNX Runtime recommends this for transformer/RNN models (MatMul-heavy); on a CNN it also turns every
    convolution into ConvInteger. linear_only=True restricts it to MatMul/Gemm, the recommended use."""
    from onnxruntime.quantization import QuantType, quantize_dynamic
    kw = {"op_types_to_quantize": ["MatMul", "Gemm"]} if linear_only else {}
    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8, **kw)
    return dst


def _chunk(n_batches: int) -> int:
    """Batches per range update. ONNX Runtime fails ("No data is collected") if the number of batches is an
    exact multiple of it, because the last update then finds nothing left, so pick one that leaves a remainder."""
    return next(k for k in range(3, max(n_batches, 2) + 2) if n_batches % k)


def quantise_static(src: Path, dst: Path, calib_batches: list[np.ndarray], per_channel: bool = True,
                    method: str = "minmax", op_types: list[str] | None = None, percentile: float = 99.99):
    """int8 weights and activations; activation ranges measured on calibration images.

    method: "minmax" (range = observed min/max: one outlier stretches it), "percentile" (clip the top
    0.01%), or "entropy". op_types: quantise only these operator types (e.g. Conv/Gemm/MatMul) and
    keep the rest, such as the squeeze-excitation Sigmoid/Mul, in float."""
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    pre = dst.with_suffix(".pre.onnx")
    quant_pre_process(str(src), str(pre))
    cm = {"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
          "entropy": CalibrationMethod.Entropy}[method]
    if method == "minmax":
        # compute ranges a few batches at a time instead of keeping every intermediate tensor of every
        # calibration image in memory (that needed >8 GB for EfficientNet and was killed)
        extra = {"CalibMaxIntermediateOutputs": _chunk(len(calib_batches))}
    else:
        # histogram calibrators keep all intermediate tensors, so call them with few images
        extra = {"CalibPercentile": percentile} if method == "percentile" else {}
    kw = {"op_types_to_quantize": op_types} if op_types else {}
    quantize_static(str(pre), str(dst), _Calib(calib_batches), quant_format=QuantFormat.QDQ,
                    per_channel=per_channel, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=cm, extra_options=extra, **kw)
    pre.unlink(missing_ok=True)
    return dst


def session(path: Path, threads: int = 1):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def onnx_logits(sess, batch: np.ndarray) -> np.ndarray:
    return sess.run(["logits"], {"image": batch.astype(np.float32)})[0]


def latency_ms(run_one, inputs: list, warmup: int = 10) -> dict:
    """Median and 90th-percentile time for one image (batch of 1)."""
    for x in inputs[:warmup]:
        run_one(x)
    ts = []
    for x in inputs:
        t = time.perf_counter(); run_one(x); ts.append((time.perf_counter() - t) * 1000)
    return {"median_ms": round(float(np.median(ts)), 2), "p90_ms": round(float(np.percentile(ts, 90)), 2)}
