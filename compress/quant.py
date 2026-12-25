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


def quantise_dynamic(src: Path, dst: Path):
    """int8 weights, activations stay float and are quantised on the fly (no calibration data needed)."""
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8)
    return dst


def quantise_static(src: Path, dst: Path, calib_batches: list[np.ndarray], per_channel: bool = True):
    """int8 weights and activations; activation ranges measured on a few hundred training images."""
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    pre = dst.with_suffix(".pre.onnx")
    quant_pre_process(str(src), str(pre))
    quantize_static(str(pre), str(dst), _Calib(calib_batches), quant_format=QuantFormat.QDQ,
                    per_channel=per_channel, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax)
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
