from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def tradeoff(out, path):
    """Accuracy against one-image CPU time for every ONNX variant; circles = EfficientNet-B0, squares = MobileNetV3."""
    pts = {k: v for k, v in out.items() if isinstance(v, dict) and "cpu_1thread" in v}
    pts.update({k: v for k, v in out.get("int8 fixes", {}).items() if "cpu_1thread" in v})
    pts.pop("ONNX int8 dynamic, linear layer only", None)      # same point as fp32 (only the classifier changes)
    short = {"ONNX fp32 (CPU)": "fp32", "ONNX int8 dynamic, all layers": "int8 dynamic, all layers",
             "ONNX int8 dynamic, linear layer only": "int8 dynamic, linear only",
             "ONNX int8 static (calibrated)": "int8 static, MinMax, all ops",
             "student (distilled), ONNX fp32 (CPU)": "fp32",
             "student (distilled), ONNX int8 static (CPU)": "int8 static, MinMax, all ops"}
    fig, ax = plt.subplots(figsize=(9, 5))
    for k, v in pts.items():
        student = k.startswith("student")
        label = short.get(k, k.split(": ", 1)[-1].replace("Percentile 99.99", "int8 static, percentile")
                          .replace("MinMax", "int8 static, MinMax").replace("Entropy", "int8 static, entropy"))
        good = v["accuracy"] > 0.95
        ax.scatter(v["cpu_1thread"]["median_ms"], 100 * v["accuracy"], marker="s" if student else "o", s=60,
                   color=("#2e9e6e" if student else "#2f6fdd") if good else "#c0392b", zorder=3)
        ax.annotate(f"{label} ({v['size_mb']} MB)", (v["cpu_1thread"]["median_ms"], 100 * v["accuracy"]),
                    textcoords="offset points", xytext=(6, -10) if ("ercentile" in k and not student) or "ntropy" in k else (6, 3),
                    fontsize=6.5, color="0.25")
    ax.set_xscale("log"); ax.set_xticks([3, 5, 10, 20, 50, 100]); ax.set_xticklabels(["3", "5", "10", "20", "50", "100"])
    ax.set_xlabel("CPU time for one image, 1 thread (ms, median, log scale)"); ax.set_ylabel("test accuracy (%)")
    ax.set_ylim(0, 105); ax.grid(alpha=0.3)
    ax.scatter([], [], marker="o", color="#2f6fdd", label="EfficientNet-B0 (4.1 M params)")
    ax.scatter([], [], marker="s", color="#2e9e6e", label="MobileNetV3-Small (1.6 M params)")
    ax.scatter([], [], marker="o", color="#c0392b", label="below 95% accuracy")
    ax.legend(fontsize=8, frameon=False, loc="center right")
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def pruning(out, path):
    pr = out["pruning"]
    xs = [0, 30, 50, 70, 90]
    base = 100 * pr["dense (gzip)"]["accuracy"]
    no_ft = [base] + [100 * pr[f"{x}%"]["accuracy"] for x in xs[1:]]
    ft = {x: 100 * pr[f"{x}% + 1 epoch fine-tune"]["accuracy"] for x in (50, 70, 90) if f"{x}% + 1 epoch fine-tune" in pr}
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(xs, no_ft, "o-", color="#c0392b", label="pruned, no retraining")
    ax.plot([0] + list(ft), [base] + list(ft.values()), "s-", color="#2e9e6e", label="pruned + 1 epoch fine-tune")
    for x, y in zip(xs, no_ft):
        ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(4, -12), fontsize=7, color="#c0392b")
    ax.set_xlabel("share of conv/linear weights set to zero (%)"); ax.set_ylabel("test accuracy (%)")
    ax.set_ylim(0, 102); ax.grid(alpha=0.3); ax.legend(fontsize=8, frameon=False, loc="lower left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def make_all(out, outdir: Path):
    outdir.mkdir(exist_ok=True)
    tradeoff(out, outdir / "tradeoff.png")
    pruning(out, outdir / "pruning.png")
