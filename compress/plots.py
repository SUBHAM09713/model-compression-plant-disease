from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def tradeoff(out, path):
    """Accuracy against one-image CPU latency, bubble area ~ file size."""
    pts = {k: v for k, v in out.items() if isinstance(v, dict) and "cpu_1thread" in v}
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for (k, v), c in zip(pts.items(), ["#2f6fdd", "#7fa6ec", "#1a3f8f", "#2e9e6e", "#1d6b49"]):
        ax.scatter(v["cpu_1thread"]["median_ms"], 100 * v["accuracy"], s=40 + 12 * v["size_mb"], color=c, alpha=0.85, label=f"{k}  ({v['size_mb']} MB)")
    ax.set_xlabel("CPU time for one image, 1 thread (ms, median)"); ax.set_ylabel("test accuracy (%)")
    ax.set_xlim(left=0); ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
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
