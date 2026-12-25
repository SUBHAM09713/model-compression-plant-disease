"""Compress the plant disease classifier and measure what each method costs and saves.

Needs a clone of github.com/SUBHAM09713/plant-disease-detector next to this repo (or PDD_DIR=path):
its data loading and training code are reused, so the teacher model is the one that repo describes.

  python -m compress.run            # ~1.5 h on an RTX 3050 + laptop CPU, resumable
  SMOKE=1 python -m compress.run    # small subset, a few minutes
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from itertools import islice
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from . import prune_distill as P
from . import quant as Q

ROOT = Path(__file__).resolve().parents[1]
PDD = Path(os.environ.get("PDD_DIR", ROOT.parent / "plant-disease-detector")).resolve()
sys.path.insert(0, str(PDD))
SMOKE = os.environ.get("SMOKE") == "1"
MODELS = ROOT / "models"
CACHE = ROOT / "results" / ("steps_smoke.json" if SMOKE else "steps.json")
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def cached(key, fn):
    c = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    if key not in c:
        t = time.time()
        c[key] = fn()
        c[key]["step_minutes"] = round((time.time() - t) / 60, 1)
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_text(json.dumps(c, indent=1))
        print(key, {k: v for k, v in c[key].items() if k != "preds"}, flush=True)
    return c[key]


def teacher_path():
    """Train the teacher with the plant-disease-detector repo's own recipe (EfficientNet-B0, 2 + 4 epochs)."""
    dst = MODELS / ("teacher_smoke.pt" if SMOKE else "teacher.pt")
    if not dst.exists():
        args = ["--subset", "2000", "--epochs-head", "1", "--epochs-finetune", "1"] if SMOKE else []
        subprocess.run([sys.executable, "-m", "src.train", "--workers", "4", *args], cwd=PDD, check=True)
        MODELS.mkdir(exist_ok=True)
        shutil.copy(PDD / "models" / "plant_disease_model.pt", dst)
    return dst


def load_teacher():
    from src.model import build_model
    ck = torch.load(teacher_path(), map_location="cpu")
    m = build_model(ck["arch"], len(ck["class_names"]), pretrained=False)
    m.load_state_dict(ck["state_dict"])
    return m.eval()


def loaders(batch=64):
    from src.data import load_plantvillage, make_loaders
    return make_loaders(load_plantvillage(), batch_size=batch, subset=2000 if SMOKE else None, num_workers=4)


def limit(dl, n_batches):
    for i, b in enumerate(dl):
        if SMOKE and i >= n_batches:
            break
        yield b


@torch.no_grad()
def eval_torch(model, test_dl, half=False):
    model = model.to(DEV).eval()
    if half:
        model = model.half()
    preds, labels, t, n = [], [], time.time(), 0
    for x, y in limit(test_dl, 5):
        x = x.to(DEV).half() if half else x.to(DEV)
        with torch.autocast("cuda", enabled=(DEV == "cuda" and not half)):
            preds.append(model(x).argmax(1).cpu()); labels.append(y)
        n += len(y)
    if DEV == "cuda":
        torch.cuda.synchronize()
    p, y = torch.cat(preds).numpy(), torch.cat(labels).numpy()
    return {"accuracy": round(float((p == y).mean()), 4), "macro_f1": round(float(f1_score(y, p, average="macro")), 4),
            "gpu_images_per_s": round(n / (time.time() - t)) if DEV == "cuda" else None, "n": int(len(y))}


def eval_onnx(path, test_dl, threads=4):
    s = Q.session(path, threads)
    preds, labels = [], []
    for x, y in limit(test_dl, 5):
        preds.append(Q.onnx_logits(s, x.numpy()).argmax(1)); labels.append(y.numpy())
    p, y = np.concatenate(preds), np.concatenate(labels)
    one = [x[i:i + 1].numpy() for x, _ in islice(test_dl, 4) for i in range(len(x))][: (30 if SMOKE else 200)]
    s1 = Q.session(path, 1)
    return {"accuracy": round(float((p == y).mean()), 4), "macro_f1": round(float(f1_score(y, p, average="macro")), 4),
            "size_mb": round(path.stat().st_size / 1e6, 2), "cpu_1thread": Q.latency_ms(lambda a: Q.onnx_logits(s1, a), one),
            "n": int(len(y))}


def train_student(train_dl, val_dl, teacher=None, epochs=4, lr=1e-3):
    """MobileNetV3-Small from ImageNet weights, full fine-tuning; with a teacher → knowledge distillation."""
    from torchvision import models
    m = models.mobilenet_v3_small(weights="DEFAULT")
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, 38)
    m = m.to(DEV)
    if teacher is not None:
        teacher = teacher.to(DEV).eval()
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * (5 if SMOKE else len(train_dl))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    scaler = torch.amp.GradScaler(enabled=DEV == "cuda")
    best, best_state = -1.0, None
    for ep in range(epochs):
        m.train()
        for x, y in limit(train_dl, 5):
            x, y = x.to(DEV), y.to(DEV)
            with torch.autocast("cuda", enabled=DEV == "cuda"):
                out = m(x)
                if teacher is not None:
                    with torch.no_grad():
                        t_out = teacher(x)
                    loss = P.kd_loss(out.float(), t_out.float(), y)
                else:
                    loss = nn.functional.cross_entropy(out, y, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        v = eval_torch(m, val_dl)["accuracy"]
        print(f"   student{' (KD)' if teacher is not None else ''} epoch {ep + 1}: val acc {v:.4f}", flush=True)
        if v > best:
            best, best_state = v, {k: t.detach().clone() for k, t in m.state_dict().items()}
    m.load_state_dict(best_state)
    return m.eval()


def finetune(model, train_dl, epochs=1, lr=1e-4):
    model = model.to(DEV).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(enabled=DEV == "cuda")
    for _ in range(epochs):
        for x, y in limit(train_dl, 5):
            with torch.autocast("cuda", enabled=DEV == "cuda"):
                loss = nn.functional.cross_entropy(model(x.to(DEV)), y.to(DEV), label_smoothing=0.1)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    return model.eval()


def main():
    t0 = time.time()
    MODELS.mkdir(exist_ok=True)
    train_dl, val_dl, test_dl, names = loaders()
    teacher = load_teacher()
    # 320 validation images for int8 calibration, in batches of 8 to keep memory low
    calib = [b for x, _ in islice(val_dl, 5) for b in np.split(x.numpy(), 8)]
    out = {"classes": len(names)}

    out["fp32 (PyTorch, GPU)"] = cached("fp32", lambda: {**eval_torch(teacher, test_dl), "size_mb": P.size_mb(teacher),
                                                         "params_M": round(sum(p.numel() for p in teacher.parameters()) / 1e6, 2)})
    out["fp16 (PyTorch, GPU)"] = cached("fp16", lambda: {**eval_torch(load_teacher(), test_dl, half=True),
                                                         "size_mb": round(P.size_mb(teacher) / 2, 2)})
    onx = Q.export_onnx(load_teacher(), MODELS / "teacher.onnx")
    out["ONNX fp32 (CPU)"] = cached("onnx_fp32", lambda: eval_onnx(onx, test_dl))
    out["ONNX int8 dynamic, all layers"] = cached("onnx_dyn", lambda: eval_onnx(Q.quantise_dynamic(onx, MODELS / "teacher_dyn.onnx"), test_dl))
    out["ONNX int8 dynamic, linear layer only"] = cached("onnx_dyn_linear", lambda: eval_onnx(
        Q.quantise_dynamic(onx, MODELS / "teacher_dyn_linear.onnx", linear_only=True), test_dl))
    out["ONNX int8 static (calibrated)"] = cached("onnx_static", lambda: eval_onnx(Q.quantise_static(onx, MODELS / "teacher_int8.onnx", calib), test_dl))

    prune_res = {}
    for amount in (0.3, 0.5, 0.7, 0.9):
        def pr(amount=amount, ft=False):
            m = P.global_prune(load_teacher(), amount)
            if ft:
                m = finetune(m, train_dl)
            m = P.finalise(m)
            return {**eval_torch(m, test_dl), "sparsity": round(P.sparsity(m), 3), "gzip_mb": P.size_mb(m, compress=True)}
        prune_res[f"{int(amount * 100)}%"] = cached(f"prune_{amount}", pr)
        if amount >= 0.5:
            prune_res[f"{int(amount * 100)}% + 1 epoch fine-tune"] = cached(f"prune_{amount}_ft", lambda a=amount: pr(a, ft=True))
    prune_res["dense (gzip)"] = {"accuracy": out["fp32 (PyTorch, GPU)"]["accuracy"], "gzip_mb": P.size_mb(teacher, compress=True)}
    out["pruning"] = prune_res

    def student(kd):
        f = MODELS / f"student_{'kd' if kd else 'plain'}{'_smoke' if SMOKE else ''}.pt"
        if f.exists():
            from torchvision import models
            m = models.mobilenet_v3_small(); m.classifier[3] = nn.Linear(m.classifier[3].in_features, 38)
            m.load_state_dict(torch.load(f)); return m.eval()
        m = train_student(train_dl, val_dl, teacher=load_teacher() if kd else None)
        torch.save(m.state_dict(), f)
        return m
    for kd in (False, True):
        key = "MobileNetV3-Small, distilled from the teacher" if kd else "MobileNetV3-Small, trained on labels only"
        out[key] = cached(f"student_{kd}", lambda kd=kd: {**eval_torch(student(kd), test_dl), "size_mb": P.size_mb(student(kd)),
                                                           "params_M": round(sum(p.numel() for p in student(kd).parameters()) / 1e6, 2)})
    so = Q.export_onnx(student(True), MODELS / "student_kd.onnx")
    out["student (distilled), ONNX fp32 (CPU)"] = cached("student_onnx", lambda: eval_onnx(so, test_dl))
    out["student (distilled), ONNX int8 static (CPU)"] = cached("student_int8", lambda: eval_onnx(Q.quantise_static(so, MODELS / "student_kd_int8.onnx", calib), test_dl))

    # int8 static quantisation lost a lot of accuracy with the defaults, so try the standard fixes
    small_calib = calib[:4]                                         # 32 images for the histogram calibrators (memory)
    heavy = ["Conv", "Gemm", "MatMul"]
    fixes = {}
    for tag, path in (("teacher", onx), ("student", so)):
        for name, kw, cal in (("MinMax, Conv/Gemm only", dict(op_types=heavy), calib),
                              ("Percentile 99.99, Conv/Gemm only", dict(method="percentile", op_types=heavy), small_calib),
                              ("Entropy, Conv/Gemm only", dict(method="entropy", op_types=heavy), small_calib)):
            key = f"fix|{tag}|{name}"

            def attempt(p=path, kw=kw, cal=cal, key=key):
                dst = MODELS / (key.replace("|", "_").replace(" ", "").replace(",", "").replace("/", "") + ".onnx")
                try:
                    return eval_onnx(Q.quantise_static(p, dst, cal, **kw), test_dl)
                except Exception as e:                              # record, don't lose the rest of the run
                    return {"error": f"{type(e).__name__}: {str(e)[:200]}"}
            fixes[f"{tag}: {name}"] = cached(key, attempt)
    out["int8 fixes"] = fixes

    out["minutes"] = round((time.time() - t0) / 60, 1)
    (ROOT / "results" / ("metrics_smoke.json" if SMOKE else "metrics.json")).write_text(json.dumps(out, indent=1))
    from .plots import make_all
    make_all(out, ROOT / "assets")
    print("done in", out["minutes"], "min")


if __name__ == "__main__":
    main()
