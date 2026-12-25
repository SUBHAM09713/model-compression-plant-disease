"""Magnitude pruning and knowledge distillation."""
from __future__ import annotations

import gzip
import io

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune


def prunable(model: nn.Module):
    return [(m, "weight") for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


def global_prune(model: nn.Module, amount: float):
    """Zero the `amount` share of conv/linear weights with the smallest magnitude, across the whole network.

    The masks stay attached (so fine-tuning keeps pruned weights at zero) until `finalise` is called."""
    prune.global_unstructured(prunable(model), pruning_method=prune.L1Unstructured, amount=amount)
    return model


def finalise(model: nn.Module):
    for m, name in prunable(model):
        if prune.is_pruned(m):
            prune.remove(m, name)
    return model


def sparsity(model: nn.Module) -> float:
    w = [m.weight for m, _ in prunable(model)]
    return float(sum((x == 0).sum().item() for x in w) / sum(x.numel() for x in w))


def size_mb(model: nn.Module, compress: bool = False) -> float:
    """Size of the saved weights; with compress=True, gzipped (zeros compress, which is the only
    storage win unstructured pruning gives without a sparse format)."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    raw = buf.getvalue()
    return round(len(gzip.compress(raw, 6) if compress else raw) / 1e6, 2)


def kd_loss(student_logits, teacher_logits, labels, T: float = 4.0, alpha: float = 0.7):
    """Hinton et al. 2015: match the teacher's softened probabilities (scaled by T²) plus the usual label loss."""
    soft = F.kl_div(F.log_softmax(student_logits / T, 1), F.softmax(teacher_logits / T, 1), reduction="batchmean")
    return alpha * soft * T * T + (1 - alpha) * F.cross_entropy(student_logits, labels)
