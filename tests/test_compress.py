import numpy as np
import torch
import torch.nn as nn

from compress import prune_distill as P
from compress import quant as Q


def tiny():
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.SiLU(), nn.AdaptiveAvgPool2d(1),
                         nn.Flatten(), nn.Linear(8, 5)).eval()


def test_onnx_export_and_int8_match_pytorch(tmp_path):
    m = tiny()
    x = np.random.default_rng(0).normal(size=(4, 3, 32, 32)).astype(np.float32)
    ref = m(torch.from_numpy(x)).detach().numpy()
    f = Q.export_onnx(m, tmp_path / "m.onnx", size=32)
    out = Q.onnx_logits(Q.session(f), x)
    assert np.allclose(ref, out, atol=1e-4)
    dyn = Q.quantise_dynamic(f, tmp_path / "d.onnx")
    st = Q.quantise_static(f, tmp_path / "s.onnx", [x, x])
    for g in (dyn, st):
        q = Q.onnx_logits(Q.session(g), x)
        assert q.shape == ref.shape and np.abs(q - ref).max() < 0.2 * np.abs(ref).max() + 0.05


def test_global_pruning_hits_target_and_survives_finalise():
    m = P.global_prune(tiny(), 0.6)
    P.finalise(m)
    assert abs(P.sparsity(m) - 0.6) < 0.02
    assert not any(n.endswith("_orig") for n, _ in m.named_parameters())


def test_pruned_weights_compress_better():
    dense = nn.Linear(256, 256)
    sparse = P.finalise(P.global_prune(nn.Sequential(nn.Linear(256, 256)), 0.9))
    assert P.size_mb(sparse, compress=True) < 0.5 * P.size_mb(dense, compress=True)


def test_kd_loss_zero_when_student_matches_teacher_and_labels_ignored():
    t = torch.randn(8, 5)
    y = t.argmax(1)
    assert P.kd_loss(t, t, y, alpha=1.0).item() < 1e-6
    assert P.kd_loss(torch.zeros(8, 5), t, y, alpha=1.0).item() > 0


def test_latency_reports_median():
    r = Q.latency_ms(lambda a: a * 2, [np.ones(3)] * 20, warmup=2)
    assert set(r) == {"median_ms", "p90_ms"}


def test_calibration_chunk_never_divides_batch_count():
    for n in range(1, 50):
        k = Q._chunk(n)
        assert k >= 3 and n % k != 0
