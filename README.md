# Compressing the plant disease model: quantisation, pruning and distillation

![tests](https://github.com/SUBHAM09713/model-compression-plant-disease/actions/workflows/tests.yml/badge.svg)

How small and fast can my [plant disease classifier](https://github.com/SUBHAM09713/plant-disease-detector) (EfficientNet-B0, 38 leaf diseases) get before it stops being accurate? This repo tries the standard compression methods on it, each scored on all **10,709 test images**, with file size and CPU time per photo (1 thread, batch of 1, which is roughly what a phone does). It's the groundwork for running the model on Android.

The teacher is retrained here with the original repo's own recipe (2 + 4 epochs) and reaches **99.27%**. The original run reached 99.42%; the difference is normal run-to-run variation.

## Results

![trade-off](assets/tradeoff.png)

| Model / method | Accuracy | Size | CPU, 1 photo |
|---|---|---|---|
| EfficientNet-B0, PyTorch fp32 (GPU) | 99.27% | 16.5 MB | – |
| EfficientNet-B0, fp16 (GPU) | 99.28% | 8.3 MB | – |
| EfficientNet-B0, ONNX fp32 | 99.29% | 16.2 MB | 23.7 ms |
| ONNX int8 *dynamic*, all layers | **7.0%** | 4.4 MB | 123 ms |
| ONNX int8 dynamic, linear layer only | 99.28% | 16.1 MB | 23.9 ms |
| ONNX int8 *static*, MinMax calibration, all ops | 70.1% | 4.9 MB | **14.0 ms** |
| ONNX int8 static, MinMax, Conv/Gemm only | 72.0% | 4.8 MB | 28.3 ms |
| ONNX int8 static, entropy, Conv/Gemm only | 70.5% | 4.8 MB | 29.4 ms |
| **ONNX int8 static, percentile 99.99%, Conv/Gemm only** | **98.38%** | **4.8 MB** | 29.1 ms |
| **MobileNetV3-Small, trained on labels** (1.56 M params) | **99.41%** | 6.4 MB | – |
| MobileNetV3-Small, distilled from EfficientNet | 99.06% | 6.4 MB | – |
| MobileNetV3-Small (distilled), ONNX fp32 | 99.05% | 6.2 MB | **3.7 ms** |
| MobileNetV3-Small, ONNX int8 static (4 calibration variants) | 12–33% | 1.9 MB | 4.2–5.0 ms |

What I learned:

1. **The best compression was a smaller model, not a compressed big one.** MobileNetV3-Small with 2.6× fewer parameters scores 99.41% (higher than the teacher), and on the CPU it's **6× faster** (3.7 ms vs 23.7 ms). Its size is 6.2 MB as float32, and nothing below had to be given up.
2. **int8 quantisation is fragile, and the calibration method decides whether it works.** With ONNX Runtime's defaults (MinMax ranges), EfficientNet drops from 99.3% to 70.1%. The usual culprit is a few extreme activation values: MinMax stretches the int8 range to cover them, leaving too little precision for the normal values. **Clipping the top 0.01% (percentile calibration) brings it back to 98.38%**, at 3.4× smaller. Entropy calibration and leaving the squeeze-excitation layers in float didn't help.
3. **But accurate int8 wasn't faster here.** The only fully int8 model (14 ms) was the inaccurate one. The accurate version only quantises the convolutions, so the graph keeps converting between int8 and float around every other operation, and on this x86 laptop CPU it ends up slower than float (29 vs 24 ms). Phones have different int8 kernels, so this needs measuring on the actual device (project 45).
4. **"Dynamic" int8 is the wrong tool for a CNN.** ONNX Runtime's dynamic mode is meant for transformer-style matrix multiplications. Applied to every layer of a CNN, it turned the convolutions into a slow integer path: 5× slower and 7% accuracy. Restricted to the one linear layer (the recommended use), it changes almost nothing.
5. **MobileNetV3 doesn't survive post-training int8 at all** (12–33% with every calibration method I tried). It's known to be hard to quantise because of its hard-swish activations and squeeze-excitation blocks. It would need quantisation-aware training, where the model learns with int8 rounding in the loop.
6. **Distillation didn't help, because the teacher wasn't better than the student.** The distilled student scored 99.06% vs 99.41% for the same model trained on labels alone (single runs). Distillation pays off when the teacher knows something the student can't learn by itself; here the student already matched the teacher.

### Pruning

Global magnitude pruning: zero the smallest weights across all convolution and linear layers, then optionally retrain for one epoch with the zeros kept.

![pruning](assets/pruning.png)

| Weights removed | No retraining | + 1 epoch fine-tune | Size (gzip) |
|---|---|---|---|
| 0% | 99.27% | – | 15.3 MB |
| 30% | 98.89% | – | 12.0 MB |
| 50% | 85.96% | **99.09%** | 9.4 MB |
| 70% | 41.70% | **98.71%** | 6.6 MB |
| 90% | 3.08% | 70.79% | 3.4 MB |

One epoch of retraining is enough to remove 70% of the weights for a 0.6-point loss. These zeros only save space when the file is compressed (gzip numbers above). Ordinary GPU and CPU kernels still multiply by every zero, so the pruned model isn't faster, which is why speed isn't in this table. Getting speed from pruning needs *structured* pruning (removing whole channels) or sparse kernels.

## Recommendation for the Android app

MobileNetV3-Small in float32 (or float16 on devices that support it): 99.4% accuracy, 6 MB, under 4 ms per photo on a laptop CPU core. EfficientNet int8 with percentile calibration (98.4%, 4.8 MB) is the fallback if size matters more than speed.

## How it works

- `compress/run.py`: retrains the teacher with the plant-disease-detector code (cloned next to this repo), then runs every method. Each finished step is cached in `results/steps.json`, so an interrupted run resumes.
- `compress/quant.py`: ONNX export, dynamic and static int8 with ONNX Runtime (QDQ format, per-channel weights), latency measurement.
- `compress/prune_distill.py`: global L1 pruning, sparsity, compressed size, and the distillation loss (Hinton et al., temperature 4, α = 0.7).
- Two ONNX Runtime problems I ran into and worked around, both with tests:
  - Static calibration keeps every intermediate activation of every calibration image in memory, more than 8 GB for EfficientNet with 320 images, and the process was killed. Ranges are now computed a few batches at a time.
  - That option crashes ("No data is collected") when the number of batches is an exact multiple of the chunk size, so the chunk size is chosen to leave a remainder.

## Run it

```bash
git clone https://github.com/SUBHAM09713/plant-disease-detector ../plant-disease-detector
pip install -r requirements.txt -r ../plant-disease-detector/requirements.txt
python -m compress.run          # ~75 min on an RTX 3050 + laptop CPU; SMOKE=1 for a quick check
pytest -q
```

## Limitations

- CPU timings are from one x86 laptop core in WSL, not a phone. The ranking of int8 vs float may differ on ARM.
- One run per method. Differences of a few tenths of a point (e.g. distilled vs not) are within run-to-run noise.
- PlantVillage photos are lab-style leaf images, so every method looks better here than it would on photos from a field.
- Quantisation-aware training, structured pruning and float16 on the CPU weren't tried.
