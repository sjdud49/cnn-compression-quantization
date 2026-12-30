# CNN Compression and Quantization on CIFAR-10

> **Status:** full CIFAR-10 run completed (seed 42); independent student interpretation and additional-seed replication pending. This is an AI-assisted learning project, not a claim of independently completed research.

## Research questions

Can an image classifier retain accuracy while reducing its storage and inference cost? Does quantization-aware training (QAT) recover accuracy lost by post-training quantization (PTQ), beyond the effect of additional training alone?

## Experimental design

| Model | Intervention |
|---|---|
| FP32 | Baseline CNN trained with cross entropy and Adam |
| FP32 fine-tuned | Same baseline, extra epochs at lower learning rate (QAT control) |
| Pruned FP32 | Magnitude-based unstructured pruning of conv/linear weights |
| INT8 PTQ | Fuse Conv/ReLU, calibrate on training inputs and convert to quantized CPU operators |
| INT8 QAT | Simulate quantization during extra training, then convert to quantized CPU operators |

- CIFAR-10: fixed random 45,000 train / 5,000 validation split; official 10,000 test images only evaluated after training and model selection.
- Calibration uses only training images; checkpoint selection uses validation accuracy. QAT validation freezes activation/weight observers.
- All five methods are evaluated on the same CPU with the same input batch and thread count for inference latency. Training can use GPU for baseline; QAT and its float control use CPU.
- Accuracy, cross-entropy, serialized state_dict bytes and median CPU per-batch latency after warm-up are recorded. File bytes include serialization overhead, not peak memory or FLOPs.
- Unstructured pruning creates zeros in dense tensors; it does **not** automatically reduce model storage or latency.

## Run

[Open in Colab](https://colab.research.google.com/github/sjdud49/cnn-compression-quantization/blob/main/experiment.ipynb)

Use a compatible Python/PyTorch/torchvision environment. The pinned `requirements.txt` (torch 2.5.1 / torchvision 0.20.1) is the local smoke-test environment, not the original GPU full-data environment. For Colab, use the existing compatible GPU-enabled pair; the notebook no longer forces CPU-only PyTorch.

```bash
pip install -r requirements.txt
python -m unittest -v test_smoke
python experiment.py --synthetic --epochs 1 --finetune-epochs 1 --batch-size 8 --calibration-batches 2 --repeats 3 --out results_smoke
python experiment.py --epochs 10 --finetune-epochs 2 --batch-size 128 --calibration-batches 32 --prune-ratio 0.5 --seed 42 --threads 2 --repeats 30 --backend fbgemm --out results_repro_seed42
```

Use `--quick --epochs 1 --finetune-epochs 1` for a small *real-data* code check, not a publishable result. For repeatability, run independent output directories using `--seed 43` and `--seed 44`. On ARM where fbgemm is unavailable, try `--backend qnnpack`. Compare latency only within the same hardware/backend and batch size.


### Re-run provenance

The archived full-data result reports `torch 2.14.1+cu130` and a Tesla T4 training runtime; the exact torchvision version and original executable commit were not recovered. The updated notebook pins the audited source snapshot [`cb88517`](https://github.com/sjdud49/cnn-compression-quantization/commit/cb88517f20972644be927813d44cdd534677cd1b), records the active torch/torchvision/device and exact command in `run_environment.json`, and explicitly matches the archived experiment settings, including two CPU benchmark threads and 30 repeats. It writes into `results_repro_seed42` so the archived `results_seed42` evidence stays unchanged. A re-run on another environment is a replication attempt rather than a guarantee of identical results. The revised notebook has not been run on the full datasets again as part of this documentation correction.

The archived `median_batch_ms` used the upper-middle sorted latency (index `repeats // 2`) after five warm-up calls. With 30 repeats, it is an upper median, rather than the average of the middle two values. The archived timing values are preserved; repeat benchmarking on the same hardware and thread count for robust comparisons.

## Outputs

- `metrics.csv`: test accuracy, loss, state bytes and median inference ms
- `history.csv`: validation accuracy/loss by epoch
- `config.json`: seed, sizes, environment, quantization backend and hyperparameters
- `comparison.png`: bar charts for accuracy, state size and latency
- `*.pt`: model state dictionaries; quantized states need the matching converted architecture to reload

## Results and limitations

### Full CIFAR-10 experiment (2026-12-30)

| Model | Test accuracy | Serialized state bytes | Median CPU latency per 128-image batch |
|---|---:|---:|---:|
| FP32 | 73.67% | 458,125 | 66.31 ms |
| FP32 fine-tuned | 75.13% | 458,125 | 125.87 ms |
| Pruned FP32 | 63.88% | 458,189 | 63.71 ms |
| INT8 PTQ | 73.78% | 126,293 | 38.97 ms |
| INT8 QAT | 74.79% | 126,293 | 79.29 ms |

PTQ reduced serialized storage by 72.43% and median CPU batch latency by 41.22% (1.70× speedup), with a +0.11 percentage-point difference in test accuracy. QAT outperformed PTQ by 1.01 points but remained 0.34 points below the matched FP32 fine-tuning control. Dense pruning did not reduce storage. These are single-seed measurements, not general superiority claims. See [full results, raw outputs and limitations](RESULTS_FULL.md).

### Real-data pilot (2026-12-30)

AI-assisted Colab run on a small CIFAR-10 subset (1,024 train / 256 validation / 256 test, 1 baseline and 1 fine-tuning epoch, seed 42, CPU). These are preliminary measurements, not full dataset results.

| Model | Test accuracy | Serialized state bytes | Median CPU latency per 128-image batch |
|---|---:|---:|---:|
| FP32 | 23.83% | 458,125 | 107.03 ms |
| FP32 fine-tuned | 26.56% | 458,125 | 161.06 ms |
| Pruned FP32 | 22.66% | 458,189 | 108.71 ms |
| INT8 PTQ | 22.66% | 126,293 | 47.38 ms |
| INT8 QAT | 25.78% | 126,293 | 48.23 ms |

PTQ reduced serialized state size by 72.43% and median CPU batch latency by about 55.7% versus FP32 in this run. QAT accuracy remained below the extra-training FP32 control. See [pilot results, settings and reproducibility notes](RESULTS_PILOT.md). The later full-data run is documented above; independent student analysis remains pending.

Synthetic end-to-end run was executed using PyTorch 2.5.1+cpu on 2026-12-28. All five model conditions completed, including actual INT8 conversion, benchmark and CSV/PNG generation. Synthetic random labels have no research meaning; no accuracy claims are made from them. The full CIFAR-10 run is documented above. Variation across seeds remains unmeasured.

The study uses one simple CNN architecture; PTQ and QAT outcomes depend on calibration, backend, hyperparameters and hardware. QAT checkpoint selection uses fake-quantized validation logits, not converted-model validation. No general superiority claims are made. Pruning is not retrained in this comparison. FP16 and distillation are follow-up ideas, not implemented here.

## Study notes

- CNN weights/activations: float to integer with scale and zero point; approximate reconstruction is scale × (q − zero_point).
- PTQ: train first, estimate quantization ranges, convert. QAT: simulate discretization during learning and convert afterward.
- Before reporting: explain Conv/ReLU fusion, calibration, fake quantization, why an FP32 fine-tuning control is needed, why CPU timings are compared on equal settings, and why sparsity is not actual acceleration.
- Complexity: a convolution costs roughly O(H W C_in C_out K²) per image; quantization does not change this operation count, but changes representation and execution kernels.

Dataset: [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html). Source dataset and trained weights are not committed.

**Contribution:** initial code and documentation generated with AI assistance; the full training run and documented analysis were AI-assisted; independent student interpretation and code review remain to be completed.

Korean walkthrough: [STUDY.md](STUDY.md). Three unit tests passed in the local PyTorch 2.5.1 CPU environment on 2026-12-28.
