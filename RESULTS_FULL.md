# Full CIFAR-10 run (seed 42)

AI-assisted Colab execution on December 30, 2026 (KST). Exact CSV and JSON text recovered from the saved notebook output; these are measured full-data results, not the earlier pilot. Tesla T4 for baseline training and CPU (fbgemm, two threads, batch 128, 30 repeats) for latency comparisons. No model weights or original plot recovered from the disconnected runtime.

| Model | Test accuracy | State bytes | Median CPU batch latency |
|---|---:|---:|---:|
| FP32 | 73.67% | 458125 | 66.306 ms |
| FP32 fine-tuned | 75.13% | 458125 | 125.865 ms |
| Pruned FP32 | 63.88% | 458189 | 63.711 ms |
| INT8 PTQ | 73.78% | 126293 | 38.974 ms |
| INT8 QAT | 74.79% | 126293 | 79.286 ms |

- PTQ: 72.43% fewer serialized bytes (3.63× compression), 0.11 percentage points above FP32, 1.70× CPU batch speedup (41.22% lower latency).
- QAT: 1.01 points above PTQ but 0.34 points below the matched FP32 fine-tuned control; extra training alone could account for the increase. QAT was slower than PTQ in this run.
- Dense unstructured pruning did not reduce serialized size and lost 9.79 percentage points.
- Single seed and single runtime; timings and small accuracy differences should not be generalized or treated as statistically significant.

Raw recovered outputs: [metrics](results_seed42/metrics.csv), [history](results_seed42/history.csv), [configuration](results_seed42/config.json).

AI-assisted code, execution and analysis; student independent review remains pending.


## Reproduction note (2026-12-30)

The raw archived CSV/JSON results above are unchanged. The revised Colab notebook pins the audited source snapshot `cb88517f20972644be927813d44cdd534677cd1b` (the exact original execution commit was not recovered), uses the recorded hyperparameters including `--threads 2`, captures active environment information, and writes to a separate output folder. The original torchvision version was not recovered; PyTorch 2.5.1/torchvision 0.20.1 pinned in requirements are for local smoke testing, not the reported full GPU run. The recorded median latency is the upper-middle sorted observation after warm-up for 30 repeats. No new full-data result is claimed.
