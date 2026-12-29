# Real-data pilot — Colab, 2026-12-30 (KST)

AI-assisted execution; not the full study or evidence of independent student research. Source: observed Colab cell output and configuration.

- CIFAR-10, seed 42, 1,024 train / 256 validation / 256 test examples; 1 baseline and 1 fine-tuning epoch; batch 128; 50% unstructured pruning; train CPU; 1 CPU thread; FBGEMM; median of 30 timed repetitions.
- PyTorch 2.14.1+cpu, torchvision 0.29.1+cpu; Linux x86_64.

```csv
model,accuracy_pct,loss,state_bytes,median_batch_ms,benchmark_batch_size,test_examples
fp32,23.828125,2.155508279800415,458125,107.03205100003288,128,256
fp32_finetuned,26.5625,2.108033299446106,458125,161.06236299992815,128,256
pruned_fp32,22.65625,2.1930582523345947,458189,108.71404799991069,128,256
int8_ptq,22.65625,2.155483841896057,126293,47.37766599987481,128,256
int8_qat,25.78125,2.108847498893738,126293,48.22663200002353,128,256
```

PTQ state bytes decreased by 72.43% versus FP32, with median CPU batch latency 107.03 to 47.38 ms and test accuracy 23.83 to 22.66%. QAT accuracy 25.78% is below the extra-training FP32 control (26.56%). No storage or latency improvement was observed for dense unstructured pruning versus FP32 in this pilot. The small subset and single epoch do not support a general accuracy or latency claim. The full 10-epoch study was interrupted to run the other project's pilot; full results and independent student review remain incomplete.

Reproduction: `python experiment.py --quick --epochs 1 --finetune-epochs 1 --out results_pilot` (using native Colab PyTorch/torchvision instead of the incompatible older pin).
