"""CIFAR-10: compare FP32, pruned, PTQ, QAT and a float fine-tuning control."""
import argparse
import copy
import csv
import io
import json
import platform
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.ao import quantization as aq
from torch.nn.utils import prune
from torch.utils.data import DataLoader, Subset, TensorDataset


class CNN(nn.Module):
    """QuantStub/DeQuantStub mark the boundary of integer inference."""

    def __init__(self):
        super().__init__()
        self.quant = aq.QuantStub()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.relu2 = nn.ReLU()
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.relu3 = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(128 * 4 * 4, 10)
        self.dequant = aq.DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.pool(self.relu1(self.conv1(x)))
        x = self.pool(self.relu2(self.conv2(x)))
        x = self.pool(self.relu3(self.conv3(x)))
        return self.dequant(self.fc(torch.flatten(x, 1)))

    def fuse(self, qat=False):
        # Fuse Conv + ReLU so converted models use quantized fused kernels.
        pairs = [["conv1", "relu1"], ["conv2", "relu2"], ["conv3", "relu3"]]
        (aq.fuse_modules_qat if qat else aq.fuse_modules)(self, pairs, inplace=True)


def seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loaders(args):
    if args.synthetic:
        # Synthetic data checks execution only; never a CIFAR-10 result.
        g = torch.Generator().manual_seed(args.seed)
        ds = TensorDataset(torch.randn(96, 3, 32, 32, generator=g),
                           torch.randint(10, (96,), generator=g))
        train, val, test = (Subset(ds, list(range(a, b))) for a, b in [(0, 64), (64, 80), (80, 96)])
    else:
        from torchvision import datasets, transforms
        tf = transforms.Compose([transforms.ToTensor(),
                 transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))])
        base = datasets.CIFAR10(args.data, train=True, download=True, transform=tf)
        test = datasets.CIFAR10(args.data, train=False, download=True, transform=tf)
        idx = torch.randperm(len(base), generator=torch.Generator().manual_seed(args.seed)).tolist()
        train, val = Subset(base, idx[5000:]), Subset(base, idx[:5000])
        if args.quick:
            train, val, test = Subset(train, range(1024)), Subset(val, range(256)), Subset(test, range(256))
    return train, val, test


def loader(ds, args, shuffle=False):
    return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(args.seed), num_workers=0)


@torch.no_grad()
def evaluate(model, dl, device):
    model.eval()
    correct = total = 0
    loss = 0.
    for x, y in dl:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        correct += (logits.argmax(1) == y).sum().item()
        loss += nn.functional.cross_entropy(logits, y, reduction="sum").item()
        total += y.numel()
    return 100 * correct / total, loss / total


def fit(model, ds, val, args, epochs, device, tag, history, lr):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_acc, best = -1., None
    for epoch in range(epochs):
        model.train()
        for x, y in loader(ds, args, True):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(x.to(device)), y.to(device))
            loss.backward()
            opt.step()
        # Observers should not update on validation images during QAT.
        if tag == "qat":
            model.apply(aq.disable_observer)
        acc, loss = evaluate(model, loader(val, args), device)
        if tag == "qat":
            model.apply(aq.enable_observer)
        history.append(dict(model=tag, epoch=epoch + 1, val_accuracy=acc, val_loss=loss))
        if acc > best_acc:
            best_acc, best = acc, copy.deepcopy(model.state_dict())
        print(tag, epoch + 1, "validation accuracy:", round(acc, 2))
    model.load_state_dict(best)
    return model.cpu().eval()


def int8_ptq(base, train, args):
    # PTQ estimates activation ranges using training images, without gradient updates.
    m = copy.deepcopy(base).eval()
    m.fuse()
    m.qconfig = aq.get_default_qconfig(args.backend)
    aq.prepare(m, inplace=True)
    with torch.no_grad():
        for i, (x, _) in enumerate(loader(train, args)):
            if i >= args.calibration_batches:
                break
            m(x)
    return aq.convert(m, inplace=False).eval()


def int8_qat(base, train, val, args, history):
    # QAT simulates rounding/clipping in training; convert to real INT8 afterward.
    m = copy.deepcopy(base).train()
    m.fuse(qat=True)
    m.qconfig = aq.get_default_qat_qconfig(args.backend)
    aq.prepare_qat(m, inplace=True)
    m = fit(m, train, val, args, args.finetune_epochs, "cpu", "qat", history, 1e-4)
    m.apply(aq.disable_observer)
    return aq.convert(m.eval(), inplace=False).eval()


def pruned_model(base, amount):
    m = copy.deepcopy(base)
    for layer in m.modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            prune.l1_unstructured(layer, name="weight", amount=amount)
            prune.remove(layer, "weight")
    # Zero weights remain in a dense tensor: no automatic size or speed guarantee.
    return m.eval()


@torch.no_grad()
def benchmark(model, x, repeats):
    model.eval()
    for _ in range(5):
        model(x)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model(x)
        times.append((time.perf_counter() - start) * 1000)
    return sorted(times)[len(times) // 2]


def state_size(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return len(buf.getvalue())


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="results")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--finetune-epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--calibration-batches", type=int, default=32)
    p.add_argument("--prune-ratio", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--backend", default="fbgemm", choices=["fbgemm", "qnnpack"])
    p.add_argument("--quick", action="store_true")
    p.add_argument("--synthetic", action="store_true")
    args = p.parse_args()
    if min(args.epochs, args.finetune_epochs, args.batch_size, args.calibration_batches, args.threads, args.repeats) < 1 or not 0 <= args.prune_ratio < 1:
        p.error("Positive counts and 0 <= prune-ratio < 1 required.")
    if args.backend not in torch.backends.quantized.supported_engines:
        p.error("Quantized backend unavailable; try --backend qnnpack.")
    torch.backends.quantized.engine = args.backend
    torch.set_num_threads(args.threads)
    seed_all(args.seed)
    train, val, test = make_loaders(args)
    history = []
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = fit(CNN(), train, val, args, args.epochs, device, "fp32", history, 1e-3)
    # Control: additional FP32 training distinguishes QAT from extra optimization steps.
    control = fit(copy.deepcopy(base), train, val, args, args.finetune_epochs, "cpu", "fp32_finetuned", history, 1e-4)
    models = {"fp32": base, "fp32_finetuned": control,
              "pruned_fp32": pruned_model(base, args.prune_ratio),
              "int8_ptq": int8_ptq(base, train, args),
              "int8_qat": int8_qat(base, train, val, args, history)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    test_dl = loader(test, args)
    x, _ = next(iter(test_dl))
    rows = []
    for name, model in models.items():
        accuracy, loss = evaluate(model, test_dl, "cpu")
        ms = benchmark(model, x, args.repeats)
        rows.append(dict(model=name, accuracy_pct=accuracy, loss=loss,
                         state_bytes=state_size(model), median_batch_ms=ms,
                         benchmark_batch_size=len(x), test_examples=len(test)))
        torch.save(model.state_dict(), out / (name + ".pt"))
        print(rows[-1])
    write_csv(out / "metrics.csv", rows)
    write_csv(out / "history.csv", history)
    (out / "config.json").write_text(json.dumps(dict(vars(args), torch=str(torch.__version__),
        platform=platform.platform(), train_device=device, train_examples=len(train),
        validation_examples=len(val), test_examples=len(test)), indent=2))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, metric, title in zip(axes, ["accuracy_pct", "state_bytes", "median_batch_ms"],
                                ["Accuracy (%)", "State size (bytes)", "Median CPU batch (ms)"]):
        ax.bar([r["model"] for r in rows], [r[metric] for r in rows])
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=40)
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
