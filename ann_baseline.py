"""Non-spiking baselines for the MNIST / CIFAR-10 benchmark, with cost measured.

Two roles, two architectures, one protocol:

* ``--arch mlp``  the SNN's *exact* topology (in_dim -> 1000 -> 10).  This is the
  architecture ceiling: it answers "what would this shape do without spikes?".
  Plain input (pixels in [0,1], no normalisation, no augmentation), so it is
  directly comparable to the SNN rows of BENCH_MNIST_CIFAR.md.
* ``--arch cnn``  a normal baseline for the dataset (small VGG-style net, batch
  norm, standard normalisation, random crop + flip for CIFAR).  This answers
  "what is a reasonable non-spiking result here?".

Every run records, in the same session and with the same measurement code as
``bench_dataset.py``:

  * training wall clock (total, and per epoch),
  * test accuracy,
  * inference latency at batch 1 and throughput at batch 512,
  * peak device memory at batch 1 **and** batch 512,
  * parameter count and weight bytes.

    python ann_baseline.py --dataset cifar10 --arch cnn --epochs 40
    python ann_baseline.py --dataset mnist   --arch mlp --epochs 15

Writes ``runs/ann_<dataset>_<arch>.json`` and prints a one-row summary.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from bench import peak_mem_mib, timing          # same measurement code as the SNN bench
from train import checked_step, write_json, source_hashes
from data import CIFAR_MEAN, CIFAR_STD, DATA_ROOT, MNIST_MEAN, MNIST_STD, input_dim

RUNS = Path(__file__).resolve().parent / "runs_v6"


# --------------------------------------------------------------------- models
class MatchedMLP(nn.Module):
    """The SNN's topology, no spikes: in_dim -> hidden -> 10."""

    def __init__(self, in_dim: int, hidden: int = 1000, n_out: int = 10):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(),
                                 nn.Linear(in_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_out))

    def forward(self, x):
        return self.net(x)


class SmallCNN(nn.Module):
    """Standard small VGG-style net (3x3 convs, BN, 3 pools, global average pool)."""

    def __init__(self, in_ch: int = 3, width: tuple[int, int, int] = (64, 128, 256),
                 n_out: int = 10):
        super().__init__()
        w1, w2, w3 = width

        def block(cin, cout):
            return [nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                    nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]

        self.features = nn.Sequential(
            *block(in_ch, w1), *block(w1, w1), nn.MaxPool2d(2),
            *block(w1, w2), *block(w2, w2), nn.MaxPool2d(2),
            *block(w2, w3), *block(w3, w3), nn.MaxPool2d(2),
        )
        self.head = nn.Linear(w3, n_out)

    def forward(self, x):
        h = self.features(x)
        h = F.adaptive_avg_pool2d(h, 1).flatten(1)
        return self.head(h)


# ------------------------------------------------------------------- data
def build_loaders(a, device):
    cifar = a.dataset == "cifar10"
    mean, std = (CIFAR_MEAN, CIFAR_STD) if cifar else ((MNIST_MEAN,), (MNIST_STD,))
    train_ops, test_ops = [transforms.ToTensor()], [transforms.ToTensor()]
    if a.normalize:
        train_ops.append(transforms.Normalize(mean, std))
        test_ops.append(transforms.Normalize(mean, std))
    if a.augment:
        train_ops = [transforms.RandomCrop(32, padding=4),
                     transforms.RandomHorizontalFlip()] + train_ops
    cls = datasets.CIFAR10 if cifar else datasets.MNIST
    root = str(DATA_ROOT)
    tr = cls(root, train=True, download=False, transform=transforms.Compose(train_ops))
    te = cls(root, train=False, download=False, transform=transforms.Compose(test_ops))
    gen = torch.Generator().manual_seed(getattr(a, "split_seed", 0))
    if not 0 < a.val_size < len(tr):
        raise ValueError("validation size must be between zero and training set size")
    n_val = a.val_size
    tr, va = random_split(tr, [len(tr) - n_val, n_val], generator=gen)
    # Validation must not inherit random training augmentation.
    va = torch.utils.data.Subset(cls(root, train=True, download=False,
                            transform=transforms.Compose(test_ops)), va.indices)

    def ld(ds, shuffle):
        return DataLoader(ds, batch_size=a.batch, shuffle=shuffle, num_workers=0,
                          pin_memory=(device.type == "cuda"),
                          generator=torch.Generator().manual_seed(a.seed if getattr(a, "loader_seed", None) is None else a.loader_seed))

    return {"train": ld(tr, True), "val": ld(va, False), "test": ld(te, False)}


@torch.no_grad()
def accuracy(net, loader, device) -> float:
    net.eval()
    c = t = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = net(x)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite ANN evaluation logits")
        c += (logits.argmax(1) == y).sum().item()
        t += y.numel()
    return c / max(t, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cifar10", choices=["mnist", "cifar10"])
    ap.add_argument("--arch", default="cnn", choices=["mlp", "cnn"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--hidden", type=int, default=1000, help="width for --arch mlp")
    ap.add_argument("--width", type=int, nargs=3, default=[64, 128, 256],
                    help="channel widths for --arch cnn")
    ap.add_argument("--val-size", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--loader-seed", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--normalize", action="store_true",
                    help="standard normalisation (off = pixels in [0,1], i.e. the SNN's input)")
    ap.add_argument("--augment", action="store_true",
                    help="random crop + flip (CIFAR only)")
    ap.add_argument("--iters", type=int, default=50, help="timing repetitions")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--bench-batch", type=int, default=512)
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    if a.epochs <= 0 or a.batch <= 0:
        raise ValueError("epochs and batch must be positive")
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(a.seed)
    cifar = a.dataset == "cifar10"
    in_ch, side = (3, 32) if cifar else (1, 28)

    net = (MatchedMLP(input_dim(a.dataset), a.hidden) if a.arch == "mlp"
           else SmallCNN(in_ch, tuple(a.width))).to(dev)
    n_par = sum(p.numel() for p in net.parameters())
    w_bytes = sum(p.numel() * p.element_size() for p in net.parameters())
    print(f"dataset {a.dataset}  arch {a.arch}  params {n_par:,}  weights "
          f"{w_bytes / 1024:.0f} KiB  device {dev}")
    print(f"input: normalize={a.normalize}  augment={a.augment}  "
          f"epochs {a.epochs}  batch {a.batch}  lr {a.lr:g}")

    ld = build_loaders(a, dev)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)

    best_val, best_ep = -1.0, 0
    out = Path(a.json_out) if a.json_out else RUNS / f"ann_{a.dataset}_{a.arch}.json"
    ckpt = out.with_suffix(".pt")
    if out.exists() or ckpt.exists():
        raise FileExistsError(f"Refusing to overwrite {out} or {ckpt}")
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    epoch_times: list[float] = []
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        te0 = time.time()
        net.train()
        for x, y in ld["train"]:
            x, y = x.to(dev), y.to(dev)
            loss = F.cross_entropy(net(x), y)
            checked_step(loss, net, opt)
        sched.step()
        epoch_times.append(time.time() - te0)
        v = accuracy(net, ld["val"], dev)
        if v > best_val:
            best_val, best_ep = v, ep
            torch.save({"model": net.state_dict(), "epoch": ep, "val_acc": v,
                        "args": vars(a)}, ckpt)
        print(f"  epoch {ep:2d}/{a.epochs}  loss {float(loss.detach()):.4f}  val {v * 100:.2f}%"
              f"{'  *' if ep == best_ep else ''}  [{time.time() - t0:.0f}s]")
    train_s = time.time() - t0

    net.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=False)["model"])
    net.eval()
    test_acc = accuracy(net, ld["test"], dev)

    # ---- inference cost, same protocol as the SNN bench -----------------------
    x1 = torch.rand(1, in_ch, side, side, device=dev)
    xB = torch.rand(a.bench_batch, in_ch, side, side, device=dev)
    lat1 = timing(lambda: net(x1), dev, a.iters, a.warmup)
    latB = timing(lambda: net(xB), dev, max(5, a.iters // 5), 3)
    mem1 = peak_mem_mib(lambda: net(x1), dev)
    memB = peak_mem_mib(lambda: net(xB), dev)
    per_sample_ms = latB["median_ms"] / a.bench_batch

    print(f"\n=== {a.dataset} / {a.arch} ===")
    print(f"  best val {best_val * 100:.2f}% @ epoch {best_ep}   test {test_acc * 100:.2f}%")
    print(f"  training {train_s:.1f} s  ({train_s / max(a.epochs, 1):.2f} s/epoch, "
          f"{len(ld['train'].dataset):,} train images)")
    print(f"  inference b=1        {lat1['median_ms']:.3f} ms   peak {format(mem1, '.0f') if mem1 is not None else 'n/a'} MiB")
    print(f"  inference b={a.bench_batch:<4d}     {per_sample_ms:.4f} ms/sample   "
          f"peak {format(memB, '.0f') if memB is not None else 'n/a'} MiB")

    write_json(out, {
        "schema_version": 6, "args": vars(a), "code_sha256": source_hashes(), "torch": torch.__version__,
        "dataset": a.dataset, "arch": a.arch, "params": n_par,
        "weight_KiB": w_bytes / 1024,
        "normalize": a.normalize, "augment": a.augment,
        "epochs": a.epochs, "batch": a.batch, "lr": a.lr, "seed": a.seed,
        "train_s": round(train_s, 1),
        "train_s_per_epoch": round(train_s / max(a.epochs, 1), 2),
        "best_epoch": best_ep, "best_val_acc": best_val, "test_acc": test_acc,
        "latency_b1_ms": lat1["median_ms"], "peak_mem_b1_MiB": mem1,
        "throughput_bB_ms": latB["median_ms"], "per_sample_ms": per_sample_ms,
        "bench_batch": a.bench_batch, "peak_mem_bB_MiB": memB,
        "device": str(dev),
    })
    print(f"\nwrote {out}")
    print(f"weights: {ckpt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
