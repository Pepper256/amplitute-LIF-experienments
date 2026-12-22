"""Architecture ceiling: a plain ReLU MLP with exactly the SNN's shape.

3072 -> 1000 -> 10, same optimiser, same schedule, same 15 epochs, same splits.
This is *not* a spiking model and it is not part of the paper's comparison -- it
exists so the CIFAR-10 numbers in BENCH_MNIST_CIFAR.md can be read against the
capacity of the architecture instead of against an absolute benchmark.

    python probe_ann_ceiling.py --dataset cifar10
"""
from __future__ import annotations

import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import get_loaders, input_dim


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cifar10", choices=["mnist", "cifar10"])
    ap.add_argument("--hidden", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-size", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(a.seed)
    ld = get_loaders(batch_size=a.batch, val_size=a.val_size, seed=a.seed,
                     dataset=a.dataset)

    net = nn.Sequential(nn.Flatten(),
                        nn.Linear(input_dim(a.dataset), a.hidden), nn.ReLU(),
                        nn.Linear(a.hidden, 10)).to(dev)
    n_par = sum(p.numel() for p in net.parameters())
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    print(f"dataset {a.dataset}  ANN {input_dim(a.dataset)}-{a.hidden}-10  "
          f"params {n_par:,}  device {dev}")

    @torch.no_grad()
    def acc(loader):
        net.eval()
        c = t = 0
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            c += (net(x).argmax(1) == y).sum().item()
            t += y.numel()
        net.train()
        return c / max(t, 1)

    t0 = time.time()
    best = 0.0
    for ep in range(1, a.epochs + 1):
        for x, y in ld["train"]:
            x, y = x.to(dev), y.to(dev)
            loss = F.cross_entropy(net(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        v = acc(ld["val"])
        best = max(best, v)
        print(f"  epoch {ep:2d}/{a.epochs}  loss {float(loss):.4f}  val {v * 100:.2f}%  "
              f"[{time.time() - t0:.0f}s]")
    print(f"\nbest val {best * 100:.2f}%   test {acc(ld['test']) * 100:.2f}%   "
          f"{time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
