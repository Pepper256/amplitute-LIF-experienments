"""An ordinary ANN MLP whose activation *is* the v5 neuron's amplitude gate.

The v5 neuron computes ``s = H(z) * f(z)`` with ``z = v~ - theta``.  Strip the
time loop (T = 1), the membrane decay and the spike counter and what is left is
a feed-forward nonlinearity.  This script trains the plain ANN

    logits = W2 . ( H(z) * f(z) ),      z = W1 . x + b1

with f = sigmoid (as requested) and, as controls, ReLU / plain sigmoid /
H*(1/2 + tanh).  Nothing spikes, nothing is summed over time, the gradient is
the true gradient of the composite function (no surrogate) unless requested.

T=1 equivalence: the SNN gates both hidden and output layers. Use
``--out-gate --threshold 1`` (and matching input scale, amplitude and gradient)
for exact forward and parameter-gradient equivalence with identical weights.
The default linear-output ANN is a different control.

Algebraic note: sigmoid(z) = 1/2 + tanh(z/2)/2, so

    H(z) sigmoid(z) = H(z) (1/2 + tanh(z/2)/2) = 1/2 H(z) (1 + tanh(z/2))

The implemented hhtanh is 0.5+tanh(z), which also differs in amplitude gain.  The script verifies this numerically.

    python ann_activation.py --check                     # derivative + identity checks
    python ann_activation.py --act relu    --epochs 15    # anchors the 98.35 % baseline
    python ann_activation.py --act hsig    --epochs 15    # the requested run
    python ann_activation.py --act hsig_full --epochs 15  # + 0.5 * surrogate delta

Writes ``runs_v6/ann_act_<act>.json`` and a checkpoint.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ann_baseline import accuracy, build_loaders      # identical data pipeline
from bench import peak_mem_mib, timing                # identical cost measurement
from data import input_dim
from train import checked_step, write_json, source_hashes

RUNS = Path(__file__).resolve().parent / "runs_v6"

KIND = {"hsig": 0, "hhtanh": 1}
F0 = {"hsig": 0.5, "hhtanh": 0.5}          # f(0): weight on the jump term


def _f(z: torch.Tensor, kind: int) -> torch.Tensor:
    return torch.sigmoid(z) if kind == 0 else 0.5 + torch.tanh(z)


def _df(z: torch.Tensor, kind: int) -> torch.Tensor:
    if kind == 0:
        s = torch.sigmoid(z)
        return s * (1.0 - s)
    t = torch.tanh(z)
    return 1.0 - t * t


class GateFn(torch.autograd.Function):
    """H(z) * f(z), with a selectable backward.

    ``branch``  d/dz = H(z) f'(z)           -- the true derivative of the composite
                                               (exact away from z = 0)
    ``full``    d/dz = H(z) f'(z) + f(0) dh(z)  -- adds the surrogate delta,
                                               mirroring the v5 ``grad_mode=full``
    """

    @staticmethod
    def forward(ctx, z, kind, grad_mode, slope):
        ctx.save_for_backward(z)
        ctx.kind, ctx.grad_mode, ctx.slope = kind, grad_mode, slope
        return (z >= 0).to(z.dtype) * _f(z, kind)

    @staticmethod
    def backward(ctx, g):
        (z,) = ctx.saved_tensors
        on = (z >= 0).to(z.dtype)
        d = _df(z, ctx.kind) * on
        if ctx.grad_mode == "full":
            d = d + F0["hsig" if ctx.kind == 0 else "hhtanh"] / (1.0 + ctx.slope * z.abs()) ** 2
        return g * d, None, None, None


def make_act(name: str, grad_mode: str = "branch", slope: float = 25.0):
    if name == "relu":
        return torch.relu
    if name == "sigmoid":
        return torch.sigmoid
    base = name[:-5] if name.endswith("_full") else name
    kind = KIND[base]
    mode = "full" if name.endswith("_full") else grad_mode
    return lambda z: GateFn.apply(z, kind, mode, slope)


class ActMLP(nn.Module):
    """Exactly ``MatchedMLP``'s topology (in_dim -> hidden -> 10); only the
    activation differs, so the parameter count is identical (795,010 on MNIST)."""

    def __init__(self, in_dim: int, hidden: int, act, n_out: int = 10,
                 act_out=None, threshold=0.0, input_scale=1.0):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, n_out)
        self.act = act
        self.act_out = act_out
        self.threshold, self.input_scale = threshold, input_scale

    def forward(self, x):
        h = self.act(self.fc1(x.flatten(1) * self.input_scale) - self.threshold)
        z = self.fc2(h)
        return self.act_out(z - self.threshold) if self.act_out is not None else z


@torch.no_grad()
def hidden_stats(net, loader, dev, batches: int = 4) -> dict:
    """Gate diagnostics on real data: how many units are on, how many are dead,
    and what range the amplitudes actually take."""
    zs = []
    h = net.fc1.register_forward_hook(lambda m, i, o: zs.append(o.detach()))
    net.eval()
    for i, (x, _) in enumerate(loader):
        net(x.to(dev))
        if i + 1 >= batches:
            break
    h.remove()
    z = torch.cat(zs, 0) - net.threshold
    on = z >= 0
    return {"on_frac": on.float().mean().item(),
            "dead_unit_frac": (~on.any(0)).float().mean().item(),
            "absz_mean": z.abs().mean().item(),
            "absz_p99": z.abs().flatten().float().quantile(0.99).item(),
            "n_checked": int(z.shape[0])}


def check() -> int:
    """Finite-difference the backward pass and verify the sigmoid/tanh identity."""
    print("=== backward check (finite difference, h = 1e-5) ===")
    ok = True
    for name, kind in KIND.items():
        z = torch.tensor([-3.0, -0.7, -0.1, 0.1, 0.7, 3.0], dtype=torch.float64,
                         requires_grad=True)
        for mode in ("branch", "full"):
            z.grad = None
            out = GateFn.apply(z, kind, mode, 25.0).sum()
            out.backward()
            got = z.grad.clone()
            num = []
            for i in range(z.numel()):
                e = torch.zeros_like(z)
                e[i] = 1e-5
                with torch.no_grad():
                    zp = (z + e).detach()
                    zm = (z - e).detach()
                    fp = ((zp >= 0) * _f(zp, kind)).sum()
                    fm = ((zm >= 0) * _f(zm, kind)).sum()
                num.append(((fp - fm) / 2e-5).item())
            num = torch.tensor(num, dtype=torch.float64)
            if mode == "branch":
                err = (got - num).abs().max().item()
                print(f"  {name:6s} branch  analytic {got.tolist()}")
                print(f"  {name:6s} branch  numeric  {num.tolist()}   max|err| {err:.2e}")
                ok &= err < 1e-6
            else:                                  # only the delta may differ
                d = (got - num)
                delta = float(_f(torch.zeros((), dtype=z.dtype), kind)) / (1.0 + 25.0 * z.abs().detach()) ** 2
                err = (d - delta).abs().max().item()
                print(f"  {name:6s} full    extra term vs f(0)*delta_hat   max|err| {err:.2e}")
                ok &= err < 1e-6

    print("\n=== identity  H*sigmoid == H*(1/2 + tanh(z/2)/2) ===")
    z = torch.linspace(-6, 6, 2001, dtype=torch.float64)
    lhs = (z >= 0) * torch.sigmoid(z)
    rhs = 0.5 * (z >= 0) * (1 + torch.tanh(z / 2))
    print(f"  max|diff| {(lhs - rhs).abs().max().item():.3e}")
    ok &= (lhs - rhs).abs().max().item() < 1e-15
    print("\nall checks passed" if ok else "\nFAILED")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--act", default="hsig",
                    choices=["relu", "sigmoid", "hsig", "hsig_full", "hhtanh", "hhtanh_full"])
    ap.add_argument("--dataset", default="mnist", choices=["mnist", "cifar10"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--hidden", type=int, default=1000)
    ap.add_argument("--slope", type=float, default=25.0, help="surrogate delta slope (k)")
    ap.add_argument("--val-size", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--loader-seed", type=int, default=None)
    ap.add_argument("--threshold", type=float, default=0.)
    ap.add_argument("--input-scale", type=float, default=1.)
    ap.add_argument("--device", default=None)
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--augment", action="store_true", help="CIFAR only; off to match the SNN")
    ap.add_argument("--out-gate", action="store_true",
                    help="also gate the output layer; use --threshold 1 for T=1 SNN control")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--bench-batch", type=int, default=512)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        return check()

    if a.epochs <= 0 or a.batch <= 0:
        raise ValueError("epochs and batch must be positive")
    out = Path(a.json_out) if a.json_out else RUNS / f"ann_act_{a.act}{'_outgate' if a.out_gate else ''}.json"
    ckpt = out.with_suffix(".pt")
    if out.exists() or ckpt.exists():
        raise FileExistsError(f"Refusing to overwrite {out} or {ckpt}")
    out.parent.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(a.seed)
    cifar = a.dataset == "cifar10"
    in_ch, side = (3, 32) if cifar else (1, 28)

    act = make_act(a.act, "branch", a.slope)
    net = ActMLP(input_dim(a.dataset), a.hidden, act,
                 act_out=(act if a.out_gate else None), threshold=a.threshold, input_scale=a.input_scale).to(dev)
    n_par = sum(p.numel() for p in net.parameters())
    w_bytes = sum(p.numel() * p.element_size() for p in net.parameters())
    print(f"dataset {a.dataset}  act {a.act}  params {n_par:,}  weights "
          f"{w_bytes / 1024:.0f} KiB  device {dev}")
    print(f"epochs {a.epochs}  batch {a.batch}  lr {a.lr:g}  seed {a.seed}  "
          f"normalize {a.normalize}")

    ld = build_loaders(a, dev)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)

    best_val, best_ep, best_state = -1.0, 0, None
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
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        print(f"  epoch {ep:2d}/{a.epochs}  loss {float(loss.detach()):.4f}  val {v * 100:.2f}%"
              f"{'  *' if ep == best_ep else ''}  [{time.time() - t0:.0f}s]")
    train_s = time.time() - t0
    net.load_state_dict(best_state)
    torch.save({"model": best_state, "args": vars(a), "epoch": best_ep, "val_acc": best_val}, ckpt)

    net.eval()
    test_acc = accuracy(net, ld["test"], dev)
    stats = hidden_stats(net, ld["test"], dev) if not cifar or a.hidden else {}

    x1 = torch.rand(1, in_ch, side, side, device=dev)
    xB = torch.rand(a.bench_batch, in_ch, side, side, device=dev)
    lat1 = timing(lambda: net(x1), dev, a.iters, a.warmup)
    latB = timing(lambda: net(xB), dev, max(5, a.iters // 5), 3)
    mem1 = peak_mem_mib(lambda: net(x1), dev)
    memB = peak_mem_mib(lambda: net(xB), dev)
    per_sample_ms = latB["median_ms"] / a.bench_batch

    print(f"\n=== {a.dataset} / MLP 784-{a.hidden}-10 / act {a.act} ===")
    print(f"  best val {best_val * 100:.2f}% @ epoch {best_ep}   test {test_acc * 100:.2f}%")
    print(f"  training {train_s:.1f} s  ({train_s / max(a.epochs, 1):.2f} s/epoch)")
    print(f"  gate: on {stats.get('on_frac', float('nan')) * 100:.1f}% of hidden units, "
          f"dead {stats.get('dead_unit_frac', float('nan')) * 100:.1f}%, "
          f"mean |z| {stats.get('absz_mean', float('nan')):.2f}, "
          f"p99 |z| {stats.get('absz_p99', float('nan')):.1f}")
    print(f"  inference b=1     {lat1['median_ms']:.3f} ms   peak {format(mem1, '.0f') if mem1 is not None else 'n/a'} MiB")
    print(f"  inference b={a.bench_batch:<4d}  {per_sample_ms:.4f} ms/sample   peak {format(memB, '.0f') if memB is not None else 'n/a'} MiB")

    write_json(out, {
        "schema_version": 6, "args": vars(a), "code_sha256": source_hashes(), "torch": torch.__version__,
        "dataset": a.dataset, "act": a.act, "out_gate": a.out_gate, "hidden": a.hidden, "params": n_par,
        "weight_KiB": w_bytes / 1024, "epochs": a.epochs, "batch": a.batch,
        "lr": a.lr, "seed": a.seed, "normalize": a.normalize, "slope": a.slope,
        "train_s": round(train_s, 1),
        "train_s_per_epoch": round(train_s / max(a.epochs, 1), 2),
        "epoch_times_s": [round(t, 1) for t in epoch_times],
        "best_epoch": best_ep, "best_val_acc": best_val, "test_acc": test_acc,
        **{k: v for k, v in stats.items()},
        "latency_b1_ms": lat1["median_ms"], "peak_mem_b1_MiB": mem1,
        "throughput_bB_ms": latB["median_ms"], "per_sample_ms": per_sample_ms,
        "bench_batch": a.bench_batch, "peak_mem_bB_MiB": memB, "device": str(dev),
    })
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
