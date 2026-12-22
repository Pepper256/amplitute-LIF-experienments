"""Same cost protocol as bench.py, but parameterised by dataset.

bench.py is pinned to MNIST (its ANN baseline is 784-input and it builds 28x28
random inputs).  This variant takes ``--dataset`` and an arbitrary list of
checkpoints, so the same protocol can be applied to the CIFAR-10 runs without
touching the table that is already in the paper.

    python bench_dataset.py --dataset cifar10 \
        --runs "v5 sigmoid T=2=runs/v5_sigf_full_cifar_T2" \
               "binary LIF T=2=runs/lif_cifar_T2"

Protocol (identical to bench.py): wall clock with a sync before and after each
call, median over --iters; peak device memory during one batch-B forward;
events counted on real data of the given dataset.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from bench import HERE, peak_mem_mib, timing, load_snn
from data import get_loaders, input_dim

RUNS = HERE / "runs_v6"


def _summary(path: Path) -> dict:
    p = path.parent / "summary.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mnist", choices=["mnist", "cifar10"])
    ap.add_argument("--runs", nargs="+", required=True,
                    help='entries of the form "label=path/to/run"')
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--device", default=None)
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    dev = torch.device(a.device) if a.device else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    dim = input_dim(a.dataset)
    side = 28 if a.dataset == "mnist" else 32
    ch = 1 if a.dataset == "mnist" else 3
    print(f"dataset {a.dataset}  in_dim {dim}  device {dev}  "
          f"iters {a.iters}  warmup {a.warmup}  batch {a.batch}")

    x1 = torch.rand(1, ch, side, side, device=dev)
    xB = torch.rand(a.batch, ch, side, side, device=dev)
    xr, _ = next(iter(get_loaders(batch_size=min(a.batch, 512), val_size=0, seed=0,
                                 dataset=a.dataset)["test"]))
    xr = xr.to(dev)
    n_b = max(5, a.iters // 5)

    rows = []
    for entry in a.runs:
        label, _, path = entry.rpartition("=")   # labels may themselves contain '='
        ckpt = Path(path) / "best.pt"
        if not ckpt.exists():
            print(f"  skip {label}: {ckpt} not found")
            continue
        net = load_snn(ckpt, dev)
        s = _summary(ckpt)
        n_syn = net.fc1.weight.numel() + net.fc2.weight.numel()
        with torch.no_grad():
            _, _, st = net(xr, return_both=True)
        ev_hidden = st["hidden_events_per_sample"]
        l2_events = ev_hidden * net.n_out
        layer1 = (1 if net.encoder == "direct" and net.cache_direct else net.T) * net.in_dim * net.hidden
        rows.append({
            "dataset": a.dataset, "model": label, "T": net.T,
            "f_shape": net.cfg.f_shape, "grad_mode": net.cfg.grad_mode,
            "params": sum(p.numel() for p in net.parameters()),
            "param_KiB": sum(p.numel() * p.element_size()
                             for p in net.parameters()) / 1024,
            "synapses": n_syn,
            "hidden_events_per_sample": ev_hidden,
            "out_events_per_sample": st["out_events_per_sample"],
            "mean_spike_value": st["mean_spike_value"],
            "layer1_macs_per_sample": layer1,
            "layer2_events_per_sample": l2_events,
            "dense_layer2_macs_per_sample": net.T * net.hidden * net.n_out,
            "ideal_event_layer2_ops_per_sample": l2_events,
            "total_ops_per_sample": layer1 + l2_events,  # hypothetical sparse implementation
            "latency_b1": timing(lambda m=net: m(x1), dev, a.iters, a.warmup),
            "throughput_bB": timing(lambda m=net: m(xB), dev, n_b, 3),
            "peak_mem_MiB": peak_mem_mib(lambda m=net: m(xB), dev),
            "train_s": s.get("wall_clock_s"),
            "test_acc": s.get("test_acc"),
        })

    print(f"\n{'model':24s} {'params':>10s} {'wts KiB':>8s} {'T':>3s} {'b1 ms':>7s} "
          f"{'ms/sample':>10s} {'peak MiB':>9s} {'ev/样本':>9s} {'test':>8s}")
    for r in rows:
        thr = r["throughput_bB"]["median_ms"] / a.batch
        pm = r.get("peak_mem_MiB")
        acc = r.get("test_acc")
        print(f"{r['model']:24s} {r['params']:10,d} {r['param_KiB']:8.0f} {r['T']:3d} "
              f"{r['latency_b1']['median_ms']:7.3f} {thr:10.4f} "
              f"{(f'{pm:.0f}' if pm else '-'):>9s} "
              f"{r['hidden_events_per_sample']:9,.0f} "
              f"{(f'{acc * 100:.2f}%' if acc else '-'):>8s}")

    print(f"\noperation accounting per sample ({a.dataset}, layer 1 analogue "
          f"under 'direct' encoding)")
    print(f"{'model':24s} {'layer1 MACs':>13s} {'layer2 events':>14s} {'total ops':>12s}")
    for r in rows:
        print(f"{r['model']:24s} {r['layer1_macs_per_sample']:13,d} "
              f"{r['layer2_events_per_sample']:14,.0f} {r['total_ops_per_sample']:12,.0f}")

    out = Path(a.json_out) if a.json_out else RUNS / f"bench_{a.dataset}.json"
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"device": str(dev), "dataset": a.dataset, "rows": rows},
                              indent=2), encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
