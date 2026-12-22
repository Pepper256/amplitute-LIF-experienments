"""Forward-only probe: where does the network sit at initialisation on each dataset?

No training, no optimiser, no weight change -- this only measures the operating
point of the v5 neuron (f = sigmoid, grad_mode = full, T = 2) on real data, so
that ``--input-scale`` can be chosen from evidence instead of guesswork.

Usage:
    python probe_dataset_scale.py --dataset mnist   --scales 1
    python probe_dataset_scale.py --dataset cifar10 --scales 1 2 4
"""
from __future__ import annotations

import argparse

import torch

from data import get_loaders, input_dim
from model import NeuronCfg, SpikingMLP


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="mnist", choices=["mnist", "cifar10"])
    p.add_argument("--scales", type=float, nargs="+", default=[1.0])
    p.add_argument("--T", type=int, default=2)
    p.add_argument("--hidden", type=int, default=1000)
    p.add_argument("--neuron", default="v5", choices=["v5", "lif"])
    p.add_argument("--f-shape", default="sigmoid")
    p.add_argument("--grad-mode", default="full")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    a = p.parse_args()

    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    loaders = get_loaders(batch_size=a.batch, val_size=0, dataset=a.dataset,
                          seed=a.seed, num_workers=0)
    x, y = next(iter(loaders["train"]))
    x = x.to(dev)
    print(f"dataset={a.dataset}  in_dim={input_dim(a.dataset)}  T={a.T}  "
          f"f={a.f_shape}  grad_mode={a.grad_mode}  batch={x.shape[0]}  device={dev}")

    for scale in a.scales:
        torch.manual_seed(a.seed)          # same weights for every scale
        cfg = NeuronCfg(neuron=a.neuron, f_shape=a.f_shape, grad_mode=a.grad_mode)
        net = SpikingMLP(hidden=a.hidden, T=a.T, cfg=cfg, in_dim=input_dim(a.dataset),
                         input_scale=scale).to(dev)
        net.eval()
        with torch.no_grad():
            logits, stats = net(x, return_stats=True)
            # recompute one step of layer-1 drive for the raw current statistics
            cur = x.flatten(1) * scale
            d1 = net.fc1(cur)
            ss = d1 / (1.0 - cfg.beta)      # steady-state potential without spiking
        lg = logits.detach()
        print(f"\n  input_scale = {scale:g}")
        print(f"    input current   mean {float(cur.mean()):.4f}  "
              f"std {float(cur.std()):.4f}")
        print(f"    layer-1 drive   mean {float(d1.mean()):+.4f}  "
              f"std {float(d1.std()):.4f}")
        print(f"    steady-state v  mean {float(ss.mean()):+.4f}  "
              f"std {float(ss.std()):.4f}   (theta = {cfg.theta:g})")
        print(f"    hidden silent fraction  {stats['silent_frac']:.4f}")
        print(f"    hidden events/neuron/step {stats['hidden_events_per_neuron_step']:.4f}")
        print(f"    mean spike amplitude    {stats['mean_amplitude']:+.4f}")
        print(f"    logit range  [{float(lg.min()):.3f}, {float(lg.max()):.3f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
