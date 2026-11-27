"""Where do the units sit at initialisation, and what gradient does each layer get?

This is Table 3 of the paper generalised to any dataset: one batch of real data,
one backward pass, **no optimiser step** (weights are untouched).  It exists to
explain the CIFAR-10 result, where the binary LIF never leaves chance while the
sigmoid amplitude domain reaches ~39%.

Reported per layer at the first step:
  * mean/std of z = v - theta,
  * the fraction of units inside the surrogate's support, |z| < w with
    w = (sqrt(2)-1)/slope (the half-width of 1/(1+slope|z|)^2),
  * the fraction at or above threshold,
and, after one backward pass, the gradient norm of each weight matrix.
"""
from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

from data import get_loaders, input_dim
from model import NeuronCfg, SpikingMLP


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cifar10", choices=["mnist", "cifar10"])
    ap.add_argument("--neuron", default="v5", choices=["v5", "lif"])
    ap.add_argument("--f-shape", default="sigmoid")
    ap.add_argument("--grad-mode", default="full")
    ap.add_argument("--T", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=1000)
    ap.add_argument("--slope", type=float, default=25.0)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    loaders = get_loaders(batch_size=a.batch, val_size=0, dataset=a.dataset,
                          seed=a.seed, num_workers=0)
    x, y = next(iter(loaders["train"]))
    x, y = x.to(dev), y.to(dev)

    torch.manual_seed(a.seed)
    cfg = NeuronCfg(neuron=a.neuron, theta=1.0, slope=a.slope,
                    f_shape=a.f_shape, grad_mode=a.grad_mode)
    net = SpikingMLP(hidden=a.hidden, T=a.T, cfg=cfg, in_dim=input_dim(a.dataset)).to(dev)
    net.train()

    # --- geometry at the first step (v starts at 0, so v_1 = drive_1) ----------
    with torch.no_grad():
        d1 = net.fc1(x.flatten(1))
        z1 = d1 - cfg.theta
        s1 = (z1 >= 0).float() * torch.sigmoid(z1) if cfg.neuron == "v5" else (z1 >= 0).float()
        d2 = net.fc2(s1)
        z2 = d2 - cfg.theta
        half = (2 ** 0.5 - 1) / a.slope

        def geo(name, z):
            print(f"  {name}:  z mean {float(z.mean()):+.3f}  std {float(z.std()):.3f}  "
                  f"frac(z>=0) {float((z >= 0).float().mean()):.3f}  "
                  f"frac(|z|<{half:.3f}) {float((z.abs() < half).float().mean()):.4f}")

        geo("layer 1", z1)
        geo("layer 2", z2)

    # --- one backward, no step -------------------------------------------------
    logits = net(x)
    loss = F.cross_entropy(logits, y)
    net.zero_grad(set_to_none=True)
    loss.backward()
    g1 = float(net.fc1.weight.grad.abs().sum()) if net.fc1.weight.grad is not None else 0.0
    g2 = float(net.fc2.weight.grad.abs().sum()) if net.fc2.weight.grad is not None else 0.0

    with torch.no_grad():
        _, _, st = net(x, return_both=True)
    lg = logits.detach()
    print(f"  loss {float(loss.detach()):.4f} (ln10 = 2.3026)   logits "
          f"[{float(lg.min()):.3f}, {float(lg.max()):.3f}]  "
          f"spread {float(lg.max() - lg.min()):.4f}")
    print(f"  out spikes/sample {st['out_events_per_sample']:.3f}   "
          f"hidden events/sample {st['hidden_events_per_sample']:.1f}   "
          f"silent_frac {st['silent_frac']:.3f}")
    print(f"  |grad fc1| {g1:.3e}   |grad fc2| {g2:.3e}   ratio {g2 / max(g1, 1e-30):.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
