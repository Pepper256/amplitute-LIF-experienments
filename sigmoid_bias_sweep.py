"""Same weights, different bias: what does f(0) = 0.5 + b actually do to the readout?

The bias in f(z)=sigmoid(z)+b is applied in BOTH layers, so changing b does not
just re-weight the readout: the hidden amplitudes change, hence layer-2's drive and
which output units fire.  The only honest way to sweep b at fixed weights is to
re-run the forward with a different cfg.f_const.

This script does that for one checkpoint and reports accuracy, mean amplitude and
the largest logit for each b.
"""
from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import torch

from data import get_loaders
from train import evaluate, make_model

RUNS = Path(__file__).resolve().parent / "runs"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/sigbias_b0p868/best.pt")
    ap.add_argument("--biases", type=float, nargs="+", default=[0.0, 0.25, 0.868, 1.5, 2.0, 4.0, 8.0])
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    loader = get_loaders(batch_size=512, val_size=0, seed=0)["test"]
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)

    print(f"checkpoint {a.ckpt}  (trained with b = "
          f"{ck['args']['f_const']:g}, f(0) = {0.5 + ck['args']['f_const']:g})")
    print(f"{'b':>7} {'f(0)':>7} {'charge':>8} {'count':>8} {'|logit|max':>11} "
          f"{'mean amp':>9} {'hidden ev':>10}")
    for b in a.biases:
        args = argparse.Namespace(**ck["args"])
        args.f_const = b
        net = make_model(args).to(dev)
        net.load_state_dict(ck["model"])
        net.eval()
        r = evaluate(net, loader, dev)
        print(f"{b:7.3f} {0.5 + b:7.3f} {r['acc_charge'] * 100:7.2f}% "
              f"{r['acc_count'] * 100:7.2f}% {r['logit_absmax_charge']:11.2f} "
              f"{r['mean_amplitude']:9.3f} {r['hidden_events_per_sample']:10.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
