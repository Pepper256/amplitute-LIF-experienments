"""Evaluate a trained v5-SNN checkpoint on MNIST.

Reports the **charge** readout (sum_t s_t / T, the v5 readout) and the **count**
readout (sum_t 1[s_t>0] / T, the ordinary rate readout) on the same weights, so the
one thing the v5 neuron changes -- what a spike is worth -- can be read off directly.

The model is stateless (v, and the accumulators start at 0 on every pass), so the
inference window ``T`` can be changed at evaluation time without retraining; this is
the same trick used in ``04_cerebellum/probe_T_cross.py``.  ``--T-eval`` changes only
how many steps are simulated.

Example
-------
    python eval.py --ckpt runs/v5/best.pt
    python eval.py --ckpt runs/v5/best.pt --T-eval 50
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from data import get_loaders
from train import build_argparser, evaluate, energy_stats, make_model, pick_device


def main() -> int:
    ap = build_argparser()
    ap.set_defaults(dry_run=False, batch_size=512)
    ap.add_argument("--ckpt", default="runs/v5/best.pt")
    ap.add_argument("--T-eval", type=int, default=None,
                    help="simulate this many steps instead of the trained T")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    a = ap.parse_args()

    dev = pick_device(a.device)
    ckpt = torch.load(a.ckpt, map_location=dev, weights_only=False)
    args = argparse.Namespace(**ckpt["args"])
    if a.T_eval is not None:
        args.T = a.T_eval

    model = make_model(args).to(dev)
    model.load_state_dict(ckpt["model"])
    model.eval()

    c = model.cfg
    print(f"ckpt {a.ckpt}  epoch {ckpt['epoch']}  val {ckpt['val_acc'] * 100:.2f}%")
    print(f"neuron={c.neuron}  beta={c.beta}  theta={c.theta}  pi={c.pi}  "
          f"grad_mode={c.grad_mode}  T_eval={model.T}")

    loaders = get_loaders(batch_size=a.batch_size, val_size=args.val_size,
                          seed=args.seed, normalize=args.normalize,
                          dataset=getattr(args, "dataset", "mnist"),
                          split_seed=getattr(args, "split_seed", None),
                          loader_seed=getattr(args, "loader_seed", None))
    res = evaluate(model, loaders[a.split], dev)
    if res["nonfinite_samples"]:
        raise FloatingPointError("Non-finite evaluation logits")
    energy = energy_stats(model, res)

    print(f"\n=== {a.split} ===")
    print(f"  charge readout      : {res['acc_charge'] * 100:.2f}%")
    print(f"  count  readout : {res['acc_count'] * 100:.2f}%")
    print(f"  hidden events / sample          : {res['hidden_events_per_sample']:.1f}")
    print(f"  mean event amplitude            : {res['mean_spike_value']:+.4f}")
    print(f"  silent (sample, unit) pairs     : {res['silent_frac'] * 100:.1f}%")
    print(f"  events / synapse                : {energy['events_per_synapse']:.3f}"
          f"   [{energy['event_kind']}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
