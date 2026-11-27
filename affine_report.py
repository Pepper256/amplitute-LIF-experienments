"""Summarise the affine-amplitude sweep and decide, per run, whether it exploded.

For every ``runs/affine_a*_b*`` directory this reports

  * best / final validation accuracy and the epoch they occur at (a collapse is
    visible as best epoch = 1 with later epochs much worse),
  * test accuracy under the charge and the count readout,
  * the largest finite logit and the fraction of non-finite samples on the test
    set (a genuine blow-up shows up here first),
  * the Frobenius norm of both weight matrices (the weights themselves do not
    blow up unless the readout does),
  * the mean spike amplitude and the hidden event count.

Trajectory shape is classified as
  OK       final >= best - 3 points
  COLLAPSE best epoch >= 2 and final is 3+ points below best
  DEAD     best val within 2 points of chance and no output activity

Usage:  python affine_report.py [--pattern affine_a*_b*]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from data import get_loaders
from train import evaluate, make_model

RUNS = Path(__file__).resolve().parent / "runs"


def load_run(d: Path, test_loader, dev):
    s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    rows = (d / "metrics.csv").read_text(encoding="utf-8").strip().splitlines()[1:]
    val = [float(r.split(",")[4]) for r in rows]
    best_ep = max(range(len(val)), key=lambda i: val[i]) + 1
    ck = torch.load(d / "best.pt", map_location=dev, weights_only=False)
    net = make_model(__import__("argparse").Namespace(**ck["args"])).to(dev)
    net.load_state_dict(ck["model"])
    net.eval()
    res = evaluate(net, test_loader, dev)          # re-measures logits on this set
    w1 = float(net.fc1.weight.detach().norm())
    w2 = float(net.fc2.weight.detach().norm())
    cfg = s["neuron_cfg"]
    return {
        "dir": d.name, "a": cfg["f_a"], "b": cfg["f_const"],
        "best_val": s["best_val_acc"], "best_ep": s["best_epoch"],
        "final_val": val[-1],
        "charge": res["acc_charge"], "count": res["acc_count"],
        "logit_absmax": res["logit_absmax_charge"],
        "nonfinite": res["nonfinite_samples"],
        "w1": w1, "w2": w2,
        "amp": s["mean_amplitude"], "events": s["hidden_events_per_sample"],
        "wall": s["wall_clock_s"],
    }


def verdict(r) -> str:
    if r["nonfinite"] > 0 or r["logit_absmax"] > 1e3:
        return "BLOW-UP"
    if r["best_val"] < 0.15:
        return "DEAD"
    if r["final_val"] < r["best_val"] - 0.03:
        return "COLLAPSE"
    return "OK"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="affine_a*_b*")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    test_loader = get_loaders(batch_size=512, val_size=0, seed=0)["test"]

    dirs = sorted(RUNS.glob(a.pattern))
    dirs = [d for d in dirs if (d / "summary.json").exists()]
    if not dirs:
        print(f"no runs matching {a.pattern} under {RUNS}")
        return 1

    rows = [load_run(d, test_loader, dev) for d in dirs]
    print(f"device {dev}   {len(rows)} runs\n")
    print(f"{'a':>6} {'b':>6} {'best':>7} {'ep':>3} {'final':>7} {'charge':>7} "
          f"{'count':>7} {'|logit|max':>11} {'nonfin':>7} {'|W1|':>7} {'|W2|':>7} "
          f"{'events':>7}  verdict")
    for r in rows:
        print(f"{r['a']:6.3f} {r['b']:6.3f} {r['best_val'] * 100:6.2f}% {r['best_ep']:3d} "
              f"{r['final_val'] * 100:6.2f}% {r['charge'] * 100:6.2f}% "
              f"{r['count'] * 100:6.2f}% {r['logit_absmax']:11.3g} "
              f"{r['nonfinite'] * 100:6.2f}% {r['w1']:7.1f} {r['w2']:7.1f} "
              f"{r['events']:7.0f}  {verdict(r)}")
    out = RUNS / "affine_summary.json"
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
