"""Train the v5-neuron SNN on MNIST with surrogate gradients.

!! DO NOT RUN WITHOUT EXPLICIT USER AUTHORISATION (AGENTS.md #4 / §八) !!
``--dry-run`` is the only safe entry point: random tensors, one forward pass,
no dataset, no optimiser, no weight change.

Examples
--------
    python train.py --dry-run                     # shape / statistics smoke test
    python train.py --epochs 15                   # v5 neuron, charge readout, T=25
    python train.py --epochs 15 --neuron lif      # the 01_direct_gradient baseline
    python train.py --epochs 15 --pi 0            # amplitude-only readout
    python train.py --epochs 15 --grad-mode branch  # no surrogate at all
"""
from __future__ import annotations

import argparse
import csv
import json
import time
import math
import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F

from data import get_loaders, input_dim
from model import NeuronCfg, SpikingMLP
from v5_neuron import GRAD_MODES, NEURONS, SURROGATES

RUNS = Path(__file__).resolve().parent / "runs_v6"

LOSSES = ("ce", "cosine", "mse")


def compute_loss(logits: torch.Tensor, y: torch.Tensor, kind: str) -> torch.Tensor:
    """Output-space objective.

    ``ce``     : cross-entropy on the readout (the default, and what 01 uses)
    ``cosine`` : 1 - cos(readout, onehot) -- **scale invariant**, so inflating every
                 logit by a common factor does not reduce the loss
    ``mse``    : mean squared error between softmax(readout) and the onehot target

    ``cosine`` is the one that matters for the "amplitude runaway" failure mode: the
    degenerate solution found by ``--grad-mode full`` was "make a few logits huge",
    which a scale-invariant loss does not reward.
    """
    if kind == "ce":
        return F.cross_entropy(logits, y)
    onehot = F.one_hot(y, logits.shape[1]).to(logits.dtype)
    if kind == "cosine":
        return 1.0 - F.cosine_similarity(logits, onehot, dim=1).mean()
    if kind == "mse":
        return F.mse_loss(torch.softmax(logits, dim=1), onehot)
    raise ValueError(f"unknown loss {kind!r}; choose from {LOSSES}")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="v5-neuron SNN, surrogate gradients, MNIST")
    # ---- neuron (NEURON.md §1.1) --------------------------------------------
    p.add_argument("--neuron", default="v5", choices=NEURONS,
                   help="v5 (NEURON.md) | v5_sub (v4 reset) | lif (01 baseline)")
    p.add_argument("--reset", choices=["zero", "subtract", "drive", "wsum"], default=None)
    p.add_argument("--jump-rule", choices=["f0", "legacy"], default="f0")
    p.add_argument("--cap-grad", choices=["exact", "ste"], default="exact")
    p.add_argument("--beta", type=float, default=0.9)
    p.add_argument("--thresh", type=float, default=1.0, help="theta")
    p.add_argument("--pi", type=float, default=1.0, help="firing baseline amplitude")
    p.add_argument("--f-shape", default="linear", choices=["linear", "sigmoid", "tanh", "tanh_const", "atan_const", "affine",
                              "square", "square_const", "sigmoid_bias"],
                   help="amplitude domain: linear (pi+min(z,cap)) or a saturating sigmoid(z)")
    p.add_argument("--f-a", type=float, default=1.0,
                   help="slope a of f_shape=affine: f(z) = a*z + f_const")
    p.add_argument("--f-const", type=float, default=0.5,
                   help="additive constant b for tanh_const / atan_const / affine")
    p.add_argument("--amp-cap", type=float, default=1.0,
                   help="G5 upper bound on the overshoot: s_t <= pi + amp_cap. "
                        "Pass a huge number (e.g. 1e30) to reproduce the unbounded v5.")
    p.add_argument("--grad-mode", default="full", choices=GRAD_MODES,
                   help="full = exact branch + surrogate event; branch = no surrogate")
    p.add_argument("--slope", type=float, default=25.0)
    p.add_argument("--surrogate", default="fast_sigmoid", choices=SURROGATES)
    # ---- network ------------------------------------------------------------
    p.add_argument("--hidden", type=int, default=1000)
    p.add_argument("--T", type=int, default=25, help="timesteps per inference")
    p.add_argument("--encoder", default="direct", choices=["direct", "poisson"])
    p.add_argument("--readout", default="charge", choices=["charge", "count"],
                   help="charge = sum(s); count = sum(1[s>0]), amplitude-STE backward")
    p.add_argument("--logit-reduce", choices=["sum", "mean"], default="sum")
    p.add_argument("--no-cache-direct", action="store_true")
    p.add_argument("--norm-floor", type=float, default=1.0)
    p.add_argument("--loss", default="ce", choices=LOSSES,
                   help="ce | cosine (scale invariant) | mse (on softmax)")
    p.add_argument("--spike-norm", default="none", choices=["none", "max", "l1"],
                   help="one-step normalisation of the presynaptic spike vector before "
                        "the weighted sum; 'max' keeps relative amplitudes, 'l1' needs "
                        "--spike-norm-target or the layer goes silent at init")
    p.add_argument("--spike-norm-target", type=float, default=None,
                   help="after L1 normalisation, rescale the per-step charge to this value")
    # ---- optimisation -------------------------------------------------------
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--val-size", type=int, default=5000)
    p.add_argument("--train-limit", type=int, default=None,
                   help="cap the training set (debugging only)")
    p.add_argument("--normalize", action="store_true")
    p.add_argument("--dataset", default="mnist", choices=["mnist", "cifar10"],
                   help="mnist (784 inputs, the default) or cifar10 (3072 inputs)")
    p.add_argument("--input-scale", type=float, default=1.0,
                   help="constant multiplier on the analogue input current; 1.0 for "
                        "MNIST, calibrated per dataset (see runs/*/INPUT_SCALE.md)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--loader-seed", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--out-dir", default=str(RUNS / "v5"))
    p.add_argument("--dry-run", action="store_true")
    return p


def make_cfg(a: argparse.Namespace) -> NeuronCfg:
    # getattr fallback keeps checkpoints trained before amp_cap existed loadable
    return NeuronCfg(neuron=a.neuron, beta=a.beta, theta=a.thresh, pi=a.pi,
                     amp_cap=getattr(a, "amp_cap", float("inf")),
                     f_shape=getattr(a, "f_shape", "linear"),
                     f_const=getattr(a, "f_const", 0.5),
                     f_a=getattr(a, "f_a", 1.0),
                     slope=a.slope, surrogate=a.surrogate, grad_mode=a.grad_mode,
                     reset_mode=getattr(a, "reset", None),
                     jump_rule=getattr(a, "jump_rule", "legacy"), cap_grad=getattr(a, "cap_grad", "exact"))


def make_model(a: argparse.Namespace) -> SpikingMLP:
    # getattr fallbacks keep checkpoints trained before --dataset / --input-scale existed
    return SpikingMLP(hidden=a.hidden, T=a.T, cfg=make_cfg(a),
                      encoder=a.encoder, readout=a.readout,
                      spike_norm=getattr(a, "spike_norm", "none"),
                      spike_norm_target=getattr(a, "spike_norm_target", None),
                      in_dim=getattr(a, "in_dim", 28 * 28),
                      input_scale=getattr(a, "input_scale", 1.0),
                      logit_reduce=getattr(a, "logit_reduce", "sum"),
                      cache_direct=not getattr(a, "no_cache_direct", False),
                      norm_floor=getattr(a, "norm_floor", 1e-6))


def pick_device(name: str | None) -> torch.device:
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def checked_step(loss, model, opt):
    """Fail before updating weights if loss or gradients are invalid (one host sync)."""
    opt.zero_grad(set_to_none=True)
    loss.backward()
    checks = [torch.isfinite(loss.detach())]
    checks.extend(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    if not bool(torch.stack(checks).all()):
        raise FloatingPointError("Non-finite loss or gradient; no optimizer update")
    opt.step()


def source_hashes():
    root = Path(__file__).resolve().parent
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob("*.py"))}


def write_json(path, data):
    # strict JSON even when configuration uses an infinite amplitude cap
    def clean(x):
        if isinstance(x, float) and not math.isfinite(x):
            return "inf" if x > 0 else "-inf" if x < 0 else None
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        return x
    Path(path).write_text(json.dumps(clean(data), indent=2, allow_nan=False), encoding="utf-8")


@torch.no_grad()
def evaluate(model: SpikingMLP, loader, device: torch.device) -> dict[str, float]:
    model.eval()
    correct = {'charge': 0, 'count': 0}
    bad_counts = {'charge': 0, 'count': 0}
    total = n_bad = 0
    acc_stats = {}
    absmax = {'charge': 0., 'count': 0.}
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        charge, count, stats = model(x, return_both=True)
        total += y.numel()
        invalid = ~torch.isfinite(charge).all(1) | ~torch.isfinite(count).all(1)
        n_bad += int(invalid.sum())
        for k, lg in (('charge', charge), ('count', count)):
            valid = torch.isfinite(lg).all(1)
            bad_counts[k] += int((~valid).sum())
            correct[k] += int(((lg.argmax(1) == y) & valid).sum())
            fin = torch.where(torch.isfinite(lg), lg, 0.)
            absmax[k] = max(absmax[k], float(fin.abs().max()))
        for k, v in stats.items():
            acc_stats[k] = acc_stats.get(k, 0.) + v * y.numel()
    if total == 0:
        raise ValueError("Empty evaluation dataset")
    out = {f"acc_{k}": c / total for k, c in correct.items()}
    out["acc"] = out[f"acc_{model.readout}"]
    out.update({k: v / total for k, v in acc_stats.items()})
    # Ratio of total charge to total actual nonzero events, not batch means.
    events = acc_stats.get("hidden_events_per_sample", 0.)
    if "hidden_charge_per_sample" in acc_stats:
        out["mean_spike_value"] = acc_stats["hidden_charge_per_sample"] / events if events else 0.
        out["mean_amplitude"] = out["mean_spike_value"] - model.cfg.f0 if events and not model.cfg.binary else 0.
    out["logit_absmax_charge"] = absmax['charge']
    out["logit_absmax"] = absmax[model.readout]
    out["nonfinite_samples"] = n_bad / total
    for k, n in bad_counts.items():
        out[f"nonfinite_{k}"] = n / total
    return out


def energy_stats(model: SpikingMLP, ev: dict[str, float]) -> dict[str, float]:
    """Event accounting.

    We keep reporting events/synapse for continuity with the rest of the project,
    but for v5 this is only an *event* count: one event now carries an analog
    value s_t >= pi > 0, i.e. it is a weighted write, not a binary accumulate.
    Both numbers are reported so the caveat is visible in the JSON.
    """
    n_syn = model.fc1.weight.numel() + model.fc2.weight.numel()
    n_ev = ev["hidden_events_per_sample"] * model.n_out
    return {
        "synapses": float(n_syn),
        "hidden_events_per_sample": ev["hidden_events_per_sample"],
        "synapse_events_per_inference": n_ev,
        "events_per_synapse": n_ev / n_syn,
        "mean_event_amplitude": ev["mean_spike_value"],
        "mean_excess_amplitude": ev["mean_amplitude"],
        "amp_cap": model.cfg.amp_cap,
        "event_kind": "binary accumulate" if model.cfg.binary else "analog weighted write",
        "input_layer_mode": "analog (direct)" if model.encoder == "direct" else "binary (poisson)",
    }


def main() -> int:
    args = build_argparser().parse_args()
    if args.encoder == "poisson" and args.normalize:
        raise SystemExit("--encoder poisson needs pixels in [0,1]; drop --normalize")
    if args.epochs <= 0 or args.batch_size <= 0 or args.val_size <= 0 or (args.train_limit is not None and args.train_limit <= 0):
        raise SystemExit("epochs, batch-size, val-size and train-limit must be positive")
    args.in_dim = input_dim(args.dataset)
    if args.loader_seed is None:
        args.loader_seed = args.seed

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    model = make_model(args).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    c = model.cfg
    print(f"device={device}  dataset={args.dataset}  in_dim={args.in_dim}  "
          f"input_scale={args.input_scale:g}")
    print(f"params={n_par:,}  T={args.T}  hidden={args.hidden}")
    print(f"neuron={c.neuron}  beta={c.beta}  theta={c.theta}  pi={c.pi}  "
          f"amp_cap={c.amp_cap:g}  grad_mode={c.grad_mode}  "
          f"surrogate={c.surrogate}  readout={model.readout}  spike_norm={model.spike_norm}  "
          f"f={c.f_shape}")
    print(f"effective_reset={c.reset}  jump_rule={c.jump_rule}  cap_grad={c.cap_grad}  "
          f"f(0)={c.f0:g}  logit_reduce={model.logit_reduce}  cache_direct={model.cache_direct}")

    if args.dry_run:
        x = torch.rand(4, 1, 28, 28, device=device) if args.in_dim == 784 \
            else torch.rand(4, 3, 32, 32, device=device)
        charge, count, stats = model(x, return_both=True)
        charge, count = charge.detach(), count.detach()
        print("dry-run forward ok (no dataset, no optimiser, no weight change)")
        print(f"  charge logits {tuple(charge.shape)}  range "
              f"[{float(charge.min()):.4f}, {float(charge.max()):.4f}]")
        print(f"  count  logits {tuple(count.shape)}  range "
              f"[{float(count.min()):.4f}, {float(count.max()):.4f}]")
        for k in ("hidden_events_per_neuron_step", "hidden_charge_per_neuron_step",
                  "mean_amplitude", "silent_frac"):
            print(f"  {k:34s} {stats[k]:.4f}")
        return 0

    out_dir = Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"Refusing to overwrite nonempty run directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "config.json", {"args": vars(args), "neuron_cfg": vars(c), "effective_reset": c.reset,
               "code_sha256": source_hashes(), "torch": torch.__version__, "device": str(device),
               "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"})
    loaders = get_loaders(batch_size=args.batch_size, val_size=args.val_size,
                          seed=args.seed, normalize=args.normalize,
                          train_limit=args.train_limit, dataset=args.dataset,
                          split_seed=args.split_seed, loader_seed=args.loader_seed)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    csv_path = out_dir / "metrics.csv"
    best_val, best_epoch = -1.0, -1
    t0 = time.time()
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["epoch", "lr", "train_loss", "train_acc", "val_acc",
                         "val_acc_charge", "val_acc_count", "val_hidden_events_per_sample",
                         "val_mean_amplitude", "val_silent_frac", "val_nonfinite_samples", "elapsed_s"])
        for epoch in range(1, args.epochs + 1):
            model.train()
            loss_sum = torch.zeros((), device=device)
            correct = torch.zeros((), device=device, dtype=torch.long)
            total = 0
            epoch_lr = opt.param_groups[0]["lr"]
            for x, y in loaders["train"]:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = compute_loss(logits, y, args.loss)
                checked_step(loss, model, opt)
                loss_sum += loss.detach() * y.numel()
                correct += (logits.detach().argmax(1) == y).sum()
                total += y.numel()
            sched.step()

            tr_loss, tr_acc = float(loss_sum) / max(total, 1), int(correct) / max(total, 1)
            val = evaluate(model, loaders["val"], device) if loaders["val"] else {}
            val_acc = val.get("acc", float("nan"))
            elapsed = time.time() - t0
            writer.writerow([epoch, epoch_lr, f"{tr_loss:.4f}",
                             f"{tr_acc:.4f}", f"{val_acc:.4f}",
                             f"{val.get('acc_charge', float('nan')):.4f}",
                             f"{val.get('acc_count', float('nan')):.4f}",
                             f"{val.get('hidden_events_per_sample', float('nan')):.1f}",
                             f"{val.get('mean_amplitude', float('nan')):.4f}",
                             f"{val.get('silent_frac', float('nan')):.3f}",
                             f"{val.get('nonfinite_samples', float('nan')):.6f}", f"{elapsed:.1f}"])
            fh.flush()
            print(f"epoch {epoch:2d}/{args.epochs}  loss {tr_loss:.4f}  "
                  f"train {tr_acc * 100:.2f}%  val {val_acc * 100:.2f}% "
                  f"(charge {val.get('acc_charge', float('nan')) * 100:.2f} / "
                  f"count {val.get('acc_count', float('nan')) * 100:.2f})  [{elapsed:.0f}s]")

            if val.get("nonfinite_samples", 1.) or not all(math.isfinite(v) for v in val.values()):
                raise FloatingPointError(f"Invalid validation at epoch {epoch}; see metrics.csv")
            if val_acc > best_val:
                best_val, best_epoch = val_acc, epoch
                torch.save({"model": model.state_dict(), "args": vars(args),
                            "epoch": epoch, "val_acc": val_acc}, out_dir / "best.pt")

    if best_epoch < 0:
        raise RuntimeError("No valid checkpoint")
    ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    test = evaluate(model, loaders["test"], device)
    if test["nonfinite_samples"] or not all(math.isfinite(v) for v in test.values()):
        raise FloatingPointError("Invalid test result")
    summary = {
        "schema_version": 6, "args": vars(args), "effective_reset": c.reset,
        "test_metrics": test,
        "best_epoch": best_epoch,
        "best_val_acc": best_val,
        "test_acc": test["acc"],
        "test_acc_charge": test["acc_charge"],
        "test_acc_count": test["acc_count"],
        "hidden_events_per_sample": test["hidden_events_per_sample"],
        "out_events_per_sample": test["out_events_per_sample"],
        "mean_amplitude": test["mean_amplitude"],
        "silent_frac": test["silent_frac"],
        "logit_absmax": test.get("logit_absmax"),
        "logit_absmax_charge": test.get("logit_absmax_charge"),
        **energy_stats(model, test),
        "neuron_cfg": vars(c),
        "dataset": args.dataset,
        "in_dim": args.in_dim,
        "input_scale": args.input_scale,
        "params": float(n_par),
        "wall_clock_s": round(time.time() - t0, 1),
    }
    write_json(out_dir / "summary.json", summary)

    print("\n=== test ===")
    print(f"accuracy (charge readout) : {test['acc_charge'] * 100:.2f}%")
    print(f"accuracy (count  readout) : {test['acc_count'] * 100:.2f}%")
    print(f"best val {best_val * 100:.2f}% @ epoch {best_epoch}")
    print(f"hidden events / sample    : {test['hidden_events_per_sample']:.1f}")
    print(f"mean actual event value   : {test['mean_spike_value']:+.4f}")
    print(f"events/synapse            : {summary['events_per_synapse']:.3f}"
          f"   [{summary['event_kind']}]")
    print(f"outputs                   : {out_dir / 'best.pt'}, {csv_path}, "
          f"{out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
