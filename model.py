"""A 784 -> hidden -> 10 spiking MLP built from the **v5 neuron** and trained with
surrogate gradients.

Everything about the neuron comes from ``../NEURON.md`` and is implemented once in
``v5_neuron.py``.  This file only assembles it into a network and defines the readout.

Three neuron modes are selectable, so that v5 can be measured against the neuron it
replaces (``01_direct_gradient``) under an otherwise identical training setup:

    --neuron v5       s = (pi + v - theta)*1[v>=theta],  reset to 0      (NEURON.md)
    --neuron v5_sub   same output,                        reset by theta (v4)
    --neuron lif      s = 1[v>=theta],                    reset by theta (01 baseline)

Readout
-------
NEURON.md §1.3 defines the neuron's natural scalar as S = (1/T) sum_t s_t, a *charge*
(analog) readout rather than a spike count.  Both are available::

    --readout charge   logits = sum_t s_t          (default; the v5 readout)
    --readout count    logits = sum_t 1[s_t > 0]   (the ordinary rate readout)

The logits are the **raw sums**, not the per-step means: argmax is invariant to the
1/T factor, and keeping the sums makes ``--neuron lif`` numerically identical to
``01_direct_gradient`` (same logit scale, hence the same effective learning rate).
Use logit_reduce="mean" for per-step mean logits.

``forward(..., return_both=True)`` returns both readouts plus the statistics, which is
what ``eval.py`` uses to compare them on the same weights.
"""
from __future__ import annotations

from dataclasses import dataclass

import math
import torch
import torch.nn as nn

from v5_neuron import GRAD_MODES, NEURONS, SURROGATES, step


@dataclass
class NeuronCfg:
    """Per-neuron parameters (NEURON.md §1.1).  theta is a unit; beta and pi are not."""

    neuron: str = "v5"                  # v5 | v5_sub | lif
    beta: float = 0.9
    theta: float = 1.0
    pi: float = 1.0
    amp_cap: float = 1.0                # G5: s <= pi + amp_cap; inf = unbounded v5
    slope: float = 25.0
    surrogate: str = "fast_sigmoid"
    grad_mode: str = "full"
    f_shape: str = "linear"             # linear | sigmoid | tanh | tanh_const
    f_const: float = 0.5                # the added constant b for tanh_const / atan_const / affine
    f_a: float = 1.0                    # the slope a for f_shape="affine"

    reset_mode: str | None = None
    jump_rule: str = "f0"
    cap_grad: str = "exact"

    def __post_init__(self) -> None:
        if self.reset_mode not in (None, "zero", "subtract", "drive", "wsum"):
            raise ValueError("invalid reset_mode")
        if self.jump_rule not in ("f0", "legacy") or self.cap_grad not in ("exact", "ste"):
            raise ValueError("invalid jump_rule or cap_grad")
        if not all(math.isfinite(v) for v in (self.beta, self.theta, self.pi, self.slope, self.f_const, self.f_a)) or self.slope <= 0 or math.isnan(self.amp_cap):
            raise ValueError("invalid neuron numeric parameters")
        if not self.binary and (self.f0 < 0 or (self.f_shape == "affine" and self.f_a < 0)):
            raise ValueError("amplitude must be nonnegative")
        if self.neuron not in NEURONS:
            raise ValueError(f"neuron must be one of {NEURONS}")
        if self.surrogate not in SURROGATES:
            raise ValueError(f"surrogate must be one of {SURROGATES}")
        if self.grad_mode not in GRAD_MODES:
            raise ValueError(f"grad_mode must be one of {GRAD_MODES}")
        if not (0.0 <= self.beta < 1.0):
            raise ValueError("beta must be in [0,1)")
        if self.theta <= 0 or self.pi < 0:
            raise ValueError("theta > 0 and pi >= 0 are required")
        if self.amp_cap < 0:
            raise ValueError("amp_cap must be >= 0 (use inf to disable the cap)")
        if self.f_shape not in ("linear", "sigmoid", "tanh", "tanh_const", "atan_const",
                               "affine", "square", "square_const", "sigmoid_bias"):
            raise ValueError("f_shape must be linear|sigmoid|tanh|tanh_const|atan_const|"
                             "affine|square|square_const|sigmoid_bias")

    @property
    def binary(self) -> bool:
        return self.neuron == "lif"

    @property
    def reset(self) -> str:
        if self.reset_mode is not None:
            return self.reset_mode
        return {"v5": "zero", "v5_drive": "drive", "v5_wsum": "wsum"}.get(
            self.neuron, "subtract")

    @property
    def f0(self) -> float:
        if self.binary:
            return 1.
        if self.f_shape == "linear":
            return self.pi
        if self.f_shape == "sigmoid":
            return .5
        if self.f_shape == "sigmoid_bias":
            return .5 + self.f_const
        if self.f_shape in ("tanh", "square"):
            return 0.
        return self.f_const


def _target(c: NeuronCfg, drive: torch.Tensor, wsum: torch.Tensor | None):
    """Reset value for the 'drive' / 'wsum' rules; None for the other rules."""
    if c.reset == "drive":
        return drive - c.theta
    if c.reset == "wsum":
        return (wsum - c.theta).unsqueeze(0).expand_as(drive)
    return None


def _event(s: torch.Tensor) -> torch.Tensor:
    """Hard event indicator forward, identity (ds) backward.

    Needed because ``1[s>0]`` is not differentiable.  This is the usual
    straight-through device and makes ``--readout count`` trainable as well as
    evaluable: the forward value is the event count, the backward value is the
    neuron's own gradient.
    """
    hard = (s > 0).to(s.dtype)
    return hard + (s - s.detach())  # legacy amplitude-STE; not gate gradient


class SpikingMLP(nn.Module):
    """Two-layer LIF/v5 network unrolled over T steps (stateless across samples)."""

    def __init__(self, hidden: int = 1000, n_out: int = 10, T: int = 25,
                 cfg: NeuronCfg | None = None, encoder: str = "direct",
                 readout: str = "charge", spike_norm: str = "none",
                 spike_norm_target: float | None = None,
                 in_dim: int = 28 * 28,
                 input_scale: float = 1.0, logit_reduce: str = "sum",
                 cache_direct: bool = True, norm_floor: float = 1.0) -> None:
        super().__init__()
        if encoder not in ("direct", "poisson"):
            raise ValueError("encoder must be 'direct' or 'poisson'")
        if readout not in ("charge", "count"):
            raise ValueError("readout must be 'charge' or 'count'")
        if spike_norm not in ("none", "max", "l1"):
            raise ValueError("spike_norm must be 'none', 'max' or 'l1'")
        if min(hidden, n_out, T, in_dim) <= 0:
            raise ValueError("dimensions and T must be positive")
        if logit_reduce not in ("sum", "mean") or not math.isfinite(norm_floor) or norm_floor <= 0:
            raise ValueError("invalid readout reduction or normalization floor")
        if not math.isfinite(input_scale) or input_scale <= 0:
            raise ValueError("input_scale must be > 0")
        self.hidden, self.n_out, self.T = hidden, n_out, T
        self.cfg = cfg or NeuronCfg()
        self.encoder, self.readout = encoder, readout
        self.spike_norm = spike_norm
        self.spike_norm_target = spike_norm_target
        self.in_dim = in_dim
        self.input_scale = float(input_scale)
        self.logit_reduce, self.cache_direct, self.norm_floor = logit_reduce, cache_direct, norm_floor

        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, n_out)

    def _drive_input(self, s: torch.Tensor) -> torch.Tensor:
        """One-step normalisation of the presynaptic spike vector before the sum.

        ``none``: drive = W s                     (the plain v5 connection)
        ``max`` : drive = W (s / max(s))           scale-invariant above the floor;
                                                   not invariant to event count,
                                                   but relative amplitudes survive
        ``l1``  : drive = W (s / ||s||_1)          above the floor, total magnitude is
                                                   removed; ``spike_norm_target``
                                                   rescales it back to a chosen
                                                   charge per step (without a target
                                                   the layer goes silent at init,
                                                   because the drive drops ~50x)
        """
        if self.spike_norm == "none":
            return s
        if self.spike_norm == "max":
            den = s.amax(dim=1, keepdim=True).clamp_min(self.norm_floor)
            return s / den
        den = s.sum(dim=1, keepdim=True).clamp_min(self.norm_floor)      # "l1"
        out = s / den
        if self.spike_norm_target is not None:
            out = out * float(self.spike_norm_target)
        return out

    # ------------------------------------------------------------- one pass --
    def _run(self, x: torch.Tensor, stats: bool = True, both: bool = True) -> dict[str, torch.Tensor]:
        if x.dim() == 4:
            x = x.flatten(1)
        B = x.shape[0]
        dev, dt = x.device, x.dtype
        c = self.cfg

        v1 = torch.zeros(B, self.hidden, device=dev, dtype=dt)
        v2 = torch.zeros(B, self.n_out, device=dev, dtype=dt)
        acc = {}
        if stats:
            acc.update({k: torch.zeros_like(v1) for k in ("s1", "e1", "c1")})
            acc.update({k: torch.zeros_like(v2) for k in ("s2", "e2", "c2", "n2")})
        else:
            if both or self.readout == "charge":
                acc["s2"] = torch.zeros_like(v2)
            if both or self.readout == "count":
                acc["c2"] = torch.zeros_like(v2)

        # reset targets for the "drive" / "wsum" rules
        wsum1 = self.fc1.weight.sum(1) if c.reset == "wsum" else None
        wsum2 = self.fc2.weight.sum(1) if c.reset == "wsum" else None

        cached = self.fc1(x * self.input_scale) if self.encoder == "direct" and self.cache_direct else None
        for _ in range(self.T):
            if cached is None:
                cur = torch.bernoulli(x) if self.encoder == "poisson" else x
                drive1 = self.fc1(cur * self.input_scale)
            else:
                drive1 = cached
            v1 = c.beta * v1 + drive1
            s1, g1, v1 = step(v1, c.theta, c.pi, c.slope, c.surrogate,
                              c.grad_mode, c.binary, c.reset, c.amp_cap,
                              _target(c, drive1, wsum1), c.f_shape, c.f_const, c.f_a, c.jump_rule, c.cap_grad)
            drive2 = self.fc2(self._drive_input(s1))      # <- analog drive
            v2 = c.beta * v2 + drive2
            s2, g2, v2 = step(v2, c.theta, c.pi, c.slope, c.surrogate,
                              c.grad_mode, c.binary, c.reset, c.amp_cap,
                              _target(c, drive2, wsum2), c.f_shape, c.f_const, c.f_a, c.jump_rule, c.cap_grad)

            if "s2" in acc:
                acc["s2"] = acc["s2"] + s2
            if "c2" in acc:
                acc["c2"] = acc["c2"] + _event(s2)
            if stats:
                acc["s1"] = acc["s1"] + s1.detach()
                acc["e1"] = acc["e1"] + g1
                acc["e2"] = acc["e2"] + g2
                acc["c1"] = acc["c1"] + (s1.detach() > 0).to(dt)
                acc["n2"] = acc["n2"] + (s2.detach() > 0).to(dt)

        return acc

    def forward(self, x: torch.Tensor, return_stats: bool = False,
                return_both: bool = False):
        diagnostics = return_stats or return_both
        r = self._run(x, stats=diagnostics, both=return_both)
        B = x.shape[0]
        scale = self.T if self.logit_reduce == "mean" else 1
        logits = r["s2" if self.readout == "charge" else "c2"] / scale

        if not (return_stats or return_both):
            return logits

        charge, count = r["s2"] / scale, r["c2"] / scale
        cfg = self.cfg
        n_ev = float(r["c1"].sum().detach())
        n_s = float(r["s1"].sum().detach())
        stats = {
            "hidden_events_per_neuron_step": float(r["c1"].mean().detach()) / self.T,
            "hidden_charge_per_neuron_step": float(r["s1"].mean().detach()) / self.T,
            "out_events_per_neuron_step": float(r["n2"].mean().detach()) / self.T,
            "out_charge_per_neuron_step": float(r["s2"].mean().detach()) / self.T,
            "hidden_events_per_sample": n_ev / B,
            "out_events_per_sample": float(r["n2"].sum().detach()) / B,
            "hidden_gate_count_per_sample": float(r["e1"].sum()) / B,
            "out_gate_count_per_sample": float(r["e2"].sum()) / B,
            "hidden_charge_per_sample": n_s / B,
            # mean excess of a spike over the minimum spike value f(0):
            # f(0) = pi for the linear domain, 0.5 for sigmoid(z).
            "mean_spike_value": (0.0 if n_ev == 0 else n_s / n_ev),
            "mean_amplitude": (0.0 if cfg.binary or n_ev == 0 else
                               n_s / n_ev - cfg.f0),
            # fraction of (sample, unit) pairs that emit nothing in the whole pass;
            # the drive is constant per sample, so silence is a per-sample property
            "silent_frac": float((r["c1"] == 0).float().mean()),
        }
        if return_both:
            return charge, count, stats
        return logits, stats

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x).argmax(dim=1)


# ----------------------------------------------------------------------- --
def _selfcheck() -> int:
    """Forward + backward on random tensors.  No dataset, no optimiser, no weight change."""
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"  {'OK  ' if cond else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")

    torch.manual_seed(0)
    x = torch.rand(8, 1, 28, 28)

    for mode, readout in (("v5", "charge"), ("v5_sub", "charge"), ("lif", "count")):
        cfg = NeuronCfg(neuron=mode)
        net = SpikingMLP(hidden=64, T=12, cfg=cfg, readout=readout)
        before = [p.detach().clone() for p in net.parameters()]

        logits, stats = net(x, return_stats=True)
        loss = torch.nn.functional.cross_entropy(logits, torch.randint(0, 10, (8,)))
        loss.backward()                                  # <- gradients, no step()
        gnorm = sum(float(p.grad.abs().sum()) for p in net.parameters()
                    if p.grad is not None)
        unchanged = all(torch.equal(a, b) for a, b in zip(before, net.parameters()))

        lg = logits.detach()
        print(f"\n  neuron={mode:6s} readout={readout}")
        print(f"    logits {tuple(logits.shape)}  range [{float(lg.min()):.4f}, "
              f"{float(lg.max()):.4f}]")
        print(f"    hidden events/neuron/step {stats['hidden_events_per_neuron_step']:.4f}"
              f"   mean amplitude {stats['mean_amplitude']:+.4f}"
              f"   silent {stats['silent_frac'] * 100:.1f}%")
        check(f"{mode}: forward shape", tuple(logits.shape) == (8, 10))
        check(f"{mode}: logits finite", bool(torch.isfinite(logits).all()))
        check(f"{mode}: gradient reaches the weights", gnorm > 0, f"|grad|_1={gnorm:.3e}")
        check(f"{mode}: no weight was modified", unchanged)

    # grad-mode ablation: all three must carry a nonzero learning signal
    for gm in GRAD_MODES:
        net = SpikingMLP(hidden=64, T=12, cfg=NeuronCfg(grad_mode=gm))
        logits = net(x)
        torch.nn.functional.cross_entropy(logits, torch.arange(8) % 10).backward()
        gn = float(net.fc1.weight.grad.abs().sum())
        check(f"grad_mode={gm:6s}: fc1 grad nonzero", gn > 0, f"|grad|_1={gn:.3e}")

    # pi = 0 collapse, and the count readout must be trainable too
    net0 = SpikingMLP(hidden=64, T=12, cfg=NeuronCfg(pi=0.0))
    lg0 = net0(x)
    check("pi=0: logits non-negative", bool((lg0 >= 0).all()))
    netc = SpikingMLP(hidden=64, T=12, readout="count")
    netc(x).sum().backward()
    check("count readout: backward works",
          float(netc.fc1.weight.grad.abs().sum()) > 0)

    print("\n" + ("ALL CHECKS PASSED" if ok else "!!! SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(_selfcheck())
