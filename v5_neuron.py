"""The v5 neuron (see ``../NEURON.md``) as a torch op with surrogate gradients.

Per step, NEURON.md says::

    ṽ_t = β v_{t-1} + I_t
    s_t = (π + ṽ_t - θ) · 1[ṽ_t >= θ]        # = f(ṽ_t - θ),  f(0) = π
    v_t = 0            if ṽ_t >= θ           # repolarise to 0, excess DISCARDED
    v_t = ṽ_t          otherwise

**G5 (amplitude bound).**  The definition above is unbounded above, and
``NEURON.md`` §6 lists that as an open assembly question.  ``amp_cap`` closes it::

    s_t = (π + min(ṽ_t - θ, amp_cap)) · 1[ṽ_t >= θ]        # s_t <= π + amp_cap

V6 uses f(0) for the jump coefficient; jump_rule="legacy" retains the old linear surrogate.
This is not only a guard on the logit scale.  It also changes the gradient: once
``ṽ - θ > amp_cap`` the output is constant, so its exact branch derivative is zero (the surrogate remains).  That restores the property an ordinary LIF has for free
(its gradient is localised near threshold) while keeping the analogue branch
active in ``0 <= ṽ-θ < amp_cap``.
``amp_cap=inf`` reproduces the unbounded v5 of ``NEURON.md``.

Why the backward pass is not the usual LIF one
----------------------------------------------
A standard LIF emits ``s = 1[ṽ >= θ]``, so *every* gradient is a
pseudo-derivative: nothing about a spike is real-valued.

In v5 the output is affine above threshold, so with ``z = ṽ - θ``::

    s = (π + z) · H(z),      H = 1[z >= 0] = Heaviside
    ds/dṽ = H(z)  +  (π + z)·δ(z)

* the first term is the **exact** (a.e.) derivative of the analogue branch and
  needs no surrogate at all;
* the second is the Dirac delta of the jump at threshold (the event itself);
  we replace δ by a smooth pseudo-derivative σ', exactly the Neftci et al. (2019)
  trick for a binary spike.

So the default ``grad_mode="full"`` is::

    ds/dṽ = 1[z >= 0] + π·σ'(z)

Two ablations are exposed, because which term carries the learning signal is not
obvious a priori and this is the whole point of the experiment::

    grad_mode="branch" : ds/dṽ = 1[z >= 0]        (no surrogate anywhere)
    grad_mode="gate"   : ds/dṽ = π·σ'(z)           (surrogate only)
    grad_mode="sig"    : ds/dṽ = σ'(z)             (plain LIF surrogate, exactly
                                                    the backward of 01_direct_gradient)

``sig`` is the control that matters for "is the forward analogue path the problem,
or the backward branch term?": it keeps the v5 forward (analogue spikes) but trains
with exactly the surrogate an ordinary LIF uses.

The reset uses the hard gate and is **not** differentiated (``v ← v·(1-gate)``,
so the reset path contributes the factor ``(1-gate)``).  Differentiating through
the reset jump is the usual practice to skip; it is a measure-zero event.
"""
from __future__ import annotations

import torch

SURROGATES = ("fast_sigmoid", "atan", "rectangular", "sigmoid_linear")
GRAD_MODES = ("full", "branch", "gate", "sig")
# "lif" is the ordinary binary neuron of 01_direct_gradient, kept as a control.
# "v5_drive" resets to (drive - theta); "v5_wsum" resets to (sum of the incoming
# weights - theta), which is input-independent.  See repolarise().
NEURONS = ("v5", "v5_sub", "v5_drive", "v5_wsum", "lif")


def surrogate_grad(z: torch.Tensor, slope: float, kind: str) -> torch.Tensor:
    """Smooth stand-in for the Dirac delta d1[z>=0]/dz, centred on z = 0.

    Same three shapes as ``01_direct_gradient/model.py`` so the two
    implementations are directly comparable.
    """
    if kind == "fast_sigmoid":
        return 1.0 / (1.0 + slope * z.abs()) ** 2
    if kind == "atan":
        return (slope / 2.0) / (1.0 + (torch.pi * slope * z / 2.0) ** 2)
    if kind == "rectangular":
        return slope * (z.abs() < 1.0 / slope).to(z.dtype)
    if kind == "sigmoid_linear":
        # z < 0 : sigmoid(4z)          -> 0 far below threshold, 0.5 at threshold
        # z >= 0: z + 0.5              -> 0.5 at threshold, grows without bound
        # C1-continuous at z = 0 (value 0.5, derivative 1.0 from both sides).
        # Note: this surrogate *increases* with distance above threshold, unlike
        # every other surrogate here; ``slope`` is unused.
        return torch.where(z < 0, torch.sigmoid(4.0 * z), z + 0.5)
    raise ValueError(f"unknown surrogate {kind!r}; choose from {SURROGATES}")


class _V5SpikeFn(torch.autograd.Function):
    """Forward: exact v5 output (with the G5 cap).  Backward: branch + surrogate event."""

    @staticmethod
    def forward(ctx, v, theta, pi, slope, kind, grad_mode, binary, amp_cap, f_shape, f_const,
                f_a, jump_rule, cap_grad):
        ctx.save_for_backward(v)
        ctx.theta, ctx.pi = float(theta), float(pi)
        ctx.slope, ctx.kind = float(slope), kind
        ctx.grad_mode, ctx.binary = grad_mode, bool(binary)
        ctx.amp_cap, ctx.f_shape = float(amp_cap), f_shape
        ctx.f_const = float(f_const)
        ctx.f_a = float(f_a)
        ctx.jump_rule, ctx.cap_grad = jump_rule, cap_grad

        z = v - ctx.theta
        gate = z >= 0
        # Avoid evaluating growing amplitude functions on inactive negative inputs.
        p = z.clamp_min(0)
        if ctx.binary:
            out = gate.to(v.dtype)
        else:
            if ctx.f_shape == "sigmoid":
                amp = torch.sigmoid(p)
            elif ctx.f_shape == "sigmoid_bias":
                amp = torch.sigmoid(p) + ctx.f_const
            elif ctx.f_shape in ("tanh", "tanh_const"):
                amp = torch.tanh(p) + (ctx.f_const if ctx.f_shape == "tanh_const" else 0.)
            elif ctx.f_shape == "atan_const":
                amp = torch.atan(p) + ctx.f_const
            elif ctx.f_shape in ("square", "square_const"):
                amp = p.square() + (ctx.f_const if ctx.f_shape == "square_const" else 0.)
            elif ctx.f_shape == "affine":
                amp = ctx.f_a * p + ctx.f_const
            else:
                amp = ctx.pi + p.clamp(max=ctx.amp_cap)
            out = torch.where(gate, amp, 0.)
        # Invalid membrane states must not be silently converted into finite spikes.
        return out.masked_fill(~torch.isfinite(v), float("nan"))

    @staticmethod
    def backward(ctx, grad_out):
        (v,) = ctx.saved_tensors
        z = v - ctx.theta
        gate = (z >= 0).to(v.dtype)
        delta = surrogate_grad(z, ctx.slope, ctx.kind)

        if ctx.binary:                      # binary LIF control: surrogate only
            d = delta
        elif ctx.f_shape == "tanh":
            # s = H(z) tanh(z) is CONTINUOUS at z=0 (f(0)=tanh 0=0),
            # so there is no jump term at all: the gradient is exact a.e.
            f = torch.tanh(z)
            branch = gate * (1.0 - f * f)
            if ctx.grad_mode == "branch" or ctx.grad_mode == "full":
                d = branch
            elif ctx.grad_mode == "sig":
                d = delta                   # deliberately surrogate-only (ablation)
            else:                           # "gate"
                d = torch.zeros_like(z)     # the jump amplitude is f(0) = 0
        elif ctx.f_shape == "atan_const":
            # s = H(z)(c + arctan z): f(0)=c, f'(z) = 1/(1+z^2) decays only algebraically
            branch = gate / (1.0 + z * z)
            jump = ctx.f_const * delta
            if ctx.grad_mode == "branch":
                d = branch
            elif ctx.grad_mode == "sig":
                d = delta
            elif ctx.grad_mode == "gate":
                d = jump
            else:                               # "full"
                d = branch + jump
        elif ctx.f_shape in ("square", "square_const"):
            # f'(z) = 2z above threshold (grows without bound), f(0) = 0 or c
            branch = torch.where(gate.bool(), 2.0 * z, 0.)
            jump = (ctx.f_const if ctx.f_shape == "square_const" else 0.0) * delta
            if ctx.grad_mode == "branch":
                d = branch
            elif ctx.grad_mode == "sig":
                d = delta
            elif ctx.grad_mode == "gate":
                d = jump
            else:                               # "full"
                d = branch + jump
        elif ctx.f_shape == "affine":
            # s = H(z)(a z + b): f'(z) = a (constant, never decays), f(0) = b
            branch = gate * ctx.f_a
            jump = ctx.f_const * delta
            if ctx.grad_mode == "branch":
                d = branch
            elif ctx.grad_mode == "sig":
                d = delta
            elif ctx.grad_mode == "gate":
                d = jump
            else:                               # "full"
                d = branch + jump
        elif ctx.f_shape == "tanh_const":
            # s = H(z)(c + tanh z): f(0) = c > 0, so the jump is back
            f = torch.tanh(z)
            branch = gate * (1.0 - f * f)
            jump = ctx.f_const * delta
            if ctx.grad_mode == "branch":
                d = branch
            elif ctx.grad_mode == "sig":
                d = delta
            elif ctx.grad_mode == "gate":
                d = jump
            else:                               # "full"
                d = branch + jump
        elif ctx.f_shape == "sigmoid_bias":
            # s = H(z)(sigmoid(z) + c): f'(z) = sigma'(z) decays exactly as for plain
            # sigmoid; only the jump weight changes, to f(0) = 0.5 + c.
            f = torch.sigmoid(z)
            branch = gate * (f * (1.0 - f))
            jump = (0.5 + ctx.f_const) * delta
            if ctx.grad_mode == "branch":
                d = branch
            elif ctx.grad_mode == "sig":
                d = delta
            elif ctx.grad_mode == "gate":
                d = jump
            else:                               # "full"
                d = branch + jump
        elif ctx.f_shape == "sigmoid":
            # s = H(z) f(z), f = sigmoid  ->  ds/dz = f'(z)H(z) + f(0) delta(z)
            f = torch.sigmoid(z)
            branch = gate * (f * (1.0 - f))     # decays with |z|, unlike the linear case
            jump = 0.5 * delta                  # f(0) = sigmoid(0) = 0.5
            if ctx.grad_mode == "branch":
                d = branch
            elif ctx.grad_mode == "sig":
                d = delta
            elif ctx.grad_mode == "gate":
                d = jump
            else:                               # "full"
                d = branch + jump
        else:
            o = z.clamp(max=ctx.amp_cap)
            # the affine branch contributes only while it is not clipped
            branch = gate if ctx.cap_grad == "ste" else gate * (z < ctx.amp_cap).to(z.dtype)
            jump = (ctx.pi + o) * delta if ctx.jump_rule == "legacy" else ctx.pi * delta
            if ctx.grad_mode == "branch":
                d = branch
            elif ctx.grad_mode == "gate":
                d = jump
            elif ctx.grad_mode == "sig":
                d = delta              # exactly the plain LIF surrogate, no (pi+z)
            else:                       # "full"
                d = branch + jump
        return grad_out * d, None, None, None, None, None, None, None, None, None, None, None, None


def spike(v: torch.Tensor, theta: float = 1.0, pi: float = 1.0,
          slope: float = 25.0, kind: str = "fast_sigmoid",
          grad_mode: str = "full", binary: bool = False,
          amp_cap: float = float("inf"), f_shape: str = "linear",
          f_const: float = 0.5, f_a: float = 1.0,
          jump_rule: str = "f0", cap_grad: str = "exact") -> torch.Tensor:
    """One v5 output (or a binary LIF output when ``binary=True``)."""
    return _V5SpikeFn.apply(v, theta, pi, slope, kind, grad_mode, binary,
                            amp_cap, f_shape, f_const, f_a, jump_rule, cap_grad)


def gate_of(v: torch.Tensor, theta: float) -> torch.Tensor:
    """The firing indicator, detached (bool has no grad_fn)."""
    return (v >= theta).to(v.dtype)


def repolarise(v: torch.Tensor, gate: torch.Tensor, theta: float,
               mode: str = "zero", target: torch.Tensor | None = None) -> torch.Tensor:
    """Reset after the output.

    ``mode="zero"``      : v <- 0                (v5; the excess is discarded)
    ``mode="subtract"``  : v <- v - theta*gate   (v4/LIF; the excess is kept)
    ``mode="drive"``     : v <- drive - theta    (only the *input* excess survives;
                           the accumulated beta*v is dropped)
    ``mode="wsum"``      : v <- sum_i w_ji - theta  (input-independent: a fixed
                           per-neuron value; equals 0 when the row sums to theta)

    ``target`` carries the pre-computed reset value for the last two modes.  The
    reset is not differentiated, consistently with the other modes.
    """
    if mode == "zero":
        return torch.where(gate.bool(), 0., v)
    if mode == "subtract":
        return v - theta * gate
    if mode in ("drive", "wsum"):
        if target is None:
            raise ValueError(f"reset='{mode}' needs a pre-computed target")
        return torch.where(gate > 0, target.detach(), v)
    raise ValueError(f"unknown reset mode {mode!r}")


def step(v: torch.Tensor, theta: float, pi: float, slope: float, kind: str,
         grad_mode: str, binary: bool, reset: str = "zero",
         amp_cap: float = float("inf"), target: torch.Tensor | None = None,
         f_shape: str = "linear", f_const: float = 0.5, f_a: float = 1.0,
         jump_rule: str = "f0", cap_grad: str = "exact"):
    """(s_t, gate_t, v_t) for one step."""
    s = spike(v, theta, pi, slope, kind, grad_mode, binary, amp_cap, f_shape, f_const, f_a, jump_rule, cap_grad)
    g = gate_of(v, theta)
    return s, g, repolarise(v, g, theta, reset, target)


# ------------------------------------------------------------------ check ----
def _selfcheck() -> int:
    """Pure unit checks of the neuron: no dataset, no optimiser, no weight change."""
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"  {'OK  ' if cond else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")

    beta, theta, pi = 0.9, 1.0, 1.0
    print(f"v5 neuron unit checks (beta={beta}, theta={theta}, pi={pi})")

    # [1] forward matches the scalar reference neuron.py exactly ----------------
    from importlib.util import module_from_spec, spec_from_file_location
    from pathlib import Path
    here = Path(__file__).resolve().parent
    ref_path = next((p for p in (here / "neuron.py", here.parents[1] / "neuron.py")
                     if p.is_file()), None)
    if ref_path is None:
        print("  SKIP  forward == neuron.py scalar reference (neuron.py not found)")
    else:
        spec = spec_from_file_location("v5_scalar_ref", ref_path)
        ref = module_from_spec(spec)
        spec.loader.exec_module(ref)
        I = torch.tensor([0.15, 0.236, 0.5, 0.8])
        v, out = torch.zeros(4), []
        for _ in range(50):
            v = beta * v + I
            s, g, v = step(v, theta, pi, 25.0, "fast_sigmoid", "full", False, "zero")
            out.append(s)
        got = torch.stack(out).sum(0)
        want = torch.tensor([sum(ref.spike_train([float(x)] * 50, beta, theta, pi))
                             for x in I])
        check("forward == neuron.py scalar reference", torch.allclose(got, want),
              f"max |diff| = {float((got - want).abs().max()):.2e}")

    # [2] reset really is to 0, and the excess really is discarded -------------
    v = torch.tensor([5.0])
    s, g, v2 = step(v, theta, pi, 25.0, "fast_sigmoid", "full", False, "zero")
    check("reset to 0 discards the excess", float(v2) == 0.0 and abs(float(s) - 5.0) < 1e-6,
          f"s={float(s):.2f} v_after={float(v2):.2f}")

    # [3] pi = 0 degenerates to ReLU-on-overshoot, and a marginal spike becomes
    #     indistinguishable from silence (the reason pi > 0 matters) ------------
    v = torch.tensor([theta])
    s0 = float(spike(v, theta, 0.0))
    check("pi=0: an event with zero overshoot outputs 0", s0 == 0.0)
    check("pi>0: the same event outputs pi", float(spike(v, theta, 1.0)) == 1.0)

    # [4] exact amplitude branch: ds/dv on a firing unit is 1 ------------------
    v = torch.tensor([1.5], requires_grad=True)
    spike(v, theta, pi, 25.0, "fast_sigmoid", "branch", False).backward()
    check("grad_mode=branch: ds/dv == 1 on the affine branch",
          abs(float(v.grad) - 1.0) < 1e-6, f"grad={float(v.grad):.6f}")

    # [5] the three grad modes differ, and all are finite ----------------------
    gs = {}
    for mode in GRAD_MODES:
        v = torch.tensor([1.02], requires_grad=True)
        spike(v, theta, pi, 25.0, "fast_sigmoid", mode, False).backward()
        gs[mode] = float(v.grad)
    check("full == branch + gate", abs(gs["full"] - (gs["branch"] + gs["gate"])) < 1e-5,
          f"full={gs['full']:.4f} branch={gs['branch']:.4f} gate={gs['gate']:.4f}")

    # [5b] G5 cap: the output is clipped AND the branch gradient dies above it ----
    cap = 0.1
    v = torch.tensor([theta + 0.5], requires_grad=True)
    s = spike(v, theta, pi, 25.0, "fast_sigmoid", "branch", False, cap)
    s.backward()
    check("cap: s = pi + cap above the cap", abs(float(s) - (pi + cap)) < 1e-6,
          f"s={float(s):.4f}")
    check("cap: branch grad = 0 above the cap", abs(float(v.grad)) < 1e-9,
          f"grad={float(v.grad):.2e}")

    v = torch.tensor([theta + 0.05], requires_grad=True)
    s = spike(v, theta, pi, 25.0, "fast_sigmoid", "branch", False, cap)
    s.backward()
    check("cap: branch grad = 1 below the cap", abs(float(v.grad) - 1.0) < 1e-6,
          f"grad={float(v.grad):.4f}")

    # [6] binary control neuron is a Heaviside ---------------------------------
    v = torch.tensor([0.99, 1.0, 1.01])
    check("binary (LIF) output is {0,1}", torch.equal(spike(v, theta, pi, binary=True),
                                                      torch.tensor([0.0, 1.0, 1.0])))

    # [7] silent regime: everything at 0, and the gate is 0 --------------------
    v = torch.full((16,), 0.5 * theta)
    s, g, v2 = step(v, theta, 0.0, 25.0, "fast_sigmoid", "full", False, "zero")
    check("sub-threshold: s = 0, gate = 0", float(s.abs().sum()) == 0.0 and float(g.sum()) == 0.0)

    print("\n" + ("ALL CHECKS PASSED" if ok else "!!! SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(_selfcheck())
