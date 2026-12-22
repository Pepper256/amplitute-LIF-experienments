"""Reference implementation of the v5 neuron (see NEURON.md).

This module contains ONE neuron and nothing else: no network, no learning rule,
no training loop.  Its purpose is to make NEURON.md executable, so that the
definition can be checked for ambiguity rather than argued about.

    python neuron.py            # runs the self-check, prints PASS/FAIL

The whole definition is `spike_train`.  Everything else is diagnostics.
"""
from __future__ import annotations

import math


def f_out(x: float, pi: float) -> float:
    """The output function.  f(x) = 0 for x < 0, pi + x for x >= 0."""
    return 0.0 if x < 0.0 else pi + x


def spike_train(I, beta: float, theta: float, pi: float) -> list[float]:
    """(s_t) for t = 1..T.  This IS the definition.

    One state variable v, initialised to 0.  At most one event per step.
    The excess above threshold is discarded: after firing v becomes exactly 0.
    """
    v = 0.0
    out = []
    for it in I:
        v = beta * v + it
        if v >= theta:                 # f(0) = pi  =>  >=
            out.append(pi + (v - theta))
            v = 0.0                    # repolarise to 0
        else:
            out.append(0.0)
    return out


def readout(s: list[float]) -> float:
    """S = (1/T) * sum_t s_t."""
    return sum(s) / len(s) if s else 0.0


# ----------------------------------------------------------------- analytic ---
def v_inf(I: float, beta: float) -> float:
    """Asymptotic potential under constant input I."""
    return I / (1.0 - beta)


def fires(I: float, beta: float, theta: float) -> bool:
    return v_inf(I, beta) > theta


def period(I: float, beta: float, theta: float) -> int:
    """Steady-state inter-spike interval starting from v = 0."""
    vi = v_inf(I, beta)
    if vi <= theta:
        raise ValueError(f"I={I} does not drive the neuron above threshold")
    return math.ceil(math.log(1.0 - theta / vi) / math.log(beta))


def overshoot(I: float, beta: float, theta: float) -> float:
    """Overshoot at the end of one period, starting from v = 0."""
    k = period(I, beta, theta)
    return v_inf(I, beta) * (1.0 - beta ** k) - theta


def delta_bound(I: float, beta: float, theta: float) -> float:
    """Upper bound on any overshoot within one period = the last integration step."""
    k = period(I, beta, theta)
    return v_inf(I, beta) * beta ** (k - 1) * (1.0 - beta)


# -------------------------------------------------------------------- check ---
def _selfcheck() -> int:
    ok = True

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal ok
        ok = ok and bool(cond)
        print(f"  {'OK  ' if cond else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")

    beta, theta, pi = 0.9, 1.0, 1.0
    print(f"neuron(beta={beta}, theta={theta}, pi={pi})")

    # [1] v0 = 0  ->  the first step sees I alone, so the overshoot is exactly I-theta
    s = spike_train([1.5], beta, theta, pi)
    check("v0 = 0 (first-step overshoot is exactly I-theta)",
          abs(s[0] - (pi + 0.5)) < 1e-12, f"s[0]={s[0]}")

    # [2] at most one event per step, even when the input is huge
    s = spike_train([1e6] * 10, beta, theta, pi)
    check("one event per step at saturation", all(x > 0 for x in s)
          and len(s) == 10)
    check("huge input does not give 1e6 events", s[0] == pi + 1e6 - theta,
          f"s[0]={s[0]:.1f}")

    # [3] excess is discarded: next step drops all the way back to I
    big = 5.0
    s = spike_train([big, 0.0], beta, theta, pi)
    check("excess discarded (v=0, not v-=theta)", s[1] == 0.0,
          "after a big spike the next step emits nothing")

    # [4] f(0) = pi  ->  exactly at threshold still fires, with overshoot 0
    s = spike_train([theta], beta, theta, pi)
    check("f(0) = pi (fires at v == theta)", s[0] == pi, f"s[0]={s[0]}")

    # [5] just below threshold does not fire
    s = spike_train([theta - 1e-12], beta, theta, pi)
    check("v slightly below theta is silent", s[0] == 0.0)

    # [6] pi = 0 degenerates to ReLU
    s = spike_train([1.5, 1.5], 0.0, theta, 0.0)
    check("pi=0 -> ReLU", abs(s[0] - 0.5) < 1e-12 and abs(s[1] - 0.5) < 1e-12)

    # [7] beta = 0 is memoryless
    s = spike_train([0.6, 0.6, 0.6], 0.0, theta, pi)
    check("beta=0 -> memoryless", all(x == 0.0 for x in s))

    # [8] analytic period matches the simulated inter-spike interval
    print("\n  period / overshoot vs analytic")
    for I in (0.15, 0.236, 0.5, 0.8):
        k = period(I, beta, theta)
        s = spike_train([I] * 400, beta, theta, pi)
        times = [t for t, x in enumerate(s) if x > 0]
        isi = {b - a for a, b in zip(times, times[1:])}
        o = overshoot(I, beta, theta)
        db = delta_bound(I, beta, theta)
        got = s[times[-1]] - pi
        print(f"    I={I:6.3f}  k_analytic={k:2d}  ISI_sim={sorted(isi)}  "
              f"ov_analytic={o:.4f}  ov_sim={got:.4f}  delta_bound={db:.4f}")
        check(f"I={I}: period matches", isi == {k})
        check(f"I={I}: overshoot matches", abs(got - o) < 1e-12)
        check(f"I={I}: overshoot < last step", o < db + 1e-12)

    # [9] saturated regime: S = pi + I - theta exactly
    print("\n  saturated regime")
    for I in (1.0, 1.2, 2.0):
        s = spike_train([I] * 100, beta, theta, pi)
        S = readout(s)
        pred = pi + I - theta
        print(f"    I={I:4.2f}  S={S:.6f}  pi+I-theta={pred:.6f}")
        check(f"I={I}: S is exactly the drive", abs(S - pred) < 1e-12)

    # [10] S == rate * (pi + mean overshoot), and S >= 0 always
    I = 0.236
    s = spike_train([I] * 100, beta, theta, pi)
    n = sum(1 for x in s if x > 0)
    ows = [x - pi for x in s if x > 0]          # overshoots, spikes only
    S = readout(s)
    check("S == rate*(pi+mean_ov)",
          abs(S - (n / 100) * (pi + sum(ows) / n)) < 1e-12)
    check("s_t >= 0 always", all(x >= 0 for x in s))
    print(f"\n    operating point I={I}: {n} spikes/100 steps, mean ov="
          f"{sum(ows) / n:.4f}, S={S:.4f}")

    print("\n" + ("ALL CHECKS PASSED" if ok else "!!! SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(_selfcheck())
