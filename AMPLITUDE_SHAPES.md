# Which amplitude domains blow up? linear, quadratic, and a shifted sigmoid

**Not all linear functions explode** — see §1–§5. The quadratic family does, and §6 measures
how: small $c$ survives at 98.19 % with logits blown up to 2.2e3, large $c$ collapses
(82.5 % → 22.1 %). Finally §7 lifts the sigmoid so that one spike is worth more than one
unit, $f(0) = 0.5 + b > 1$: harmless up to $b\approx3$, mildly harmful beyond. §8 drops spiking
altogether and trains the same gate as an ordinary ANN activation: it reaches 98.11 %, and the
$T=1$ SNN's deficit turns out to be its readout convention rather than its spikes.

**No.** With $f(z)=a\,z+b$ riding on the threshold crossing, $s_t = H(z)\,f(z)$, 9 of the 12
cells of the requested grid reach **98.1–98.4 %** on MNIST at $T=2$ — the same as the saturating
domains of §8 of `BENCH_MNIST_CIFAR.md`. Nothing explodes: no non-finite outputs, logits stay
in the tens, and the weight norms *shrink* as $a$ grows.

The only three failures are the ones with $b=0$, and they fail at initialisation for the reason
already established for $\tanh$: $f(0)=0$ removes the jump term and the branch term is gated by
$H(z)$, so the gradient is identically zero.

The surprise is what this does to an earlier conclusion of ours: the $\approx 59\,\%$ collapse we
had attributed to "a linear amplitude with an exact gradient" is caused by the **amplitude cap**,
not by linearity, and it happens at $T=2$ as well as $T=25$.

## 1. Design

Requested grid, all on **MNIST, $T=2$, 15 epochs, seed 0**, `--f-shape affine` (uncapped),
`--grad-mode full` (the exact product rule $\mathrm{d}s/\mathrm{d}z = a\,H(z) + b\,\hat\delta(z)$,
verified numerically in `_check_affine.py`):

| | values |
|---|---|
| $a$ | $1$ (exact), $a<1$, $a>1$ |
| $b$ | $0$ (exact), $0<b<1$, $1$ (exact), $b>1$ |

The free values are **sampled, not chosen** — `affine_grid.py`, `numpy` seed `20261126`:

```
a < 1  -> 0.739      a > 1 -> 1.339      0 < b < 1 -> 0.479      b > 1 -> 1.977
```

so the grid is $a\in\{1,\ 0.739,\ 1.339\}$ × $b\in\{0,\ 0.479,\ 1,\ 1.977\}$ = 12 runs
(`runs/affine_grid.csv`, one run per cell in `runs/affine_a*_b*`).

Note on the model: `f_shape="affine"` deliberately **ignores** `--amp-cap`; there is no ceiling.

## 2. Full grid

| run | $a$ | $b$ | test (charge) | count | best val | $|$logit$|_{\max}$ | $\lVert W_1\rVert_F$ | $\lVert W_2\rVert_F$ | hidden events |
|---|---|---|---|---|---|---|---|---|---|
| a0p739_b0p0 | 0.739 | 0.000 | **9.80** | 9.80 | 10.82 | 0.0 | 18.3 | 1.8 | 4 |
| a0p739_b0p479 | 0.739 | 0.479 | **98.34** | 41.43 | 98.02 | 42.3 | 54.2 | 8.5 | 809 |
| a0p739_b1p0 | 0.739 | 1.000 | **98.10** | 85.72 | 97.92 | 35.9 | 53.1 | 8.0 | 1027 |
| a0p739_b1p977 | 0.739 | 1.977 | **98.17** | 88.12 | 97.98 | 36.0 | 48.4 | 7.4 | 606 |
| a1p0_b0p0 | 1.000 | 0.000 | **9.80** | 9.80 | 10.82 | 0.0 | 18.3 | 1.8 | 4 |
| a1p0_b0p479 | 1.000 | 0.479 | **98.25** | 40.70 | 98.14 | 48.6 | 47.4 | 7.1 | 634 |
| a1p0_b1p0 | 1.000 | 1.000 | **98.10** | 85.01 | 98.02 | 42.6 | 46.8 | 6.9 | 841 |
| a1p0_b1p977 | 1.000 | 1.977 | **98.16** | 88.43 | 98.02 | 44.3 | 44.4 | 6.4 | 465 |
| a1p339_b0p0 | 1.339 | 0.000 | **9.80** | 9.80 | 10.82 | 0.0 | 18.3 | 1.8 | 4 |
| a1p339_b0p479 | 1.339 | 0.479 | **98.40** | 45.74 | 98.22 | 58.0 | 43.8 | 6.3 | 495 |
| a1p339_b1p0 | 1.339 | 1.000 | **98.20** | 84.48 | 98.06 | 51.6 | 42.6 | 6.2 | 643 |
| a1p339_b1p977 | 1.339 | 1.977 | **98.20** | 87.75 | 98.10 | 47.3 | 40.6 | 5.7 | 347 |

For reference, the saturating domains at the same protocol are 98.27 % ($\tfrac12+\tanh$) and
98.00 % ($\sigma$) — see `BENCH_MNIST_CIFAR.md` §8. **The affine family is not worse.**

## 3. Three separate mechanisms, none of them "explosion"

### 3.1 $b=0$ is fatal — this is the jump, again

All three $b=0$ rows stop at 10.82 % validation with **4 hidden events per sample** (essentially
silent), $\lVert W_1\rVert = 18.3$ (the initialisation value, i.e. the weights never moved).
Identical to $\tanh$ in `BENCH_MNIST_CIFAR.md` §8.1: $f(0)=0$ ⇒ no $\hat\delta$ term, and the
branch term still carries $H(z)=0$ on unfired units ⇒ gradient exactly zero.

### 3.2 $a$ is not a stability knob

$|$logit$|_{\max}$ rises with $a$ (42 → 49 → 58 at $b=0.479$) but the weights *fall*
($\lVert W_1\rVert$ 54.2 → 47.4 → 43.8): the network rescales itself to keep the readout in the
same range. Accuracy is flat across $a\in[0.74,\ 1.34]$ — a 1.8× range. There is no threshold
beyond which a larger $a$ becomes unstable in this protocol.

### 3.3 The cap, not the linearity, causes the 59 % collapse

The old $\pi+\min(z,c)$ domain is an affine amplitude **with a ceiling**: $f(z)=1+\min(z,1)$, so
$f'=1$ below $z=1$ and the branch term is switched **off** above it (`branch = gate*(z < cap)`).
Two controls make the attribution unambiguous:

| | $T=2$ | $T=25$ |
|---|---|---|
| **capped** $1+\min(z,1)$ | **59.48 %** | **58.73 %** |
| **uncapped** $z+1$ ($a=1,\ b=1$) | **98.10 %** | **98.52 %** |

Removing the cap is worth 38.6 points at $T=2$ and 39.8 at $T=25$; $T$ itself is worth nothing
on the uncapped side (+0.42) and nothing on the capped side (−0.75).

The mechanism is visible in the diagnostics of the capped run: $|$logit$|_{\max}=4.0$ and
$\lVert W_2\rVert=35.0$, against $42.6$ and $6.9$ for the uncapped one. The cap pins every
amplitude into $\{0\}\cup[1,2]$, so a 2-step readout can only span $\{0\}\cup[1,4]$ — about
15× narrower than the uncapped 59 — and the optimiser answers by inflating $W_2$ by 5× to buy
back resolution that the nonlinearity has thrown away. Accuracy ends at 59 %.

**So the requirement is not "f′ must decay".** A strictly constant $f'=a>0$ everywhere is
harmless (98.10 % at $a=1$; 98.20 % at $a=1.339$). What is harmful is an $f'$ that is switched
off *discontinuously* at a ceiling, which freezes every unit at the same amplitude and destroys
the readout's dynamic range. Requirement (i) of the paper should be restated in that form.

Why a constant branch is harmless at all: with a softmax readout a term that raises all ten
logits equally is (nearly) a null direction, and $\sum_j \partial L/\partial \ell_j = 0$ exactly.
The branch term therefore only acts through *differences* between units, which is why letting it
be constant neither helps nor explodes.

## 4. What this changes in the paper

`main.tex` §4 and Table 1 say the linear domain "collapses to 58.73 %" with the exact gradient,
and Table 1 prints that number in the **$T=2$** column. Two corrections:

1. **The run behind 58.73 % is $T=25$, not $T=2$** (`runs/v5_lifparams`, args `T=25`,
   `pi=1.0`, capped). The $T=2$ value is 59.48 % — nearly the same, so the table's conclusion
   survives, but the provenance should be stated correctly.
2. **The cause is the cap, not the linearity.** The sentence "the linear domain $\pi+\min(z,c)$
   has $f'\equiv 1$ up to the cap. With the exact product rule it collapses to 58.73 %" invites
   the reader to conclude that a constant $f'$ is the problem. It is not: the same $f'=1$ with
   no cap gives 98.10 %. The problem is the switch-off at the cap.

A minimal edit that keeps the paper's argument intact: keep the two requirements but state (i)
as *"$f'$ must not be switched off at a ceiling"* rather than *"$f'$ must decay"*, and cite the
uncapped control as the evidence. The saturating domains still satisfy the corrected requirement
(their $f'$ decays smoothly to zero without a discontinuity in the amplitude).

Table 4 of the paper (the two collapse modes, "logit range $[0,\,53.4]$, 38.4 % all-zero
samples, spread 10.27") is also built from the $T=25$ capped run and should carry the same
provenance note. The corresponding $T=2$ capped run measured here has $|$logit$|_{\max}=4.0$
and $\lVert W_2\rVert=35.0$, i.e. the *same* pathology with different numbers.

## 5. Caveats

- MNIST only, $T=2$, one seed, 15 epochs, 12 runs — the grid is a screen, not a curve.
- The sampled values are one draw each; "$a<1$" and "$a>1$" are represented by 0.739 and 1.339,
  and $a$ up to ~1.34 is all that was tested. A much larger $a$ (say 10) was not tried and
  could still misbehave.
- `f_shape="affine"` ignores `--amp-cap`, so the uncapped rows are genuinely unbounded; the
  observed logits (36–59) are a self-regulating equilibrium, not a bound imposed by the code.
- The capped/uncapped comparison holds `b=1` and changes two things at once (cap and the
  jump weight at the cap: `(pi+o)*delta` vs `b*delta`). At the crossing $o\approx 0$, so the
  jump weight is 1 in both, but a stricter control would isolate them further.

## 6. Quadratic amplitude: $f(z)=z^2$ and $f(z)=z^2+c$

Same protocol (MNIST, $T=2$, 15 epochs, seed 0, uncapped, exact product rule
$\mathrm{d}s/\mathrm{d}z = 2z\,H(z) + f(0)\,\hat\delta(z)$, verified numerically in
`_check_square.py`). The positive constant is **sampled** (`numpy` seed `20261127`):
$c=0.521$ (small) and $c=1.740$ (large).

| $f$ | $c$ | test (charge) | count | best val | best ep | final val | $|$logit$|_{\max}$ | $\lVert W_1\rVert$ | $\lVert W_2\rVert$ | events |
|---|---|---|---|---|---|---|---|---|---|---|
| $z^2$ | — | **9.80** | 9.80 | 10.82 | 1 | 10.82 | 0 | 18.3 | 1.8 | 4 |
| $z^2+c$ | 0.521 | **98.19** | 71.65 | 98.14 | 15 | 98.14 | **2.2e3** | 44.4 | 5.7 | 357 |
| $z^2+c$ | 1.740 | 81.74¹ | 77.17 | 82.52 | **1** | **22.12** | 672¹ | 26.2 | 3.1 | 454 |

¹ measured on the best checkpoint (epoch 1); by epoch 15 accuracy had fallen to 22.12 %.

### 6.1 What happens, in order

**$z^2$ alone is dead** (9.80 %, 4 events, weights untouched at 18.3) — the same $f(0)=0$ failure
as $\tanh$ and $b=0$. No surprise.

**$z^2+0.521$ trains to 98.19 % — with logits of 2202.** Compare the affine family, whose logits
sat at 36–59 (§2). The convergence in *accuracy* is real, but the readout is no longer a
controlled quantity: the mean spike amplitude is still 0.14 while the largest logit is 2200, so a
handful of units carry enormous amplitudes. The charge−count gap is the widest seen anywhere in
this document: **98.19 % against 71.65 %**, i.e. 26.5 points of information sitting in the
amplitude rather than in the spike count.

**$z^2+1.740$ collapses.** Epoch 1 already reaches 82.52 %, then accuracy decays every epoch to
22.12 % while the mean spike amplitude grows to 11.2 per event. This is the first genuine
divergence in the whole study: the branch term $f'=2z$ is *proportional to the deviation it is
supposed to correct*, so the louder a unit already is, the harder the gradient pushes it — a
positive feedback loop. The run does not survive it.

### 6.2 Why the quadratic family behaves differently from the affine one

For affine $f'=a$ is the same constant for every unit, so the branch term moves all ten logits
together and softmax makes that a near-null direction (§3.3). For $f'=2z$ the push is
**proportional to each unit's own deviation**, so it does not cancel across units: it amplifies
whatever difference already exists. That is exactly the "residual that grows with distance"
case of the paper's Table 4, and here it produces two regimes depending on $c$:

| $c$ | amplitude scale | outcome |
|---|---|---|
| 0.521 | median spike stays small | argmax survives; logits explode to 2.2e3 but accuracy holds (98.19 %) |
| 1.740 | mean amplitude → 11.2 | positive feedback wins; accuracy collapses 82.5 → 22.1 % |

So the answer to "does a growing $f'$ kill the run?" is **it depends on where the unit sits, and
$c$ controls that**: the jump term $c$ sets the initial amplitude, and a larger initial amplitude
puts units far enough above threshold for $2z$ to dominate.

### 6.3 Where this leaves the taxonomy

| behaviour of $f'$ | example | result |
|---|---|---|
| zero jump, $f(0)=0$ | $\tanh z$, $z^2$, $az$ | **dead** (9.8 %), gradient identically 0 |
| constant | $az+b$, $b>0$ | **fine** (98.1–98.4 %), logits 36–59 |
| decaying | $\sigma$, $\tfrac12+\tanh$, $\tfrac12+\arctan$ | **fine** (97.1–98.3 %) |
| switched off at a ceiling | $\pi+\min(z,c)$ | **collapse** (59 %) |
| growing, $f'=2z$ | $z^2+c$ | **blows up**: 2.2e3 logits at small $c$, accuracy collapse at large $c$ |

That is a cleaner statement than "f′ must decay": what matters is that $f'$ be **bounded and not
discontinuous**. Constant is harmless, decaying is fine, growing is unstable, and a hard switch-off
destroys the readout's range.

## 7. Shifted sigmoid: $f(z)=\sigma(z)+b$, so that $f(0)=0.5+b>1$

The last test asks the opposite question from §6: instead of letting the amplitude grow
unboundedly, keep the *shape* of $\sigma$ (same decaying $f'=\sigma(1-\sigma)$) but **lift the
floor** so that a single spike is worth more than one unit — $f(0)>1$.

Sampled biases (`numpy` seed `20261128`, constrained to $b>0.5$): **0.868, 1.541, 3.506**, i.e.
$f(0)=1.368,\ 2.041,\ 4.006$. Same protocol: MNIST, $T=2$, 15 epochs, seed 0, uncapped. The
product rule $\mathrm{d}s/\mathrm{d}z=\sigma'(z)H(z)+(0.5+b)\hat\delta(z)$ is verified in
`_check_sigmoid_bias.py` (the $b=0$ case reproduces the plain sigmoid exactly).

| $b$ | $f(0)=0.5+b$ | test (charge) | count | best val | best ep | $|$logit$|_{\max}$ | mean amp |
|---|---|---|---|---|---|---|---|
| 0 (plain $\sigma$) | 0.500 | 98.00 | 96.61 | 97.80 | 14 | ~2 | — |
| 0.868 | 1.368 | **98.19** | 97.39 | 98.10 | 14 | 3.7 | 0.53 |
| 1.541 | 2.041 | 98.11 | 97.38 | 98.12 | 11 | 5.1 | 1.19 |
| 3.506 | 4.006 | 97.04 | 96.59 | 96.92 | 12 | 9.0 | 3.16 |

Nothing explodes, nothing collapses. The bias is nearly free: across a **16× range of $f(0)$**
the accuracy moves by ~1 point, with a shallow optimum near $f(0)\approx1.4$.

### 7.1 The bias is a knob on *how much count is mixed into the charge*

Since $s_t=H(z)(\sigma(z)+b)$, the charge readout is exactly

$$\sum_t s_t=\underbrace{\sum_t\sigma(z_t)}_{\text{amplitude}}+\;b\underbrace{\sum_t H(z_t)}_{\text{spike count}},$$

so $b$ interpolates between the charge readout ($b=0$) and the count readout ($b\to\infty$).
The count readout is the *worse* of the two on this task (96.61 against 98.00), so a large $b$
should degrade accuracy — and it does, but slowly, because the amplitude part keeps compensating.

That interpolation is visible in the `count` column of the fixed-weight sweep below: as $b$
grows the network's *spiking* becomes less informative (97.86 → 96.45), while the charge readout
stays flat.

### 7.2 Same weights, different bias

The bias is applied in **both layers**, so it cannot be changed at the readout alone: the hidden
amplitudes change, hence layer-2's drive and which output units fire. Sweeping $b$ therefore
requires re-running the forward, which `sigmoid_bias_sweep.py` does for the $b=0.868$ checkpoint:

| $b$ | $f(0)$ | charge | count | $|$logit$|_{\max}$ | mean amp |
|---|---|---|---|---|---|
| 0.000 | 0.500 | 98.14 | 97.86 | 2.00 | −0.33 |
| 0.250 | 0.750 | **98.25** | 97.90 | 2.50 | −0.08 |
| 0.868 | 1.368 | 98.19 | 97.39 | 3.74 | 0.53 |
| 1.500 | 2.000 | 98.17 | 97.17 | 5.00 | 1.17 |
| 2.000 | 2.500 | 98.15 | 97.05 | 6.00 | 1.67 |
| 4.000 | 4.500 | 98.11 | 96.73 | 10.00 | 3.67 |
| 8.000 | 8.500 | 97.98 | **96.45** | 18.00 | 7.67 |

Two things to read:

- **The charge readout is flat to within 0.27 points over $f(0)\in[0.5,\,8.5]$.** The hop from
  "one spike = 1 unit" to "one spike = 8.5 units" changes essentially nothing, on the same
  weights. For a softmax readout, a per-spike constant is close to an additive term on the
  logits, and the ranking survives it.
- **The count readout degrades monotonically** (97.86 % → 96.45 %), exactly as the mixture
  argument predicts: the forward pass is being pushed to encode information in spike *timing
  and count* while the readout increasingly weights the amplitude offset.

### 7.3 Verdict on the last family

Lifting the sigmoid so that $s(0)>1$ is **safe**: no divergence, no collapse, and a very shallow
optimum around $f(0)\approx1.4$–$2$. It is also **not useful**: it buys at most +0.19 points over
the plain sigmoid (98.19 against 98.00), which is inside the single-seed noise of this protocol,
and by $f(0)\approx4$ it costs a full point. Its only systematic effect is to convert the model
into a partial count readout, which is the direction with *less* information.

## 8. The same gate as an ordinary ANN activation

Drop the time loop entirely: a plain feed-forward MLP whose hidden activation **is** the v5 gate,

$$\text{logits}=W_2\,H(z)f(z),\qquad z=W_1x+b_1 ,$$

trained with the derivative of the composite taken in the **distributional** sense,

$$\frac{\mathrm{d}}{\mathrm{d}z}\big[H(z)f(z)\big]=f'(z)H(z)+f(0)\,\hat\delta(z),
\qquad \hat\delta(z)=\frac{1}{(1+25|z|)^2},$$

which is exactly the v5 product rule with the delta replaced by the surrogate. Nothing spikes, there
is no membrane and no $\theta$ ($\theta$ would only shift $b_1$, so it is absorbed), and the
backward is checked against finite differences to $2\times10^{-11}$ (`ann_activation.py --check`).

Topology and protocol are the SNN's: 784–1000–10, 15 epochs, Adam $10^{-3}$ with cosine, batch 128,
val 5000 of the train split, pixels in $[0,1]$, seed 0. The ReLU row is therefore the same run as
`BENCH_MNIST_CIFAR.md` §6 (98.35 %) — it reproduced to the digit, which validates the harness.

| activation | backward | test | best ep | on % | dead % | $\lvert z\rvert$ mean | train s | b=1 ms | ms/sample @512 |
|---|---|---|---|---|---|---|---|---|---|
| ReLU | — | **98.35** | 14 | 50.5 | 3.0 | 0.87 | 160.0 | 1.003 | 0.0098 |
| $H\cdot(\tfrac12+\tanh z)$ | branch + $1.0\,\hat\delta$ | 98.26 | 14 | 46.8 | 0.6 | 0.92 | 162.7 | 1.167 | 0.0120 |
| $H\cdot\sigma(z)$ | **branch + $0.5\,\hat\delta$** | **98.11** | 12 | 53.9 | 0.0 | 1.28 | 162.5 | 1.129 | 0.0112 |
| $H\cdot(\tfrac12+\tanh z)$ | branch only | 98.05 | 10 | 47.4 | 3.7 | 0.93 | 158.6 | 1.204 | 0.0117 |
| $H\cdot\sigma(z)$ | branch only | 97.74 | 8 | 57.7 | 3.0 | 1.45 | 158.7 | 1.089 | 0.0107 |
| $\sigma(z)$ | $\sigma'$ | 97.54 | 12 | 37.3 | 0.0 | 2.37 | 151.0 | 0.950 | 0.0095 |
| $H\cdot\sigma(z)$ + gated output | branch + $0.5\,\hat\delta$ | 97.31 | 13 | 52.4 | 0.1 | 1.50 | 169.4 | 1.267 | 0.0116 |

("on %" = fraction of hidden units with $z>0$ on the test set after training; "dead %" = units that
are off for every test image; peak device memory is 85–89 MiB for all rows, i.e. identical.)

### 8.1 The requested model works: 98.11 %, −0.24 from ReLU

An ANN using the SNN's activation reaches within a quarter point of ReLU, at the same parameter
count, +1.5 % wall clock and the same memory, and it beats the **plain sigmoid** by 0.57 points.
The gate is therefore not a handicap for an ordinary network — it is a usable nonlinearity.

### 8.2 The delta term is not a spiking artefact: +0.37 and +0.21

Removing $f(0)\hat\delta$ and keeping only the branch term costs 0.37 points for $\sigma$ and 0.21 for
$\tfrac12+\tanh$. The jump term is the part of the derivative that keeps recruiting units sitting on
the gate; it matters in a network with no time dimension at all.

### 8.3 The amplitude-domain ordering survives without spikes

$\sigma<\tfrac12+\tanh$ in both worlds: ANN 98.11 < 98.26 (Δ 0.15) and SNN at $T=1$ 97.42 < 98.03
(Δ 0.61). Same sign, so the ordering is a property of the **domain**, not of spiking. (Caveat: the
SNN's $\tfrac12+\tanh$ rows ran with `amp_cap=1.0`, which clips the amplitude for $z>0.549$; the ANN
rows are uncapped. This is a sign test, not a matched comparison.)

### 8.4 Gating the output layer costs 0.80 — that is the whole $T=1$ SNN deficit

The SNN also gates **layer 2**: its logits are $\sum_t s_2$, and each term lies in
$\{0\}\cup(0.5,1)$. Adding that same gate to the ANN (linear head → gated head):

| $T=1$, $f=\sigma$ | test |
|---|---|
| ANN, linear head | **98.11** |
| ANN with gated output — the exact $T=1$ SNN function | **97.31** |
| SNN | **97.42** |

The ANN and the SNN are then 0.11 apart, i.e. indistinguishable at this sample size. **The $T=1$
SNN's deficit is its readout convention, not its spikes.**

The mechanism is visible in the loss: with logits in $\{0\}\cup(0.5,1)$ the largest possible margin is
1, so cross-entropy cannot go below $\approx0.31$ even on a perfectly separated batch. Training loss
saturates at **1.47** with the gated head against **0.007** with the linear one; accuracy survives on
the ranking alone, while the gradient is squeezed.

### 8.5 Why the SNN needs the delta and the ANN barely does

Gate state at initialisation (`probe_init_gate.py`, real MNIST, 6 144 images, drive std 0.19):

| | $z$ at init | units on at init |
|---|---|---|
| ANN | $W_1x+b_1$ | **50.8 %** |
| SNN $T=1$ | $W_1x+b_1-1$ | **0.0 %** |
| SNN $T=2$ | $1.9\,(0.5\,W_1x+b_1)-1$ | **0.0 %** |

The SNN starts **completely silent**, so with $f(0)=0$ its gradient would be exactly zero and the
delta term is the only thing that can produce a first spike. The ANN starts half-on, its branch term
is alive from step 1, and the delta is merely a bonus. Same function class, different starting point.

### 8.6 Worth 4 points against the binary neuron, measured with no spiking at all

At $T=1$ the binary LIF scores 94.25 % while the ANN with $H\cdot\sigma$ scores 98.11 % and with
$H\cdot(\tfrac12+\tanh)$ 98.26 %. That 3.9–4.0 point gap — the value of a *graded* output when only
one event is allowed — is here reproduced by a model that never emits a spike. The amplitude's
advantage is the difference between a bit and a number, not anything about spikes.

### 8.7 Limits

- One seed. The ±0.2 pt noise means 97.31 vs 97.42 is **not** a real difference, and 98.11 vs 98.26
  is not one either.
- No charge/count distinction: a plain ANN cannot sum over time, so the SNN's count readout has no
  analogue here.
- ReLU is still the best (98.35). The gate is *not* an improvement over a normal activation; it is
  only *not a handicap*.
- The uncapped ANN $H\cdot(\tfrac12+\tanh)$ is not the capped SNN domain (§8.3 caveat).

## 9. Reproduce


```powershell
python affine_grid.py                     # draws the 12 cells (seeded)
python _check_affine.py                   # verifies ds/dz = a*H(z) + b*delta_hat

# 12 cells
python train.py --neuron v5 --f-shape affine --f-a 1.0 --f-const 0.479 `
                --grad-mode full --amp-cap 1e30 --T 2 --out-dir runs/affine_a1p0_b0p479

# the two controls
python train.py --neuron v5 --f-shape linear --pi 1.0 --amp-cap 1.0 --grad-mode full `
                --T 2  --out-dir runs/affine_capped_a1_b1_T2       # 59.48 %
python train.py --neuron v5 --f-shape affine --f-a 1.0 --f-const 1.0 --grad-mode full `
                --amp-cap 1e30 --T 25 --out-dir runs/affine_a1p0_b1p0_T25  # 98.52 %

python affine_report.py --pattern 'affine_*'   # §2 table + runs/affine_summary.json

# quadratic family (§6)
python _check_square.py                       # verifies ds/dz = 2z*H(z) + f(0)*delta_hat
python train.py --neuron v5 --f-shape square --f-const 0.0 --grad-mode full `
                --amp-cap 1e30 --T 2 --out-dir runs/sq_square
python train.py --neuron v5 --f-shape square_const --f-const 0.521 --grad-mode full `
                --amp-cap 1e30 --T 2 --out-dir runs/sq_squarec_0p521
python train.py --neuron v5 --f-shape square_const --f-const 1.74 --grad-mode full `
                --amp-cap 1e30 --T 2 --out-dir runs/sq_squarec_1p74
python affine_report.py --pattern 'sq_*'

# shifted sigmoid (§7)
python _check_sigmoid_bias.py                 # verifies ds/dz with f(0) = 0.5 + b
python train.py --neuron v5 --f-shape sigmoid_bias --f-const 0.868 --grad-mode full `
                --amp-cap 1e30 --T 2 --out-dir runs/sigbias_b0p868
python sigmoid_bias_sweep.py --ckpt runs/sigbias_b0p868/best.pt

# the gate as a plain ANN activation (§8)
python ann_activation.py --check                                  # derivatives + identity
python probe_init_gate.py                                         # on-fraction at init
python ann_activation.py --act relu     --epochs 15               # 98.35 % anchor
python ann_activation.py --act hsig_full --epochs 15              # 98.11 %  <- requested
python ann_activation.py --act hhtanh_full --epochs 15            # 98.26 %
python ann_activation.py --act hsig_full --epochs 15 --out-gate   # 97.31 %  = T=1 SNN
```
