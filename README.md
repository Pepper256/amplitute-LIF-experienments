> **V6 corrected code:** see [RERUN_V6.md](RERUN_V6.md) for fixes, regression tests and reproducible rerun commands. This README and the original `runs/` describe historical experiments, not revalidated v6 results.

# Amplitude-encoding SNN: does a spike have to be a bit?

Code, raw results and write-ups for one question: **does a spike have to be a bit?**

The neuron studied here fires like a LIF but emits an *amplitude* instead of a 1:

```
s_t = H(z_t) · f(z_t),        z_t = ṽ_t − θ
```

so one event can be worth 0.5, 1.0, 3.0 … units instead of exactly one. Differentiating with the
product rule (H = Heaviside, δ = Dirac) gives

```
ds/dz = f′(z)·H(z)  +  f(0)·δ(z)
        └ exact ─┘     └ the only surrogated term ┘
```

The whole point is the first term: for a binary LIF it is absent and *both* terms must be faked;
here the branch is a real derivative and only the jump at threshold is approximated
(`δ̂ = 1/(1+25|z|)²`). Everything below is trained with surrogate-gradient BPTT, single seed,
identical protocols across models, on MNIST and CIFAR-10.

---

## Headline results

Test accuracy, 15 epochs, Adam 1e-3 + cosine, batch 128, seed 0. 784-1000-10 (MNIST) /
3072-1000-10 (CIFAR) for every spiking and matched-ANN row.

| MNIST | T=1 | T=2 | T=25 | ANN (same shape) |
|---|---|---|---|---|
| **v5, f = σ** | 97.42 | 98.00 | **98.43** | 98.35 |
| **v5, f = ½+tanh** | 98.03 | **98.27** | 98.46 | — |
| binary LIF (same code) | 94.25 | 96.67 | 98.38 | — |

| CIFAR-10 | T=1 | T=2 | T=25 | ANN MLP (same shape) |
|---|---|---|---|---|
| **v5, f = σ** | 41.28 | 47.22 | **49.70** | 50.54 |
| **v5, f = ½+tanh** | 38.88 | 47.19 | — | — |
| binary LIF (same code) | 25.11 | 22.45 | 46.46 | — |

A normal CNN gets 87.80 on CIFAR and 99.63 on MNIST — neither spiking model is competitive with a
convolutional architecture; the comparison that matters here is *same topology, different neuron*.

### What the amplitude buys

| | T=1 | T=2 | T=25 |
|---|---|---|---|
| MNIST: ½+tanh − binary LIF | **+3.78** | +1.60 | +0.08 |
| CIFAR: σ − binary LIF | **+16.17** | **+24.77** | +2.76 |
| CIFAR: charge readout − count readout (σ) | **17.4** | 15.3 | **2.8** |

The last row is the cleanest evidence: same weights, same forward pass, only the readout changes.
At T=1 a spike count is a 0/1 indicator, so *all* the classification is carried by the amplitude;
by T=25 counting has caught up and the amplitude is nearly redundant. In other words the amplitude
buys **low latency**, and nothing else.

---

## Which amplitude domains actually work

Sweeping `f` in `s = H(z)f(z)` on MNIST at T=2 (all uncapped unless stated):

| behaviour of f′ | example | result |
|---|---|---|
| none, f(0) = 0 | tanh, z², az | **dead** — 9.80 %, gradient identically 0 |
| constant | az + b, b > 0 | **fine** — 98.10–98.40 %, 9/12 grid cells |
| decaying | σ, ½+tanh, ½+arctan, σ+b | **fine** — 97.04–98.27 % |
| switched off at a ceiling | π + min(z, c) | **collapse** — 59.48 % |
| growing, f′ = 2z | z² + c | **blows up** — logits 2.2e3 at c = 0.52, 82.5 → 22.1 % at c = 1.74 |

The collapse is caused by the **cap**, not by linearity: the same 1 + z without a cap scores 98.10
(T=2) and 98.52 (T=25). So the working requirement is *“f′ must be bounded and must not be switched
off discontinuously”*, not *“f′ must decay”*. Details in [`AMPLITUDE_SHAPES.md`](AMPLITUDE_SHAPES.md).

## The gate as an ordinary ANN activation

Strip the time loop entirely — a plain MLP with `logits = W2·H(z)f(z)` and the distributional
derivative (finite-difference checked to 2e-11):

| activation | test | note |
|---|---|---|
| ReLU | 98.35 | same topology, same protocol |
| H·(½+tanh z) | 98.26 | branch + 1.0·δ̂ |
| **H·σ(z)** | **98.11** | branch + 0.5·δ̂ — the requested model |
| H·σ(z), branch only | 97.74 | no δ term |
| σ(z) | 97.54 | no gate |
| H·σ(z) with gated output | 97.31 | = the T=1 SNN, exactly |

Two things fall out. (i) The SNN's activation is a perfectly usable ANN nonlinearity — a quarter
point behind ReLU, matching the SNN's own T=1 ordering (σ < ½+tanh). (ii) Putting the gate on the
*output* layer as well reproduces the T=1 SNN to 0.11 points, so that SNN's deficit is its readout
convention (logits confined to {0} ∪ (0.5,1), margin ≤ 1, cross-entropy floor ≈ 0.31), not its
spikes. See [`AMPLITUDE_SHAPES.md`](AMPLITUDE_SHAPES.md) §8.

---

## Layout

Paths are left exactly as they were in the working directory, so every command and every `runs/…`
reference inside the documents works verbatim.

| path | contents |
|---|---|
| `v5_neuron.py` | the neuron: one autograd `Function`, all `f` shapes, 7 unit checks (`python v5_neuron.py`) |
| `neuron.py`, `NEURON.md` | the original scalar reference implementation and the neuron specification |
| `model.py` | `in_dim → hidden → 10`, charge/count readout, forward+backward self-check |
| `train.py` | training entry point (`--neuron v5|lif`, `--T`, `--f-shape`, `--grad-mode`, `--amp-cap`, `--dataset`) |
| `eval.py` | load a checkpoint, report charge and count on the same weights |
| `data.py` | MNIST / CIFAR-10 loaders, offline, no normalisation by default |
| `ann_baseline.py` | matched-topology ANN and a normal CNN, with training/inference cost |
| `ann_activation.py` | the ANN whose activation is the gate (`--check` verifies the derivative) |
| `bench.py`, `bench_dataset.py` | latency / throughput / peak-memory measurement |
| `affine_grid.py`, `affine_report.py` | the 12-cell linear-domain sweep |
| `_check_affine.py`, `_check_square.py`, `_check_sigmoid_bias.py` | analytic vs numeric derivative checks |
| `sigmoid_bias_sweep.py` | fixed-weight bias sweep (forward must be re-run, the bias acts in both layers) |
| `probe_*.py` | scale calibration, gradient at init, ANN ceiling, gate state at init |
| `BENCH_MNIST_CIFAR.md` | the cross-dataset benchmark write-up (T = 1, 2, 25, ANN baselines) |
| `AMPLITUDE_SHAPES.md` | the amplitude-domain study (linear, quadratic, shifted sigmoid, ANN activation) |
| `runs/v5_lifparams/FINDINGS.md` | the lab notebook, 1900 lines, **in Chinese** — every round in order, including the mistakes |
| `runs/` | one directory per run: `summary.json`, `metrics.csv`, `train.log` (weights are not committed) |

## Reproduce

```bash
# 1. environment (any recent PyTorch; this box used torch 2.12 ROCm on a Radeon 780M)
pip install -r requirements.txt

# 2. data — put the torchvision folders under ./data (or export SNN_DATA_ROOT)
#    data/MNIST/raw/...        data/cifar-10-batches-py/...

# 3. sanity, no training
python v5_neuron.py                 # neuron unit checks
python model.py                     # forward + backward, no weight update
python ann_activation.py --check    # distributional derivative vs finite differences
python _check_affine.py             # product rule for f = az+b

# 4. the main comparison (≈3 min each on the 780M)
python train.py --neuron v5  --T 2 --f-shape sigmoid   --out-dir runs/v5_sig_T2
python train.py --neuron lif --T 2                     --out-dir runs/lif_T2
python train.py --neuron v5  --T 25 --f-shape sigmoid  --out-dir runs/v5_sig_T25
python ann_baseline.py --dataset mnist --arch mlp --epochs 15

# 5. the amplitude domain the study cares about
python train.py --neuron v5 --T 2 --f-shape tanh_const --f-const 0.5 `
                --input-scale 0.5 --out-dir runs/v5_tanhc_full_T2
```

Every number in the documents was produced by one of these commands; the run directory named in
each table row holds its `summary.json`, and the command is recorded in `FINDINGS.md`.

## Cost accounting caveat

The benchmarks report `events_per_synapse`, but for this neuron one event is **not one bit**: it is
an analog weighted write of magnitude `π + overshoot` ≥ 1. Event counts are therefore *not*
directly comparable with binary-spike energy numbers, and `summary.json` keeps
`event_kind` / `mean_event_amplitude` for that reason. Measured on the same topology, the spiking
model is 3–3.6× slower at inference than the ANN and 1.36–1.70× slower to train.

## Status and limits

- **Single seed** everywhere (±0.2 pt at 10 000 test images). Differences under ~0.4 pt are not
  resolved by this design.
- CIFAR runs are all still improving at the best epoch (14–15), so those accuracies are lower bounds.
- T = 25 was reached with a different input scale than T = 2 — not a tuned hyper-parameter: total
  charge scales as `T × scale × mean amplitude`, so the optimum halves when T doubles, and the
  measured optima follow that rule.
- The one prior-art comparison this study owes and has not done is against an MLF / virtual-neuron
  baseline of the same family.

## Docs

| document | what it is |
|---|---|
| [`BENCH_MNIST_CIFAR.md`](BENCH_MNIST_CIFAR.md) | benchmark: protocol, T = 1/2/25, ANN baselines with measured cost, ceiling analysis |
| [`AMPLITUDE_SHAPES.md`](AMPLITUDE_SHAPES.md) | which amplitudes train: linear/quadratic/shifted-sigmoid, cap vs linearity, the gate as an ANN activation |
| [`runs/v5_lifparams/FINDINGS.md`](runs/v5_lifparams/FINDINGS.md) | lab notebook, chronological, Chinese |

This folder is self-contained: all v5-neuron code, the run-by-run results and the three write-ups.
The paper is deliberately **not** included here.
