# Cross-dataset benchmark, T = 2: MNIST vs CIFAR-10

Two questions, one protocol: does the amplitude domain (`f = sigmoid`) help as much on a
harder dataset as it does on MNIST, and what does it cost?

Everything below is one seed (0), **T = 2 inference steps**, 15 epochs, identical
architecture and hyper-parameters per dataset. The only thing that changes across rows is
the neuron and (in the diagnostic sweep) the input scale.

## 1. Protocol

| item | value |
|---|---|
| architecture | `in_dim → 1000 → 10` (784 for MNIST, 3072 = 3×32×32 for CIFAR-10) |
| amplitude neuron | `--neuron v5 --f-shape sigmoid --grad-mode full`, i.e. `s = H(z)·σ(z)`, so `s ∈ {0} ∪ [0.5, 1)` |
| control | `--neuron lif`, i.e. `s ∈ {0,1}`, reset by subtraction |
| shared | `θ = 1`, `β = 0.9`, surrogate `1/(1+25\|z\|)²`, readout `charge` = Σ_t s_t (no /T) |
| input | `direct` encoding: the image is a constant analogue current, pixels in [0,1], no normalisation |
| training | Adam 1e-3, cosine to 0 over 15 epochs, batch 128, 55k/50k train with a 5k val split, cross-entropy |
| cost | `bench_dataset.py`, same protocol as `bench.py`: wall clock with sync, median of 50, batch-1 latency and batch-512 throughput, peak device memory |
| ANN baselines | `ann_baseline.py`, same measurement code, same session — see §6 |

Run directories:

| row | run |
|---|---|
| MNIST, `f=σ` | `runs/v5_sigf_full_T2` |
| MNIST, LIF | `runs/lif_T2` |
| CIFAR, `f=σ`, scale 1.0 | `runs/v5_sigf_full_cifar_T2` |
| CIFAR, `f=σ`, scale 0.5 / 0.3 | `runs/v5_sigf_full_cifar_T2_s05` / `..._s03` |
| CIFAR, LIF, scale 1.0 | `runs/lif_cifar_T2` |
| CIFAR, LIF, scale 0.5 / 0.3 | `runs/lif_cifar_T2_s05` / `..._s03` |

## 2. Headline: both datasets at the protocol default (input_scale = 1.0)

| dataset | neuron | **test (charge)** | if the amplitude is discarded (count) | hidden events / sample | b=1 latency | ms / sample @ b512 | peak MiB | params |
|---|---|---|---|---|---|---|---|---|
| MNIST | `f = σ` | **98.00 %** | 96.61 % (−1.39) | 701 | 3.60 ms | 0.0236 | 68 | 795,010 |
| MNIST | binary LIF | 96.67 % | 96.67 % (0) | 614 | 3.33 ms | 0.0235 | 64 | 795,010 |
| CIFAR-10 | `f = σ` | **39.49 %** | 25.01 % (−14.48) | 295 | 5.49 ms | 0.0333 | 98 | 3,083,010 |
| CIFAR-10 | binary LIF | **10.00 %** | 10.00 % (0) | 595 | 4.70 ms | 0.0332 | 94 | 3,083,010 |

Three things to read off this table.

1. **On MNIST the gap is 1.33 points; on CIFAR it is 29.49.** The binary LIF never leaves
   chance on CIFAR (loss pinned to ln 10 = 2.3026 for all 15 epochs, best epoch = 1).
   **§7 repeats all of this at T = 25, where the gap closes to +0.05 and +3.24 respectively —
   read the two sections together.**
2. **Discarding the amplitude costs 14.5 points on CIFAR but only 1.4 on MNIST.** Same
   weights, same forward pass, only the readout changes from Σ s to Σ 1[s>0]. The amplitude
   is not a tie-breaker here, it is the readout.
3. **Cost is essentially unchanged**: +8 % latency at b=1 on MNIST, +17 % on CIFAR, same
   peak memory, same total operation count (layer 1 is a dense analogue matmul in both).

## 3. Diagnostic: is the CIFAR LIF failure real, or an operating-point artefact?

At scale 1.0 the CIFAR LIF is stuck at "all output logits exactly 0". `probe_grad_init.py`
shows the initial gradients are *present and larger* than the `f=σ` ones, so this is not a
missing-gradient bug:

| dataset | neuron | ‖∇fc1‖ at init | ‖∇fc2‖ at init | out spikes/sample | logit spread |
|---|---|---|---|---|---|
| MNIST | `f=σ` | 4.69e−03 | 2.16e−03 | 0.000 | 0.0000 |
| MNIST | binary LIF | 1.06e−02 | 7.26e−03 | 0.000 | 0.0000 |
| CIFAR-10 | `f=σ` | 1.07e−01 | 7.74e−03 | 0.000 | 0.0000 |
| CIFAR-10 | binary LIF | 2.01e−01 | 3.26e−02 | 0.000 | 0.0000 |

What differs is the *operating point after the first epoch*: CIFAR's drive is 1.6× wider
than MNIST's at init (layer-1 `z` std 0.306 vs 0.194), so the hidden layer starts firing
2.4 % of unit-steps instead of 0.2 %, and those units saturate at `s=1` where the binary
neuron's only gradient term, `δ̂(z)`, has decayed to 0.01–0.001. So the binary network has
no usable gradient on the units that *are* active, while `f=σ` keeps `σ'(z)H(z)` alive.

If that reading is right, shrinking the input current should rescue the binary neuron. It
does:

| input_scale | `f = σ` (charge) | binary LIF | gap |
|---|---|---|---|
| 1.0 | 39.49 % | 10.00 % | **+29.49** |
| 0.5 | **47.22 %** | 22.45 % | **+24.77** |
| 0.3 | 46.13 % | **27.19 %** | **+18.94** |

So: **the default-scale CIFAR LIF failure is an optimisation artefact, not a law**, and the
honest comparison is the best row of each model — 47.22 % vs 27.19 %, i.e. **+20.0 points**.
The amplitude neuron wins at every scale tested, and it wins *before* any scale tuning,
whereas the binary neuron has to be calibrated to escape chance at all.

Note also that both models prefer scale < 1: the default scale 1.0 was inherited from the
MNIST protocol and is simply too hot for a 3072-input layer. That is a property of `direct`
encoding, not of either neuron.

## 4. The ceiling of this architecture (measured, not assumed)

A flat `3072 → 1000 → 10` ReLU MLP — the SNN's exact shape, same optimiser, same
schedule, same 15 epochs — reaches **50.54 %** test on CIFAR-10. (Measured twice, by
`probe_ann_ceiling.py` and by `ann_baseline.py`, which agree to the digit; the full ANN
baseline table with training and inference cost is §6.)

| model | CIFAR-10, T=2 | distance from the ANN ceiling |
|---|---|---|
| ANN 3072-1000-10 (no spikes) | **50.54 %** | — |
| `f = σ` (best scale, 0.5) | 47.22 % | **−3.32** |
| binary LIF (best scale, 0.3) | 27.19 % | **−23.35** |

This reframes the result: at T=2 the amplitude neuron is within **3.3 points** of what this
architecture can do *without* spiking at all, while the binary neuron is 23 points short of
it. The large absolute gap to conv nets on CIFAR is a property of the architecture (an MLP
on raw pixels), not of the spiking neuron.

## 5. What this does and does not say

Does say:

- The amplitude domain's contribution **grows with task difficulty**: +1.33 points on MNIST
  at T=2, +20 points on CIFAR-10 at T=2 under best-of-sweep, and the same weights lose
  14.5 points on CIFAR if the amplitude is replaced by a spike count.
- On CIFAR the neuron is not the bottleneck: the amplitude neuron is 3.3 points from the
  spiking-free ceiling of the same architecture (§4). The remaining gap to conv nets is
  architecture, not spikes.

Does not say:

- That these are competitive CIFAR numbers. They are not, and no convolution was used.
  §6.2 shows why that matters: a 289k-parameter CNN reaches 87.80 % on the same data, so the
  SNN's 47 % is an architecture limit, not a limit of the neuron.
- That the ANN baselines are SOTA either. The CNN is 32/64/128 trained for 30 epochs — a
  reference line, not a tuned model — and it is also still improving at the last epoch.
- Anything about seeds: single seed throughout, for the SNNs and the ANNs alike.
- That 15 epochs is enough: **every CIFAR run ends at its best epoch (14–15) while still
  improving**, because the cosine schedule reaches 0 exactly when training stops. All CIFAR
  numbers are lower bounds.
- Anything about seeds: single seed throughout.
- That the scale sweep is a tuned hyper-parameter. It was run as a *diagnostic* after the
  scale-1.0 LIF collapsed; the headline rows in §2 deliberately use the untuned default.

## 6. ANN baselines (no spikes)

Trained with `ann_baseline.py`, which records training time, inference time and inference
memory in the **same session and with the same measurement code** as the SNN rows above.
Two architectures per dataset, because they answer two different questions:

- **`mlp`** = the SNN's exact topology (`in_dim → 1000 → 10`), plain input (pixels in
  [0,1], no normalisation, no augmentation, 15 epochs). This is the architecture ceiling:
  "what would this shape do without spikes?"
- **`cnn`** = a normal baseline for the dataset: 6× 3×3 conv (32/64/128), batch norm, three
  pools, global average pool, `1.1 MiB` of weights. Standard normalisation, and random
  crop + flip for CIFAR.

| dataset | model | input | epochs | params | weights | **train** | s / epoch | **test** | **b=1 latency** | **ms/sample @512** | **peak mem b1 / b512** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MNIST | MLP 784-1000-10 | raw [0,1] | 15 | 795,010 | 3.1 MiB | 144.7 s | 9.65 | **98.35 %** | 0.99 ms | 0.0095 | 78 / 82 MiB |
| MNIST | CNN 32/64/128 | norm | 12 | 288,170 | 1.1 MiB | 325.1 s | 27.09 | **99.63 %** | 3.25 ms | 0.118 | 71 / 479 MiB |
| CIFAR-10 | MLP 3072-1000-10 | raw [0,1] | 15 | 3,083,010 | 11.8 MiB | 167.8 s | 11.19 | **50.54 %** | 1.83 ms | 0.0147 | 119 / 123 MiB |
| CIFAR-10 | CNN 32/64/128 | norm+crop+flip | 30 | 288,746 | 1.1 MiB | 772.2 s | 25.74 | **87.80 %** | 3.34 ms | 0.0541 | 77 / 608 MiB |

Cross-check: the project's other MNIST ANN (`02_ann2snn`, 784-512-512 with batch norm,
671,754 params) reaches 98.53 % in 122.3 s — consistent with the MLP row above.

Both CIFAR numbers are still improving at the last epoch (MLP best = 15, CNN best = 30), so
they are lower bounds too. The CNN runs use `MIOPEN_FIND_MODE=FAST`; without it the ROCm
conv path spends minutes per epoch searching kernels.

### 6.1 Same architecture, spikes vs no spikes

The only apples-to-apples pair, and the one that isolates the neuron:

| dataset | model | test | params | train s/epoch | b=1 latency | ms/sample @512 | peak b512 |
|---|---|---|---|---|---|---|---|
| MNIST | ANN MLP | **98.35 %** | 795,010 | 9.65 | **0.99 ms** | **0.0095** | 82 MiB |
| MNIST | `f = σ`, T=2 | 98.00 % | 795,010 | 13.09 | 3.60 ms | 0.0236 | 73 MiB |
| MNIST | binary LIF, T=2 | 96.67 % | 795,010 | 13.23 | 3.33 ms | 0.0235 | 64 MiB |
| CIFAR-10 | ANN MLP | **50.54 %** | 3,083,010 | 11.19 | **1.83 ms** | **0.0147** | 123 MiB |
| CIFAR-10 | `f = σ`, T=2 (scale 0.5) | 47.22 % | 3,083,010 | 19.03 | 5.49 ms | 0.0333 | 98 MiB |
| CIFAR-10 | binary LIF, T=2 (scale 0.3) | 27.19 % | 3,083,010 | 18.26 | 4.70 ms | 0.0332 | 94 MiB |

What the price of spiking is, concretely:

| | accuracy lost vs ANN | training time | inference latency | inference memory |
|---|---|---|---|---|
| MNIST, `f = σ` | **−0.35 pt** | **+36 %** (13.09 vs 9.65 s/epoch) | **3.6×** | −9 MiB (smaller) |
| MNIST, binary LIF | −1.68 pt | +37 % | 3.4× | −18 MiB |
| CIFAR-10, `f = σ` | **−3.32 pt** | **+70 %** (19.03 vs 11.19 s/epoch) | **3.0×** | −25 MiB |
| CIFAR-10, binary LIF | −23.35 pt | +63 % | 2.6× | −29 MiB |

So on MNIST the amplitude neuron buys back essentially all of the accuracy that spiking
costs (−0.35 pt) while still paying 3.6× the latency; on CIFAR it buys back most of it. The
binary neuron buys back less on MNIST and almost nothing on CIFAR.

Note the memory direction: at batch 512 the SNN is *smaller* (73 vs 82 MiB on MNIST, 98 vs
123 on CIFAR). Peak memory here is dominated by allocator behaviour and by the input
tensor, not by the model, so the difference is within measurement noise — do not read it as
an SNN advantage.

### 6.2 Against a proper baseline

| dataset | SNN (`f = σ`, T=2) | ANN MLP (same shape) | ANN CNN (proper) |
|---|---|---|---|
| MNIST | 98.00 % | 98.35 % | **99.63 %** |
| CIFAR-10 | 47.22 % | 50.54 % | **87.80 %** |

The gap to the CNN is **architecture**, not spikes: the SNN is a two-layer MLP over raw
pixels, and the matched MLP is only 3.3 points ahead of it. Any claim about SNN accuracy on
CIFAR has to be made at equal architecture, which is what §6.1 does.

## 7. T = 25

Same protocol, same architecture, 15 epochs, seed 0. Two things change: the number of
integration steps, and — necessarily — the input scale.

### 7.1 Why the input scale has to move with T

Under `direct` encoding the image is a constant current, so the total charge delivered to a
unit grows linearly with T. Multiplying T by 12.5 at a fixed scale therefore pushes the
network into the *uniform saturation* fixed point of §5 of the paper: every output unit fires
at every step, all ten logits become equal, and the loss pins to ln 10 = 2.3026.

Measured on CIFAR at T=25 (2-epoch probes):

| input_scale | `f = σ` | binary LIF |
|---|---|---|
| 0.5 (the T=2 choice) | **dead**, loss pinned at 2.3026 (stopped after 3 epochs) | — |
| 0.1 | escapes slowly (18.6 % after 2 epochs) | **dead** (loss 2.3027) |
| 0.05 | 37.8 % | 10.5 % (barely moving) |
| **0.02** | **38.1 %** | **35.0 %** |
| 0.01 | 37.1 % | 34.3 % |

So 0.02 is the common scale used below for both neurons. MNIST needs no rescaling: it still
trains at scale 1.0 (98.43 %). Its initial layer-1 drive is only 1.6× narrower than CIFAR's
(std 0.189 vs 0.309), which is the right direction but not the whole story — the collapse is
a property of the whole cascade, not of the first layer alone.

### 7.2 Full T sweep, matched scale within each T

| dataset | T | input_scale | neuron | **test (charge)** | count | val | train | s/epoch | b=1 latency | ms/sample @512 | peak mem | hidden events / sample |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MNIST | 2 | 1.0 | `f = σ` | 98.00 % | 96.61 % | 97.80 % | 198 s | 13.1 | 3.60 ms | 0.0236 | 68 MiB | 701 |
| MNIST | 2 | 1.0 | binary LIF | 96.67 % | 96.67 % | 95.98 % | 200 s | 13.2 | 3.33 ms | 0.0235 | 64 MiB | 614 |
| MNIST | 25 | 1.0 | `f = σ` | **98.43 %** | 98.28 % | 98.36 % | 482 s | 31.8 | 28.95 ms | 0.1324 | 207 MiB | 2 599 |
| MNIST | 25 | 1.0 | binary LIF | 98.38 % | 98.38 % | 98.20 % | 458 s | 30.2 | 27.82 ms | 0.1223 | 157 MiB | 1 125 |
| CIFAR-10 | 2 | 0.5 | `f = σ` | 47.22 % | 31.92 % | 45.58 % | 288 s | 19.0 | 5.49 ms | 0.0333 | 98 MiB | 438 |
| CIFAR-10 | 2 | 0.5 | binary LIF | 22.45 % | 22.45 % | 21.18 % | 278 s | 18.4 | 4.70 ms | 0.0332 | 94 MiB | 665 |
| CIFAR-10 | 25 | 0.02 | `f = σ` | **49.70 %** | 46.94 % | 48.04 % | 673 s | 44.5 | 30.06 ms | 0.3319 | 375 MiB | 620 |
| CIFAR-10 | 25 | 0.02 | binary LIF | 46.46 % | 46.46 % | 45.32 % | 656 s | 43.3 | 27.01 ms | 0.3088 | 325 MiB | 142 |

### 7.3 Four things this settles

**① The gap collapses with T, on both datasets.**

| dataset | T=2 | T=25 |
|---|---|---|
| MNIST | **+1.33** (98.00 vs 96.67) | **+0.05** (98.43 vs 98.38) |
| CIFAR-10 | **+24.77** (47.22 vs 22.45) | **+3.24** (49.70 vs 46.46) |

This is the same pattern the paper reports for MNIST and for rate coding: the amplitude is a
*short-window* device.

**② The binary neuron is the one that gains from T; the amplitude neuron barely moves.**

| dataset | binary LIF | `f = σ` |
|---|---|---|
| MNIST | 96.67 → 98.38 (**+1.71**) | 98.00 → 98.43 (+0.43) |
| CIFAR-10 | 22.45 → 46.46 (**+24.01**) | 47.22 → 49.70 (+2.48) |

A binary readout at T=2 has only three possible values per class (0, 1, 2); at T=25 it has
26. The amplitude already supplies that resolution at T=2, so more steps add little.

**③ The same collapse shows up inside the amplitude neuron, in the charge − count gap.**

| dataset | T=2 | T=25 |
|---|---|---|
| MNIST | 98.00 → 96.61 (**−1.39**) | 98.43 → 98.28 (**−0.15**) |
| CIFAR-10 | 47.22 → 31.92 (**−15.30**) | 49.70 → 46.94 (**−2.76**) |

Same weights, only the readout changed. The 15.3 points that the amplitude carries on CIFAR at
T=2 are worth 2.8 at T=25 — because the spike *count* has by then accumulated the same
resolution.

**④ The advantage splits into a readout part and a training part, and only the training
part is T-independent — it just shrinks too.** Comparing the amplitude neuron *with its
amplitude discarded* (count readout) against the binary neuron isolates what the amplitude
did during training, holding the readout fixed:

| CIFAR-10 | total gap | after discarding the amplitude | readout part |
|---|---|---|---|
| T=2 | +24.77 | **+9.47** (31.92 vs 22.45) | +15.30 |
| T=25 | +3.24 | **+0.48** (46.94 vs 46.46, n.s.) | +2.76 |

At T=2 the amplitude helps *training* as well as readout — the trained weights are better by
9.5 points even when scored by spike count. At T=25 that training advantage is gone (0.48 is
inside one standard error of ~0.5 points on 10k test images). Consistent with the paper's
mechanism: the branch term gives a usable gradient on units that are already firing, which
matters when few steps are available and stops mattering when many are.

### 7.4 What T = 25 costs

| | T=2 | T=25 | ratio |
|---|---|---|---|
| training, MNIST | 198 s | 482 s | 2.4× |
| training, CIFAR-10 | 288 s | 673 s | 2.3× |
| b=1 latency, MNIST | 3.60 ms | 28.95 ms | **8.0×** |
| b=1 latency, CIFAR-10 | 5.49 ms | 30.06 ms | **5.5×** |
| peak memory, CIFAR-10 | 98 MiB | 375 MiB | 3.8× |
| layer-1 MACs, CIFAR-10 | 6.1 M | 76.8 M | 12.5× |

Paying 8× the latency on MNIST to gain +0.43 points over T=2 is a bad trade; the same 8×
buys the binary neuron +1.71, which is why T matters for it and not for the amplitude
neuron.

### 7.5 Against the non-spiking ceiling

| dataset | T | `f = σ` | binary LIF | ANN MLP (same shape, §6) |
|---|---|---|---|---|
| MNIST | 2 | 98.00 % | 96.67 % | 98.35 % |
| MNIST | 25 | **98.43 %** | 98.38 % | 98.35 % |
| CIFAR-10 | 2 | 47.22 % | 22.45 % | 50.54 % |
| CIFAR-10 | 25 | **49.70 %** | 46.46 % | 50.54 % |

At T=25 the amplitude neuron **matches the non-spiking MLP on MNIST** (98.43 vs 98.35) and
comes within **0.84 points** on CIFAR-10 (49.70 vs 50.54). The binary neuron is 4.1 points
short on CIFAR even at T=25.

## 8. Amplitude domain: tanh, ½+tanh, σ — on both datasets

Everything at **T = 2**, 15 epochs, seed 0, 15-epoch cosine schedule; only the amplitude
domain changes. `f = tanh z` has `f(0) = 0`; `f = ½ + tanh z` has `f(0) = ½`; `f = σ(z)` has
`f(0) = ½`. All three use the exact product rule (`--grad-mode full`).

| dataset | $f$ | input_scale | **test (charge)** | count | val | train | s/epoch | b=1 latency | ms/sample @512 | peak mem | hidden events | layer-2 events |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MNIST | $\tfrac12+\tanh z$ | 1.0 | **98.27 %** | 97.64 % | 98.22 % | 186 s | 12.3 | 3.40 ms | 0.0243 | 68 MiB | 507 | 5 068 |
| MNIST | $\sigma(z)$ | 1.0 | 98.00 % | 96.61 % | 97.80 % | 198 s | 13.1 | 3.60 ms | 0.0236 | 68 MiB | 701 | 6 888 |
| MNIST | $\tanh z$ | 1.0 | **9.80 %** | 9.80 % | 10.82 % | 187 s | 12.4 | 3.75 ms | 0.0218 | 68 MiB | 3 | 31 |
| CIFAR-10 | $\tfrac12+\tanh z$ | 0.3 | **47.19 %** | 33.06 % | 45.44 % | 234 s | 15.4 | 5.31 ms | 0.0332 | 98 MiB | 212 | 2 119 |
| CIFAR-10 | $\sigma(z)$ | 0.5 | 47.22 % | 31.92 % | 45.58 % | 288 s | 19.0 | 5.49 ms | 0.0333 | 98 MiB | 438 | 4 401 |
| CIFAR-10 | $\tanh z$ | 0.5 | **10.00 %** | 10.00 % | 9.64 % | 234 s | 15.4 | 4.86 ms | 0.0337 | 98 MiB | 2 | 17 |

(The ½+tanh run at scale 0.5 on CIFAR is in §8.2 as the failure case.)

### 8.1 $f(0) = 0$ is fatal on both datasets, and for a reason that does not depend on the data

$\tanh z$ is 9.80 % on MNIST and 10.00 % on CIFAR — chance both times, best epoch 1, hidden
activity 3 and 2 events per sample (essentially silent). This is not an empirical
coincidence: one backward pass at initialisation gives

| $f$ | ‖∇fc1‖ at init (CIFAR) | ‖∇fc2‖ at init (CIFAR) |
|---|---|---|
| $\tfrac12+\tanh z$ | 2.62e−01 | 8.82e−03 |
| $\sigma(z)$ | 1.06e−01 | 7.64e−03 |
| $\tanh z$ | **0.000e+00** | **0.000e+00** |

The geometry is identical in all three rows (layer-1 `z` mean −0.993, sd 0.30, 0.2 % of units
above threshold; no output spike; loss exactly ln 10). With `f(0) = 0` the delta term vanishes,
and the branch term still carries `H(z) = 0` on every unit that has not fired — so the gradient
is *identically* zero and no dataset can rescue it. Same output on MNIST (the paper's Table 3).

### 8.2 The MNIST ordering does not survive the move to CIFAR — and the reason is the scale

On MNIST the ordering is $\tfrac12+\tanh$ (98.27) > $\sigma$ (98.00) > $\tanh$ (9.80).
On CIFAR the two working domains are **indistinguishable**: 47.19 vs 47.22, a 0.03-point
difference on 10 000 test images (1 SE ≈ 0.5).

But that comparison only works if each domain is given its own input scale, because the total
charge into layer 2 is proportional to the *mean spike amplitude*:

| $f$ | mean amplitude (trained) | predicted scale relative to σ | measured best scale |
|---|---|---|---|
| $\sigma(z)$ | 0.71 | 1.00 | **0.5** |
| $\tfrac12+\tanh z$ | 1.05 (≈ 1.5×) | 0.67 → 0.33 | **0.3** |

Given σ's 0.5, ½+tanh should need ≈ 0.33; the measured optimum is 0.3. At σ's scale (0.5) it
collapses instead:

| ½+tanh on CIFAR, input_scale | epoch 1 | epoch 3 | epoch 15 (test) |
|---|---|---|---|
| 0.5 (σ's scale) | 10.19 %, loss 2.3017 | 10.66 % | **30.06 %** — still climbing, never recovered |
| 0.3 | 20.49 %, loss 2.1340 | 38.62 % | **47.19 %** |

So the honest statement is: **with a matched operating point, the two saturating domains tie on
CIFAR**, while ½+tanh keeps a small edge on MNIST. The paper's Table 1 ordering is real on
MNIST but is not a general law — and the mechanism it was attributed to (tail decay) predicts
the *sign* of the difference, not that it must be visible at every scale and dataset.

### 8.3 What ½+tanh buys in cost

At equal accuracy on CIFAR, ½+tanh is the cheaper model: 212 hidden events per sample against
σ's 438, and 2 119 layer-2 events against 4 401 (a factor of 2.1), with the same peak memory
and a slightly lower batch-1 latency (5.31 vs 5.49 ms). Its wider amplitude range
($[0.5, 1.5)$ against $[0.5, 1.0)$) lets it reach the same readout resolution with fewer spikes.

### 8.4 ½+tanh against the binary LIF and against the ANN, at matched protocol

All rows T = 2, 15 epochs, seed 0, same architecture per dataset; the ANN rows are the
spiking-free MLP of §6 with the SNN's exact shape (784-1000-10 / 3072-1000-10).

| dataset | model | test | params | train | s/epoch | b=1 latency | ms/sample @512 | peak mem | hidden events |
|---|---|---|---|---|---|---|---|---|---|
| MNIST | **ANN MLP** | **98.35 %** | 795,010 | 145 s | **9.65** | **0.99 ms** | **0.0095** | 82 MiB | — |
| MNIST | ½+tanh, T=2 | 98.27 % | 795,010 | 186 s | 12.3 | 3.40 ms | 0.0243 | 68 MiB | **507** |
| MNIST | binary LIF, T=2 | 96.67 % | 795,010 | 200 s | 13.2 | 3.33 ms | 0.0235 | 64 MiB | 614 |
| CIFAR-10 | **ANN MLP** | **50.54 %** | 3,083,010 | 168 s | **11.19** | **1.83 ms** | **0.0147** | 123 MiB | — |
| CIFAR-10 | ½+tanh, T=2 | 47.19 % | 3,083,010 | 234 s | 15.4 | 5.31 ms | 0.0332 | 98 MiB | **212** |
| CIFAR-10 | binary LIF, T=2 | 27.19 % | 3,083,010 | 277 s | 18.3 | 4.70 ms | 0.0332 | 94 MiB | 817 |

Digits worth keeping:

| | MNIST | CIFAR-10 |
|---|---|---|
| ½+tanh − ANN MLP | **−0.08** (98.27 vs 98.35) | **−3.35** (47.19 vs 50.54) |
| ½+tanh − binary LIF | **+1.60** | **+20.00** |
| binary LIF − ANN MLP | −1.68 | −23.35 |
| ½+tanh / ANN training time | 1.28× | 1.39× |
| ½+tanh / ANN b=1 latency | 3.4× | 2.9× |
| ½+tanh events / LIF events | 0.83× | **0.26×** |

**On MNIST the amplitude neuron is statistically the ANN**: 98.27 against 98.35 is half a
point of test accuracy, inside the noise of a single seed, and it is the *only* SNN row here
that reaches the non-spiking reference. The binary LIF is 1.68 points below it.

**On CIFAR it is 3.35 points short of the MLP but 20 points ahead of the LIF** — so the
neuron choice buys an order of magnitude more than the spiking/non-spiking choice does at this
architecture.

**And it is the cheapest spiking row**: 507 hidden events on MNIST against the LIF's 614, and
212 on CIFAR against 817 — a factor of 3.9 fewer events for 20 points more accuracy. The
reason is §8.3: the $[0.5, 1.5)$ amplitude range reaches readout resolution that the LIF has to
pay for in spike count.

At T = 25 on MNIST (no CIFAR ½+tanh run at T=25 yet): ½+tanh 98.46 / LIF 98.38 / ANN 98.35 —
i.e. all three converge, and the amplitude neuron edges past the ANN. The T=2 rows above are
the informative ones, because that is where the readout resolution is scarce.

## 9. T = 1: σ and ½+tanh (plus the LIF control)

T = 1 means **one forward step**: the readout is a single event per unit, so a binary neuron
can only produce logits in $\{0,1\}$ and the ten classes are almost entirely tied. This is the
regime where an amplitude domain should matter most, and it is the only regime where the SNN's
operation count is on top of an ANN's (layer 1 is one dense matmul, no repetition).

Input scales follow the same charge rule as §8.2 — the optimum moves with T and with the mean
amplitude, and the measured values match the prediction: σ at T=1 needs 1.0 (2× its T=2 value
of 0.5) and ½+tanh needs 0.6 (2× its 0.3, and ≈0.67× σ's by the amplitude ratio).

| dataset | model | input_scale | **test (charge)** | count | val | train | s/epoch | b=1 latency | ms/sample @512 | peak mem | hidden events | layer-2 events |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MNIST | ½+tanh | 1.0 | **98.03 %** | 96.59 % | 98.00 % | 162 s | 10.8 | 1.97 ms | 0.0139 | 62 MiB | 212 | 2 119 |
| MNIST | σ | 1.0 | 97.42 % | 94.76 % | 97.50 % | 166 s | 11.1 | 1.99 ms | 0.0142 | 62 MiB | 373 | 3 731 |
| MNIST | binary LIF | 1.0 | 94.25 % | 94.25 % | 93.94 % | 163 s | 10.9 | 1.75 ms | 0.0136 | 60 MiB | 373 | 3 730 |
| CIFAR-10 | σ | 1.0 | **41.28 %** | 23.86 % | 40.12 % | 185 s | 12.2 | 2.95 ms | 0.0219 | 80 MiB | 178 | 1 784 |
| CIFAR-10 | ½+tanh | 0.6 | 38.88 % | 24.04 % | 37.94 % | 185 s | 12.2 | 2.92 ms | 0.0234 | 86 MiB | 156 | 1 564 |
| CIFAR-10 | binary LIF | 0.15 | 25.11 % | 25.11 % | 23.48 % | 183 s | 12.0 | 2.87 ms | 0.0221 | 84 MiB | 449 | 4 492 |

(Event columns in this table are from the cost run, one batch of 512; the full-test values in
`summary.json` differ by under 3 %.)


### 9.1 The amplitude is worth the most at T = 1

Charge readout against count readout, same weights, same forward pass:

| dataset | model | charge | count | gap |
|---|---|---|---|---|
| MNIST | ½+tanh | 98.03 % | 96.59 % | −1.44 |
| MNIST | σ | 97.42 % | 94.76 % | −2.66 |
| CIFAR-10 | σ | 41.28 % | 23.86 % | **−17.42** |
| CIFAR-10 | ½+tanh | 38.88 % | 24.04 % | **−14.84** |

The CIFAR gap grows monotonically as T shrinks: **17.4 / 14.8 points at T=1, 15.3 / 14.1 at
T=2, and 2.8 at T=25** (σ only — ½+tanh has no T=25 CIFAR run; see §7.3③ for the σ row). With
one step a spike count is a 0/1 indicator, so essentially all of the classification is carried
by the amplitude.

### 9.2 Two orderings, both stable in T

| | T=1 | T=2 | T=25 |
|---|---|---|---|
| MNIST, ½+tanh − σ | **+0.61** | +0.27 | +0.03 (98.46 vs 98.43) |
| MNIST, ½+tanh − LIF | **+3.78** | +1.60 | +0.08 |
| CIFAR, ½+tanh − σ | **−2.40** | −0.03 | — (not measured) |
| CIFAR, σ − LIF | **+16.17** | +24.77 | +2.76 |

On MNIST ½+tanh always leads σ, by a margin that shrinks with T. On CIFAR it is the other way
round at T=1 and a tie at T=2 — the same reversal §8.2 found, and for the same reason: the two
domains were compared at matched *operating points*, not matched scale numbers, and ½+tanh's
advantage on MNIST does not transfer.

The robust statement is the one about the *binary* neuron: at T=1 the LIF is 3.78 points behind
on MNIST and **16.17 points behind on CIFAR**. Its one event per unit cannot rank ten classes.

### 9.3 Cost at T = 1

All three models cost essentially the same (b=1: 1.75–1.99 ms on MNIST, 2.87–2.95 ms on
CIFAR), and **layer 1 is exactly one dense matmul**: $784{,}000$ MACs on MNIST and
$3{,}072{,}000$ on CIFAR, i.e. the same as the ANN of the same shape. So the T=1 rows are the
only place in this document where an "SNN" genuinely matches an ANN's arithmetic:

| | T=1 | T=2 | T=25 |
|---|---|---|---|
| MNIST layer-1 MACs | **784 000** | 1 568 000 | 19 600 000 |
| ANN MLP MACs (same shape) | 795 010 | 795 010 | 795 010 |
| CIFAR layer-1 MACs | **3 072 000** | 6 144 000 | 76 800 000 |
| ANN MLP MACs (same shape) | 3 083 010 | 3 083 010 | 3 083 010 |

Against the ANN (§6), T=1 on MNIST costs 0.32 points (98.03 vs 98.35) and on CIFAR 9.26
(41.28 vs 50.54) — so the one-step SNN is cheaper than any other SNN row here and pays for it
in accuracy, with the amplitude neuron paying the least on MNIST.

## 10. Reproduce

```powershell
# data (CIFAR-10 is already in ../../data/cifar-10-batches-py)
python train.py --dataset cifar10 --neuron v5 --f-shape sigmoid --grad-mode full `
                --T 2 --out-dir runs/v5_sigf_full_cifar_T2
python train.py --dataset cifar10 --neuron lif --T 2 --out-dir runs/lif_cifar_T2
python train.py --dataset cifar10 --neuron lif --T 2 --input-scale 0.3 `
                --out-dir runs/lif_cifar_T2_s03

# amplitude-domain comparison (§8).  Each domain needs its own input scale: the
# charge into layer 2 scales with the mean amplitude (tanh+0.5 is ~1.5x sigma).
python train.py --dataset cifar10 --neuron v5 --f-shape tanh_const --f-const 0.5 `
                --grad-mode full --T 2 --input-scale 0.3 `
                --out-dir runs/v5_tanhc_full_cifar_T2_s03
python train.py --dataset cifar10 --neuron v5 --f-shape tanh --grad-mode full `
                --T 2 --input-scale 0.5 --out-dir runs/v5_tanh_full_cifar_T2_s05

# T = 25 (§7).  The input scale must shrink with T or the readout saturates:
# scale 0.5 at T=25 collapses, 0.02 is the working window.  MNIST needs no rescaling.
python train.py --dataset mnist   --neuron lif --T 25 --out-dir runs/lif_T25
python train.py --dataset cifar10 --neuron v5 --f-shape sigmoid --grad-mode full `
                --T 25 --input-scale 0.02 --out-dir runs/v5_sigf_full_cifar_T25_s002
python train.py --dataset cifar10 --neuron lif --T 25 --input-scale 0.02 `
                --out-dir runs/lif_cifar_T25_s002

# T = 1 (§9).  Scale doubles again: sigma 1.0, tanh+0.5 0.6 (the amplitude ratio
# predicts 0.67x sigma), and the LIF needs a much smaller one to be rankable.
python train.py --dataset cifar10 --neuron v5 --f-shape sigmoid --grad-mode full `
                --T 1 --input-scale 1.0 --out-dir runs/v5_sigf_full_cifar_T1_s10
python train.py --dataset cifar10 --neuron v5 --f-shape tanh_const --f-const 0.5 `
                --grad-mode full --T 1 --input-scale 0.6 `
                --out-dir runs/v5_tanhc_full_cifar_T1_s06
python train.py --dataset cifar10 --neuron lif --T 1 --input-scale 0.15 `
                --out-dir runs/lif_cifar_T1_s015

# initialisation geometry + per-layer gradients (no training, no weight change)
python probe_grad_init.py --dataset cifar10 --neuron lif
python probe_dataset_scale.py --dataset cifar10 --scales 1 2 4

# spiking-free ceiling of the same architecture
python probe_ann_ceiling.py --dataset cifar10

# cost
python bench_dataset.py --dataset mnist  --runs "v5 sigmoid T=2=runs/v5_sigf_full_T2" `
                                              "binary LIF T=2=runs/lif_T2"
python bench_dataset.py --dataset cifar10 --runs "v5 sigmoid T=2=runs/v5_sigf_full_cifar_T2_s05" `
                                               "binary LIF T=2=runs/lif_cifar_T2_s03"

# ANN baselines (§6).  MIOPEN_FIND_MODE=FAST first: without it the ROCm conv
# path searches kernels for minutes per epoch.
$env:MIOPEN_FIND_MODE="FAST"; $env:MIOPEN_FIND_ENFORCE="NONE"
python ann_baseline.py --dataset mnist   --arch mlp --epochs 15                       # 98.35%
python ann_baseline.py --dataset mnist   --arch cnn --epochs 12 --normalize `
                       --width 32 64 128                                            # 99.63%
python ann_baseline.py --dataset cifar10 --arch mlp --epochs 15                       # 50.54%
python ann_baseline.py --dataset cifar10 --arch cnn --epochs 30 --normalize --augment `
                       --width 32 64 128                                            # 87.80%
```

Machine-readable: `runs/bench_mnist.json`, `runs/bench_cifar10.json`,
`runs/ann_{mnist,cifar10}_{mlp,cnn}.json`, and each run's `summary.json` / `metrics.csv`.
