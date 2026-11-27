"""Why the T = 1 SNN needs the surrogate delta and the plain ANN does not, quantified.

At initialisation both models are the same affine map followed by the same gate.
The only difference is where the gate sits:

    ANN :  z = W1 x + b1
    SNN :  z = beta-accumulated (W1 (s x) + b1) - theta,   theta = 1

With PyTorch's default init the ANN's z straddles zero and about half the units
start switched on; the SNN's z is shifted down by exactly theta, so (almost)
nothing starts on, H(z) = 0, and the branch term of the product rule is
identically zero -- leaving the surrogate delta as the only way to get the first
spike.  This probe measures that, plus the sigmoid slope the branch term would
have once units do switch on.

    python probe_init_gate.py            # forward only, no weight updates
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ann_baseline import build_loaders
from data import input_dim

HIDDEN, SEED, BETA, THETA = 1000, 0, 0.9, 1.0


def main() -> int:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class A:
        dataset = "mnist"
        batch = 1024
        seed = SEED
        val_size = 5000
        normalize = False
        augment = False

    ld = build_loaders(A, dev)
    torch.manual_seed(SEED)
    fc = nn.Linear(input_dim("mnist"), HIDDEN).to(dev)

    xs = torch.cat([x for x, _ in ld["test"]][:6], 0).flatten(1).to(dev)
    with torch.no_grad():
        drive = fc(xs)                                   # t = 1 input current, scale 1
        print(f"MNIST test subset {xs.shape[0]} images, drive std {drive.std():.4f}, "
              f"mean {drive.mean():+.4f}, |drive| mean {drive.abs().mean():.4f}")

        for label, z, s in (("ANN   z = drive",                      drive, 1.0),
                            ("SNN T=1  z = drive*1.0 - 1",            drive - THETA, 1.0),
                            ("SNN T=2  z = 1.9*drive*0.5 - 1",        (1 + BETA) * drive * 0.5 - THETA, 0.5)):
            on = (z > 0).float()
            sig = torch.sigmoid(z)
            d = (sig * (1 - sig) * on)
            print(f"  {label:34s} on {on.mean() * 100:5.1f}% of units   "
                  f"branch slope |f'H| mean {d.mean():.5f}   "
                  f"f(0)=0.5 delta at z=0: 0.5")

    print("\nreading: the ANN starts with ~half the units on, so its branch term is")
    print("alive from step 1; the SNN starts with (almost) none on, so at b = 0 its")
    print("gradient would be exactly 0 and the delta term is what bootstraps it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
