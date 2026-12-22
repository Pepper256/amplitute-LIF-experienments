"""Draw the 12 (a, b) pairs for the affine-amplitude experiment.

The values are SAMPLED, not hand-picked, with a fixed seed so the grid is
reproducible.  Categories, as specified:

    a:  1 (exactly) | a < 1 (sampled) | a > 1 (sampled)
    b:  0 (exactly) | 0 < b < 1 (sampled) | 1 (exactly) | b > 1 (sampled)

Writes runs/affine_grid.csv and prints the grid.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parent / "runs"
SEED = 20261126

rng = np.random.default_rng(SEED)
a_lt = round(float(rng.uniform(0.20, 0.80)), 3)     # 0 < a < 1
a_gt = round(float(rng.uniform(1.30, 3.00)), 3)     # a > 1
b_mid = round(float(rng.uniform(0.20, 0.80)), 3)    # 0 < b < 1
b_gt = round(float(rng.uniform(1.50, 3.00)), 3)     # b > 1

AA = [("a=1", 1.0), (f"a<1 ({a_lt})", a_lt), (f"a>1 ({a_gt})", a_gt)]
BB = [("b=0", 0.0), (f"0<b<1 ({b_mid})", b_mid), ("b=1", 1.0), (f"b>1 ({b_gt})", b_gt)]

rows: list[tuple[float, float]] = []
print(f"seed {SEED}:  a<1 -> {a_lt}   a>1 -> {a_gt}   b in (0,1) -> {b_mid}   b>1 -> {b_gt}\n")
print(f"{'':14s}" + "".join(f"{lab:>16s}" for lab, _ in BB))
for alab, a in AA:
    line = f"{alab:14s}"
    for _, b in BB:
        line += f"{f'a={a:g} b={b:g}':>16s}"
        rows.append((a, b))
    print(line)

RUNS.mkdir(parents=True, exist_ok=True)
out = RUNS / "affine_grid.csv"
out.write_text("a,b\n" + "".join(f"{a},{b}\n" for a, b in rows), encoding="utf-8")
print(f"\n{len(rows)} runs -> {out}")
