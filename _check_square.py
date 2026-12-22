"""Unit check of f_shape='square' and 'square_const': f(z) = z^2 (+ c) on the firing side.

Product rule:  ds/dz = 2z*H(z) + f(0)*delta_hat(z),  with f(0) = 0 for square
and f(0) = c for square_const.
"""
import torch

from v5_neuron import spike


def check(shape: str, c: float) -> None:
    theta = 1.0
    print(f"\n{shape}  c={c:g}")
    print(f"  {'z':>7} {'s':>10} {'ds/dv':>10} {'predicted':>11}")
    for z in [-0.5, -0.05, 0.0, 0.05, 0.5, 2.0]:
        v = torch.tensor([theta + z], requires_grad=True)
        s = spike(v, theta=theta, slope=25.0, kind="fast_sigmoid", grad_mode="full",
                  amp_cap=float("inf"), f_shape=shape, f_const=c)
        s.backward()
        delta = 1.0 / (1.0 + 25.0 * abs(z)) ** 2
        f0 = 0.0 if shape == "square" else c
        pred = (2.0 * z if z >= 0 else 0.0) + f0 * delta
        print(f"  {z:7.2f} {float(s.detach()):10.4f} {float(v.grad):10.4f} {pred:11.4f}")


if __name__ == "__main__":
    check("square", 0.0)
    check("square_const", 1.0)
    check("square_const", 0.5)
