"""Unit check of f_shape='sigmoid_bias': f(z) = sigmoid(z) + c on the firing side.

Product rule:  ds/dz = sigma'(z)*H(z) + (0.5 + c)*delta_hat(z).

Note the structural point this domain is for: since s = sigma(z) + c,
the charge readout becomes  sum_t sigma(z_t)  +  c * (number of spikes), i.e. a
mixture of the charge readout and the count readout, with mixing weight c.  At
c = 0 it is the plain sigmoid; as c grows it tends to the count readout.
"""
import torch

from v5_neuron import spike


def check(c: float) -> None:
    theta = 1.0
    print(f"\nsigmoid_bias  c={c:g}   f(0) = {0.5 + c:g}   range per spike = "
          f"({0.5 + c:g}, {1.0 + c:g})")
    print(f"  {'z':>7} {'s':>10} {'ds/dv':>10} {'predicted':>11}")
    for z in [-2.0, -0.5, -0.05, 0.0, 0.05, 1.0, 3.0]:
        v = torch.tensor([theta + z], requires_grad=True)
        s = spike(v, theta=theta, slope=25.0, kind="fast_sigmoid", grad_mode="full",
                  amp_cap=float("inf"), f_shape="sigmoid_bias", f_const=c)
        s.backward()
        delta = 1.0 / (1.0 + 25.0 * abs(z)) ** 2
        sig = 1.0 / (1.0 + torch.exp(torch.tensor(-z)))
        branch = float(sig * (1 - sig)) if z >= 0 else 0.0
        pred = branch + (0.5 + c) * delta
        print(f"  {z:7.2f} {float(s.detach()):10.4f} {float(v.grad):10.4f} {pred:11.4f}")


if __name__ == "__main__":
    check(0.0)      # reduces to the plain sigmoid
    check(0.6)      # f(0) = 1.1  > 1
    check(2.0)      # f(0) = 2.5
