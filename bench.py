"""Inference cost (time + space) of every trained model in this repo.

One protocol for everything, on this machine:

* **latency at batch = 1** — wall clock around one forward, synchronised before and
  after (what a caller waits for), median over ``--iters``.
* **throughput at batch = B** — samples/s from the same measurement.
* **space** — parameter bytes, and peak device memory during one batch-B forward.
* for spiking models, the events per sample (activity on real MNIST).

Wall clock instead of HIP events: the repo already found device timing unreliable for
short kernels on the 780M iGPU, and a T-step SNN is a long chain of tiny kernels.

    python bench.py                      # writes runs/bench.json
    python bench.py --iters 50 --batch 512
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE / "../../02_ann2snn"))   # append: never shadow our data.py
from data import get_loaders                      # noqa: E402
from train import make_model                      # noqa: E402

ANN_CKPT = HERE / "../../02_ann2snn/runs/ann_best.pt"
ANN_SUMMARY = HERE / "../../02_ann2snn/runs/ann_summary.json"
LIF25_CKPT = HERE / "../../01_direct_gradient/runs/best.pt"
LIF25_SUMMARY = HERE / "../../01_direct_gradient/runs/summary.json"
RUNS = HERE / "runs"

SNN_SPECS = [
    ("LIF T=25 (01 baseline)", LIF25_CKPT, LIF25_SUMMARY),
    ("LIF T=2", RUNS / "lif_T2/best.pt", RUNS / "lif_T2/summary.json"),
    ("v5 linear+sig T=2", RUNS / "v5_sig_T2/best.pt", RUNS / "v5_sig_T2/summary.json"),
    ("v5 linear+sig T=25", RUNS / "v5_sig_T25/best.pt", RUNS / "v5_sig_T25/summary.json"),
    ("v5 sigmoid+full T=2", RUNS / "v5_sigf_full_T2/best.pt",
     RUNS / "v5_sigf_full_T2/summary.json"),
    ("v5 sigmoid+sig T=2", RUNS / "v5_sigf_sig_T2/best.pt",
     RUNS / "v5_sigf_sig_T2/summary.json"),
    ("v5 sigmoid+full T=1", RUNS / "v5_sigf_full_T1/best.pt",
     RUNS / "v5_sigf_full_T1/summary.json"),
    ("v5 sigmoid+full T=25", RUNS / "v5_sigf_full_T25/best.pt",
     RUNS / "v5_sigf_full_T25/summary.json"),
    ("v5 tanh+0.5 T=1", RUNS / "v5_tanhc_full_T1/best.pt",
     RUNS / "v5_tanhc_full_T1/summary.json"),
    ("v5 tanh+0.5 T=2", RUNS / "v5_tanhc_full_T2/best.pt",
     RUNS / "v5_tanhc_full_T2/summary.json"),
    ("v5 tanh+0.5 T=25", RUNS / "v5_tanhc_full_T25/best.pt",
     RUNS / "v5_tanhc_full_T25/summary.json"),
]


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


@torch.inference_mode()
def timing(fn, dev: torch.device, iters: int, warmup: int) -> dict:
    for _ in range(warmup):
        fn()
    _sync(dev)
    ts: list[float] = []
    for _ in range(iters):
        _sync(dev)
        t0 = time.perf_counter()
        fn()
        _sync(dev)
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    med = statistics.median(ts)
    return {"median_ms": med,
            "p90_ms": ts[min(len(ts) - 1, int(0.9 * len(ts)))],
            "min_ms": ts[0],
            "calls_per_s": 1000.0 / med, "samples_per_s": 1000.0 / med}  # legacy key: calls/s


@torch.inference_mode()
def peak_mem_mib(fn, dev: torch.device) -> float | None:
    if dev.type != "cuda":
        return None
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    fn()
    _sync(dev)
    return torch.cuda.max_memory_allocated(dev) / 2 ** 20


def _train_info(summary_path: Path) -> dict:
    if not Path(summary_path).exists():
        return {}
    s = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    return {"train_s": s.get("wall_clock_s"), "test_acc": s.get("test_acc")}


def _mk_args(a: dict) -> argparse.Namespace:
    """Accept both arg schemas: this package's, and 01_direct_gradient's."""
    if "neuron" in a:
        return argparse.Namespace(**a)
    return argparse.Namespace(
        hidden=a["hidden"], T=a["T"], beta=a["beta"], thresh=a["thresh"],
        pi=1.0, amp_cap=float("inf"), slope=a.get("slope", 25.0),
        surrogate=a.get("surrogate", "fast_sigmoid"), grad_mode="full",
        neuron="lif", encoder=a.get("encoder", "direct"),
        readout="count", spike_norm="none", spike_norm_target=None,
        f_shape="linear")


def load_snn(ckpt_path: Path, dev: torch.device):
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    net = make_model(_mk_args(ck["args"])).to(dev)
    net.load_state_dict(ck["model"])
    net.eval()
    return net


def load_ann(dev: torch.device):
    from ann_model import ReLUMLP, folded_parameters
    ck = torch.load(ANN_CKPT, map_location=dev, weights_only=False)
    net = ReLUMLP(hidden=512, n_out=10, bn=True).to(dev)
    net.load_state_dict(ck["model"])
    net.eval()
    (w1, b1), (w2, b2), (w3, b3) = [tuple(t.detach().to(dev) for t in p)
                                    for p in folded_parameters(net)]

    def forward(x: torch.Tensor) -> torch.Tensor:      # deployed form: BN folded
        h = x.flatten(1)
        h = torch.relu(h @ w1.T + b1)
        h = torch.relu(h @ w2.T + b2)
        return h @ w3.T + b3

    return forward, net


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--device", default=None)
    ap.add_argument("--json-out", default=str(HERE / "runs_v6" / "bench.json"))
    a = ap.parse_args()

    dev = torch.device(a.device) if a.device else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    print(f"device {dev}  iters {a.iters}  warmup {a.warmup}  batch {a.batch}")

    x1 = torch.rand(1, 1, 28, 28, device=dev)
    xB = torch.rand(a.batch, 1, 28, 28, device=dev)
    xr, _ = next(iter(get_loaders(batch_size=min(a.batch, 512), val_size=0, seed=0)["test"]))
    xr = xr.to(dev)
    n_b = max(5, a.iters // 5)
    rows = []

    fwd, ann = load_ann(dev)
    n_par = sum(p.numel() for p in ann.parameters())
    rows.append({
        "model": "ANN 784-512-512-10 (BN folded)", "kind": "ann", "T": 1,
        "params": n_par,
        "param_KiB": sum(p.numel() * p.element_size() for p in ann.parameters()) / 1024,
        "macs_per_sample": n_par,
        "latency_b1": timing(lambda: fwd(x1), dev, a.iters, a.warmup),
        "throughput_bB": timing(lambda: fwd(xB), dev, n_b, 3),
        "peak_mem_MiB": peak_mem_mib(lambda: fwd(xB), dev),
        **_train_info(ANN_SUMMARY),
    })

    for name, ckpt, summ in SNN_SPECS:
        if not Path(ckpt).exists():
            print(f"  skip {name}: {ckpt} not found")
            continue
        net = load_snn(ckpt, dev)
        n_syn = net.fc1.weight.numel() + net.fc2.weight.numel()
        with torch.no_grad():
            _, _, st = net(xr, return_both=True)
        ev = st["hidden_events_per_sample"] * net.n_out
        layer1 = (1 if net.encoder == "direct" and net.cache_direct else net.T) * net.in_dim * net.hidden
        rows.append({
            "model": name, "kind": "snn", "T": net.T, "f_shape": net.cfg.f_shape,
            "params": sum(p.numel() for p in net.parameters()),
            "param_KiB": sum(p.numel() * p.element_size() for p in net.parameters()) / 1024,
            "synapses": n_syn,
            "state_KiB_per_sample": (net.hidden + net.n_out) * 4 / 1024,
            "layer1_macs_per_sample": layer1,
            "layer2_events_per_sample": ev,
            "dense_layer2_macs_per_sample": net.T * net.hidden * net.n_out,
            "total_ops_per_sample": layer1 + ev,  # hypothetical sparse implementation
            "latency_b1": timing(lambda m=net: m(x1), dev, a.iters, a.warmup),
            "throughput_bB": timing(lambda m=net: m(xB), dev, n_b, 3),
            "peak_mem_MiB": peak_mem_mib(lambda m=net: m(xB), dev),
            "mean_spike_value": st["mean_spike_value"],
            **_train_info(summ),
        })

    hdr = f"b{a.batch} ms"
    print(f"\n{'model':28s} {'params':>9s} {'wts KiB':>8s} {'T':>3s} {'b1 ms':>7s} "
          f"{'samp/s':>8s} {hdr:>8s} {'peak MiB':>9s} {'ev/样':>8s} {'test':>7s}")
    for r in rows:
        thr = r["throughput_bB"]
        ev = r.get("layer2_events_per_sample")
        acc = r.get("test_acc")
        pm = r.get("peak_mem_MiB")
        print(f"{r['model']:28s} {r['params']:9,d} {r['param_KiB']:8.0f} {r['T']:3d} "
              f"{r['latency_b1']['median_ms']:7.3f} "
              f"{1000.0 / (thr['median_ms'] / a.batch):8.0f} {thr['median_ms']:8.2f} "
              f"{(f'{pm:.0f}' if pm else '-'):>9s} "
              f"{(f'{ev:,.0f}' if ev else '-'):>8s} "
              f"{(f'{acc * 100:.2f}%' if acc else '-'):>7s}")

    print("\noperation accounting per sample (layer 1 is analogue under 'direct' encoding)")
    print(f"{'model':28s} {'layer1 MACs':>13s} {'layer2 events':>14s} {'total ops':>12s}")
    for r in rows:
        if r["kind"] == "ann":
            ops = r["macs_per_sample"]
            print(f"{r['model']:28s} {ops:13,d} {'-':>14s} {ops:12,d}")
        else:
            print(f"{r['model']:28s} {r['layer1_macs_per_sample']:13,d} "
                  f"{r['layer2_events_per_sample']:14,.0f} "
                  f"{r['total_ops_per_sample']:12,.0f}")

    out = Path(a.json_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"device": str(dev), "rows": rows}, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
