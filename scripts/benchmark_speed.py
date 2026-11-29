"""Step 0.4: measure how long one training iteration takes on this machine.

The real hedging networks are built in Phases 5-6. This script times a stand-in with
the same size and the same amount of work, so we can decide early what runs on the
laptop and what goes to Kaggle:

* feed-forward style: the network is called once per time step, because each call
  needs the previous hedge as an input (Eq. 9);
* band-network style: the network does not need the previous hedge (Eq. 12), so all
  time steps go through it in one batch, followed by a cheap step-by-step clamp.

One "iteration" = simulate paths, run the hedge, compute the entropic loss, backpropagate
and take one Adam step, exactly the unit the paper counts (1,000 per training run).

Usage:  python scripts/benchmark_speed.py            (paper size: 50,000 paths)
        python scripts/benchmark_speed.py --n-paths 10000
"""

from __future__ import annotations

import argparse
import math
import platform
import time

import torch
from torch import nn

N_STEPS = 30  # T = 30/365, dt = 1/365
SIGMA, DT = 0.2, 1 / 365
# Full paper sweep: 22 costs x 5 seeds x 2 options, each trained for 1,000 iterations.
FULL_GRID_RUNS_PER_NETWORK = 22 * 5 * 2
ITERATIONS_PER_RUN = 1000


def mlp(in_features: int, out_features: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(4):
        layers += [nn.Linear(in_features if i == 0 else 32, 32), nn.ReLU()]
    layers.append(nn.Linear(32, out_features))
    return nn.Sequential(*layers)


def simulate(n_paths: int) -> torch.Tensor:
    z = torch.randn(N_STEPS, n_paths)
    log_s = torch.cumsum(SIGMA * math.sqrt(DT) * z - 0.5 * SIGMA**2 * DT, dim=0)
    return torch.cat([torch.ones(1, n_paths), torch.exp(log_s)])  # shape (N_STEPS + 1, n_paths)


def features(s: torch.Tensor) -> torch.Tensor:
    """Inputs per step: log-moneyness, time to maturity, volatility. Shape (N_STEPS, n_paths, 3)."""
    n_paths = s.shape[1]
    tau = torch.arange(N_STEPS, 0, -1, dtype=s.dtype)[:, None].expand(N_STEPS, n_paths) * DT
    return torch.stack([s[:-1].log(), tau, torch.full_like(tau, SIGMA)], dim=-1)


def iteration_feedforward(net: nn.Module, opt: torch.optim.Optimizer, n_paths: int) -> None:
    s = simulate(n_paths)
    x = features(s)
    hedge = torch.zeros(n_paths)
    pnl = torch.zeros(n_paths)
    for t in range(N_STEPS):
        prev = hedge
        hedge = torch.tanh(net(torch.cat([x[t], prev[:, None]], dim=1)).squeeze(1))
        pnl = pnl + hedge * (s[t + 1] - s[t]) - 1e-3 * s[t] * (hedge - prev).abs()
    pnl = pnl - torch.relu(s[-1] - 1.0)
    loss = torch.exp(-pnl).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()


def iteration_band(net: nn.Module, opt: torch.optim.Optimizer, n_paths: int) -> None:
    s = simulate(n_paths)
    bands = net(features(s))  # all time steps in one batch
    lower, upper = 0.5 - bands[..., 0], 0.5 + bands[..., 1]
    hedge = torch.zeros(n_paths)
    pnl = torch.zeros(n_paths)
    for t in range(N_STEPS):
        prev = hedge
        hedge = torch.minimum(torch.maximum(prev, lower[t]), upper[t])
        pnl = pnl + hedge * (s[t + 1] - s[t]) - 1e-3 * s[t] * (hedge - prev).abs()
    pnl = pnl - torch.relu(s[-1] - 1.0)
    loss = torch.exp(-pnl).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()  # GPU work is asynchronous: wait before reading the clock


def time_it(step, net: nn.Module, n_paths: int, repeats: int) -> float:
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(2):  # warm-up, not timed
        step(net, opt, n_paths)
    _sync()
    start = time.perf_counter()
    for _ in range(repeats):
        step(net, opt, n_paths)
    _sync()
    return (time.perf_counter() - start) / repeats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-paths", type=int, default=50_000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--device", default="cpu", help="cpu or cuda (Kaggle GPU)")
    args = parser.parse_args()

    torch.set_default_device(args.device)  # every tensor below is created on this device
    torch.manual_seed(0)
    print(f"Machine: {platform.processor() or platform.machine()} | torch {torch.__version__}")
    print(f"Device: {args.device} | CPU threads used by PyTorch: {torch.get_num_threads()}")
    print(f"Paths per iteration: {args.n_paths:,} | steps: {N_STEPS}\n")

    t_ff = time_it(iteration_feedforward, mlp(4, 1), args.n_paths, args.repeats)
    t_band = time_it(iteration_band, mlp(3, 2), args.n_paths, args.repeats)

    scale = 50_000 / args.n_paths  # rough: cost grows about linearly with paths
    per_net = FULL_GRID_RUNS_PER_NETWORK * ITERATIONS_PER_RUN
    hours = (t_ff + t_band) * scale * per_net / 3600

    print(f"Feed-forward network: {t_ff:.3f} s per iteration")
    print(f"Band network:         {t_band:.3f} s per iteration")
    print(f"One 1,000-iteration run (both networks): {(t_ff + t_band) * scale * 1000 / 60:.1f} min")
    print(f"Full paper sweep (440 runs) on this machine: about {hours:.0f} hours")


if __name__ == "__main__":
    main()
