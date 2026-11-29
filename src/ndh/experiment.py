"""One experiment = one (option, method, cost, seed): build, train, evaluate (paper Section 5).

Shared by scripts/train_one.py (a single run) and scripts/run_sweep.py (the full grid of
Phase 8), so both run exactly the same code.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from torch import nn

from ndh.hedgers import FeedForwardHedger, NoTransactionBandHedger, WhalleyWilmottHedger
from ndh.market import make_time_grid
from ndh.options import OptionSpec
from ndh.train import MarketSetup, evaluate, train
from ndh.utils import set_seed

METHODS = ["band", "feedforward", "whalley_wilmott"]
STRIKES = {"european": 1.0, "lookback": 1.03}  # Sections 5.1 and 5.2


@dataclass
class RunResult:
    row: dict  # one line of the results table
    history: list[float]  # training loss per iteration (empty for Whalley-Wilmott)
    hedger: nn.Module


def make_hedger(method: str, option: OptionSpec, cfg: dict, cost: float) -> nn.Module:
    model = cfg["model"]
    if method == "feedforward":
        return FeedForwardHedger(option, model["n_layers"], model["n_units"])
    if method == "band":
        return NoTransactionBandHedger(
            option, model["n_layers"], model["n_units"], model.get("clamp_slope", 0.0)
        )
    if method == "whalley_wilmott":
        return WhalleyWilmottHedger(option, cost, cfg["risk"]["lam"])
    raise ValueError(f"unknown method: {method!r}")


def run_one(
    cfg: dict,
    option_kind: str,
    method: str,
    cost: float,
    seed: int,
    device: torch.device | str = "cpu",
    lr: float | None = None,
    progress: bool = False,
) -> RunResult:
    """Train (unless Whalley-Wilmott) and evaluate one hedger; fully determined by the seed."""
    device = torch.device(device)
    set_seed(seed)
    market, t = cfg["market"], cfg["training"]
    option = OptionSpec(option_kind, STRIKES[option_kind])
    grid = make_time_grid(market["maturity_days"], market["days_per_year"], market["time_grid"])
    sigma = market["sigma"]
    sigma = tuple(sigma) if isinstance(sigma, list) else sigma  # [low, high]: sampled per path
    setup = MarketSetup(
        option, grid, sigma, cost, cfg["risk"]["lam"], market["scheme"], str(device)
    )
    hedger = make_hedger(method, option, cfg, cost).to(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    lr = t["lr"] if lr is None else lr

    start = time.perf_counter()
    history: list[float] = []
    if any(p.requires_grad for p in hedger.parameters()):
        history = train(hedger, setup, t["n_paths"], t["n_iterations"], lr, generator, progress)
    result = evaluate(hedger, setup, t["n_paths"], t["n_eval"], generator)
    row = {
        "option": option_kind,
        "method": method,
        "cost": cost,
        "seed": seed,
        "lr": lr,
        "time_grid": market["time_grid"],
        "sigma": str(market["sigma"]),
        "n_paths": t["n_paths"],
        "n_iterations": t["n_iterations"] if history else 0,
        **result.as_dict(),
        "final_train_loss": history[-1] if history else float("nan"),
        "seconds": round(time.perf_counter() - start, 1),
    }
    return RunResult(row, history, hedger.cpu())
