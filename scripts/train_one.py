"""Train and evaluate ONE hedger at ONE cost, then print and save the result.

Examples (from the project folder, with the virtual environment active):

    python scripts/train_one.py --config configs/dev.yaml --cost 0.001
    python scripts/train_one.py --config configs/dev.yaml --cost 0.001 --method band
    python scripts/train_one.py --config configs/dev.yaml --cost 0.001 --method whalley_wilmott
    python scripts/train_one.py --config configs/base.yaml --cost 0.00055 --option lookback

The full sweeps of Phase 8 call the same functions for every cost and seed.
Results are written to runs/ (ignored by Git).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from ndh.config import load_config
from ndh.hedgers import FeedForwardHedger, NoTransactionBandHedger, WhalleyWilmottHedger
from ndh.market import make_time_grid
from ndh.options import OptionSpec
from ndh.train import MarketSetup, evaluate, train
from ndh.utils import get_device, set_seed

METHODS = ["feedforward", "band", "whalley_wilmott"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/dev.yaml")
    parser.add_argument("--method", default="feedforward", choices=METHODS)
    parser.add_argument("--option", choices=["european", "lookback"], help="override the config")
    parser.add_argument("--cost", type=float, required=True, help="transaction cost rate c")
    parser.add_argument("--seed", type=int, help="default: the config's first seed")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.option:
        cfg["option"]["kind"] = args.option
        cfg["option"]["strike"] = 1.0 if args.option == "european" else 1.03
    seed = args.seed if args.seed is not None else cfg["seeds"][0]
    set_seed(seed)
    device = get_device(cfg["device"])
    market = cfg["market"]

    option = OptionSpec.from_config(cfg)
    grid = make_time_grid(market["maturity_days"], market["days_per_year"], market["time_grid"])
    setup = MarketSetup(
        option, grid, market["sigma"], args.cost, cfg["risk"]["lam"], market["scheme"], str(device)
    )
    model = cfg["model"]
    if args.method == "feedforward":
        hedger = FeedForwardHedger(option, model["n_layers"], model["n_units"])
    elif args.method == "band":
        hedger = NoTransactionBandHedger(
            option, model["n_layers"], model["n_units"], model.get("clamp_slope", 0.0)
        )
    else:  # Eq. (20): a formula, nothing to train
        hedger = WhalleyWilmottHedger(option, args.cost, cfg["risk"]["lam"])
    hedger.to(device)
    generator = torch.Generator(device=device).manual_seed(seed)

    t = cfg["training"]
    start = time.perf_counter()
    history = []
    if any(p.requires_grad for p in hedger.parameters()):
        history = train(
            hedger, setup, t["n_paths"], t["n_iterations"], t["lr"], generator, progress=True
        )
    result = evaluate(hedger, setup, t["n_paths"], t["n_eval"], generator)
    minutes = (time.perf_counter() - start) / 60

    print(f"\n{args.method} | {option.kind} | c = {args.cost:g} | seed {seed} | {minutes:.1f} min")
    if history:
        print(f"first / last training loss: {history[0]:.6f} / {history[-1]:.6f}")
    print(f"evaluation loss  : {result.loss:.6f} +- {result.loss_std:.6f}")
    print(f"utility (paper)  : {result.utility:.6f}")
    print(f"evaluation price : {result.price:.6f} +- {result.price_std:.6f}")

    out = Path("runs") / cfg["experiment"]["name"]
    out.mkdir(parents=True, exist_ok=True)
    name = f"{args.method}_{option.kind}_c{args.cost:g}_s{seed}.json"
    record = {"args": vars(args), "config": cfg, "history": history, **result.as_dict()}
    (out / name).write_text(json.dumps(record, indent=1))
    print(f"saved {out / name}")


if __name__ == "__main__":
    main()
